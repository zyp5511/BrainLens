"""Display-only reference montages for the multi-channel Reader.

A montage row is a fixed linear combination of acquired channels (``parents``/``weights``), so the
existing reader path reads the full-rate signal, re-references, filters and only then decimates.
Nothing here is written to a run: saved counts, events and the Triad panel keep their own montage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .models import ChannelSpec, RecordingSpec, ToolkitError, canonical_digest

AVERAGE = "average"
CUSTOM_BIPOLAR = "custom_bipolar"
LONGITUDINAL = "longitudinal_bipolar"
DISPLAY_MONTAGES = (AVERAGE, CUSTOM_BIPOLAR, LONGITUDINAL)

POSITIVE_UP = "positive_up"
NEGATIVE_UP = "negative_up"
POLARITIES = (POSITIVE_UP, NEGATIVE_UP)

MONTAGE_FORMAT = "brainlens-display-montage"
MAX_PAIRS = 128
MAX_LABEL_CHARS = 32
MAX_JSON_CHARS = 20_000

_REFERENCE_KINDS = frozenset({"seeg", "ecog", "eeg"})
_BAD, _NON_VOLTAGE, _NOT_EEG = "bad", "non-voltage", "not EEG/SEEG/ECoG"

# Standard 10-20 longitudinal chains: temporal and parasagittal on both sides, plus midline.
_LONGITUDINAL_CHAINS: tuple[tuple[str, ...], ...] = (
    ("Fp1", "F7", "T3", "T5", "O1"),
    ("Fp1", "F3", "C3", "P3", "O1"),
    ("Fp2", "F8", "T4", "T6", "O2"),
    ("Fp2", "F4", "C4", "P4", "O2"),
    ("Fz", "Cz", "Pz"),
)
# Electrodes renamed by the 10-20 revision: either acquired label denotes the same site.
_SYNONYMS = {"T3": ("T3", "T7"), "T4": ("T4", "T8"), "T5": ("T5", "P7"), "T6": ("T6", "P8")}


@dataclass(frozen=True)
class MontageRow:
    """One displayed trace: ``label`` is its unique identity, ``source_id`` the acquired channel it navigates to."""

    label: str
    source_id: str
    inputs: tuple[tuple[str, float], ...]
    pair: tuple[str, str] | None = None  # acquired (anode, cathode) ids; None for average rows


@dataclass(frozen=True)
class DisplayMontage:
    kind: str
    rows: tuple[MontageRow, ...]
    reference_ids: tuple[str, ...] = ()
    excluded: tuple[tuple[str, str], ...] = ()  # (channel name, reason) kept out of the average pool
    absent: tuple[str, ...] = ()  # longitudinal pairs without an unambiguous acquired match
    document: dict[str, Any] | None = None
    digest: str = ""

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        return tuple(row.pair for row in self.rows if row.pair is not None)


def normalize_polarity(polarity: str | None) -> str:
    """Return the validated polarity; the Reader default keeps positive values pointing up."""
    value = POSITIVE_UP if polarity is None else str(polarity)
    if value not in POLARITIES:
        raise ToolkitError("invalid_polarity", f"Polarity must be one of {', '.join(POLARITIES)}; got {value!r}.", polarity=value)
    return value


def _is_bad(rec: RecordingSpec, ch: ChannelSpec) -> bool:
    """A channel is bad when a BAD marker naming it (or any channel) covers the whole recording.

    Channel-status markers carry the channel name while other markers carry its id.
    """
    duration = rec.duration
    for m in rec.markers:
        if not m.label.upper().startswith("BAD"):
            continue
        if m.channels and not any(token in {ch.id, ch.name} for token in m.channels):
            continue
        if m.source == "channel_status" or (m.start <= 1e-9 and m.end >= duration - 1e-9):
            return True
    return False


def channel_exclusion_reason(
    rec: RecordingSpec, ch: ChannelSpec, run_excluded: frozenset[str] = frozenset(),
) -> str | None:
    """Why a channel cannot join a common-average reference pool; None when it is a good EEG channel."""
    if ch.unit != "V":
        return _NON_VOLTAGE
    if ch.is_auxiliary or ch.kind not in _REFERENCE_KINDS:
        return _NOT_EEG
    if ch.id in run_excluded:
        return "excluded by run"
    if _is_bad(rec, ch):
        return _BAD
    return None


def good_channels(rec: RecordingSpec, run_excluded: frozenset[str] = frozenset()) -> list[ChannelSpec]:
    return [ch for ch in rec.channels if channel_exclusion_reason(rec, ch, run_excluded) is None]


def resolve_acquired(rec: RecordingSpec, token: str) -> ChannelSpec:
    """Resolve one acquired channel by id, name or original label; never a positional or fuzzy match."""
    text = str(token).strip()
    exact = [c for c in rec.channels if text in {c.id, c.name, c.original_label}]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ToolkitError("montage_channel_ambiguous", f"Channel {token!r} names {len(exact)} acquired channels; use its exact id.", channel=token)
    low = text.casefold()
    loose = [c for c in rec.channels if low in {c.id.casefold(), c.name.casefold(), c.original_label.casefold()}]
    if len(loose) == 1:
        return loose[0]
    if len(loose) > 1:
        raise ToolkitError("montage_channel_ambiguous", f"Channel {token!r} matches {len(loose)} acquired channels; use its exact id.", channel=token)
    raise ToolkitError("montage_channel_not_found", f"Channel {token!r} is not an acquired channel of recording {rec.slug!r}.", channel=token)


def _row_channel(row: MontageRow, rec: RecordingSpec) -> ChannelSpec:
    raw = {c.id: c for c in rec.channels}
    primary = raw[row.source_id]
    inputs = dict(row.inputs)
    return ChannelSpec(
        id="dm_" + canonical_digest({"kind": "bipolar" if row.pair else "average", "label": row.label, "inputs": row.inputs})[:16],
        name=row.label,
        original_label=row.label,
        kind=primary.kind,
        unit="V",
        source_unit="V",
        contacts=list(dict.fromkeys(ct for cid in inputs if cid in raw for ct in (raw[cid].contacts or [raw[cid].name]))),
        parents=list(inputs),
        weights=[inputs[cid] for cid in inputs],
        shaft=primary.shaft,
        contact_index=primary.contact_index,
        is_auxiliary=False,
    )


def montage_channels(rec: RecordingSpec, montage: DisplayMontage) -> list[ChannelSpec]:
    """Virtual channel definitions; the reader combines their full-rate parents as for run-derived channels."""
    return [_row_channel(row, rec) for row in montage.rows]


def _tokens(value: Any) -> list[str]:
    if isinstance(value, str):
        value = value.strip()
        value = json.loads(value) if value.startswith("[") else [part for part in value.split(",")]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ToolkitError("invalid_montage", "Reference channels must be a list of acquired channel names.")
    return [item.strip() for item in value if item.strip()]


def build_average(
    rec: RecordingSpec, reference_pool: Any = None, run_excluded: frozenset[str] = frozenset(),
) -> DisplayMontage:
    """Common average reference of the good EEG/SEEG/ECoG channels; bad and non-voltage channels stay out."""
    excluded = [(c.name, reason) for c in rec.channels if (reason := channel_exclusion_reason(rec, c, run_excluded)) is not None]
    eligible = good_channels(rec, run_excluded)
    if reference_pool is not None:
        pool = [resolve_acquired(rec, token) for token in _tokens(reference_pool)]
        for ch in pool:
            reason = channel_exclusion_reason(rec, ch, run_excluded)
            if reason is not None:
                raise ToolkitError(
                    "montage_channel_not_good",
                    f"Channel {ch.name!r} cannot join the reference pool ({reason}). Only good EEG/SEEG/ECoG voltage channels are averaged.",
                    channel=ch.name,
                )
    else:
        pool = eligible
    seen: set[str] = set()
    pool = [ch for ch in pool if not (ch.id in seen or seen.add(ch.id))]
    if len(pool) < 2:
        raise ToolkitError(
            "montage_unavailable",
            "Common average reference needs at least 2 good EEG/SEEG/ECoG voltage channels; "
            f"recording {rec.slug!r} has {len(pool)}.",
            recording=rec.slug,
        )
    ids = [ch.id for ch in pool]
    ref_ids = set(ids)
    share = -1.0 / len(pool)
    rows = tuple(
        MontageRow(ch.name, ch.id, ((ch.id, 1.0 + (share if ch.id in ref_ids else 0.0)),
                                    *((cid, share) for cid in ids if cid != ch.id)))
        for ch in eligible
    )
    document = {
        "format": MONTAGE_FORMAT, "version": 1, "kind": AVERAGE,
        "recording": {"id": rec.id, "fingerprint": rec.fingerprint},
        "reference_channels": [ch.name for ch in pool],
    }
    return DisplayMontage(AVERAGE, rows, tuple(ids), tuple(excluded), (), document, canonical_digest(document))


def _pair_items(payload: Any) -> list[Any]:
    if isinstance(payload, dict):
        kind = payload.get("kind", CUSTOM_BIPOLAR)
        if payload.get("format", MONTAGE_FORMAT) != MONTAGE_FORMAT or kind != CUSTOM_BIPOLAR:
            raise ToolkitError("invalid_montage", "Expected a bipolar display montage document (kind 'custom_bipolar').")
        pairs = payload.get("pairs")
    else:
        pairs = payload
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ToolkitError("invalid_montage", f"A bipolar montage needs 1–{MAX_PAIRS} pairs.", pairs=len(pairs) if isinstance(pairs, list) else None)
    return pairs


def _pair_field(item: Any, key: str, index: int) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 64:
        raise ToolkitError("invalid_montage", f"Pair {index + 1}: {key!r} must be a channel name.", pair=index + 1)
    return value.strip()


def _check_identity(item: Any, key: str, resolved: ChannelSpec) -> None:
    saved = item.get(key)
    if saved is not None and saved != resolved.id:
        raise ToolkitError(
            "montage_channel_mismatch",
            f"{resolved.name!r} is acquired channel {resolved.id!r}, but the montage file expects {saved!r}; "
            "the recording changed since this montage was saved.",
            channel=resolved.name,
            expected=saved,
        )


def build_custom_bipolar(rec: RecordingSpec, montage_json: str | None) -> DisplayMontage:
    """Named bipolar pairs bound to exact acquired identities (``anode − cathode``)."""
    if not montage_json or not str(montage_json).strip():
        raise ToolkitError("invalid_montage", "Select bipolar pairs before choosing the custom bipolar montage.")
    if len(str(montage_json)) > MAX_JSON_CHARS:
        raise ToolkitError("invalid_montage", f"Montage JSON exceeds {MAX_JSON_CHARS} characters.")
    try:
        payload = json.loads(montage_json)
    except (TypeError, ValueError) as exc:
        raise ToolkitError("invalid_montage", f"Montage JSON is not valid: {exc}") from exc
    if isinstance(payload, dict):
        saved = payload.get("recording")
        if isinstance(saved, dict) and (
            (saved.get("id") not in {None, rec.id}) or (saved.get("fingerprint") not in {None, rec.fingerprint})
        ):
            raise ToolkitError(
                "montage_recording_mismatch",
                "This montage was saved for another recording; channel identities no longer match.",
                recording=rec.slug,
            )
    by_id = {c.id: c for c in rec.channels}
    rows: list[MontageRow] = []
    labels: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for index, item in enumerate(_pair_items(payload)):
        if not isinstance(item, dict):
            raise ToolkitError("invalid_montage", f"Pair {index + 1} must be an object with anode and cathode.", pair=index + 1)
        anode = resolve_acquired(rec, _pair_field(item, "anode", index))
        cathode = resolve_acquired(rec, _pair_field(item, "cathode", index))
        _check_identity(item, "anode_id", anode)
        _check_identity(item, "cathode_id", cathode)
        if anode.id == cathode.id:
            raise ToolkitError("montage_pair_invalid", f"Pair {index + 1}: anode and cathode are the same channel ({anode.name!r}).", pair=index + 1)
        for ch in (anode, cathode):
            if ch.unit != "V":
                raise ToolkitError("montage_channel_not_voltage", f"Pair {index + 1}: {ch.name!r} has no verified voltage unit ({ch.source_unit!r}).", channel=ch.name)
        if (anode.id, cathode.id) in seen_pairs or (cathode.id, anode.id) in seen_pairs:
            raise ToolkitError("montage_duplicate_pair", f"Pair {index + 1} ({anode.name}-{cathode.name}) is already in this montage.", pair=index + 1)
        seen_pairs.add((anode.id, cathode.id))
        name = item.get("name")
        label = (name.strip() if isinstance(name, str) and name.strip() else f"{anode.name}-{cathode.name}")[:MAX_LABEL_CHARS]
        if any(ord(ch) < 32 for ch in label):
            raise ToolkitError("invalid_montage", f"Pair {index + 1}: name contains control characters.", pair=index + 1)
        if label.casefold() in labels:
            raise ToolkitError("montage_duplicate_label", f"Pair name {label!r} is used twice; each displayed pair needs a unique name.", pair=index + 1)
        labels.add(label.casefold())
        rows.append(MontageRow(label, anode.id, ((anode.id, 1.0), (cathode.id, -1.0)), (anode.id, cathode.id)))
    document = {
        "format": MONTAGE_FORMAT, "version": 1, "kind": CUSTOM_BIPOLAR,
        "name": payload["name"] if isinstance(payload, dict) and isinstance(payload.get("name"), str) else None,
        "recording": {"id": rec.id, "fingerprint": rec.fingerprint},
        "pairs": [
            {"name": row.label, "anode": by_id[row.pair[0]].name, "cathode": by_id[row.pair[1]].name,
             "anode_id": row.pair[0], "cathode_id": row.pair[1]}
            for row in rows
        ],
    }
    return DisplayMontage(CUSTOM_BIPOLAR, tuple(rows), (), (), (), document, canonical_digest(document))


def build_longitudinal(rec: RecordingSpec) -> DisplayMontage:
    """Standard 10-20 longitudinal bipolar montage; only exact acquired scalp labels match, absent pairs are listed."""
    if rec.modality != "scalp":
        raise ToolkitError("montage_unavailable", "The 10-20 longitudinal montage applies to scalp EEG recordings.", recording=rec.slug)
    by_id = {c.id: c for c in rec.channels}
    slots: dict[str, ChannelSpec | str] = {}
    for chain in _LONGITUDINAL_CHAINS:
        for name in chain:
            if name in slots:
                continue
            wanted = {label.casefold() for label in _SYNONYMS.get(name, (name,))}
            hits = [
                c for c in rec.channels
                if c.unit == "V" and not c.is_auxiliary
                and ({c.name.strip().casefold(), c.original_label.strip().casefold()} & wanted)
            ]
            slots[name] = hits[0] if len(hits) == 1 else ("ambiguous: " + ", ".join(sorted(c.name for c in hits)) if hits else "missing")
    rows: list[MontageRow] = []
    absent: list[str] = []
    for chain in _LONGITUDINAL_CHAINS:
        for anode, cathode in zip(chain, chain[1:]):
            a, b = slots[anode], slots[cathode]
            if isinstance(a, ChannelSpec) and isinstance(b, ChannelSpec):
                rows.append(MontageRow(f"{a.name}-{b.name}", a.id, ((a.id, 1.0), (b.id, -1.0)), (a.id, b.id)))
            else:
                why = [f"{n} {slots[n]}" for n in (anode, cathode) if not isinstance(slots[n], ChannelSpec)]
                absent.append(f"{anode}-{cathode} ({'; '.join(why)})")
    if not rows:
        raise ToolkitError(
            "montage_unavailable",
            "No 10-20 longitudinal bipolar pair matches an exact acquired scalp label (Fp1, F7, T3/T7, …); "
            "use custom bipolar pairs instead.",
            recording=rec.slug,
        )
    document = {
        "format": MONTAGE_FORMAT, "version": 1, "kind": LONGITUDINAL,
        "recording": {"id": rec.id, "fingerprint": rec.fingerprint},
        "pairs": [{"name": row.label, "anode": by_id[row.pair[0]].name, "cathode": by_id[row.pair[1]].name,
                   "anode_id": row.pair[0], "cathode_id": row.pair[1]} for row in rows],
        "absent_pairs": absent,
    }
    return DisplayMontage(LONGITUDINAL, tuple(rows), (), (), tuple(absent), document, canonical_digest(document))


def build_display_montage(
    rec: RecordingSpec,
    montage: str,
    *,
    montage_json: str | None = None,
    reference_pool: Any = None,
    run_excluded: frozenset[str] = frozenset(),
) -> DisplayMontage:
    if montage == AVERAGE:
        if rec.reference == "bipolar":
            raise ToolkitError(
                "montage_unavailable",
                "Recording is already bipolar; a common average of difference channels is not defined.",
                recording=rec.slug,
            )
        return build_average(rec, reference_pool, run_excluded)
    if montage == CUSTOM_BIPOLAR:
        return build_custom_bipolar(rec, montage_json)
    if montage == LONGITUDINAL:
        return build_longitudinal(rec)
    raise ToolkitError("invalid_montage", f"Unknown display montage {montage!r}.", montage=montage)


def montage_options(rec: RecordingSpec, run_excluded: frozenset[str] = frozenset()) -> dict[str, dict[str, Any]]:
    """Which display montages this recording supports, so the UI can disable the rest with a reason."""
    good = len(good_channels(rec, run_excluded))
    voltage = sum(1 for c in rec.channels if c.unit == "V")
    longitudinal: dict[str, Any] = {"available": False, "reason": "scalp EEG recordings only"}
    if rec.modality == "scalp":
        try:
            longitudinal = {"available": True, "reason": None, "pairs": len(build_longitudinal(rec).rows)}
        except ToolkitError as exc:
            longitudinal = {"available": False, "reason": exc.message}
    average_reason = None
    if rec.reference == "bipolar":
        average_reason = "recording is already bipolar"
    elif good < 2:
        average_reason = "needs at least 2 good EEG/SEEG/ECoG voltage channels"
    return {
        AVERAGE: {"available": average_reason is None, "reason": average_reason, "good_channels": good},
        CUSTOM_BIPOLAR: {"available": voltage >= 2, "reason": None if voltage >= 2 else "needs at least 2 voltage channels"},
        LONGITUDINAL: longitudinal,
    }


def montage_notice(rec: RecordingSpec, montage: DisplayMontage) -> str:
    """Explicit statement of what the traces are and which saved analysis they do not touch."""
    if montage.kind == AVERAGE:
        note = (
            f"Display montage: common average reference over {len(montage.reference_ids)} good channel(s) "
            "(display-only; saved counts, event overlays and the Triad panel stay on the run/acquired channel)"
        )
        if montage.excluded:
            names = ", ".join(f"{name} ({reason})" for name, reason in montage.excluded[:6])
            note += f". Reference pool excludes: {names}" + ("…" if len(montage.excluded) > 6 else "")
        return note + "."
    if montage.kind == LONGITUDINAL:
        note = (
            f"Display montage: 10-20 longitudinal bipolar, {len(montage.rows)} pair(s) matched "
            "(T3/T4/T5/T6 = T7/T8/P7/P8; display-only; the Triad panel and interval exclusion use each pair's first channel)"
        )
        if montage.absent:
            note += f". Absent: {'; '.join(montage.absent[:6])}" + ("…" if len(montage.absent) > 6 else "")
        return note + "."
    return (
        f"Display montage: custom bipolar pairs ({len(montage.rows)} pair(s); display-only; "
        "the Triad panel and interval exclusion use each pair's first channel)."
    )


def montage_details(montage: DisplayMontage, rec: RecordingSpec) -> dict[str, Any]:
    by_id = {c.id: c for c in rec.channels}
    return {
        "kind": montage.kind,
        "digest": montage.digest,
        "document": montage.document,
        "reference_pool": [by_id[cid].name for cid in montage.reference_ids],
        "excluded": [{"channel": name, "reason": reason} for name, reason in montage.excluded],
        "absent_pairs": list(montage.absent),
        "rows": [
            {"label": row.label, "source_channel": by_id[row.source_id].name,
             "pair": [by_id[row.pair[0]].name, by_id[row.pair[1]].name] if row.pair else None}
            for row in montage.rows
        ],
    }
