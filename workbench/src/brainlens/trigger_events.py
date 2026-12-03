"""Extract rising-edge trigger onsets from an explicitly selected acquired analog voltage channel.

Operates on bounded recording-clock windows using verified native physical samples without scanning
the entire file on window changes. Saved trigger onsets are written as recording-wide local review
annotations (``channel=None``, ``duration=0``) through ``review_annotations.import_review_annotations_tsv``
without modifying source acquisition files or clinical HFO judgments.

Response contract for ``trigger_events(store, body, *, save=False)``:

Request ``body`` (JSON object):
    case: Registered case slug.
    recording: Registered recording slug.
    fingerprint: Expected active recording fingerprint.
    channel: Explicitly selected acquired analog voltage channel (name, id, or original label).
    threshold_uv: Physical voltage threshold in microvolts (µV); converted once to volts.
    start: Window start in recording-clock seconds (finite, >= 0).
    end: Window end in recording-clock seconds (finite, > start, <= recording duration).
    label: Annotation ``trial_type`` label (validated via ``review_annotations`` rules).
    preview_digest: Required when ``save=True``; must match the recomputed digest for the active
        verified recording snapshot and parameters.

Response (JSON-serializable dict):
    mode: ``"preview"`` or ``"save"``.
    case: Case slug.
    recording: Recording slug.
    recording_fingerprint: Verified active recording fingerprint.
    channel: Metadata for the resolved acquired analog voltage channel
        (``id``, ``name``, ``original_label``, ``unit``, ``source_unit``, ``sfreq_hz``, ``native_rate``).
    threshold_uv: Parsed threshold in µV.
    window: ``{"start_seconds", "end_seconds", "duration_seconds"}``.
    label: Validated annotation label.
    annotation_scope: ``"recording"`` (saved annotations are recording-wide with ``channel=None``).
    count: Number of detected rising-edge onsets in ``[start, end)``.
    onsets_seconds: Sorted list of recording-clock onset times in seconds.
    preview_digest: Deterministic SHA-256 hex digest binding parameters, recording, and onsets.
    pieces_scanned: Number of continuous recorded pieces intersecting the window.
    gaps_in_window: List of ``{"start_seconds", "end_seconds"}`` recording clock gaps in the window.
    limits: ``{"max_window_seconds", "max_samples", "max_events"}``.

    Additional keys returned only when ``save=True``:
    saved: Count of newly added recording-wide local annotations (0 on duplicate repeat save).
    skipped_duplicates: Count of detected onsets already present in local annotations.
    total_annotations: Total local annotations stored for this recording snapshot.
    revision: Current snapshot revision of ``review_annotations.json``.
"""

from __future__ import annotations

import math
import re
import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .io_integrity import verified_window_source, verify_raw_filenames, verify_source_recording_integrity
from .io_signals import _VOLT_UNITS, _read_edf_bdf_native_slice, open_mne_raw
from .models import ChannelSpec, RecordingPiece, RecordingSpec, ToolkitError, canonical_digest
from .review_annotations import (
    _BOUNDARY_EPS,
    _check_fingerprint,
    _parse_number,
    _validate_label,
    _validate_target,
    format_events_tsv,
    import_review_annotations_tsv,
)
from .storage import WorkbenchStore
from .triad_views import _READER_CACHE

MAX_WINDOW_SECONDS = 600.0
MAX_WINDOW_SAMPLES = 2_000_000
MAX_TRIGGER_EVENTS = 1000
_CHUNK_SAMPLES = 131_072
_DIGITAL_STATUS_LABELS = frozenset({"status", "bdf status", "bdf_status"})
_PACKED_STIM_RE = re.compile(r"^sti[\s_-]*0*\d+$", re.IGNORECASE)


def _reject(code: str, message: str, **details: Any) -> None:
    raise ToolkitError(code, message, **details)


def _require_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        _reject("invalid_trigger_request", "Trigger extraction request body must be a JSON object.")
    return body


def _require_fingerprint(rec: RecordingSpec, body: dict[str, Any]) -> str:
    fp = body.get("fingerprint")
    if not isinstance(fp, str) or not fp.strip():
        _reject(
            "invalid_trigger_request",
            "Provide the active recording fingerprint before previewing or saving trigger onsets.",
        )
    _check_fingerprint(rec, fp.strip())
    return rec.fingerprint


def _resolve_analog_trigger_channel(rec: RecordingSpec, raw_channel: Any) -> tuple[int, ChannelSpec]:
    if not isinstance(raw_channel, str) or not raw_channel.strip():
        _reject("invalid_trigger_channel", "Select an acquired analog voltage channel.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_channel):
        _reject("invalid_trigger_channel", "Channel name contains invalid control characters.")
    token = raw_channel.strip()

    exact = [(i, c) for i, c in enumerate(rec.channels) if token in {c.name, c.id, c.original_label}]
    chosen: tuple[int, ChannelSpec] | None = None
    if len(exact) == 1:
        chosen = exact[0]
    elif len(exact) > 1:
        by_name = [(i, c) for i, c in exact if c.name == token]
        if len(by_name) == 1:
            chosen = by_name[0]
        else:
            _reject("invalid_trigger_channel", f"Channel {token!r} is ambiguous in recording {rec.slug!r}.")
    else:
        low = token.casefold()
        folded = [
            (i, c)
            for i, c in enumerate(rec.channels)
            if low in {c.name.casefold(), c.id.casefold(), c.original_label.casefold()}
        ]
        if len(folded) == 1:
            chosen = folded[0]
        else:
            _reject("channel_not_acquired", f"Channel {token!r} is not an acquired channel of {rec.slug!r}.", channel=token)

    assert chosen is not None
    ch_idx, ch = chosen

    # Explicitly reject digital BDF Status and packed digital trigger channels before unit checks
    # so digital status channels are rejected even if a file header mislabels them with voltage units.
    suffix = Path(rec.path).suffix.lower()
    labels_lower = {
        tok.strip().lower()
        for tok in (ch.name, ch.original_label)
        if isinstance(tok, str) and tok.strip()
    }
    if suffix == ".bdf" and (labels_lower & _DIGITAL_STATUS_LABELS):
        _reject(
            "unsupported_trigger_channel",
            f"Channel {ch.name!r} is a digital BDF Status/packed trigger channel; select an analog voltage channel.",
            channel=ch.name,
            reason="digital_bdf_status",
        )
    if (
        ch.kind.lower() == "stim"
        or any(lbl in {"bdf status", "bdf_status"} for lbl in labels_lower)
        or any(_PACKED_STIM_RE.match(lbl) for lbl in labels_lower)
    ):
        _reject(
            "unsupported_trigger_channel",
            f"Channel {ch.name!r} is a digital/packed trigger channel; select an analog voltage channel.",
            channel=ch.name,
            reason="digital_packed_trigger",
        )

    if ch.unit != "V" or (ch.source_unit is not None and ch.source_unit not in _VOLT_UNITS):
        _reject(
            "unsupported_trigger_channel",
            f"Channel {ch.name!r} does not have verified physical voltage units ({ch.source_unit or ch.unit!r}).",
            channel=ch.name,
            unit=ch.unit,
            source_unit=ch.source_unit,
            reason="nonvoltage_channel",
        )

    return ch_idx, ch


def _validate_window(rec: RecordingSpec, raw_start: Any, raw_end: Any) -> tuple[float, float]:
    start = _parse_number(raw_start, "start")
    end = _parse_number(raw_end, "end")
    duration = float(rec.duration)
    if start < 0.0:
        _reject("invalid_trigger_window", "Window start must be nonnegative.", start_seconds=start, duration_seconds=duration)
    if end > duration + _BOUNDARY_EPS:
        _reject(
            "invalid_trigger_window",
            f"Window end {end:g} s exceeds recording duration ({duration:g} s).",
            end_seconds=end,
            duration_seconds=duration,
        )
    end_clamped = min(duration, end) if end > duration else end
    if not end_clamped > start:
        _reject(
            "invalid_trigger_window",
            "Window end must be strictly greater than window start.",
            start_seconds=start,
            end_seconds=end_clamped,
            duration_seconds=duration,
        )
    if end_clamped - start > MAX_WINDOW_SECONDS + _BOUNDARY_EPS:
        _reject(
            "trigger_window_too_large",
            f"Choose a window of at most {MAX_WINDOW_SECONDS:g} s for trigger extraction.",
            max_window_seconds=MAX_WINDOW_SECONDS,
            requested_seconds=round(end_clamped - start, 6),
        )
    return float(start), float(end_clamped)


def _pieces_for_recording(rec: RecordingSpec) -> list[RecordingPiece]:
    if rec.pieces:
        return list(rec.pieces)
    return [RecordingPiece(start_sample=0, stop_sample=rec.n_samples, onset_seconds=0.0)]


def _piece_native_bounds(
    piece: RecordingPiece,
    rec_sfreq: float,
    native_sfreq: float,
    start_s: float,
    end_s: float,
) -> tuple[int, int, int, int] | None:
    """Return ``(piece_nat_start, piece_nat_stop, idx_lo, idx_hi)`` for samples in ``[start_s, end_s)``.

    ``idx_lo`` and ``idx_hi`` are offsets relative to ``piece_nat_start``. Every offset ``k`` in
    ``[idx_lo, idx_hi)`` has recording-clock time ``piece.onset_seconds + k / native_sfreq`` in
    ``[start_s, end_s)``. Edges at or after ``end_s`` are excluded.
    """
    ratio = native_sfreq / rec_sfreq
    piece_nat_start = int(round(piece.start_sample * ratio))
    piece_nat_stop = int(round(piece.stop_sample * ratio))
    piece_len = piece_nat_stop - piece_nat_start
    if piece_len <= 0:
        return None
    piece_end_s = piece.onset_seconds + piece_len / native_sfreq
    if end_s <= piece.onset_seconds or start_s >= piece_end_s:
        return None

    off_start = piece.sample_offset(start_s, native_sfreq)
    off_end = piece.sample_offset(end_s, native_sfreq)
    idx_lo = max(0, min(piece_len, int(math.ceil(off_start))))
    idx_hi = max(idx_lo, min(piece_len, int(math.ceil(off_end))))
    if idx_hi <= idx_lo:
        return None
    return piece_nat_start, piece_nat_stop, idx_lo, idx_hi


@contextmanager
def _native_edf_bdf_reader(
    rec: RecordingSpec,
    ch_idx: int,
) -> Iterator[Callable[[int, int], np.ndarray]]:
    """Open a verified, bounded direct native reader for one lower-rate EDF/BDF signal."""
    is_bdf = Path(rec.path).suffix.lower() == ".bdf"
    with verified_window_source(rec) as (path, directory, _bp, signature):
        raw = open_mne_raw(path, preload=False)
        try:
            verify_raw_filenames(
                rec,
                raw.filenames,
                directory,
                signature,
                opened_stat=getattr(raw, "_brainlens_fd_stat", None),
            )
            if int(raw.n_times) != int(rec.n_samples) or abs(float(raw.info["sfreq"]) - float(rec.sfreq)) > 1e-2:
                _reject("source_recording_modified", "Source recording geometry changed on disk.", recording=rec.slug)
            extras = list(getattr(raw, "_raw_extras", None) or [])
            geometry = extras[0] if extras and isinstance(extras[0], dict) else {}
            signals = geometry.get("sel")
            file_signal = int(signals[ch_idx]) if signals is not None and ch_idx < len(signals) else ch_idx
            source_path = Path(str(raw.filenames[0]))
            stream = getattr(raw, "_brainlens_stream", None)

            def read_slice(nat_start: int, nat_stop: int) -> np.ndarray:
                volts, _ = _read_edf_bdf_native_slice(
                    source_path,
                    file_signal,
                    nat_start,
                    nat_stop,
                    is_bdf=is_bdf,
                    stream=stream,
                )
                return np.asarray(volts, dtype=np.float64)

            yield read_slice
        finally:
            raw.close()


def _scan_piece_edges(
    read_slice: Callable[[int, int], np.ndarray],
    piece: RecordingPiece,
    piece_nat_start: int,
    idx_lo: int,
    idx_hi: int,
    native_sfreq: float,
    threshold_v: float,
    onsets: list[float],
) -> None:
    """Detect rising edges on one continuous piece, using 1 predecessor sample when ``idx_lo > 0``."""
    has_predecessor = idx_lo > 0
    read_start = piece_nat_start + (idx_lo - 1 if has_predecessor else 0)
    read_stop = piece_nat_start + idx_hi
    if read_stop - read_start < 2:
        return

    carry: float | None = None
    cursor = read_start
    while cursor < read_stop:
        chunk_end = min(read_stop, cursor + _CHUNK_SAMPLES)
        chunk = np.asarray(read_slice(cursor, chunk_end), dtype=np.float64).ravel()
        if chunk.size != chunk_end - cursor:
            _reject(
                "source_recording_modified",
                "Source signal read returned fewer samples than expected.",
            )

        if carry is not None:
            buf = np.empty(chunk.size + 1, dtype=np.float64)
            buf[0] = carry
            buf[1:] = chunk
            base_nat_idx = cursor
        else:
            buf = chunk
            base_nat_idx = cursor + 1

        prev = buf[:-1]
        curr = buf[1:]
        rising = np.flatnonzero(
            np.isfinite(prev) & np.isfinite(curr) & (prev < threshold_v) & (curr >= threshold_v)
        )
        if rising.size:
            if len(onsets) + int(rising.size) > MAX_TRIGGER_EVENTS:
                _reject(
                    "too_many_trigger_events",
                    f"Detected more than {MAX_TRIGGER_EVENTS} trigger onsets in this window; "
                    "narrow the time range or raise the threshold.",
                    limit=MAX_TRIGGER_EVENTS,
                    detected_at_least=len(onsets) + int(rising.size),
                )
            for rel in rising:
                nat_idx = base_nat_idx + int(rel)
                onset_s = round(piece.onset_seconds + (nat_idx - piece_nat_start) / native_sfreq, 9)
                onsets.append(onset_s)

        carry = float(chunk[-1])
        cursor = chunk_end


def _extract_onsets(
    rec: RecordingSpec,
    ch_idx: int,
    ch: ChannelSpec,
    threshold_v: float,
    start_s: float,
    end_s: float,
) -> tuple[list[float], float, bool, int]:
    """Read bounded verified native physical samples and return ``(onsets, native_sfreq, native_rate, pieces_scanned)``."""
    native_sfreq = float(ch.source_sfreq) if ch.source_sfreq is not None else float(rec.sfreq)
    is_lower_rate = abs(native_sfreq - float(rec.sfreq)) > 1e-3
    suffix = Path(rec.path).suffix.lower()

    if is_lower_rate and suffix not in {".edf", ".bdf"}:
        _reject(
            "native_samples_unavailable",
            f"True native physical samples at {native_sfreq:g} Hz are unavailable for channel {ch.name!r} "
            f"in {suffix or 'this'} format.",
            channel=ch.name,
            source_sfreq_hz=native_sfreq,
            recording_sfreq_hz=rec.sfreq,
        )

    plan: list[tuple[RecordingPiece, int, int, int, int]] = []
    total_read_samples = 0
    for piece in _pieces_for_recording(rec):
        bounds = _piece_native_bounds(piece, float(rec.sfreq), native_sfreq, start_s, end_s)
        if bounds is None:
            continue
        p_nat_start, p_nat_stop, idx_lo, idx_hi = bounds
        read_count = (idx_hi - idx_lo) + (1 if idx_lo > 0 else 0)
        total_read_samples += read_count
        if total_read_samples > MAX_WINDOW_SAMPLES:
            _reject(
                "trigger_window_too_large",
                f"Selected window exceeds the {MAX_WINDOW_SAMPLES} native sample limit; narrow the time range.",
                max_samples=MAX_WINDOW_SAMPLES,
                requested_samples=total_read_samples,
            )
        plan.append((piece, p_nat_start, p_nat_stop, idx_lo, idx_hi))

    onsets: list[float] = []
    if not plan:
        # Even when the selected window lies strictly inside a gap, verify active source integrity.
        verify_source_recording_integrity(rec)
        return onsets, native_sfreq, True, 0

    if is_lower_rate:
        with _native_edf_bdf_reader(rec, ch_idx) as read_native:
            for piece, p_nat_start, _p_nat_stop, idx_lo, idx_hi in plan:
                _scan_piece_edges(read_native, piece, p_nat_start, idx_lo, idx_hi, native_sfreq, threshold_v, onsets)
    else:
        def read_full(s0: int, s1: int) -> np.ndarray:
            return _READER_CACHE.read(rec, [ch_idx], s0, s1)[0]

        for piece, p_nat_start, _p_nat_stop, idx_lo, idx_hi in plan:
            _scan_piece_edges(read_full, piece, p_nat_start, idx_lo, idx_hi, native_sfreq, threshold_v, onsets)

    return onsets, native_sfreq, True, len(plan)


def _preview_digest(
    *,
    case: str,
    recording: str,
    fingerprint: str,
    ch: ChannelSpec,
    threshold_uv: float,
    start_s: float,
    end_s: float,
    label: str,
    native_sfreq: float,
    onsets: list[float],
) -> str:
    return canonical_digest({
        "case": case,
        "recording": recording,
        "fingerprint": fingerprint,
        "channel_id": ch.id,
        "channel_name": ch.name,
        "threshold_uv": threshold_uv,
        "start_seconds": start_s,
        "end_seconds": end_s,
        "label": label,
        "sfreq_hz": native_sfreq,
        "onsets_seconds": onsets,
    })


def trigger_events(
    store: WorkbenchStore,
    body: dict[str, Any],
    *,
    save: bool = False,
) -> dict[str, Any]:
    """Preview or save rising-edge trigger onsets from an acquired analog voltage channel.

    When ``save=False``, extracts and returns all rising-edge onsets in ``[start, end)`` together
    with a deterministic ``preview_digest`` without mutating any persisted state.

    When ``save=True``, requires ``body["preview_digest"]``, recomputes extraction against the
    verified active recording snapshot, rejects stale or mismatched digests, and writes the
    extracted onsets as recording-wide (``channel=None``, ``duration=0``) local review annotations
    via ``import_review_annotations_tsv`` (atomic and duplicate-safe).
    """
    req = _require_body(body)
    case, recording, rec = _validate_target(store, req.get("case"), req.get("recording"))
    fingerprint = _require_fingerprint(rec, req)
    ch_idx, ch = _resolve_analog_trigger_channel(rec, req.get("channel"))
    threshold_uv = _parse_number(req.get("threshold_uv"), "threshold_uv")
    threshold_v = threshold_uv * 1e-6  # Convert µV -> V exactly once.
    start_s, end_s = _validate_window(rec, req.get("start"), req.get("end"))
    label = _validate_label(req.get("label"))

    provided_digest: str | None = None
    if save:
        raw_digest = req.get("preview_digest")
        if not isinstance(raw_digest, str) or not raw_digest.strip():
            _reject("preview_required", "Preview trigger onsets before saving.")
        provided_digest = raw_digest.strip()

    onsets, native_sfreq, native_rate, pieces_scanned = _extract_onsets(
        rec, ch_idx, ch, threshold_v, start_s, end_s
    )
    digest = _preview_digest(
        case=case,
        recording=recording,
        fingerprint=fingerprint,
        ch=ch,
        threshold_uv=threshold_uv,
        start_s=start_s,
        end_s=end_s,
        label=label,
        native_sfreq=native_sfreq,
        onsets=onsets,
    )

    gaps_in_window = [
        {"start_seconds": round(max(start_s, a), 6), "end_seconds": round(min(end_s, b), 6)}
        for a, b in rec.gaps()
        if a < end_s and b > start_s
    ]

    result: dict[str, Any] = {
        "mode": "save" if save else "preview",
        "case": case,
        "recording": recording,
        "recording_fingerprint": fingerprint,
        "channel": {
            "id": ch.id,
            "name": ch.name,
            "original_label": ch.original_label,
            "unit": ch.unit,
            "source_unit": ch.source_unit,
            "sfreq_hz": native_sfreq,
            "native_rate": native_rate,
        },
        "threshold_uv": threshold_uv,
        "window": {
            "start_seconds": start_s,
            "end_seconds": end_s,
            "duration_seconds": end_s - start_s,
        },
        "label": label,
        "annotation_scope": "recording",
        "count": len(onsets),
        "onsets_seconds": onsets,
        "preview_digest": digest,
        "pieces_scanned": pieces_scanned,
        "gaps_in_window": gaps_in_window,
        "limits": {
            "max_window_seconds": MAX_WINDOW_SECONDS,
            "max_samples": MAX_WINDOW_SAMPLES,
            "max_events": MAX_TRIGGER_EVENTS,
        },
    }

    if not save:
        return result

    assert provided_digest is not None
    if not secrets.compare_digest(provided_digest, digest):
        _reject(
            "stale_trigger_preview",
            "Trigger preview does not match the current parameters or active recording; preview again before saving.",
            expected_digest=digest,
            provided_digest=provided_digest,
        )
    if not onsets:
        _reject(
            "no_trigger_events",
            "No trigger onsets were detected in the selected window; nothing to save.",
        )

    # Save as recording-wide point annotations (channel=None -> "n/a", duration=0) through the
    # existing validated, lock-protected, duplicate-safe review annotations writer.
    rows = [
        {
            "id": f"trig_{idx:06d}",
            "onset": onset,
            "duration": 0.0,
            "trial_type": label,
            "channel": None,
        }
        for idx, onset in enumerate(onsets)
    ]
    tsv_text = format_events_tsv(rows)
    saved_doc = import_review_annotations_tsv(
        store,
        case,
        recording,
        tsv_text,
        expected_fingerprint=fingerprint,
    )
    result["saved"] = int(saved_doc["imported"])
    result["skipped_duplicates"] = int(saved_doc["skipped_duplicates"])
    result["total_annotations"] = int(saved_doc["total"])
    result["revision"] = int(saved_doc["revision"])
    return result
