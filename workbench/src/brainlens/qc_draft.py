"""QC draft staging, single-branch payload construction, and BIDS channels.tsv export."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import secrets
import threading
from pathlib import Path
from typing import Any

from . import deid
from .models import (
    AnalysisConfig,
    ChannelSpec,
    ExclusionSpec,
    RecordingSpec,
    ToolkitError,
    canonical_digest,
    utc_now,
)
from .pipeline import analyze_case
from .signal_prep import resolve_channel
from .storage import WorkbenchStore, sanitize_slug

BIDS_CHANNELS_COLUMNS = ("name", "type", "units", "status", "status_description")

_BIDS_TYPE_MAP: dict[str, str] = {
    "seeg": "SEEG",
    "ecog": "ECOG",
    "eeg": "EEG",
    "eog": "EOG",
    "ecg": "ECG",
    "emg": "EMG",
    "stim": "TRIG",
    "resp": "RESP",
    "misc": "MISC",
    "bio": "MISC",
}

_BIDS_VOLT_UNIT_MAP: dict[str, str] = {
    "V": "V",
    "mV": "mV",
    "uV": "uV",
    "µV": "uV",
    "μV": "uV",
    "nV": "nV",
}
_BIDS_VOLT_UNIT_LOWER_MAP: dict[str, str] = {
    "v": "V",
    "mv": "mV",
    "uv": "uV",
    "µv": "uV",
    "μv": "uV",
    "nv": "nV",
}

_BOUNDARY_EPS = 1e-6


def _clean_tsv_cell(value: Any) -> str:
    if value is None:
        return "n/a"
    text = " ".join(str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ").split())
    return text if text else "n/a"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def bids_channel_type(ch: ChannelSpec) -> str:
    """Return a valid uppercase BIDS channel type for an acquired channel."""
    return _BIDS_TYPE_MAP.get(str(ch.kind or "").strip().lower(), "MISC")


def bids_channel_units(ch: ChannelSpec) -> str:
    """Return a valid BIDS SI unit string, or 'n/a' when missing/dimensionless/unverified."""
    if ch.unit != "V":
        return "n/a"
    src = str(ch.source_unit or "").strip()
    if src in _BIDS_VOLT_UNIT_MAP:
        return _BIDS_VOLT_UNIT_MAP[src]
    if src.lower() in _BIDS_VOLT_UNIT_LOWER_MAP:
        return _BIDS_VOLT_UNIT_LOWER_MAP[src.lower()]
    return "V"


def _resolve_raw_channel(recording: RecordingSpec, token: str) -> ChannelSpec:
    tok = str(token or "").strip()
    if not tok:
        raise ToolkitError("invalid_qc_channel", "Channel identifier cannot be empty.")
    return resolve_channel(recording, tok)


def _load_verified_run_bundle(
    store: WorkbenchStore,
    case_slug: str,
    rec_slug: str,
    recording: RecordingSpec,
    run_name: str | None,
    *,
    require_run: bool = False,
) -> tuple[str | None, dict[str, Any] | None]:
    if not run_name:
        return None, None
    rslug = sanitize_slug(run_name)
    if not store.has_run(case_slug, rec_slug, rslug):
        if require_run:
            raise ToolkitError("run_not_found", f"Run {run_name!r} not found for {case_slug}/{rec_slug}.")
        return None, None
    bundle = store.load_run(case_slug, rec_slug, rslug)
    meta = bundle.get("meta") or {}
    summary = bundle.get("summary") or {}
    run_fp = meta.get("recording_fingerprint") or summary.get("recording_fingerprint")
    if run_fp and run_fp != recording.fingerprint:
        raise ToolkitError(
            "run_recording_mismatch",
            f"Run {rslug!r} for {case_slug}/{rec_slug} belongs to superseded recording snapshot {str(run_fp)[:12]} "
            f"(current registered recording is {recording.fingerprint[:12]}).",
            recording=rec_slug,
            run_name=rslug,
        )
    return rslug, bundle


def _format_interval_span(start: float, end: float) -> str:
    return f"[{round(float(start), 4):g}, {round(float(end), 4):g})s"


def extract_source_bad_statuses(recording: RecordingSpec) -> dict[str, Any]:
    """Inspect authoritative recording markers for source bad channels and source BAD intervals."""
    bad_channels: dict[str, list[str]] = {}
    bad_intervals: list[dict[str, Any]] = []
    duration = float(recording.duration)

    for m in recording.markers:
        label = str(m.label or "").strip()
        if not label.upper().startswith("BAD"):
            continue
        resolved_ids: list[str] = []
        resolved_names: list[str] = []
        for tok in m.channels:
            try:
                ch = resolve_channel(recording, tok)
            except ToolkitError:
                continue
            if ch.id not in resolved_ids:
                resolved_ids.append(ch.id)
                resolved_names.append(ch.name)
        is_full_channel_status = bool(resolved_ids) and (
            m.source == "channel_status"
            or (float(m.start) <= _BOUNDARY_EPS and float(m.end) >= max(0.0, duration - _BOUNDARY_EPS))
        )
        if is_full_channel_status:
            reason = f"source bad channel ({label})"
            for cid in resolved_ids:
                bad_channels.setdefault(cid, [])
                if reason not in bad_channels[cid]:
                    bad_channels[cid].append(reason)
        elif float(m.end) > float(m.start):
            bad_intervals.append({
                "start": float(m.start),
                "end": min(duration, float(m.end)),
                "channels": resolved_ids,
                "channel_names": resolved_names,
                "global": not bool(resolved_ids),
                "label": label,
                "source": m.source,
            })

    return {
        "source_bad_channels": bad_channels,
        "source_bad_intervals": bad_intervals,
    }


def extract_applied_qc_state(
    recording: RecordingSpec,
    run_name: str | None,
    run_bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    """Summarize applied channel/interval exclusions and QC coverage from a saved run."""
    if run_bundle is None:
        return {
            "has_run": False,
            "run_name": None,
            "applied_bad_channels": {},
            "applied_bad_intervals": [],
            "qc_by_channel": {},
            "selected_channel_ids": set(),
            "zero_valid_channels": set(),
        }

    cfg_raw = (run_bundle.get("config") or {}).get("analysis_config") or {}
    cfg = AnalysisConfig.model_validate(cfg_raw) if cfg_raw else AnalysisConfig.for_modality(recording.modality)
    qc = run_bundle.get("qc") or {}
    qc_by_channel = {
        str(row["channel_id"]): row
        for row in (qc.get("per_channel") or [])
        if isinstance(row, dict) and row.get("channel_id")
    }

    if cfg.channels:
        selected_ids: set[str] = set()
        for tok in cfg.channels:
            try:
                selected_ids.add(resolve_channel(recording, tok).id)
            except ToolkitError:
                continue
    else:
        selected_ids = {
            c.id
            for c in recording.channels
            if c.kind in {"seeg", "ecog", "eeg"} and not c.is_auxiliary
        }

    duration = float(recording.duration)
    win_start = float(cfg.start_seconds)
    win_end = float(cfg.end_seconds) if cfg.end_seconds is not None else duration
    applied_bad_channels: dict[str, list[str]] = {}
    applied_bad_intervals: list[dict[str, Any]] = []
    by_id = {c.id: c for c in recording.channels}
    eeg_ids = [c.id for c in recording.channels if not c.is_auxiliary] or [c.id for c in recording.channels]
    eeg_id_set = set(eeg_ids)

    for ex in cfg.exclusions:
        ex_start = float(ex.start)
        ex_end = float(ex.end)
        ex_reason = str(ex.reason or "").strip() or f"Excluded {_format_interval_span(ex_start, ex_end)}"
        if ex.scope == "acquired":
            resolved: list[ChannelSpec] = []
            for tok in ex.channels:
                try:
                    ch = resolve_channel(recording, tok)
                except ToolkitError:
                    continue
                if all(r.id != ch.id for r in resolved):
                    resolved.append(ch)
            covers_all = (
                (ex_start <= _BOUNDARY_EPS and ex_end >= max(0.0, duration - _BOUNDARY_EPS))
                or (ex_start <= win_start + _BOUNDARY_EPS and ex_end >= max(0.0, win_end - _BOUNDARY_EPS))
            )
            if covers_all and resolved:
                desc = f"applied exclusion ({run_name}): {ex_reason}"
                for ch in resolved:
                    applied_bad_channels.setdefault(ch.id, [])
                    if desc not in applied_bad_channels[ch.id]:
                        applied_bad_channels[ch.id].append(desc)
            elif resolved:
                res_ids = [c.id for c in resolved]
                is_global = bool(eeg_id_set) and set(res_ids) >= eeg_id_set
                applied_bad_intervals.append({
                    "start": ex_start,
                    "end": ex_end,
                    "scope": "acquired",
                    "global": is_global,
                    "channels": [] if is_global else res_ids,
                    "channel_names": [] if is_global else [c.name for c in resolved],
                    "reason": ex_reason,
                })
        else:
            applied_bad_intervals.append({
                "start": ex_start,
                "end": ex_end,
                "scope": "derived",
                "global": False,
                "channels": list(ex.channels),
                "channel_names": [by_id[c].name if c in by_id else c for c in ex.channels],
                "reason": ex_reason,
            })

    zero_valid_channels = {
        cid
        for cid, row in qc_by_channel.items()
        if int(row.get("covered_samples") or 0) > 0 and int(row.get("valid_samples") or 0) <= 0
    }

    return {
        "has_run": True,
        "run_name": run_name,
        "applied_bad_channels": applied_bad_channels,
        "applied_bad_intervals": applied_bad_intervals,
        "qc_by_channel": qc_by_channel,
        "selected_channel_ids": selected_ids,
        "zero_valid_channels": zero_valid_channels,
    }


def _derived_channel_pool(run_bundle: dict[str, Any] | None) -> dict[str, str]:
    if not run_bundle:
        return {}
    out: dict[str, str] = {}
    for row in (run_bundle.get("summary") or {}).get("channels") or []:
        cid = str(row.get("channel_id") or "").strip()
        cname = str(row.get("channel_name") or "").strip()
        if cid:
            out[cid] = cname or cid
        if cname:
            out[cname] = cname
    return out


def normalize_qc_draft(
    recording: RecordingSpec,
    bad_channels: list[Any] | None = None,
    bad_intervals: list[Any] | None = None,
    *,
    run_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize staged bad raw contacts and bad intervals against recording geometry."""
    if bad_channels is not None and not isinstance(bad_channels, list):
        raise ToolkitError("invalid_qc_draft", "bad_channels must be a list of raw contact identifiers.")
    if bad_intervals is not None and not isinstance(bad_intervals, list):
        raise ToolkitError("invalid_qc_draft", "bad_intervals must be a list of interval objects.")

    norm_channels: list[dict[str, Any]] = []
    seen_ch: dict[str, dict[str, Any]] = {}
    for entry in bad_channels or []:
        if isinstance(entry, str):
            token = entry
            reason = ""
        elif isinstance(entry, dict):
            token = str(entry.get("channel_id") or entry.get("channel") or entry.get("name") or "")
            reason = str(entry.get("reason") or "").strip()
        else:
            raise ToolkitError("invalid_qc_channel", "Each bad channel entry must be a channel name/ID or object.")
        ch = _resolve_raw_channel(recording, token)
        if ch.id in seen_ch:
            if reason and reason not in seen_ch[ch.id]["reasons"]:
                seen_ch[ch.id]["reasons"].append(reason)
            continue
        item = {
            "channel_id": ch.id,
            "channel_name": ch.name,
            "reasons": [reason] if reason else [],
        }
        seen_ch[ch.id] = item
        norm_channels.append(item)

    duration = float(recording.duration)
    derived_pool = _derived_channel_pool(run_bundle)
    norm_intervals: list[dict[str, Any]] = []
    seen_intervals: set[tuple[float, float, str, tuple[str, ...]]] = set()

    for idx, item in enumerate(bad_intervals or []):
        if not isinstance(item, dict):
            raise ToolkitError("invalid_qc_interval", f"Bad interval #{idx + 1} must be an object with start and end.")
        raw_start = item.get("start")
        raw_end = item.get("end")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            raise ToolkitError("invalid_qc_interval", f"Bad interval #{idx + 1} start/end must be numeric.")
        try:
            start = float(raw_start)
            end = float(raw_end)
        except (TypeError, ValueError) as exc:
            raise ToolkitError("invalid_qc_interval", f"Bad interval #{idx + 1} start/end must be finite numbers.") from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise ToolkitError("invalid_qc_interval", f"Bad interval #{idx + 1} start/end must be finite numbers.")
        if start < -_BOUNDARY_EPS or end > duration + _BOUNDARY_EPS:
            raise ToolkitError(
                "invalid_qc_interval",
                f"Bad interval [{start:g}, {end:g})s falls outside recording duration [0, {duration:g}]s.",
                start=start,
                end=end,
                duration_seconds=duration,
            )
        start = max(0.0, start)
        end = min(duration, end)
        if end <= start:
            raise ToolkitError(
                "invalid_qc_interval",
                f"Bad interval end ({end:g}s) must exceed start ({start:g}s).",
                start=start,
                end=end,
            )
        if not recording.time_slices(start, end):
            raise ToolkitError(
                "empty_qc_interval",
                f"Bad interval [{start:g}, {end:g})s falls inside a recording clock gap with no recorded samples.",
                start=start,
                end=end,
                gaps=recording.gaps(),
            )

        scope = str(item.get("scope") or "acquired").strip().lower()
        if scope not in {"acquired", "derived"}:
            raise ToolkitError("invalid_qc_interval", f"Unsupported interval scope {scope!r}; expected 'acquired' or 'derived'.")

        raw_chs = item.get("channels")
        if raw_chs is not None and not isinstance(raw_chs, list):
            raise ToolkitError("invalid_qc_interval", "Bad interval channels must be a list of channel names/IDs.")

        ch_ids: list[str] = []
        ch_names: list[str] = []
        if raw_chs:
            if scope == "acquired":
                for tok in raw_chs:
                    ch = _resolve_raw_channel(recording, str(tok))
                    if ch.id not in ch_ids:
                        ch_ids.append(ch.id)
                        ch_names.append(ch.name)
            else:
                for tok in raw_chs:
                    t_s = str(tok or "").strip()
                    if not t_s:
                        raise ToolkitError("invalid_qc_interval", "Derived interval channel cannot be empty.")
                    if derived_pool and t_s not in derived_pool:
                        raise ToolkitError("unknown_derived_channel", f"Derived channel {t_s!r} is not in the parent run montage.")
                    if t_s not in ch_ids:
                        ch_ids.append(t_s)
                        ch_names.append(derived_pool.get(t_s, t_s))
        else:
            scope = "acquired"

        is_global = not bool(ch_ids)
        dedup_key = (round(start, 6), round(end, 6), scope, tuple(sorted(ch_ids)))
        if dedup_key in seen_intervals:
            continue
        seen_intervals.add(dedup_key)

        custom_reason = str(item.get("reason") or "").strip()
        if not custom_reason:
            if is_global:
                custom_reason = f"QC bad interval {_format_interval_span(start, end)} (global)"
            else:
                custom_reason = f"QC bad interval {_format_interval_span(start, end)} ({', '.join(ch_names)})"

        norm_intervals.append({
            "start": round(start, 6),
            "end": round(end, 6),
            "scope": scope,
            "global": is_global,
            "channels": ch_ids,
            "channel_names": ch_names,
            "reason": custom_reason,
        })

    return {
        "bad_channels": norm_channels,
        "bad_intervals": norm_intervals,
    }


def _existing_full_acquired_exclusions(recording: RecordingSpec, run_bundle: dict[str, Any] | None) -> set[str]:
    if run_bundle is None:
        return set()
    cfg_raw = (run_bundle.get("config") or {}).get("analysis_config") or {}
    if not cfg_raw:
        return set()
    cfg = AnalysisConfig.model_validate(cfg_raw)
    duration = float(recording.duration)
    out: set[str] = set()
    for ex in cfg.exclusions:
        if ex.scope == "acquired" and ex.start <= _BOUNDARY_EPS and ex.end >= max(0.0, duration - _BOUNDARY_EPS):
            for tok in ex.channels:
                try:
                    out.add(resolve_channel(recording, tok).id)
                except ToolkitError:
                    continue
    return out


def build_qc_branch_request(
    store: WorkbenchStore,
    case_slug: str,
    recording_slug: str,
    *,
    parent_run: str | None = "baseline",
    bad_channels: list[Any] | None = None,
    bad_intervals: list[Any] | None = None,
    run_name: str | None = None,
    reason: str | None = None,
    expected_recording_fingerprint: str | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ONE branch submission payload for the existing branch pipeline from staged QC items."""
    cslug = sanitize_slug(case_slug)
    if not store.has_case(cslug):
        raise ToolkitError("case_not_found", f"Case {case_slug!r} is not registered.")
    rslug = sanitize_slug(recording_slug)
    if rslug not in store.list_recordings(cslug):
        raise ToolkitError("recording_not_found", f"Recording {recording_slug!r} not found in case {cslug!r}.")
    recording = store.load_recording(cslug, rslug)

    if expected_recording_fingerprint and expected_recording_fingerprint != recording.fingerprint:
        raise ToolkitError(
            "run_recording_mismatch",
            f"Staged QC draft belongs to recording fingerprint {expected_recording_fingerprint[:12]}, "
            f"but registered recording {rslug!r} has fingerprint {recording.fingerprint[:12]}.",
            recording=rslug,
        )

    require_parent = bool(parent_run and sanitize_slug(parent_run) != "baseline")
    eff_parent, parent_bundle = _load_verified_run_bundle(
        store,
        cslug,
        rslug,
        recording,
        parent_run,
        require_run=require_parent,
    )

    normalized = normalize_qc_draft(
        recording,
        bad_channels=bad_channels,
        bad_intervals=bad_intervals,
        run_bundle=parent_bundle,
    )
    staged_chs = normalized["bad_channels"]
    staged_ints = normalized["bad_intervals"]
    if not staged_chs and not staged_ints:
        raise ToolkitError("empty_qc_draft", "Stage at least one bad channel or bad interval before applying a branch.")

    # Preserve existing parent-run exclusions; avoid adding redundant full-recording channel exclusions already present.
    already_full = _existing_full_acquired_exclusions(recording, parent_bundle)
    new_channels = [c for c in staged_chs if c["channel_id"] not in already_full]
    if not new_channels and not staged_ints:
        # Still honor explicit channel list when caller requests re-applying an already-excluded channel.
        new_channels = list(staged_chs)

    name_counts: dict[str, int] = {}
    for c in recording.channels:
        name_counts[c.name] = name_counts.get(c.name, 0) + 1

    overrides: dict[str, Any] = dict(extra_overrides or {})
    if new_channels:
        existing_ov_chs = list(overrides.get("exclude_channels") or [])
        for c in new_channels:
            tok = c["channel_name"] if name_counts.get(c["channel_name"], 0) == 1 else c["channel_id"]
            if tok not in existing_ov_chs:
                existing_ov_chs.append(tok)
        overrides["exclude_channels"] = existing_ov_chs

    if staged_ints:
        existing_ov_ints = list(overrides.get("exclude_intervals") or [])
        for iv in staged_ints:
            spec: dict[str, Any] = {
                "start": iv["start"],
                "end": iv["end"],
                "reason": iv["reason"],
                "scope": iv["scope"],
            }
            if iv["channels"]:
                spec["channels"] = list(iv["channels"])
            existing_ov_ints.append(spec)
        overrides["exclude_intervals"] = existing_ov_ints

    summary_parts: list[str] = []
    if staged_chs:
        ch_list = ", ".join(c["channel_name"] for c in staged_chs[:4])
        if len(staged_chs) > 4:
            ch_list += f" (+{len(staged_chs) - 4})"
        summary_parts.append(f"{len(staged_chs)} bad ch ({ch_list})")
    if staged_ints:
        iv_list = ", ".join(
            f"{_format_interval_span(iv['start'], iv['end'])} {'global' if iv['global'] else '/'.join(iv['channel_names'])}"
            for iv in staged_ints[:3]
        )
        if len(staged_ints) > 3:
            iv_list += f" (+{len(staged_ints) - 3})"
        summary_parts.append(f"{len(staged_ints)} bad interval ({iv_list})")
    eff_reason = str(reason or "").strip() or f"QC draft apply: {'; '.join(summary_parts)}"

    if run_name and str(run_name).strip():
        eff_run_name = sanitize_slug(str(run_name).strip())
    else:
        digest = canonical_digest({
            "parent_run": eff_parent,
            "overrides": overrides,
        })[:6]
        slug_parts = ["qc"]
        if eff_parent and eff_parent != "baseline":
            slug_parts.append(eff_parent[:18])
        if staged_chs:
            slug_parts.append(f"{len(staged_chs)}ch")
        if staged_ints:
            slug_parts.append(f"{len(staged_ints)}int")
        slug_parts.append(digest)
        eff_run_name = sanitize_slug("_".join(slug_parts))

    return {
        "target": f"{cslug}/{rslug}",
        "case": cslug,
        "recording": rslug,
        "recording_fingerprint": recording.fingerprint,
        "parent_run": eff_parent or "baseline",
        "run_name": eff_run_name,
        "overrides": overrides,
        "reason": eff_reason,
        "staged": normalized,
    }


def apply_qc_draft(
    case_slug: str,
    recording_slug: str,
    *,
    workspace_dir: str | Path | None = None,
    parent_run: str | None = "baseline",
    bad_channels: list[Any] | None = None,
    bad_intervals: list[Any] | None = None,
    run_name: str | None = None,
    reason: str | None = None,
    expected_recording_fingerprint: str | None = None,
    extra_overrides: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Apply staged QC bad channels and bad intervals as ONE branch through analyze_case."""
    store = WorkbenchStore(workspace_dir)
    req = build_qc_branch_request(
        store,
        case_slug,
        recording_slug,
        parent_run=parent_run,
        bad_channels=bad_channels,
        bad_intervals=bad_intervals,
        run_name=run_name,
        reason=reason,
        expected_recording_fingerprint=expected_recording_fingerprint,
        extra_overrides=extra_overrides,
    )
    return analyze_case(
        target=req["target"],
        workspace_dir=store.root,
        run_name=req["run_name"],
        overrides=req["overrides"],
        parent_run=req["parent_run"],
        reason=req["reason"],
        overwrite=overwrite,
    )


def build_bids_channels_rows(
    recording: RecordingSpec,
    *,
    run_name: str | None = None,
    run_bundle: dict[str, Any] | None = None,
    bad_channels: list[Any] | None = None,
    bad_intervals: list[Any] | None = None,
    include_draft: bool = True,
    redact: Any = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build authoritative BIDS channels.tsv rows without ever marking missing/unmeasured channels as good."""
    source_state = extract_source_bad_statuses(recording)
    applied_state = extract_applied_qc_state(recording, run_name, run_bundle)
    staged = (
        normalize_qc_draft(recording, bad_channels=bad_channels, bad_intervals=bad_intervals, run_bundle=run_bundle)
        if include_draft
        else {"bad_channels": [], "bad_intervals": []}
    )

    staged_bad_by_id: dict[str, list[str]] = {}
    for item in staged["bad_channels"]:
        reasons = item.get("reasons") or []
        label = (
            f"staged bad channel (draft, unapplied): {'; '.join(reasons)}"
            if reasons
            else "staged bad channel (draft, unapplied)"
        )
        staged_bad_by_id[item["channel_id"]] = [label]

    staged_intervals_by_id: dict[str, list[str]] = {}
    for iv in staged["bad_intervals"]:
        if iv["scope"] != "acquired":
            continue
        span_txt = _format_interval_span(iv["start"], iv["end"])
        target_ids = (
            [c.id for c in recording.channels if not c.is_auxiliary]
            if iv["global"]
            else list(iv["channels"])
        )
        tag = f"staged bad interval {span_txt} ({'global' if iv['global'] else 'scoped'}, draft, unapplied)"
        for cid in target_ids:
            staged_intervals_by_id.setdefault(cid, []).append(tag)

    applied_intervals_by_id: dict[str, list[str]] = {}
    for iv in applied_state["applied_bad_intervals"]:
        if iv["scope"] != "acquired":
            continue
        span_txt = _format_interval_span(iv["start"], iv["end"])
        target_ids = (
            [c.id for c in recording.channels if not c.is_auxiliary]
            if iv["global"]
            else list(iv["channels"])
        )
        tag = f"applied bad interval {span_txt} ({run_name})"
        for cid in target_ids:
            applied_intervals_by_id.setdefault(cid, []).append(tag)

    source_intervals_by_id: dict[str, list[str]] = {}
    for iv in source_state["source_bad_intervals"]:
        span_txt = _format_interval_span(iv["start"], iv["end"])
        target_ids = (
            [c.id for c in recording.channels if not c.is_auxiliary]
            if iv["global"]
            else list(iv["channels"])
        )
        tag = f"source bad interval {span_txt} ({iv['label']})"
        for cid in target_ids:
            source_intervals_by_id.setdefault(cid, []).append(tag)

    rows: list[dict[str, str]] = []
    counts = {"total": 0, "good": 0, "bad": 0, "na": 0, "source_bad": 0, "applied_bad": 0, "staged_bad": 0}
    has_draft_items = bool(staged["bad_channels"] or staged["bad_intervals"])

    for ch in recording.channels:
        cid = ch.id
        src_reasons = list(source_state["source_bad_channels"].get(cid, []))
        app_reasons = list(applied_state["applied_bad_channels"].get(cid, []))
        stg_reasons = list(staged_bad_by_id.get(cid, []))

        qc_row = applied_state["qc_by_channel"].get(cid)
        zero_valid = (
            cid in applied_state["zero_valid_channels"]
            and cid in applied_state["selected_channel_ids"]
            and ch.unit == "V"
        )
        if zero_valid and not src_reasons and not app_reasons:
            app_reasons.append(f"applied QC invalid ({run_name}): 0 valid samples")

        partial_notes = [
            *source_intervals_by_id.get(cid, []),
            *applied_intervals_by_id.get(cid, []),
            *staged_intervals_by_id.get(cid, []),
        ]

        full_bad_reasons = [*src_reasons, *app_reasons, *stg_reasons]
        if src_reasons:
            counts["source_bad"] += 1
        if app_reasons:
            counts["applied_bad"] += 1
        if stg_reasons:
            counts["staged_bad"] += 1

        if full_bad_reasons:
            status = "bad"
            desc_parts = [*full_bad_reasons, *partial_notes]
            status_desc = "; ".join(desc_parts)
            counts["bad"] += 1
        else:
            # Never export missing, unverified, or unmeasured channels as "good".
            unmeasured_reasons: list[str] = []
            if ch.unit != "V":
                unmeasured_reasons.append("unverified physical units")
            if not applied_state["has_run"]:
                unmeasured_reasons.append("unmeasured (no applied QC run)")
            elif qc_row is None or int(qc_row.get("covered_samples") or 0) <= 0:
                unmeasured_reasons.append("unmeasured (0 covered samples)")
            elif cid not in applied_state["selected_channel_ids"]:
                unmeasured_reasons.append(
                    "auxiliary channel (not assessed)" if ch.is_auxiliary else "not included in analyzed channel selection"
                )

            if unmeasured_reasons:
                status = "n/a"
                status_desc = "; ".join([*unmeasured_reasons, *partial_notes])
                counts["na"] += 1
            else:
                status = "good"
                status_desc = "; ".join(partial_notes) if partial_notes else "n/a"
                counts["good"] += 1

        ch_name = redact(ch.name) if redact else ch.name
        desc_out = redact(status_desc) if (redact and status_desc != "n/a") else status_desc
        rows.append({
            "name": _clean_tsv_cell(ch_name),
            "type": bids_channel_type(ch),
            "units": bids_channel_units(ch),
            "status": status,
            "status_description": _clean_tsv_cell(desc_out),
        })
        counts["total"] += 1

    meta = {
        "has_draft_items": has_draft_items,
        "mode": "draft" if (include_draft and has_draft_items) else "applied",
        "counts": counts,
        "staged_bad_channel_count": len(staged["bad_channels"]),
        "staged_bad_interval_count": len(staged["bad_intervals"]),
    }
    return rows, meta


def render_bids_channels_tsv(rows: list[dict[str, str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(BIDS_CHANNELS_COLUMNS), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _clean_tsv_cell(row.get(k)) for k in BIDS_CHANNELS_COLUMNS})
    return buf.getvalue()


def export_bids_channels_tsv(
    case_slug: str,
    recording: str | None = None,
    run_name: str | None = "baseline",
    *,
    bad_channels: list[Any] | None = None,
    bad_intervals: list[Any] | None = None,
    include_draft: bool = True,
    expected_recording_fingerprint: str | None = None,
    workspace_dir: str | Path | None = None,
    deidentify: bool = False,
    pseudonym: str | None = None,
) -> dict[str, Any]:
    """Write a downloadable BIDS *_channels.tsv into the case exports folder without modifying raw data."""
    store = WorkbenchStore(workspace_dir)
    cslug = sanitize_slug(case_slug)
    if not store.has_case(cslug):
        raise ToolkitError("case_not_found", f"Case {case_slug!r} is not registered.")
    recs = store.list_recordings(cslug)
    if not recs:
        raise ToolkitError("no_recordings", f"Case {cslug!r} has no recordings.")
    rslug = sanitize_slug(recording) if recording else recs[0]
    if rslug not in recs:
        raise ToolkitError("recording_not_found", f"Recording {recording!r} not found in case {cslug!r}.")

    rec_model = store.load_recording(cslug, rslug)
    if expected_recording_fingerprint and expected_recording_fingerprint != rec_model.fingerprint:
        raise ToolkitError(
            "run_recording_mismatch",
            f"QC channels export targets recording fingerprint {expected_recording_fingerprint[:12]}, "
            f"but registered recording {rslug!r} now has fingerprint {rec_model.fingerprint[:12]}.",
            recording=rslug,
        )

    require_run = bool(run_name and sanitize_slug(run_name) != "baseline")
    eff_run, run_bundle = _load_verified_run_bundle(
        store,
        cslug,
        rslug,
        rec_model,
        run_name,
        require_run=require_run,
    )

    case_label, rec_label = cslug, rslug
    display_run = sanitize_slug(eff_run) if eff_run else "inspected"
    redact = None
    if deidentify:
        case_label, labels = deid.share_labels(cslug, recs, pseudonym)
        rec_label = labels[rslug]
        redact = deid.recording_redactor([rec_model], aliases={cslug: case_label, rslug: rec_label}, pseudonym=pseudonym)
        display_run = sanitize_slug(redact(display_run))

    rows, meta = build_bids_channels_rows(
        rec_model,
        run_name=eff_run,
        run_bundle=run_bundle,
        bad_channels=bad_channels,
        bad_intervals=bad_intervals,
        include_draft=include_draft,
        redact=redact,
    )
    tsv_text = render_bids_channels_tsv(rows)

    exp_dir = store.case_dir(cslug) / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_desc-qcdraft" if meta["mode"] == "draft" else ""
    if deidentify:
        base_name = f"{rec_label}_{display_run}{suffix}_desc-deidentified"
    else:
        raw_stem = sanitize_slug(f"{rslug}_{display_run}")
        max_prefix = max(16, 80 - len(suffix))
        if len(raw_stem) > max_prefix:
            h8 = hashlib.sha256(f"{rslug}|{eff_run or ''}".encode("utf-8")).hexdigest()[:8]
            raw_stem = f"{raw_stem[:max(1, max_prefix - 9)].rstrip('_')}_{h8}"
        base_name = sanitize_slug(f"{raw_stem}{suffix}")

    tsv_path = exp_dir / f"{base_name}_channels.tsv"
    _atomic_write_text(tsv_path, tsv_text)

    return {
        "case": case_label,
        "recording": rec_label,
        "run_name": eff_run,
        "recording_fingerprint": rec_model.fingerprint,
        "deidentified": deidentify,
        "mode": meta["mode"],
        "has_draft_items": meta["has_draft_items"],
        "channels_exported": len(rows),
        "counts": meta["counts"],
        "staged_bad_channel_count": meta["staged_bad_channel_count"],
        "staged_bad_interval_count": meta["staged_bad_interval_count"],
        "tsv_path": str(tsv_path),
        "filename": tsv_path.name,
        "generated_at": utc_now(),
    }


def describe_bootstrap_qc_state(
    recording: RecordingSpec | None,
    run_name: str | None,
    run_bundle: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compact source + applied QC summary for /api/bootstrap so the Reader distinguishes applied vs draft."""
    if recording is None:
        return None
    src = extract_source_bad_statuses(recording)
    app = extract_applied_qc_state(recording, run_name, run_bundle)
    return {
        "has_applied_run": app["has_run"],
        "run_name": app["run_name"],
        "source_bad_channel_ids": sorted(src["source_bad_channels"].keys()),
        "source_bad_channels": src["source_bad_channels"],
        "source_bad_intervals": src["source_bad_intervals"],
        "applied_bad_channel_ids": sorted(set(app["applied_bad_channels"].keys()) | app["zero_valid_channels"]),
        "applied_bad_channels": app["applied_bad_channels"],
        "applied_bad_intervals": app["applied_bad_intervals"],
    }
