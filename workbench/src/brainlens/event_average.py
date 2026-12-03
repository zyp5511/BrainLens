"""Event-locked mean and SEM of acquired voltage channels on the true acquisition clock."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .channel_order import ChannelDisplayOrder
from .io_integrity import verify_source_recording_integrity
from .models import ChannelSpec, RecordingPiece, RecordingSpec, ToolkitError, read_json
from .reader_spectrum import _native_source
from .review_annotations import list_review_annotations
from .storage import WorkbenchStore, sanitize_slug
from .triad_views import _READER_CACHE

MAX_CHANNELS = 4
MAX_WINDOW_MS = 5000.0
MAX_TRIALS = 2000
MAX_TOTAL_SAMPLES = 2_000_000
DEFAULT_PRE_MS = 200.0
DEFAULT_POST_MS = 500.0
UNITS = "µV"
_TIME_EPS = 1e-9


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _require_number(value: Any, code: str, label: str) -> float:
    num = _finite_float(value)
    if num is None:
        raise ToolkitError(code, f"{label} must be a finite number.")
    return num


def _resolve_channel(rec: RecordingSpec, token: str) -> ChannelSpec | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    for ch in rec.channels:
        if cleaned == ch.id:
            return ch
    matches = [ch for ch in rec.channels if cleaned in (ch.name, ch.original_label)]
    if not matches:
        key = cleaned.casefold()
        matches = [ch for ch in rec.channels if key in (ch.name.casefold(), ch.original_label.casefold())]
    return matches[0] if len(matches) == 1 else None



def _parse_channels(rec: RecordingSpec, raw: Any) -> list[ChannelSpec]:
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
    elif isinstance(raw, (list, tuple)):
        tokens = [str(t).strip() for t in raw if str(t).strip()]
    else:
        tokens = []
    if not tokens:
        raise ToolkitError("invalid_event_average_channels", "Select at least one acquired voltage channel.")
    if len(tokens) > MAX_CHANNELS:
        raise ToolkitError(
            "too_many_event_average_channels",
            f"Select at most {MAX_CHANNELS} channels for event-locked averaging.",
            limit=MAX_CHANNELS,
        )
    chosen: list[ChannelSpec] = []
    for token in tokens:
        ch = _resolve_channel(rec, token)
        if ch is None:
            raise ToolkitError(
                "channel_not_acquired",
                f"Channel {token!r} is not an acquired channel of {rec.slug}.",
                channel=token,
            )
        if ch.unit != "V":
            raise ToolkitError(
                "unsupported_channel_unit",
                f"Channel {ch.name!r} has unit {ch.unit!r}; event averaging requires voltage (V) channels.",
                channel=ch.name,
                unit=ch.unit,
            )
        if ch not in chosen:
            chosen.append(ch)
    return chosen


def _recording_pieces(rec: RecordingSpec) -> list[RecordingPiece]:
    if rec.pieces:
        return list(rec.pieces)
    return [RecordingPiece(start_sample=0, stop_sample=rec.n_samples, onset_seconds=0.0)]


def _bad_marker_time_spans(rec: RecordingSpec) -> dict[str, list[tuple[float, float]]]:
    """True-time BAD_* spans per channel. Channel-scoped markers apply only to their named channels."""
    spans: dict[str, list[tuple[float, float]]] = {ch.id: [] for ch in rec.channels}
    for marker in rec.markers:
        label_upper = marker.label.strip().upper()
        if not (label_upper == "BAD" or label_upper.startswith("BAD_")):
            continue
        start_s = max(0.0, float(marker.start))
        end_s = min(float(rec.duration), float(marker.end))
        if end_s < start_s:
            continue
        if not marker.channels:
            for ch in rec.channels:
                spans[ch.id].append((start_s, end_s))
        else:
            matched_ids: set[str] = set()
            for tok in marker.channels:
                ch = _resolve_channel(rec, tok)
                if ch is not None:
                    matched_ids.add(ch.id)
            for cid in matched_ids:
                spans[cid].append((start_s, end_s))
    return spans


def _qc_invalid_time_spans(
    store: WorkbenchStore,
    rec: RecordingSpec,
    case: str,
    run_name: str | None,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, Any]]:
    """True-time invalid intervals from the active run's saved QC, keyed by acquired channel id."""
    spans: dict[str, list[tuple[float, float]]] = {ch.id: [] for ch in rec.channels}
    info: dict[str, Any] = {
        "run_name": run_name or None,
        "status": "not_requested" if not run_name else None,
        "source": None,
        "reason": None,
    }
    if not run_name:
        return spans, info
    if not store.has_run(case, rec.slug, run_name):
        info.update(status="no_run", reason="no_run")
        return spans, info
    try:
        bundle = store.load_run(case, rec.slug, run_name, reconcile=False)
        meta, summary = bundle["meta"], bundle["summary"]
    except (ToolkitError, OSError, ValueError, KeyError) as exc:
        info.update(status="unavailable", reason=getattr(exc, "code", None) or type(exc).__name__)
        return spans, info

    qc_path = store.resolve_workspace_artifact_path(meta.get("qc_json_path"))
    try:
        if qc_path is not None and qc_path.is_file():
            info["source"] = "qc.json"
        elif (bundle["generation_dir"] / "qc_summary.json").is_file():
            qc_path = bundle["generation_dir"] / "qc_summary.json"
            info["source"] = "qc_summary.json"
        else:
            info.update(status="missing", reason="qc_artifact_missing")
            return spans, info
        loaded = read_json(qc_path)
        qc = loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError, TypeError) as exc:
        info.update(status="unavailable", reason=type(exc).__name__)
        return spans, info

    if not qc:
        info.update(status="missing", reason="qc_artifact_empty")
        return spans, info

    fp = qc.get("recording_fingerprint") or meta.get("recording_fingerprint") or summary.get("recording_fingerprint")
    if fp and fp != rec.fingerprint:
        info.update(status="run_recording_mismatch", reason="run_recording_mismatch")
        return spans, info

    coverage = qc.get("coverage") or {}
    sfreq = _finite_float(coverage.get("sfreq")) or float(rec.sfreq)
    pieces = _recording_pieces(rec)
    invalid = qc.get("invalid_intervals")
    if not isinstance(invalid, dict):
        info.update(status="unavailable", reason="qc_intervals_missing")
        return spans, info
    verified_ids: set[str] = set()
    for cid, raw_intervals in invalid.items():
        if cid not in spans or not isinstance(raw_intervals, list):
            continue
        complete = True
        for item in raw_intervals:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                complete = False
                continue
            left, right = _finite_float(item[0]), _finite_float(item[1])
            if left is None or right is None or right <= left:
                complete = False
                continue
            for piece in pieces:
                lo = max(left, float(piece.start_sample))
                hi = min(right, float(piece.stop_sample))
                if lo < hi:
                    spans[cid].append((float(piece.time_at(lo, sfreq)), float(piece.time_at(hi, sfreq))))
        if complete:
            verified_ids.add(cid)
    if verified_ids == spans.keys():
        info.update(status="available", reason=None)
    elif verified_ids or any(spans.values()):
        info.update(status="partial", reason="qc_intervals_incomplete")
    else:
        info.update(status="unavailable", reason="qc_channels_unverified")
    return spans, info


def _overlaps_any(start_s: float, end_s: float, spans: list[tuple[float, float]]) -> bool:
    for a, b in spans:
        if b > a:
            if a < end_s - _TIME_EPS and b > start_s + _TIME_EPS:
                return True
        else:
            if start_s - _TIME_EPS <= a < end_s - _TIME_EPS:
                return True
    return False


def _native_rate_for(rec: RecordingSpec, ch: ChannelSpec) -> tuple[float, bool]:
    """Return (native_sfreq_hz, is_lower_rate_edf_bdf)."""
    if ch.source_sfreq is not None and abs(float(ch.source_sfreq) - float(rec.sfreq)) > 1e-3:
        if rec.path.lower().endswith((".edf", ".bdf")):
            return float(ch.source_sfreq), True
        raise ToolkitError(
            "native_rate_unavailable",
            f"Native-rate reading for lower-rate channel {ch.name!r} ({ch.source_sfreq:g} Hz) is only supported for EDF/BDF.",
            channel=ch.name,
            source_sfreq_hz=float(ch.source_sfreq),
            recording_sfreq_hz=float(rec.sfreq),
        )
    return float(rec.sfreq), False


def _find_piece(pieces: list[RecordingPiece], onset: float, rec_sfreq: float) -> tuple[int, RecordingPiece] | None:
    for idx, piece in enumerate(pieces):
        p_start = float(piece.onset_seconds)
        p_end = float(piece.time_at(piece.stop_sample, rec_sfreq))
        if p_start <= onset < p_end:
            return idx, piece
    return None


def _collect_event_onsets(
    store: WorkbenchStore,
    case: str,
    recording: str,
    rec: RecordingSpec,
    source: str,
    label: str,
) -> list[float]:
    if source == "acquisition":
        onsets = [float(m.start) for m in rec.markers if m.label == label]
    elif source == "local":
        payload = list_review_annotations(store, case, recording, expected_fingerprint=rec.fingerprint)
        onsets = [float(item["onset"]) for item in payload.get("annotations", []) if item.get("trial_type") == label]
    else:
        raise ToolkitError(
            "invalid_event_source",
            "Event source must be 'acquisition' or 'local'.",
            source=source,
        )
    onsets.sort()
    return onsets


def event_average(store: WorkbenchStore, body: dict[str, Any]) -> dict[str, Any]:
    """Compute event-locked mean and SEM (µV) on native samples for selected acquired voltage channels."""
    if not isinstance(body, dict):
        raise ToolkitError("invalid_event_average_request", "Request body must be a JSON object.")

    case = body.get("case")
    recording = body.get("recording")
    if not isinstance(case, str) or not case.strip() or sanitize_slug(case) != case or not store.has_case(case):
        raise ToolkitError("case_not_found", "Select a registered case.")
    if (
        not isinstance(recording, str)
        or not recording.strip()
        or sanitize_slug(recording) != recording
        or recording not in store.list_recordings(case)
    ):
        raise ToolkitError("recording_not_found", "Select a recording registered to this case.")

    rec = store.load_recording(case, recording)
    expected_fp = body.get("fingerprint") or body.get("recording_fingerprint")
    if expected_fp is not None and expected_fp != rec.fingerprint:
        raise ToolkitError(
            "run_recording_mismatch",
            "Recording changed; reload the reader before computing event averages.",
            recording=rec.slug,
            expected_fingerprint=expected_fp,
            current_fingerprint=rec.fingerprint,
        )

    verify_source_recording_integrity(rec)

    source = body.get("source")
    if source not in {"acquisition", "local"}:
        raise ToolkitError("invalid_event_source", "Event origin must be 'acquisition' or 'local'.")

    raw_label = body.get("label")
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise ToolkitError("invalid_event_label", "Select an event label.")
    label = raw_label

    chosen = _parse_channels(rec, body.get("channels"))

    pre_ms = _require_number(DEFAULT_PRE_MS if body.get("pre_ms") is None else body.get("pre_ms"),
                             "invalid_event_window", "Pre-event window (ms)")
    post_ms = _require_number(DEFAULT_POST_MS if body.get("post_ms") is None else body.get("post_ms"),
                              "invalid_event_window", "Post-event window (ms)")
    if pre_ms < 0 or post_ms < 0:
        raise ToolkitError("invalid_event_window", "Pre-event and post-event windows must be non-negative.")
    total_ms = pre_ms + post_ms
    if total_ms <= 0:
        raise ToolkitError("invalid_event_window", "Total epoch window (pre_ms + post_ms) must be positive.")
    if total_ms > MAX_WINDOW_MS + _TIME_EPS:
        raise ToolkitError(
            "event_window_too_large",
            f"Total epoch window must be at most {MAX_WINDOW_MS:g} ms.",
            max_window_ms=MAX_WINDOW_MS,
        )

    baseline = True if body.get("baseline") is None else bool(body.get("baseline"))
    if baseline and pre_ms <= 0:
        raise ToolkitError(
            "invalid_baseline_window",
            "Baseline correction over [-pre, 0) requires pre_ms > 0.",
        )

    run_name_raw = body.get("run_name")
    run_name = str(run_name_raw).strip() if isinstance(run_name_raw, str) and run_name_raw.strip() else None

    onsets = _collect_event_onsets(store, case, recording, rec, source, label)
    if len(onsets) > MAX_TRIALS:
        raise ToolkitError(
            "event_budget_exceeded",
            f"Event label {label!r} has {len(onsets)} occurrences, exceeding the limit of {MAX_TRIALS} trials.",
            n_events=len(onsets),
            max_trials=MAX_TRIALS,
        )

    channel_specs: list[tuple[ChannelSpec, float, bool, int, int]] = []
    total_budget_samples = 0
    for ch in chosen:
        fs, is_native_lower = _native_rate_for(rec, ch)
        n_pre = int(round(pre_ms * fs / 1000.0))
        n_post = int(round(post_ms * fs / 1000.0))
        if n_pre + n_post < 1:
            raise ToolkitError(
                "invalid_event_window",
                f"Epoch window is shorter than 1 sample at {fs:g} Hz for channel {ch.name!r}.",
            )
        if baseline and n_pre < 1:
            raise ToolkitError(
                "invalid_baseline_window",
                f"Pre-event window {pre_ms:g} ms has 0 samples at {fs:g} Hz for baseline correction.",
            )
        total_budget_samples += len(onsets) * (n_pre + n_post)
        channel_specs.append((ch, fs, is_native_lower, n_pre, n_post))

    if total_budget_samples > MAX_TOTAL_SAMPLES:
        raise ToolkitError(
            "sample_budget_exceeded",
            f"Requested {total_budget_samples} epoch samples across selected channels, exceeding the limit of {MAX_TOTAL_SAMPLES}.",
            requested_samples=total_budget_samples,
            max_total_samples=MAX_TOTAL_SAMPLES,
        )

    pieces = _recording_pieces(rec)
    bad_spans = _bad_marker_time_spans(rec)
    qc_spans, qc_info = _qc_invalid_time_spans(store, rec, case, run_name)
    rec_sfreq = float(rec.sfreq)
    rec_dur = float(rec.duration)

    has_native_lower = any(is_lower for _, _, is_lower, _, _ in channel_specs)
    results_by_id: dict[str, dict[str, Any]] = {}

    def _compute_channel(
        ch: ChannelSpec,
        fs: float,
        is_native_lower: bool,
        n_pre: int,
        n_post: int,
        native_reader: Any = None,
    ) -> dict[str, Any]:
        ch_idx = rec.channels.index(ch)
        n_epoch = n_pre + n_post
        ratio = fs / rec_sfreq
        ch_bad = bad_spans.get(ch.id, [])
        ch_qc = qc_spans.get(ch.id, [])
        rejected = {"edge": 0, "gap": 0, "bad_marker": 0, "qc_invalid": 0, "nonfinite": 0}
        trials: list[np.ndarray] = []

        for onset in onsets:
            if onset < 0 or onset >= rec_dur:
                rejected["edge"] += 1
                continue
            found = _find_piece(pieces, onset, rec_sfreq)
            if found is None:
                rejected["gap"] += 1
                continue
            piece_idx, piece = found
            p_native_start = round(piece.start_sample * ratio) if is_native_lower else piece.start_sample
            p_native_stop = round(piece.stop_sample * ratio) if is_native_lower else piece.stop_sample

            center = p_native_start + int(round((onset - piece.onset_seconds) * fs))
            if center >= p_native_stop:
                rejected["edge" if piece_idx == len(pieces) - 1 else "gap"] += 1
                continue
            lo = center - n_pre
            hi = center + n_post

            if lo < p_native_start:
                rejected["edge" if piece_idx == 0 else "gap"] += 1
                continue
            if hi > p_native_stop:
                rejected["edge" if piece_idx == len(pieces) - 1 else "gap"] += 1
                continue

            epoch_start_s = float(piece.onset_seconds) + (lo - p_native_start) / fs
            epoch_end_s = float(piece.onset_seconds) + (hi - p_native_start) / fs

            if ch_bad and _overlaps_any(epoch_start_s, epoch_end_s, ch_bad):
                rejected["bad_marker"] += 1
                continue
            if ch_qc and _overlaps_any(epoch_start_s, epoch_end_s, ch_qc):
                rejected["qc_invalid"] += 1
                continue

            if is_native_lower:
                # Map native [lo, hi) back to packed sample bounds for _native_source reader
                packed_a = max(piece.start_sample, int(math.floor(lo / ratio)))
                packed_b = min(piece.stop_sample, int(math.ceil(hi / ratio)))
                raw_uv = np.asarray(native_reader(ch_idx, piece, packed_a, packed_b), dtype=np.float64).ravel()
                # Align exact native slice if packed rounding widened it
                first_native = max(p_native_start, math.ceil(packed_a * ratio - 1e-9))
                rel_lo = lo - first_native
                rel_hi = rel_lo + n_epoch
                if rel_lo < 0 or rel_hi > raw_uv.size:
                    rejected["nonfinite"] += 1
                    continue
                seg = raw_uv[rel_lo:rel_hi]
            else:
                seg = np.asarray(_READER_CACHE.read(rec, [ch_idx], lo, hi)[0], dtype=np.float64) * 1e6

            if seg.size != n_epoch or not np.all(np.isfinite(seg)):
                rejected["nonfinite"] += 1
                continue

            if baseline:
                seg = seg - float(np.mean(seg[:n_pre]))
            trials.append(seg)

        times_ms = [float(t) for t in (np.arange(-n_pre, n_post, dtype=np.float64) / fs) * 1000.0]
        n_included = len(trials)
        n_total = len(onsets)
        n_rejected = n_total - n_included

        if n_included == 0:
            mean_uv = None
            sem_uv = None
            status = "no_usable_epochs"
        elif n_included == 1:
            mean_uv = [float(v) for v in trials[0]]
            sem_uv = None
            status = "ok"
        else:
            stack = np.vstack(trials)
            mean_arr = np.mean(stack, axis=0)
            sem_arr = np.std(stack, axis=0, ddof=1) / math.sqrt(n_included)
            mean_uv = [float(v) for v in mean_arr]
            sem_uv = [float(v) for v in sem_arr]
            status = "ok"

        return {
            "channel_id": ch.id,
            "channel_name": ch.name,
            "original_label": ch.original_label,
            "channel_space": "acquired",
            "sfreq_hz": fs,
            "native_rate": True,
            "units": UNITS,
            "n_pre_samples": n_pre,
            "n_post_samples": n_post,
            "times_ms": times_ms,
            "mean_uv": mean_uv,
            "sem_uv": sem_uv,
            "sem_defined": n_included >= 2,
            "status": status,
            "n_total": n_total,
            "n_included": n_included,
            "n_rejected": n_rejected,
            "rejected": rejected,
        }

    # Compute full-rate channels first
    for ch, fs, is_lower, n_pre, n_post in channel_specs:
        if not is_lower:
            results_by_id[ch.id] = _compute_channel(ch, fs, False, n_pre, n_post)

    # Compute lower-rate native EDF/BDF channels inside one verified native context
    if has_native_lower and onsets:
        with _native_source(rec) as native_reader:
            for ch, fs, is_lower, n_pre, n_post in channel_specs:
                if is_lower:
                    results_by_id[ch.id] = _compute_channel(ch, fs, True, n_pre, n_post, native_reader)
    elif has_native_lower:
        for ch, fs, is_lower, n_pre, n_post in channel_specs:
            if is_lower:
                results_by_id[ch.id] = _compute_channel(ch, fs, True, n_pre, n_post)

    order = ChannelDisplayOrder(rec)
    ordered_channels = sorted(chosen, key=lambda c: order.position(c.id, c.name))
    series = [results_by_id[ch.id] for ch in ordered_channels]
    rates = sorted({row["sfreq_hz"] for row in series})

    return {
        "case": case,
        "recording": recording,
        "recording_fingerprint": rec.fingerprint,
        "run_name": run_name,
        "source": source,
        "label": label,
        "units": UNITS,
        "window": {
            "pre_ms": pre_ms,
            "post_ms": post_ms,
            "baseline": baseline,
            "baseline_window_ms": [-pre_ms, 0.0] if baseline else None,
        },
        "n_events": len(onsets),
        "heterogeneous_rates": len(rates) > 1,
        "rates_hz": rates,
        "qc": qc_info,
        "series": series,
        "limits": {
            "max_channels": MAX_CHANNELS,
            "max_window_ms": MAX_WINDOW_MS,
            "max_trials": MAX_TRIALS,
            "max_total_samples": MAX_TOTAL_SAMPLES,
        },
    }
