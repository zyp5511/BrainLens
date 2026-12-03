"""Read-only Welch power spectra of acquired channels over one bounded window, with saved-run QC."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import welch

from .channel_order import ChannelDisplayOrder
from .io_integrity import verify_raw_filenames, verified_window_source
from .io_signals import _read_edf_bdf_native_slice, open_mne_raw
from .models import ChannelSpec, RecordingPiece, RecordingSpec, ToolkitError, read_json, true_runs_mask
from .storage import WorkbenchStore
from .triad_views import _READER_CACHE

MAX_WINDOW_SECONDS = 60.0
MAX_OVERLAY_CHANNELS = 2
# One Hann segment never exceeds this many points, so plotted grids stay small at high sample rates.
MAX_POINTS = 4096
RESOLUTIONS_HZ = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_RESOLUTION_HZ = 0.5
MIN_SEGMENT_SAMPLES = 8
CHANNEL_BLOCK = 16
LINE_NOISE_FREQUENCIES_HZ = (50.0, 60.0)
UNITS = "µV²/Hz"


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _number(value: Any, code: str, label: str) -> float:
    number = _finite(value)
    if number is None:
        raise ToolkitError(code, f"{label} must be a finite number.")
    return number


def _compact(values: np.ndarray) -> list[float]:
    return [float(f"{float(v):.6g}") for v in np.asarray(values, dtype=np.float64).ravel()]


def _segment_count(n: int, nperseg: int) -> int:
    """Welch segments with 50% overlap in a run of n samples; a shorter run yields none."""
    return 0 if n < nperseg else 1 + (n - nperseg) // (nperseg - nperseg // 2)


class _WelchTotal:
    """Segment-weighted Welch sum for one channel. A run never spans pieces or nonfinite samples."""

    def __init__(self, sfreq: float, nperseg: int):
        self.sfreq, self.nperseg = sfreq, nperseg
        self.step = nperseg - nperseg // 2
        self.total: np.ndarray | None = None
        self.freqs: np.ndarray | None = None
        self.segments = self.samples = self.nonfinite = self.covered = 0
        # Per contiguous piece: [samples, segments, covered samples].
        self.pieces: list[list[int]] = []

    @property
    def psd(self) -> np.ndarray | None:
        return None if not self.segments else self.total / self.segments

    def add(self, freqs: np.ndarray, psd: np.ndarray, n: int, index: int) -> None:
        segments = _segment_count(n, self.nperseg)
        if not segments:
            return
        self.total = psd * segments if self.total is None else self.total + psd * segments
        self.freqs = freqs
        self.segments += segments
        covered = self.nperseg + (segments - 1) * self.step
        self.covered += covered
        self.pieces[index][1] += segments
        self.pieces[index][2] += covered


def _welch(data: np.ndarray, sfreq: float, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    return welch(data, fs=sfreq, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nperseg,
                 detrend="constant", scaling="density", axis=-1)


def _accumulate(pieces: list[np.ndarray], sfreq: float, nperseg: int) -> list[_WelchTotal]:
    """Average Hann periodograms over every finite run of every contiguous piece.

    ``pieces[i]`` holds shape (channels, samples) of one contiguous piece. Every call uses the same
    segment length, so all pieces share one frequency grid and combine by segment count.
    """
    totals = [_WelchTotal(sfreq, nperseg) for _ in range(pieces[0].shape[0])]
    for index, block in enumerate(pieces):
        finite = np.isfinite(block)
        for total, bad in zip(totals, (~finite).sum(axis=1)):
            total.samples += block.shape[1]
            total.nonfinite += int(bad)
            total.pieces.append([block.shape[1], 0, 0])
        if block.shape[1] < nperseg:
            continue
        whole = finite.all(axis=1)
        if whole.any():
            freqs, psd = _welch(block[whole], sfreq, nperseg)
            for row, i in enumerate(np.flatnonzero(whole)):
                totals[i].add(freqs, psd[row], block.shape[1], index)
        # A channel with dropouts is split at each nonfinite run instead of bridging it.
        for i in np.flatnonzero(~whole):
            for a, b in true_runs_mask(finite[i]):
                if b - a >= nperseg:
                    freqs, psd = _welch(block[i, a:b], sfreq, nperseg)
                    totals[i].add(freqs, psd, b - a, index)
    return totals


def _native_span(piece: RecordingPiece, a: int, b: int, sfreq: float, source_sfreq: float) -> tuple[int, int]:
    """Native sample range of packed samples [a, b) for a lower-rate EDF/BDF signal."""
    ratio = source_sfreq / sfreq
    # EDF signals are indexed from the first file data record, including after a TAL clock gap.
    first = max(round(piece.start_sample * ratio), math.ceil(a * ratio - 1e-9))
    last = min(round(piece.stop_sample * ratio), math.ceil(b * ratio - 1e-9))
    return first, last


@contextmanager
def _native_source(rec: RecordingSpec) -> Iterator[Callable[[int, RecordingPiece, int, int], np.ndarray]]:
    """Bracket native reads of lower-rate EDF/BDF signals with the reader's source verification."""
    is_bdf = Path(rec.path).suffix.lower() == ".bdf"
    with verified_window_source(rec) as (path, directory, _bp, signature):
        raw = open_mne_raw(path, preload=False)
        try:
            verify_raw_filenames(rec, raw.filenames, directory, signature, opened_stat=getattr(raw, "_brainlens_fd_stat", None))
            if int(raw.n_times) != int(rec.n_samples) or abs(float(raw.info["sfreq"]) - float(rec.sfreq)) > 1e-2:
                raise ToolkitError("source_recording_modified", "Source recording geometry changed on disk.", recording=rec.slug)
            extras = list(getattr(raw, "_raw_extras", None) or [])
            geometry = extras[0] if extras and isinstance(extras[0], dict) else {}
            signals = geometry.get("sel")
            source = Path(str(raw.filenames[0])), getattr(raw, "_brainlens_stream", None)

            def read(index: int, piece: RecordingPiece, a: int, b: int) -> np.ndarray:
                file_signal = int(signals[index]) if signals is not None and index < len(signals) else index
                first, last = _native_span(piece, a, b, rec.sfreq, float(rec.channels[index].source_sfreq or rec.sfreq))
                volts, _ = _read_edf_bdf_native_slice(source[0], file_signal, first, last, is_bdf=is_bdf, stream=source[1])
                return volts * 1e6
            yield read
        finally:
            raw.close()


def _resolution_for(sfreq: float, requested: float) -> int:
    """Segment length for a requested resolution, coarsened until its grid fits MAX_POINTS."""
    for candidate in sorted({requested, *(r for r in RESOLUTIONS_HZ if r > requested)}):
        nperseg = max(MIN_SEGMENT_SAMPLES, int(round(sfreq / candidate)))
        if nperseg // 2 + 1 <= MAX_POINTS:
            return nperseg
    raise ToolkitError("spectrum_resolution_unavailable", "No spectrum resolution fits this sample rate under the point limit.")


def _line_ratio(freqs: np.ndarray, psd: np.ndarray, f0: float) -> float | None:
    """Center mean within ±1 Hz over the median of both 2–5 Hz flanks, as in the saved QC."""
    center = (freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)
    flank = ((freqs >= f0 - 5.0) & (freqs <= f0 - 2.0)) | ((freqs >= f0 + 2.0) & (freqs <= f0 + 5.0))
    if not center.any() or not flank.any():
        return None
    reference = float(np.median(psd[flank]))
    return _finite(float(np.mean(psd[center])) / reference) if reference > 0 else None


def _window(rec: RecordingSpec, start_seconds: Any, end_seconds: Any) -> dict[str, Any]:
    duration = rec.duration
    requested_start = 0.0 if start_seconds is None else _number(start_seconds, "invalid_spectrum_window", "Start time")
    requested_end = min(duration, MAX_WINDOW_SECONDS) if end_seconds is None else _number(end_seconds, "invalid_spectrum_window", "End time")
    start, end = min(duration, max(0.0, requested_start)), min(duration, max(0.0, requested_end))
    if not end > start:
        raise ToolkitError("invalid_spectrum_window", "The window must end after it starts inside this recording.",
                           start_seconds=start, end_seconds=end, duration_seconds=duration)
    if end - start > MAX_WINDOW_SECONDS + 1e-9:
        raise ToolkitError("spectrum_window_too_large",
                           f"Choose a window of at most {MAX_WINDOW_SECONDS:g} s for one spectrum.",
                           max_window_seconds=MAX_WINDOW_SECONDS)
    return {"start_seconds": round(start, 6), "end_seconds": round(end, 6),
            "requested_start_seconds": requested_start, "requested_end_seconds": requested_end,
            "clipped": (start, end) != (requested_start, requested_end),
            "duration_seconds": duration, "max_window_seconds": MAX_WINDOW_SECONDS}


def _plotted_channels(rec: RecordingSpec, tokens: list[str]) -> list[ChannelSpec]:
    by_token: dict[str, ChannelSpec] = {}
    for ch in rec.channels:
        for token in (ch.id, ch.name, ch.original_label):
            by_token.setdefault(token, ch)
            by_token.setdefault(token.lower(), ch)
    chosen: list[ChannelSpec] = []
    for token in tokens:
        name = token.strip()
        ch = by_token.get(name) or by_token.get(name.lower())
        if ch is None:
            raise ToolkitError("channel_not_acquired", f"Channel {token!r} is not an acquired channel of {rec.slug}.", channel=token)
        if ch not in chosen:
            chosen.append(ch)
    return chosen


def _lowpass(rec: RecordingSpec, ch: ChannelSpec) -> float | None:
    values = [v for v in (_finite(ch.source_lowpass), _finite(rec.lowpass)) if v is not None and v > 0]
    return min(values) if values else None


def _evaluated_frequencies(rec: RecordingSpec, qc: dict[str, Any]) -> list[float]:
    saved = {float(f) for f in qc.get("line_noise_frequencies_hz") or []}
    return sorted(set(LINE_NOISE_FREQUENCIES_HZ) | saved | ({float(rec.line_freq)} if rec.line_freq else set()))


def _saved_qc(store: WorkbenchStore, rec: RecordingSpec, case: str, run_name: str | None, start: float, end: float) -> dict[str, Any]:
    """Saved qc.json of the current run keyed by acquired channel. Nothing is measured or inferred here."""
    run = run_name or "baseline"
    out: dict[str, Any] = {
        "status": None, "run_name": run, "source": None, "reason": None, "recording_fingerprint": None,
        "reference_mode": None, "line_noise_frequencies_hz": [], "assessed_seconds": None, "segments": None,
        "unmapped_channel_count": 0, "channels": {},
    }
    if not store.has_run(case, rec.slug, run):
        out.update(status="no_run", reason="no_run")
        return out
    try:
        bundle = store.load_run(case, rec.slug, run, reconcile=False)
        meta, summary = bundle["meta"], bundle["summary"]
    except (ToolkitError, OSError, ValueError, KeyError) as exc:
        out.update(status="unavailable", reason=getattr(exc, "code", None) or type(exc).__name__)
        return out
    out["reference_mode"] = (summary.get("effective_reference") or {}).get("mode") or "original"
    qc_path = store.resolve_workspace_artifact_path(meta.get("qc_json_path"))
    qc: dict[str, Any] = {}
    try:
        if qc_path is not None and qc_path.is_file():
            out["source"] = "qc.json"
        elif Path(bundle["generation_dir"], "qc_summary.json").is_file():
            qc_path, out["source"] = Path(bundle["generation_dir"]) / "qc_summary.json", "qc_summary.json"
        else:
            out.update(status="missing", reason="qc_artifact_missing")
            return out
        loaded = read_json(qc_path)
        qc = loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError, TypeError) as exc:
        out.update(status="unavailable", reason=type(exc).__name__)
        return out
    if not qc:
        out.update(status="missing", reason="qc_artifact_empty")
        return out
    fingerprint = qc.get("recording_fingerprint") or meta.get("recording_fingerprint") or summary.get("recording_fingerprint")
    out["recording_fingerprint"] = fingerprint
    if fingerprint and fingerprint != rec.fingerprint:
        # The run was assessed on other source bytes. Its numbers are withheld, never remapped.
        out.update(status="run_recording_mismatch", reason="run_recording_mismatch")
        return out
    coverage = qc.get("coverage") or {}
    ids = {ch.id for ch in rec.channels}
    line_noise = qc.get("line_noise") or {}
    listed = [row.get("channel_id") for row in (line_noise.get("channels") or []) + (qc.get("per_channel") or [])]
    ratios = {row["channel_id"]: row.get("ratios") or {} for row in line_noise.get("channels") or [] if row.get("channel_id") in ids}
    per_channel = {row["channel_id"]: row for row in qc.get("per_channel") or [] if row.get("channel_id") in ids}
    assessed_ids = set(ratios) | set(per_channel) | {cid for cid in coverage.get("channels") or [] if cid in ids}
    out["unmapped_channel_count"] = len(set(listed) - {None} - ids)
    out["line_noise_frequencies_hz"] = [float(f) for f in line_noise.get("evaluated_frequencies_hz") or []]
    sfreq = _finite(coverage.get("sfreq")) or rec.sfreq
    first = _finite(coverage.get("start_sample"))
    last = _finite(coverage.get("end_sample"))
    out["segments"] = coverage.get("segments") or None
    if first is not None and last is not None:
        windows = out["segments"] or [{"start_seconds": 0.0, "end_seconds": rec.duration}]
        assessed = []
        for segment in windows:
            for piece, a, b in rec.time_slices(segment["start_seconds"], segment["end_seconds"]):
                a, b = max(a, first), min(b, last)
                if a < b:
                    assessed.append([round(piece.time_at(a, sfreq), 4), round(piece.time_at(b, sfreq), 4)])
        out["assessed_spans_seconds"] = assessed
        out["assessed_seconds"] = [assessed[0][0], assessed[-1][1]] if assessed else None
    window_slices = rec.time_slices(start, end)
    flat = set(qc.get("flat_window_channels") or [])
    amplitude = set(qc.get("amplitude_warning_channels") or [])
    invalid = qc.get("invalid_intervals") or {}
    for ch in rec.channels:
        assessed = ch.id in assessed_ids
        saved = ratios.get(ch.id)
        measured = None
        if assessed and saved is not None:
            # The QC engine evaluates a ±5 Hz band on the common resampled grid.
            # Both flanks must also be measurable at this contact's native rate.
            nyquist = min(rec.sfreq, float(ch.source_sfreq or rec.sfreq)) / 2
            measured = {
                str(int(f)): _finite(saved.get(str(int(f)))) if f + 5 < nyquist else None
                for f in out["line_noise_frequencies_hz"]
            }
        peak = max(((f, r) for f, r in (measured or {}).items() if r is not None), key=lambda item: item[1], default=None)
        invalid_seconds = 0.0
        for a, b in invalid.get(ch.id) or []:
            left, right = _finite(a), _finite(b)
            if left is not None and right is not None:
                for piece, a, b in window_slices:
                    lo, hi = max(left, a), min(right, b)
                    if lo < hi:
                        invalid_seconds += max(0.0, min(end, piece.time_at(hi, sfreq))
                                               - max(start, piece.time_at(lo, sfreq)))
        out["channels"][ch.id] = {
            "assessed": assessed,
            "line_noise": measured,
            "line_noise_peak_hz": float(peak[0]) if peak else None,
            "line_noise_saved_ratio": peak[1] if peak else None,
            "flat": (ch.name in flat) if assessed else None,
            "amplitude_warning": (ch.name in amplitude) if assessed else None,
            "valid_seconds": _finite(per_channel.get(ch.id, {}).get("valid_seconds")) if assessed else None,
            "invalid_seconds_in_window": round(invalid_seconds, 4) if assessed else None,
        }
    out.update(status="available", reason=None)
    return out


def _stub_total(ch: ChannelSpec, expected_samples: int, rec: RecordingSpec) -> _WelchTotal:
    """Count the samples a window should hold before anything is read."""
    rate = float(ch.source_sfreq) if ch.source_sfreq else rec.sfreq
    total = _WelchTotal(rate, MIN_SEGMENT_SAMPLES)
    total.samples = round(expected_samples * rate / rec.sfreq)
    return total


def _channel_report(ch: ChannelSpec, total: _WelchTotal, sfreq: float | None, nperseg: int | None,
                    frequencies: list[float], rec: RecordingSpec, unreadable: set[str]) -> dict[str, Any]:
    psd = total.psd
    if ch.unit != "V":
        status, reason = "unsupported_unit", "unsupported_unit"
    elif ch.id in unreadable:
        status, reason = "native_unavailable", "native_unavailable"
    elif not total.samples:
        status, reason = "no_acquired_samples", "no_acquired_samples"
    elif psd is None:
        status, reason = "insufficient_data", ("too_short" if total.samples < MIN_SEGMENT_SAMPLES else "no_segment")
    else:
        status, reason = "ok", None
    peak = None
    line_noise = None
    if psd is not None:
        usable = total.freqs >= 1.0
        if usable.any():
            index = int(np.argmax(psd[usable]))
            peak = {"hz": round(float(total.freqs[usable][index]), 6), "psd": _finite(psd[usable][index])}
        line_noise = {str(int(f)): _line_ratio(total.freqs, psd, f) for f in frequencies}
    return {
        "channel_id": ch.id, "channel_name": ch.name, "original_label": ch.original_label,
        "channel_space": "acquired", "kind": ch.kind, "auxiliary": ch.is_auxiliary, "unit": ch.unit,
        "sfreq_hz": sfreq, "source_sfreq_hz": ch.source_sfreq, "recording_sfreq_hz": rec.sfreq,
        "native_rate": sfreq is not None and (ch.source_sfreq is None or abs(sfreq - float(ch.source_sfreq)) < 1e-3),
        "nyquist_hz": sfreq / 2 if sfreq else None, "lowpass_hz": _lowpass(rec, ch),
        "status": status, "reason": reason,
        "samples": total.samples if total else 0, "nonfinite_samples": total.nonfinite if total else 0,
        "segments": total.segments if total else 0,
        "acquired_seconds": round(total.samples / sfreq, 6) if total and sfreq else 0.0,
        "analyzed_seconds": round(total.covered / sfreq, 6) if total and sfreq else 0.0,
        "nperseg": nperseg, "resolution_hz": sfreq / nperseg if sfreq and nperseg else None,
        "peak": peak, "line_noise": line_noise,
    }


def _table(reports: list[dict[str, Any]], qc: dict[str, Any], frequencies: list[float]) -> list[dict[str, Any]]:
    """Saved line noise worst first. Channels without a measured ratio follow in display order."""
    keys = [str(int(f)) for f in frequencies]
    table = []
    for position, row in enumerate(reports):
        saved = qc["channels"].get(row["channel_id"], {})
        window = row["line_noise"] or {}
        measured = [window.get(k) for k in keys if window.get(k) is not None]
        table.append({
            "channel_id": row["channel_id"], "channel_name": row["channel_name"], "position": position,
            "status": row["status"], "reason": row["reason"], "analyzed_seconds": row["analyzed_seconds"],
            "peak_hz": row["peak"]["hz"] if row["peak"] else None,
            "assessed": saved.get("assessed", False),
            "line_noise_saved": saved.get("line_noise"),
            "line_noise_saved_peak_hz": saved.get("line_noise_peak_hz"),
            "line_noise_saved_ratio": saved.get("line_noise_saved_ratio"),
            "line_noise_window": {k: window.get(k) for k in keys},
            "line_noise_window_ratio": max(measured) if measured else None,
            "flat": saved.get("flat"), "amplitude_warning": saved.get("amplitude_warning"),
            "valid_seconds": saved.get("valid_seconds"), "invalid_seconds_in_window": saved.get("invalid_seconds_in_window"),
        })
    table.sort(key=lambda r: (r["line_noise_saved_ratio"] is None, -(r["line_noise_saved_ratio"] or 0.0), r["position"]))
    return table


def reader_spectrum(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    run_name: str | None = None,
    start_seconds: Any = None,
    end_seconds: Any = None,
    channels: Any = None,
    resolution_hz: Any = None,
) -> dict[str, Any]:
    """Welch power spectral density of acquired channels over [start_seconds, end_seconds) of one recording.

    Each contiguous recorded piece is averaged on its own, so an unrecorded clock gap or a run of
    nonfinite samples never contributes a transition. Pieces combine as a segment-weighted mean.
    """
    if not store.has_case(case):
        raise ToolkitError("case_not_found", f"Case {case!r} is not registered.")
    if recording not in store.list_recordings(case):
        raise ToolkitError("recording_not_found", f"Recording {recording!r} not found in case {case!r}.")
    rec = store.load_recording(case, recording)
    window = _window(rec, start_seconds, end_seconds)
    resolution = _number(DEFAULT_RESOLUTION_HZ if resolution_hz is None else resolution_hz,
                         "invalid_spectrum_resolution", "Resolution")
    if not any(abs(resolution - r) < 1e-6 for r in RESOLUTIONS_HZ):
        raise ToolkitError("invalid_spectrum_resolution", f"Resolution must be one of {RESOLUTIONS_HZ} Hz.",
                           allowed=list(RESOLUTIONS_HZ))
    tokens = [str(t).strip() for t in (channels.split(",") if isinstance(channels, str) else list(channels or [])) if str(t).strip()]
    if len(tokens) > MAX_OVERLAY_CHANNELS:
        raise ToolkitError("too_many_spectrum_channels", f"Overlay at most {MAX_OVERLAY_CHANNELS} channels.",
                           limit=MAX_OVERLAY_CHANNELS)
    plotted = _plotted_channels(rec, tokens)
    order = ChannelDisplayOrder(rec)
    ordered = sorted(rec.channels, key=lambda ch: order.position(ch.id, ch.name))
    voltage = [ch for ch in ordered if ch.unit == "V"]
    if not plotted:
        plotted = [next((ch for ch in voltage if not ch.is_auxiliary), voltage[0] if voltage else None)]
    plotted = [ch for ch in plotted if ch is not None]
    start, end = window["start_seconds"], window["end_seconds"]
    slices = rec.time_slices(start, end)
    gaps = [{"start_seconds": round(max(start, a), 6), "end_seconds": round(min(end, b), 6),
             "duration_seconds": round(min(end, b) - max(start, a), 6)} for a, b in rec.gaps() if a < end and b > start]
    pieces = [{"start_seconds": round(piece.time_at(a, rec.sfreq), 6), "end_seconds": round(piece.time_at(b, rec.sfreq), 6),
               "samples": b - a, "sfreq_hz": rec.sfreq} for piece, a, b in slices]
    longest = max((b - a for _, a, b in slices), default=0)

    # Full-rate signals come unchanged from the verified reader cache. The cache only holds a
    # lower-rate EDF/BDF signal resampled onto the recording grid, so those are read natively.
    edf_bdf = Path(rec.path).suffix.lower() in {".edf", ".bdf"}
    lower = [ch for ch in voltage if ch.source_sfreq and abs(float(ch.source_sfreq) - rec.sfreq) > 1e-3]
    native = [ch for ch in lower if edf_bdf]
    full = [ch for ch in voltage if ch not in lower]
    unreadable = {ch.id for ch in lower if ch not in native}
    settings: dict[str, tuple[float | None, int | None]] = {
        ch.id: ((float(ch.source_sfreq) if ch in native else rec.sfreq) if ch.id not in unreadable else None, None)
        for ch in voltage
    }
    expected = sum(b - a for _, a, b in slices)
    totals: dict[str, _WelchTotal] = {ch.id: _stub_total(ch, expected, rec) for ch in voltage}
    if slices and full:
        nperseg = min(_resolution_for(rec.sfreq, resolution), longest)
        if nperseg >= MIN_SEGMENT_SAMPLES:
            for first in range(0, len(full), CHANNEL_BLOCK):
                block = full[first:first + CHANNEL_BLOCK]
                picks = [rec.channels.index(ch) for ch in block]
                blocks = [_READER_CACHE.read(rec, picks, a, b) * 1e6 for _, a, b in slices]
                for ch, total in zip(block, _accumulate(blocks, rec.sfreq, nperseg)):
                    totals[ch.id], settings[ch.id] = total, (rec.sfreq, nperseg)
    if slices and native:
        with _native_source(rec) as read:
            for ch in native:
                sfreq = float(ch.source_sfreq)
                nperseg = min(_resolution_for(sfreq, resolution), max(1, round(longest * sfreq / rec.sfreq)))
                if nperseg < MIN_SEGMENT_SAMPLES:
                    continue
                index = rec.channels.index(ch)
                blocks = [np.atleast_2d(read(index, piece, a, b)) for piece, a, b in slices]
                totals[ch.id], settings[ch.id] = _accumulate(blocks, sfreq, nperseg)[0], (sfreq, nperseg)

    qc = _saved_qc(store, rec, case, run_name, start, end)
    frequencies = _evaluated_frequencies(rec, qc)
    reports = [_channel_report(ch, totals[ch.id], *settings[ch.id], frequencies, rec, unreadable)
               for ch in [c for c in ordered if c.unit == "V"]]
    for ch in ordered:
        if ch.unit != "V":
            reports.append(_channel_report(ch, _WelchTotal(rec.sfreq, MIN_SEGMENT_SAMPLES), None, None, frequencies, rec, unreadable))
    reports.sort(key=lambda row: order.position(row["channel_id"], row["channel_name"]))
    table = _table(reports, qc, frequencies)
    by_id = {row["channel_id"]: row for row in reports}
    spectra = []
    for ch in plotted:
        row, total = by_id[ch.id], totals[ch.id]
        if row["status"] != "ok":
            continue
        spectra.append({
            "channel_id": ch.id, "channel_name": ch.name, "channel_space": "acquired", "units": UNITS,
            "sfreq_hz": row["sfreq_hz"], "resolution_hz": row["resolution_hz"], "nperseg": row["nperseg"],
            "segments": total.segments, "analyzed_seconds": row["analyzed_seconds"],
            "nonfinite_samples": row["nonfinite_samples"], "nyquist_hz": row["nyquist_hz"], "lowpass_hz": row["lowpass_hz"],
            "freqs_hz": _compact(total.freqs), "psd": _compact(total.psd),
            "pieces": [{"start_seconds": piece["start_seconds"], "end_seconds": piece["end_seconds"],
                        "samples": count[0], "segments": count[1]} for piece, count in zip(pieces, total.pieces)],
        })
    qc.pop("channels", None)
    active_run = None if qc["status"] == "no_run" else qc["run_name"]
    return {
        "case": case, "recording": recording, "recording_fingerprint": rec.fingerprint,
        "run_name": active_run,
        "units": UNITS,
        "method": {"estimate": "welch", "window": "hann", "overlap": 0.5, "detrend": "constant", "scaling": "density",
                   "combination": "segment-weighted mean over contiguous pieces"},
        "window": window, "pieces": pieces, "gaps": gaps, "acquired_seconds": round(sum(p["samples"] for p in pieces) / rec.sfreq, 6),
        "resolution": {"requested_hz": resolution, "allowed_hz": list(RESOLUTIONS_HZ),
                       "reduced": any(r["resolution_hz"] and r["resolution_hz"] > resolution + 1e-9
                                      for r in reports if r["status"] == "ok")},
        "montage": {"mode": "acquired", "run_name": active_run, "run_reference_mode": qc["reference_mode"]},
        "channels": reports, "spectra": spectra, "table": table,
        "qc": qc,
        "limits": {"max_window_seconds": MAX_WINDOW_SECONDS, "max_overlay_channels": MAX_OVERLAY_CHANNELS, "max_points": MAX_POINTS},
    }
