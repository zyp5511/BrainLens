"""Polarity-preserving template search on the true clock of a registered recording."""

from __future__ import annotations

import heapq
import math
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import correlate, resample_poly

from .analysis_windows import AnalysisWindow, prepared_windows
from .evidence_map import _artifact
from .io_integrity import (
    verified_window_source,
    verify_raw_filenames,
    verify_source_recording_integrity,
)
from .io_signals import open_mne_raw, read_scaled_volts
from .models import (
    ChannelSpec,
    RecordingSpec,
    ToolkitError,
    canonical_digest,
    complement_intervals,
    read_json,
)
from .signal_prep import _bad_marker_spans
from .storage import WorkbenchStore, run_analysis_signature
from .triad_views import _verify_run_recording_binding

# Number of candidate starts per block; each read also includes neighboring starts and template overlap.
_BLOCK_STARTS = 65_536
_MAX_TEMPLATE_SAMPLES = 32_768
_MAX_SECONDS = 10
_MIN_SAMPLES = 8


@dataclass
class _Lead:
    rec: RecordingSpec
    ch: ChannelSpec
    picks: list[int]
    weights: list[float]
    identity: tuple
    reference: str
    run: str | None
    signature: str | None
    windows: list[AnalysisWindow]
    bad: list[tuple[int, int]]
    valid: np.ndarray | None

    @property
    def space(self):
        return "run_derived" if self.ch.parents else "acquired"

    def read(self, raw, window, start, stop):
        # Bound transient parent-channel data even for large average-reference montages.
        values = np.zeros(stop - start)
        for i in range(0, len(self.picks), 8):
            data = read_scaled_volts(raw, self.rec, start, stop, picks=self.picks[i : i + 8])
            values += np.asarray(self.weights[i : i + 8]) @ data
        values *= 1e6
        if self.valid is not None:
            values[~self.valid[start - window.offset : stop - window.offset]] = np.nan
        return values

    def row(self, piece, start, stop, preview):
        return {
            "recording": self.rec.slug,
            "recording_fingerprint": self.rec.fingerprint,
            "channel": self.ch.name,
            "channel_id": self.ch.id,
            "channel_space": self.space,
            "reference": self.reference,
            "run_name": self.run,
            "analysis_signature": self.signature,
            "start_seconds": piece.time_at(start, self.rec.sfreq),
            "end_seconds": piece.time_at(stop, self.rec.sfreq),
            "preview_uv": preview,
        }


def _normalized_name(s):
    return " ".join(s.casefold().split())


def _wiring(ch, raw_by_id):
    parents = ch.parents or [ch.id]
    weights = ch.weights if ch.parents else [1.0]
    if not parents or len(parents) != len(weights) or not all(p in raw_by_id for p in parents):
        raise ToolkitError("invalid_channel_definition", "Missing parent signal for this channel.")
    picks = [raw_by_id[p][0] for p in parents]

    # Positional IDs like ch0000 can denote different electrodes in another recording.
    def identity(pid):
        parent = raw_by_id[pid][1]
        return tuple(_normalized_name(c) for c in (parent.contacts or [parent.name]))

    wiring = tuple(sorted((identity(p), w) for p, w in zip(parents, weights)))
    return picks, list(weights), wiring


def _lead(store, case, recording, channel, run_name, match=None):
    rec = store.load_recording(case, recording)
    raw_by_id = {c.id: (i, c) for i, c in enumerate(rec.channels)}
    signature = valid = None
    mode = "original"
    windows = [AnalysisWindow(p, a, b, a, None) for p, a, b in rec.time_slices(0, rec.duration)]
    pool = rec.channels
    if run_name:
        bundle = store.load_run(case, recording, run_name, reconcile=False)
        _verify_run_recording_binding(rec, bundle, run_name)
        rec_dir = store.recording_dir(case, recording).resolve()
        manifest = _artifact(store, bundle["meta"].get("prepared_json_path"), rec_dir)
        if not manifest or not manifest.is_file():
            raise ToolkitError(
                "prepared_data_unavailable", "Restore the saved run's prepared channel definitions."
            )
        prepared = read_json(manifest)
        if prepared.get("recording_fingerprint", rec.fingerprint) != rec.fingerprint:
            raise ToolkitError("run_recording_mismatch", "Prepared montage and recording do not match.")
        pool = [ChannelSpec.model_validate(ch) for ch in prepared["channels"]]
        mode = prepared["reference"]["mode"]
        signature = run_analysis_signature(bundle)
        windows = prepared_windows(prepared)
        path = _artifact(store, prepared.get("valid_path"), rec_dir, manifest.parent)
        if path is None or not path.is_file():
            raise ToolkitError("prepared_data_unavailable", "Restore the saved run's valid signal mask.")
        valid = np.load(path, mmap_mode="r", allow_pickle=False)
        if valid.dtype != np.bool_ or valid.shape != (len(pool), prepared["n_samples"]):
            raise ToolkitError(
                "prepared_data_unavailable", "The run's validity mask differs from its manifest."
            )

    if match is None:
        token = _normalized_name(channel)
        matches = [
            i
            for i, c in enumerate(pool)
            if token in {_normalized_name(c.id), _normalized_name(c.name), _normalized_name(c.original_label)}
        ]
    else:
        if rec.reference == "unknown" or match.rec.reference == "unknown":
            raise ToolkitError("unknown_reference", "Cross-recording search requires documented references.")
        matches = [
            i
            for i, c in enumerate(pool)
            if c.kind == match.ch.kind
            and _wiring(c, raw_by_id)[2] == match.identity
            and bool(c.parents) == bool(match.ch.parents)
        ]
    if len(matches) != 1:
        raise ToolkitError(
            "unmatched_channel", "Select a single source channel with a unique electrode mapping."
        )
    index = matches[0]
    ch = pool[index]
    if ch.unit != "V" or ch.is_auxiliary:
        raise ToolkitError(
            "unsupported_channel", "Morphology search requires an EEG channel measured in volts."
        )
    picks, weights, wiring = _wiring(ch, raw_by_id)
    reference = mode if ch.parents else rec.reference
    if match:
        if reference != match.reference:
            raise ToolkitError("reference_mismatch", "The reference montage differs between recordings.")
        if not ch.parents:
            desc = _normalized_name(rec.reference_description or "")
            other = _normalized_name(match.rec.reference_description or "")
            explicit_pair = rec.reference == "bipolar" and len(ch.contacts) == 2
            if not explicit_pair and (not desc or desc != other):
                raise ToolkitError(
                    "reference_mismatch", "The acquired reference cannot be matched between recordings."
                )
    bad = [span for pick in picks for span in _bad_marker_spans(rec, rec.channels[pick])]
    return _Lead(
        rec,
        ch,
        picks,
        weights,
        wiring,
        reference,
        run_name,
        signature,
        windows,
        bad,
        None if valid is None else valid[index],
    )


@contextmanager
def _open(rec):
    with (
        verified_window_source(rec) as (path, directory, _, signature),
        open_mne_raw(path, preload=False) as raw,
    ):
        verify_raw_filenames(
            rec, raw.filenames, directory, signature, opened_stat=getattr(raw, "_brainlens_fd_stat", None)
        )
        yield raw


def _preview(signal):
    # An extrema-preserving thumbnail retains narrow transients in long templates.
    if len(signal) <= 128:
        return signal.tolist()
    out = []
    for chunk in np.array_split(signal, 64):
        i, j = sorted((int(np.argmin(chunk)), int(np.argmax(chunk))))
        out.extend((float(chunk[i]), float(chunk[j])))
    return out


def _template(lead, start, end):
    rec = lead.rec
    if not (
        math.isfinite(start)
        and math.isfinite(end)
        and 0 <= start < end <= rec.duration
        and end - start <= _MAX_SECONDS
    ):
        raise ToolkitError("invalid_template", f"Select a continuous interval up to {_MAX_SECONDS} seconds.")
    spans = rec.time_slices(start, end)
    if len(spans) != 1:
        raise ToolkitError("invalid_template", "The template must lie within one acquired recording piece.")
    piece, a, b = spans[0]
    if start < piece.onset_seconds or end > piece.time_at(piece.stop_sample, rec.sfreq):
        raise ToolkitError("invalid_template", "The template overlaps a recording gap.")
    if not _MIN_SAMPLES <= b - a <= _MAX_TEMPLATE_SAMPLES:
        raise ToolkitError(
            "invalid_template", f"Select between {_MIN_SAMPLES} and {_MAX_TEMPLATE_SAMPLES} samples."
        )
    window = next((w for w in lead.windows if w.start <= a and b <= w.stop), None)
    if window is None or any(i < b and j > a for i, j in lead.bad):
        raise ToolkitError("invalid_template", "The template crosses excluded or unavailable signal.")
    with _open(rec) as raw:
        values = lead.read(raw, window, a, b)
    if not np.all(np.isfinite(values)) or np.ptp(values) <= 1e-6:
        raise ToolkitError("invalid_template", "The template is flat or contains unavailable samples.")
    return values, lead.row(piece, a, b, _preview(values)), a, b


def _rate_template(values, sfreq, target_sfreq):
    if sfreq == target_sfreq:
        return values
    ratio = Fraction(target_sfreq / sfreq).limit_denominator(1024)
    size = round(len(values) * target_sfreq / sfreq)
    if not _MIN_SAMPLES <= size <= _MAX_TEMPLATE_SAMPLES or not math.isclose(
        float(ratio), target_sfreq / sfreq, rel_tol=1e-7
    ):
        raise ToolkitError("unsupported_sample_rate", "The target sample rate cannot represent this template.")
    return resample_poly(values, ratio.numerator, ratio.denominator, padtype="line")[:size]


def _scores(values, template, energy):
    finite = np.isfinite(values)
    x = np.where(finite, values, 0.0)
    n = len(template)
    # Center the block to reduce cancellation in running variance at large DC offsets.
    if finite.any():
        x -= x[finite].mean()

    def window_sum(v):
        prefix = np.concatenate(([0.0], np.cumsum(v, dtype=np.float64)))
        return prefix[n:] - prefix[:-n]

    var = window_sum(x * x) - window_sum(x) ** 2 / n
    covered = window_sum(finite) == n
    good = covered & (var > n * (1e-6) ** 2)
    corr = correlate(x, template, mode="valid", method="auto")
    scores = np.full(len(corr), -np.inf)
    scores[good] = np.clip(corr[good] / np.sqrt(var[good] * energy), -1.0, 1.0)
    scores[np.abs(scores - 1.0) < 1e-12] = 1.0  # Repeated digital samples can differ by FFT roundoff.
    return scores


def _scan(lead, template, *, exclude, level, limit, rank, heap, progress):
    rec = lead.rec
    centered = template - template.mean()
    energy = np.dot(centered, centered)
    if energy <= len(template) * 1e-12:
        return
    n = len(template)
    block = max(1, _BLOCK_STARTS)
    with _open(rec) as raw:
        for window in lead.windows:
            # Gaps, invalid parents and the original selection split the searchable pieces.
            excluded = lead.bad if exclude is None else [*lead.bad, exclude]
            for a, b in complement_intervals(excluded, window.start, window.stop):
                stop = b - n + 1  # exclusive limit of admissible starts
                last_peak = -n
                for left in range(a, stop, block):
                    right = min(stop, left + block)
                    first, last = max(a, left - n + 1), min(stop, right + n - 1)
                    signal = lead.read(raw, window, first, last + n - 1)
                    scores = _scores(signal, centered, energy)
                    neighborhood = maximum_filter1d(scores, size=2 * n - 1, mode="constant", cval=-np.inf)
                    crop = slice(left - first, right - first)
                    matches = (
                        np.flatnonzero((scores[crop] >= level) & (scores[crop] == neighborhood[crop])) + left
                    )
                    for start in matches:
                        start = int(start)
                        if (
                            start - last_peak < n
                        ):  # equal-height plateau: prefer the earliest distinct occurrence
                            continue
                        last_peak = start
                        offset = start - first
                        score = float(scores[offset])
                        priority = (score, -rank, -start)
                        if len(heap) == limit and priority <= heap[0][0]:
                            continue
                        row = lead.row(window.piece, start, start + n, _preview(signal[offset : offset + n]))
                        row.update(
                            score=score,
                            id="morph_"
                            + canonical_digest(
                                [rec.slug, rec.fingerprint, lead.ch.id, lead.signature, start, n]
                            )[:20],
                        )
                        if len(heap) < limit:
                            heapq.heappush(heap, (priority, row))
                        else:
                            heapq.heapreplace(heap, (priority, row))
                    if progress:
                        progress(right / rec.n_samples)


def search_similar(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    channel: str,
    start_seconds: float,
    end_seconds: float,
    target_recordings: list[str] | None = None,
    limit: int = 20,
    min_score: float = 0.75,
    progress_cb=None,
    run_name: str | None = None,
) -> dict:
    """Find distinct signed-correlation peaks on the same physical lead; write no findings or judgments."""
    if not isinstance(channel, str) or not channel.strip():
        raise ToolkitError("invalid_channel", "Select a template channel.")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ToolkitError("invalid_search_limit", "Choose a result limit between 1 and 100.")
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0 < min_score <= 1:
        raise ToolkitError("invalid_similarity_threshold", "Minimum correlation must be in (0, 1].")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in (start_seconds, end_seconds)):
        raise ToolkitError("invalid_template", "Select a numeric start and end in recording seconds.")
    if target_recordings is not None and (
        not isinstance(target_recordings, list)
        or not target_recordings
        or not all(isinstance(r, str) and r for r in target_recordings)
    ):
        raise ToolkitError("invalid_targets", "Specify a nonempty list of recordings from this case.")
    source = _lead(store, case, recording, channel, run_name)
    values, template_row, a, b = _template(source, start_seconds, end_seconds)
    targets = list(dict.fromkeys(target_recordings or [recording]))
    heap, skipped, searched = [], [], []
    for rank, slug in enumerate(targets):
        try:
            lead = source if slug == recording else _lead(store, case, slug, channel, run_name, match=source)
            template = _rate_template(values, source.rec.sfreq, lead.rec.sfreq)
        except ToolkitError as exc:
            if exc.code not in {
                "unknown_reference",
                "reference_mismatch",
                "unmatched_channel",
                "run_not_found",
                "unsupported_channel",
                "recording_not_found",
                "unsupported_sample_rate",
            }:
                raise
            skipped.append({"recording": slug, "reason": exc.code, "message": exc.message})
            continue
        same_source = lead.rec.fingerprint == source.rec.fingerprint or bool(
            source.rec.source_sha256 and source.rec.source_sha256 == lead.rec.source_sha256
        )
        callback = None
        if progress_cb:

            def callback(fraction, index=rank, name=slug):
                progress_cb("morphology", (index + fraction) / len(targets), f"Searching {name}")

        _scan(
            lead,
            template,
            exclude=(a, b) if same_source else None,
            level=min_score,
            limit=limit,
            rank=rank,
            heap=heap,
            progress=callback,
        )
        searched.append(slug)
    verify_source_recording_integrity(source.rec)
    return {
        "case": case,
        "method": "signed_normalized_cross_correlation",
        "template": template_row,
        "candidates": [item[1] for item in sorted(heap, reverse=True)],
        "min_score": min_score,
        "limit": limit,
        "searched_recordings": searched,
        "skipped_recordings": skipped,
    }
