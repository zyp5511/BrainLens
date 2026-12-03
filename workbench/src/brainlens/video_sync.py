"""Read-only bidirectional time synchronization between EEG recordings and local video media."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import stat
from typing import Any

from .io_signals import recording_stem
from .models import RecordingSpec, ToolkitError, canonical_digest, file_sha256
from .storage import WorkbenchStore

VIDEO_MANIFEST_SUFFIX = ".video.json"
DEFAULT_MAX_ANCHOR_ERROR_SECONDS = 0.25
DEFAULT_MAX_DRIFT_PPM = 10_000.0
_MAX_MANIFEST_BYTES = 8 * 1024**2
_MAX_ALLOWED_ANCHOR_ERROR_SECONDS = 10.0
_MAX_ALLOWED_DRIFT_PPM = 100_000.0
_BOUNDARY_EPS = 1e-9
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")

_VIDEO_MEDIA_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".ogg": "video/ogg",
    ".ogv": "video/ogg",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}
ALLOWED_VIDEO_SUFFIXES = frozenset(_VIDEO_MEDIA_TYPES)

__all__ = [
    "ALLOWED_VIDEO_SUFFIXES",
    "DEFAULT_MAX_ANCHOR_ERROR_SECONDS",
    "DEFAULT_MAX_DRIFT_PPM",
    "VIDEO_MANIFEST_SUFFIX",
    "ResolvedVideoMedia",
    "VideoAnchor",
    "VideoGap",
    "VideoInterval",
    "VideoSegment",
    "VideoSyncIndex",
    "load_video_sync",
    "map_eeg_to_video",
    "map_video_to_eeg",
    "resolve_video_media",
    "video_manifest_path",
    "video_sync_info",
]


def _require(condition: Any, message: str, *, code: str = "invalid_video_manifest", **details: Any) -> None:
    if not condition:
        raise ToolkitError(code, message, **details)


def _finite_number(value: Any, name: str, *, code: str = "invalid_video_manifest") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolkitError(code, f"{name} must be a finite number.")
    out = float(value)
    if not math.isfinite(out):
        raise ToolkitError(code, f"{name} must be a finite number.")
    return out


def _positive_number(value: Any, name: str, *, code: str = "invalid_video_manifest") -> float:
    out = _finite_number(value, name, code=code)
    if out <= 0.0:
        raise ToolkitError(code, f"{name} must be greater than zero.")
    return out


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    st = path.stat()
    return (
        int(getattr(st, "st_dev", 0)),
        int(getattr(st, "st_ino", 0)),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


@lru_cache(maxsize=32)
def _cached_sha256(path: Path, signature: tuple[int, int, int, int, int]) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if signature != _stat_signature(path):
        raise ToolkitError("video_source_changed", f"Local video file {path.name!r} changed during verification.")
    return digest


def _read_strict_json(path: Path) -> tuple[Any, str]:
    try:
        st = path.stat()
    except OSError as exc:
        raise ToolkitError("invalid_video_manifest", "Cannot access the video sync manifest.") from exc
    _require(stat.S_ISREG(st.st_mode), "Video sync manifest must be a regular file.")
    _require(st.st_size < _MAX_MANIFEST_BYTES, "Video sync manifest exceeds 8 MiB.")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ToolkitError("invalid_video_manifest", "Cannot read the video sync manifest.") from exc
    digest = hashlib.sha256(raw).hexdigest()

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {token}")

    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ToolkitError("invalid_video_manifest", "Video sync manifest is not valid strict UTF-8 JSON.") from exc
    return doc, digest


def _recording_root(rec: RecordingSpec) -> tuple[Path, Path]:
    rec_path = Path(rec.path)
    if rec_path.exists():
        resolved = rec_path.resolve()
        return resolved, resolved.parent
    parent = rec_path.parent.resolve() if rec_path.parent.exists() else rec_path.parent
    return parent / rec_path.name, parent


def video_manifest_path(rec: RecordingSpec) -> Path:
    """Return the expected adjacent <recording>.video.json path for a registered recording."""
    rec_resolved, root = _recording_root(rec)
    return root / f"{recording_stem(rec_resolved)}{VIDEO_MANIFEST_SUFFIX}"


def _locate_manifest(rec: RecordingSpec) -> tuple[Path, Path] | None:
    rec_resolved, root = _recording_root(rec)
    if not root.is_dir():
        return None
    candidate = root / f"{recording_stem(rec_resolved)}{VIDEO_MANIFEST_SUFFIX}"
    if not candidate.exists() and not candidate.is_symlink():
        return None
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ToolkitError("invalid_video_manifest", "Video sync manifest path cannot be resolved.") from exc
    _require(resolved.is_relative_to(root), "Video sync manifest must reside within the recording directory.")
    _require(resolved.is_file(), "Video sync manifest is missing or not a regular file.")
    return root, resolved


def _resolve_local_video(root: Path, raw_path: Any, expected_sha256: Any = None) -> tuple[Path, str, tuple[int, int, int, int, int], str, str | None]:
    _require(isinstance(raw_path, str) and bool(raw_path.strip()), "Video path must be a non-empty relative path.")
    _require("\x00" not in raw_path and "\\" not in raw_path, "Video path contains disallowed path characters.")
    _require(not _URI_SCHEME_RE.match(raw_path), "Remote or URI video paths are not permitted; use a local file in the recording directory.")
    rel = Path(raw_path)
    _require(not rel.is_absolute() and ".." not in rel.parts, "Video path must be relative to the recording directory without parent traversal.")
    _require(rel.suffix.lower() in ALLOWED_VIDEO_SUFFIXES, f"Unsupported local video media format: {rel.suffix or '<none>'}.")
    candidate = root / rel
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ToolkitError("invalid_video_path", "Video path cannot be resolved within the recording directory.") from exc
    _require(resolved.is_relative_to(root), "Video path must stay within the recording directory.", code="invalid_video_path")
    _require(resolved.suffix.lower() in ALLOWED_VIDEO_SUFFIXES, f"Unsupported local video media format: {resolved.suffix or '<none>'}.", code="invalid_video_path")
    try:
        st = resolved.stat()
    except OSError as exc:
        raise ToolkitError("video_media_missing", f"Local video file {raw_path!r} does not exist in the recording directory.") from exc
    _require(stat.S_ISREG(st.st_mode), f"Local video path {raw_path!r} must be a regular file.", code="invalid_video_path")
    sig = _stat_signature(resolved)
    verified_sha: str | None = None
    if expected_sha256 is not None:
        _require(isinstance(expected_sha256, str) and bool(_SHA256_RE.fullmatch(expected_sha256)), "Video sha256 must be a 64-character lowercase hex digest.")
        actual_sha = _cached_sha256(resolved, sig)
        if actual_sha != expected_sha256:
            raise ToolkitError("video_source_changed", f"Video file {raw_path!r} SHA-256 differs from the manifest.")
        verified_sha = actual_sha
    norm_rel = resolved.relative_to(root).as_posix()
    media_type = _VIDEO_MEDIA_TYPES[resolved.suffix.lower()]
    return resolved, norm_rel, sig, media_type, verified_sha


def _clamp_boundary(value: float, lo: float, hi: float) -> float:
    if lo - _BOUNDARY_EPS <= value < lo:
        return lo
    if hi < value <= hi + _BOUNDARY_EPS:
        return hi
    return value


def _subtract_intervals(base_start: float, base_end: float, cuts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if base_end <= base_start:
        return []
    clipped = sorted((max(base_start, a), min(base_end, b)) for a, b in cuts if b > base_start and a < base_end)
    if not clipped:
        return [(base_start, base_end)]
    merged: list[tuple[float, float]] = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    out: list[tuple[float, float]] = []
    cursor = base_start
    for a, b in merged:
        if a > cursor:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < base_end:
        out.append((cursor, base_end))
    return out


@dataclass(frozen=True)
class VideoAnchor:
    label: str
    eeg_seconds: float
    video_seconds: float
    predicted_video_seconds: float
    video_residual_seconds: float
    eeg_residual_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "eeg_seconds": self.eeg_seconds,
            "video_seconds": self.video_seconds,
            "predicted_video_seconds": self.predicted_video_seconds,
            "video_residual_seconds": self.video_residual_seconds,
            "eeg_residual_seconds": self.eeg_residual_seconds,
        }


@dataclass(frozen=True)
class VideoInterval:
    eeg_start_seconds: float
    eeg_end_seconds: float
    video_start_seconds: float
    video_end_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eeg_start_seconds": self.eeg_start_seconds,
            "eeg_end_seconds": self.eeg_end_seconds,
            "video_start_seconds": self.video_start_seconds,
            "video_end_seconds": self.video_end_seconds,
        }


@dataclass(frozen=True)
class VideoGap:
    kind: str
    eeg_start_seconds: float
    eeg_end_seconds: float
    video_start_seconds: float | None
    video_end_seconds: float | None
    segment_id: str | None
    video_path: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "eeg_start_seconds": self.eeg_start_seconds,
            "eeg_end_seconds": self.eeg_end_seconds,
            "video_start_seconds": self.video_start_seconds,
            "video_end_seconds": self.video_end_seconds,
            "segment_id": self.segment_id,
            "video_path": self.video_path,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VideoSegment:
    id: str
    video_path: str
    resolved_path: Path
    media_type: str
    file_size_bytes: int
    stat_signature: tuple[int, int, int, int, int]
    video_sha256: str | None
    video_duration_seconds: float
    fps: float | None
    eeg_start_seconds: float
    eeg_end_seconds: float
    video_start_seconds: float
    video_end_seconds: float
    offset_seconds: float
    drift_ppm: float
    clock_rate: float
    parameter_source: str
    fitted_offset_seconds: float
    fitted_drift_ppm: float
    anchor_span_seconds: float
    max_abs_error_seconds: float
    rms_error_seconds: float
    max_anchor_error_seconds: float
    max_drift_ppm: float
    anchors: tuple[VideoAnchor, ...]
    active_intervals: tuple[VideoInterval, ...]

    def eeg_to_video_raw(self, eeg_seconds: float) -> float:
        return self.offset_seconds + self.clock_rate * eeg_seconds

    def video_to_eeg_raw(self, video_seconds: float) -> float:
        return (video_seconds - self.offset_seconds) / self.clock_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "video_path": self.video_path,
            "media_type": self.media_type,
            "file_size_bytes": self.file_size_bytes,
            "video_sha256": self.video_sha256,
            "video_duration_seconds": self.video_duration_seconds,
            "fps": self.fps,
            "eeg_start_seconds": self.eeg_start_seconds,
            "eeg_end_seconds": self.eeg_end_seconds,
            "video_start_seconds": self.video_start_seconds,
            "video_end_seconds": self.video_end_seconds,
            "offset_seconds": self.offset_seconds,
            "drift_ppm": self.drift_ppm,
            "clock_rate": self.clock_rate,
            "parameter_source": self.parameter_source,
            "fitted_offset_seconds": self.fitted_offset_seconds,
            "fitted_drift_ppm": self.fitted_drift_ppm,
            "anchor_count": len(self.anchors),
            "anchor_span_seconds": self.anchor_span_seconds,
            "max_abs_error_seconds": self.max_abs_error_seconds,
            "rms_error_seconds": self.rms_error_seconds,
            "max_anchor_error_seconds": self.max_anchor_error_seconds,
            "max_drift_ppm": self.max_drift_ppm,
            "anchors": [anchor.to_dict() for anchor in self.anchors],
            "active_intervals": [interval.to_dict() for interval in self.active_intervals],
        }


@dataclass(frozen=True)
class ResolvedVideoMedia:
    case: str
    recording: str
    recording_fingerprint: str
    sync_id: str
    segment_id: str
    relative_path: str
    resolved_path: Path
    media_type: str
    file_size_bytes: int
    sha256: str | None
    stat_signature: tuple[int, int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "recording": self.recording,
            "recording_fingerprint": self.recording_fingerprint,
            "sync_id": self.sync_id,
            "segment_id": self.segment_id,
            "video_path": self.relative_path,
            "media_type": self.media_type,
            "file_size_bytes": self.file_size_bytes,
            "video_sha256": self.sha256,
        }


def _parse_gap_entries(raw_gaps: Any, rec_duration: float, *, lo: float = 0.0, hi: float | None = None) -> list[tuple[float, float, str]]:
    if raw_gaps is None:
        return []
    _require(isinstance(raw_gaps, list), "gaps must be a list of gap objects.")
    upper = rec_duration if hi is None else hi
    parsed: list[tuple[float, float, str]] = []
    for idx, entry in enumerate(raw_gaps):
        _require(isinstance(entry, dict), f"Gap entry #{idx + 1} must be an object.")
        start = _finite_number(entry.get("eeg_start_seconds"), f"gaps[{idx}].eeg_start_seconds")
        end = _finite_number(entry.get("eeg_end_seconds"), f"gaps[{idx}].eeg_end_seconds")
        _require(
            0.0 <= start <= rec_duration and 0.0 <= end <= rec_duration,
            f"Gap #{idx + 1} [{start}, {end}] lies outside recording bounds [0, {rec_duration}].",
            code="video_sync_out_of_bounds",
        )
        _require(
            end > start,
            f"Gap #{idx + 1} end ({end}) must exceed start ({start}).",
            code="non_monotonic_video_sync",
        )
        _require(
            lo - _BOUNDARY_EPS <= start and end <= upper + _BOUNDARY_EPS,
            f"Gap #{idx + 1} [{start}, {end}] lies outside its segment bounds [{lo}, {upper}].",
            code="video_sync_out_of_bounds",
        )
        reason = entry.get("reason", "explicit_gap")
        _require(isinstance(reason, str) and bool(reason.strip()), f"gaps[{idx}].reason must be a non-empty string.")
        if parsed and start < parsed[-1][1]:
            raise ToolkitError(
                "non_monotonic_video_sync",
                f"Gap #{idx + 1} overlaps or precedes the previous gap ({parsed[-1][1]} > {start}).",
            )
        parsed.append((start, end, reason.strip()))
    return parsed


def _build_segment(
    raw_seg: dict[str, Any],
    *,
    default_id: str,
    root: Path,
    rec: RecordingSpec,
    eeg_gaps: list[tuple[float, float]],
    default_max_error: float,
    default_max_drift: float,
) -> tuple[VideoSegment, list[tuple[float, float, str]]]:
    seg_id = raw_seg.get("id", default_id)
    _require(isinstance(seg_id, str) and 0 < len(seg_id.strip()) <= 128, "Segment id must be a non-empty string.")
    seg_id = seg_id.strip()

    video_doc = raw_seg.get("video")
    _require(isinstance(video_doc, dict), f"Segment {seg_id!r} requires a 'video' object.")
    resolved, norm_rel, sig, media_type, verified_sha = _resolve_local_video(
        root, video_doc.get("path"), video_doc.get("sha256")
    )
    video_duration = _positive_number(video_doc.get("duration_seconds"), f"Segment {seg_id!r} video.duration_seconds")
    fps_raw = video_doc.get("fps")
    fps = _positive_number(fps_raw, f"Segment {seg_id!r} video.fps") if fps_raw is not None else None

    max_error = (
        _positive_number(raw_seg["max_anchor_error_seconds"], f"Segment {seg_id!r} max_anchor_error_seconds")
        if raw_seg.get("max_anchor_error_seconds") is not None
        else default_max_error
    )
    _require(max_error <= _MAX_ALLOWED_ANCHOR_ERROR_SECONDS, "max_anchor_error_seconds exceeds allowed verification ceiling.")
    max_drift = (
        _positive_number(raw_seg["max_drift_ppm"], f"Segment {seg_id!r} max_drift_ppm")
        if raw_seg.get("max_drift_ppm") is not None
        else default_max_drift
    )
    _require(max_drift <= _MAX_ALLOWED_DRIFT_PPM, "max_drift_ppm exceeds allowed drift ceiling.")

    raw_anchors = raw_seg.get("anchors")
    _require(isinstance(raw_anchors, list), f"Segment {seg_id!r} requires a list of synchronization anchors.")
    _require(
        len(raw_anchors) >= 2,
        f"Segment {seg_id!r} requires at least two synchronization anchors to verify offset and drift.",
        code="insufficient_video_anchors",
    )

    parsed_anchors: list[tuple[str, float, float]] = []
    for idx, entry in enumerate(raw_anchors):
        _require(isinstance(entry, dict), f"Segment {seg_id!r} anchor #{idx + 1} must be an object.")
        e_sec = _finite_number(entry.get("eeg_seconds"), f"anchors[{idx}].eeg_seconds")
        v_sec = _finite_number(entry.get("video_seconds"), f"anchors[{idx}].video_seconds")
        _require(
            0.0 <= e_sec <= rec.duration,
            f"Anchor #{idx + 1} eeg_seconds ({e_sec}) is outside recording bounds [0, {rec.duration}].",
            code="video_sync_out_of_bounds",
        )
        _require(
            0.0 <= v_sec <= video_duration,
            f"Anchor #{idx + 1} video_seconds ({v_sec}) is outside video bounds [0, {video_duration}].",
            code="video_sync_out_of_bounds",
        )
        for g_start, g_end in eeg_gaps:
            if g_start < e_sec < g_end:
                raise ToolkitError(
                    "video_anchor_in_gap",
                    f"Anchor #{idx + 1} at EEG {e_sec}s lies inside an EEG acquisition gap [{g_start}, {g_end}].",
                )
        if parsed_anchors:
            _, prev_e, prev_v = parsed_anchors[-1]
            if e_sec <= prev_e or v_sec <= prev_v:
                raise ToolkitError(
                    "non_monotonic_video_sync",
                    f"Segment {seg_id!r} anchors must be strictly increasing in both EEG and video time "
                    f"(anchor #{idx}: ({prev_e}, {prev_v}) -> anchor #{idx + 1}: ({e_sec}, {v_sec})).",
                )
        label_raw = entry.get("label", f"anchor-{idx + 1}")
        _require(isinstance(label_raw, str) and bool(label_raw.strip()), f"anchors[{idx}].label must be a non-empty string.")
        parsed_anchors.append((label_raw.strip(), e_sec, v_sec))

    n = len(parsed_anchors)
    mean_e = sum(e for _, e, _ in parsed_anchors) / n
    mean_v = sum(v for _, _, v in parsed_anchors) / n
    denom = sum((e - mean_e) ** 2 for _, e, _ in parsed_anchors)
    numer = sum((e - mean_e) * (v - mean_v) for _, e, v in parsed_anchors)
    _require(denom > 0.0 and numer > 0.0, f"Segment {seg_id!r} anchors do not define a strictly increasing clock map.", code="non_monotonic_video_sync")
    fitted_rate = numer / denom
    fitted_offset = mean_v - fitted_rate * mean_e
    fitted_drift_ppm = (fitted_rate - 1.0) * 1e6

    has_offset = "offset_seconds" in raw_seg and raw_seg["offset_seconds"] is not None
    has_drift = "drift_ppm" in raw_seg and raw_seg["drift_ppm"] is not None
    if has_drift and not has_offset:
        raise ToolkitError("invalid_video_manifest", f"Segment {seg_id!r} declared drift_ppm without offset_seconds.")

    if has_offset:
        offset_seconds = _finite_number(raw_seg["offset_seconds"], f"Segment {seg_id!r} offset_seconds")
        drift_ppm = _finite_number(raw_seg["drift_ppm"], f"Segment {seg_id!r} drift_ppm") if has_drift else 0.0
        clock_rate = 1.0 + drift_ppm * 1e-6
        parameter_source = "declared_verified"
    else:
        offset_seconds = fitted_offset
        drift_ppm = fitted_drift_ppm
        clock_rate = fitted_rate
        parameter_source = "anchor_fitted"

    if clock_rate <= 0.0:
        raise ToolkitError("non_monotonic_video_sync", f"Segment {seg_id!r} clock rate must be strictly positive.")
    if abs(drift_ppm) > max_drift:
        raise ToolkitError(
            "video_sync_drift_exceeded",
            f"Segment {seg_id!r} clock drift ({drift_ppm:.2f} ppm) exceeds limit ({max_drift:.2f} ppm).",
            drift_ppm=drift_ppm,
            max_drift_ppm=max_drift,
        )

    anchors_out: list[VideoAnchor] = []
    sq_err_sum = 0.0
    max_abs_err = 0.0
    for label, e_sec, v_sec in parsed_anchors:
        pred_v = offset_seconds + clock_rate * e_sec
        pred_e = (v_sec - offset_seconds) / clock_rate
        v_res = v_sec - pred_v
        e_res = e_sec - pred_e
        abs_err = abs(v_res)
        max_abs_err = max(max_abs_err, abs_err)
        sq_err_sum += v_res * v_res
        anchors_out.append(
            VideoAnchor(
                label=label,
                eeg_seconds=e_sec,
                video_seconds=v_sec,
                predicted_video_seconds=pred_v,
                video_residual_seconds=v_res,
                eeg_residual_seconds=e_res,
            )
        )
    rms_err = math.sqrt(sq_err_sum / n)
    if max_abs_err > max_error:
        raise ToolkitError(
            "video_sync_verification_failed",
            f"Segment {seg_id!r} anchor residual ({max_abs_err:.4f}s) exceeds tolerance ({max_error:.4f}s).",
            max_abs_error_seconds=max_abs_err,
            max_anchor_error_seconds=max_error,
            fitted_offset_seconds=fitted_offset,
            fitted_drift_ppm=fitted_drift_ppm,
        )

    explicit_start = raw_seg.get("eeg_start_seconds")
    explicit_end = raw_seg.get("eeg_end_seconds")
    if explicit_start is not None:
        eeg_start = _finite_number(explicit_start, f"Segment {seg_id!r} eeg_start_seconds")
        _require(0.0 <= eeg_start <= rec.duration, f"Segment {seg_id!r} eeg_start_seconds is out of recording bounds.", code="video_sync_out_of_bounds")
    else:
        eeg_start = max(0.0, (0.0 - offset_seconds) / clock_rate)

    if explicit_end is not None:
        eeg_end = _finite_number(explicit_end, f"Segment {seg_id!r} eeg_end_seconds")
        _require(0.0 <= eeg_end <= rec.duration, f"Segment {seg_id!r} eeg_end_seconds is out of recording bounds.", code="video_sync_out_of_bounds")
    else:
        eeg_end = min(rec.duration, (video_duration - offset_seconds) / clock_rate)

    _require(eeg_end > eeg_start, f"Segment {seg_id!r} EEG bounds [{eeg_start}, {eeg_end}] are empty or inverted.", code="non_monotonic_video_sync")

    raw_v_start = offset_seconds + clock_rate * eeg_start
    raw_v_end = offset_seconds + clock_rate * eeg_end
    if raw_v_start < -_BOUNDARY_EPS or raw_v_end > video_duration + _BOUNDARY_EPS:
        raise ToolkitError(
            "video_sync_out_of_bounds",
            f"Segment {seg_id!r} maps EEG [{eeg_start}, {eeg_end}] to video [{raw_v_start:.6f}, {raw_v_end:.6f}], "
            f"outside video duration [0, {video_duration}].",
        )
    video_start = _clamp_boundary(raw_v_start, 0.0, video_duration)
    video_end = _clamp_boundary(raw_v_end, 0.0, video_duration)
    _require(video_end > video_start, f"Segment {seg_id!r} mapped video bounds are empty or inverted.", code="non_monotonic_video_sync")

    for anchor in anchors_out:
        if anchor.eeg_seconds < eeg_start - _BOUNDARY_EPS or anchor.eeg_seconds > eeg_end + _BOUNDARY_EPS:
            raise ToolkitError(
                "video_sync_out_of_bounds",
                f"Segment {seg_id!r} anchor {anchor.label!r} at EEG {anchor.eeg_seconds}s lies outside segment bounds [{eeg_start}, {eeg_end}].",
            )

    seg_gaps = _parse_gap_entries(raw_seg.get("gaps"), rec.duration, lo=eeg_start, hi=eeg_end)

    segment = VideoSegment(
        id=seg_id,
        video_path=norm_rel,
        resolved_path=resolved,
        media_type=media_type,
        file_size_bytes=sig[2],
        stat_signature=sig,
        video_sha256=verified_sha,
        video_duration_seconds=video_duration,
        fps=fps,
        eeg_start_seconds=eeg_start,
        eeg_end_seconds=eeg_end,
        video_start_seconds=video_start,
        video_end_seconds=video_end,
        offset_seconds=offset_seconds,
        drift_ppm=drift_ppm,
        clock_rate=clock_rate,
        parameter_source=parameter_source,
        fitted_offset_seconds=fitted_offset,
        fitted_drift_ppm=fitted_drift_ppm,
        anchor_span_seconds=anchors_out[-1].eeg_seconds - anchors_out[0].eeg_seconds,
        max_abs_error_seconds=max_abs_err,
        rms_error_seconds=rms_err,
        max_anchor_error_seconds=max_error,
        max_drift_ppm=max_drift,
        anchors=tuple(anchors_out),
        active_intervals=(),
    )
    return segment, seg_gaps


@dataclass(frozen=True)
class VideoSyncIndex:
    """Validated, immutable, read-only video synchronization index bound to a recording fingerprint."""

    case: str
    recording: str
    recording_id: str
    recording_fingerprint: str
    recording_duration_seconds: float
    synthetic: bool
    sync_id: str
    manifest_name: str
    manifest_fingerprint_bound: bool
    source: str
    root_dir: Path
    segments: tuple[VideoSegment, ...]
    gaps: tuple[VideoGap, ...]
    eeg_gaps: tuple[tuple[float, float], ...]
    warnings: tuple[str, ...]

    def info(self) -> dict[str, Any]:
        return {
            "available": True,
            "status": "available",
            "reason": None,
            "case": self.case,
            "recording": self.recording,
            "recording_id": self.recording_id,
            "recording_fingerprint": self.recording_fingerprint,
            "recording_duration_seconds": self.recording_duration_seconds,
            "synthetic": self.synthetic,
            "sync_id": self.sync_id,
            "manifest_name": self.manifest_name,
            "manifest_fingerprint_bound": self.manifest_fingerprint_bound,
            "source": self.source,
            "segments": [seg.to_dict() for seg in self.segments],
            "gaps": [gap.to_dict() for gap in self.gaps],
            "eeg_gaps": [{"eeg_start_seconds": a, "eeg_end_seconds": b} for a, b in self.eeg_gaps],
            "warnings": list(self.warnings),
        }

    def map_eeg_to_video(self, eeg_seconds: float) -> dict[str, Any]:
        t = _finite_number(eeg_seconds, "eeg_seconds", code="video_sync_out_of_bounds")
        if t < 0.0 or t > self.recording_duration_seconds:
            raise ToolkitError(
                "video_sync_out_of_bounds",
                f"eeg_seconds ({t}) is outside recording bounds [0, {self.recording_duration_seconds}].",
                eeg_seconds=t,
                recording_duration_seconds=self.recording_duration_seconds,
            )

        for seg in self.segments:
            for iv in seg.active_intervals:
                if iv.eeg_start_seconds <= t <= iv.eeg_end_seconds:
                    raw_v = seg.eeg_to_video_raw(t)
                    v = _clamp_boundary(raw_v, iv.video_start_seconds, iv.video_end_seconds)
                    if v < 0.0 or v > seg.video_duration_seconds:
                        raise ToolkitError(
                            "video_sync_out_of_bounds",
                            f"Mapped video_seconds ({v}) is outside video bounds [0, {seg.video_duration_seconds}].",
                        )
                    return {
                        "available": True,
                        "status": "mapped",
                        "reason": None,
                        "direction": "eeg_to_video",
                        "case": self.case,
                        "recording": self.recording,
                        "recording_fingerprint": self.recording_fingerprint,
                        "sync_id": self.sync_id,
                        "segment_id": seg.id,
                        "video_path": seg.video_path,
                        "media_type": seg.media_type,
                        "eeg_seconds": t,
                        "video_seconds": v,
                        "offset_seconds": seg.offset_seconds,
                        "drift_ppm": seg.drift_ppm,
                        "gap": None,
                    }

        for gap in self.gaps:
            if gap.eeg_start_seconds <= t <= gap.eeg_end_seconds:
                return {
                    "available": False,
                    "status": "gap",
                    "reason": gap.kind,
                    "direction": "eeg_to_video",
                    "case": self.case,
                    "recording": self.recording,
                    "recording_fingerprint": self.recording_fingerprint,
                    "sync_id": self.sync_id,
                    "segment_id": gap.segment_id,
                    "video_path": gap.video_path,
                    "media_type": None,
                    "eeg_seconds": t,
                    "video_seconds": None,
                    "offset_seconds": None,
                    "drift_ppm": None,
                    "gap": gap.to_dict(),
                }

        raise ToolkitError(
            "video_sync_out_of_bounds",
            f"eeg_seconds ({t}) lies outside synchronized video coverage.",
            eeg_seconds=t,
        )

    def _select_segments(self, *, video_path: str | None = None, segment_id: str | None = None) -> tuple[VideoSegment, ...]:
        selected = self.segments
        if segment_id is not None:
            _require(isinstance(segment_id, str) and bool(segment_id.strip()), "segment_id must be a non-empty string.", code="unknown_video_segment")
            selected = tuple(seg for seg in selected if seg.id == segment_id.strip())
            if not selected:
                raise ToolkitError("unknown_video_segment", f"Unknown video segment: {segment_id!r}.")
        if video_path is not None:
            _require(isinstance(video_path, str) and bool(video_path.strip()), "video_path must be a non-empty string.", code="unknown_video_segment")
            norm_query = Path(video_path.strip()).as_posix().removeprefix("./")
            selected = tuple(seg for seg in selected if seg.video_path == norm_query)
            if not selected:
                raise ToolkitError("unknown_video_segment", f"Unknown local video path: {video_path!r}.")
        distinct_files = {seg.video_path for seg in selected}
        if len(distinct_files) > 1:
            raise ToolkitError(
                "ambiguous_video_segment",
                "Recording has multiple video files; specify video_path or segment_id.",
                available_videos=sorted(distinct_files),
            )
        return selected

    def map_video_to_eeg(
        self,
        video_seconds: float,
        *,
        video_path: str | None = None,
        segment_id: str | None = None,
    ) -> dict[str, Any]:
        v = _finite_number(video_seconds, "video_seconds", code="video_sync_out_of_bounds")
        if v < 0.0:
            raise ToolkitError(
                "video_sync_out_of_bounds",
                f"video_seconds ({v}) must be non-negative.",
                video_seconds=v,
            )
        selected = self._select_segments(video_path=video_path, segment_id=segment_id)
        video_duration = selected[0].video_duration_seconds
        target_video_path = selected[0].video_path
        if v > video_duration:
            raise ToolkitError(
                "video_sync_out_of_bounds",
                f"video_seconds ({v}) exceeds video duration ({video_duration}).",
                video_seconds=v,
                video_duration_seconds=video_duration,
            )

        selected_ids = {seg.id for seg in selected}
        for seg in selected:
            for iv in seg.active_intervals:
                if iv.video_start_seconds <= v <= iv.video_end_seconds:
                    raw_e = seg.video_to_eeg_raw(v)
                    e = _clamp_boundary(raw_e, iv.eeg_start_seconds, iv.eeg_end_seconds)
                    if e < 0.0 or e > self.recording_duration_seconds:
                        raise ToolkitError(
                            "video_sync_out_of_bounds",
                            f"Mapped eeg_seconds ({e}) is outside recording bounds [0, {self.recording_duration_seconds}].",
                        )
                    return {
                        "available": True,
                        "status": "mapped",
                        "reason": None,
                        "direction": "video_to_eeg",
                        "case": self.case,
                        "recording": self.recording,
                        "recording_fingerprint": self.recording_fingerprint,
                        "sync_id": self.sync_id,
                        "segment_id": seg.id,
                        "video_path": seg.video_path,
                        "media_type": seg.media_type,
                        "video_seconds": v,
                        "eeg_seconds": e,
                        "offset_seconds": seg.offset_seconds,
                        "drift_ppm": seg.drift_ppm,
                        "gap": None,
                    }

        for gap in self.gaps:
            if gap.video_start_seconds is not None and gap.video_end_seconds is not None:
                if gap.video_path == target_video_path and (
                    segment_id is None or gap.segment_id is None or gap.segment_id in selected_ids
                ):
                    if gap.video_start_seconds <= v <= gap.video_end_seconds:
                        return {
                            "available": False,
                            "status": "gap",
                            "reason": gap.kind,
                            "direction": "video_to_eeg",
                            "case": self.case,
                            "recording": self.recording,
                            "recording_fingerprint": self.recording_fingerprint,
                            "sync_id": self.sync_id,
                            "segment_id": gap.segment_id,
                            "video_path": gap.video_path,
                            "media_type": None,
                            "video_seconds": v,
                            "eeg_seconds": None,
                            "offset_seconds": None,
                            "drift_ppm": None,
                            "gap": gap.to_dict(),
                        }

        for seg in selected:
            if seg.video_start_seconds <= v <= seg.video_end_seconds:
                candidate_e = _clamp_boundary(seg.video_to_eeg_raw(v), seg.eeg_start_seconds, seg.eeg_end_seconds)
                for gap in self.gaps:
                    if gap.eeg_start_seconds <= candidate_e <= gap.eeg_end_seconds:
                        return {
                            "available": False,
                            "status": "gap",
                            "reason": gap.kind,
                            "direction": "video_to_eeg",
                            "case": self.case,
                            "recording": self.recording,
                            "recording_fingerprint": self.recording_fingerprint,
                            "sync_id": self.sync_id,
                            "segment_id": seg.id,
                            "video_path": seg.video_path,
                            "media_type": None,
                            "video_seconds": v,
                            "eeg_seconds": None,
                            "offset_seconds": None,
                            "drift_ppm": None,
                            "gap": gap.to_dict(),
                        }

        raise ToolkitError(
            "video_sync_out_of_bounds",
            f"video_seconds ({v}) lies outside synchronized EEG recording coverage.",
            video_seconds=v,
        )

    def resolve_media(
        self,
        *,
        segment_id: str | None = None,
        video_path: str | None = None,
    ) -> ResolvedVideoMedia:
        selected = self._select_segments(video_path=video_path, segment_id=segment_id)
        seg = selected[0]
        resolved, norm_rel, sig, media_type, verified_sha = _resolve_local_video(
            self.root_dir, seg.video_path, seg.video_sha256
        )
        if sig != seg.stat_signature or resolved != seg.resolved_path:
            raise ToolkitError("video_source_changed", f"Local video file {seg.video_path!r} changed on disk.")
        return ResolvedVideoMedia(
            case=self.case,
            recording=self.recording,
            recording_fingerprint=self.recording_fingerprint,
            sync_id=self.sync_id,
            segment_id=seg.id,
            relative_path=norm_rel,
            resolved_path=resolved,
            media_type=media_type,
            file_size_bytes=sig[2],
            sha256=verified_sha,
            stat_signature=sig,
        )


def _check_expected_fingerprint(rec: RecordingSpec, expected_fingerprint: str | None) -> None:
    if expected_fingerprint is None:
        return
    if not isinstance(expected_fingerprint, str) or expected_fingerprint != rec.fingerprint:
        raise ToolkitError(
            "stale_video_sync",
            "Registered recording fingerprint changed; reload video sync metadata.",
            expected_fingerprint=expected_fingerprint,
            actual_fingerprint=rec.fingerprint,
        )


def _no_video_info(case: str, recording: str, rec: RecordingSpec) -> dict[str, Any]:
    return {
        "available": False,
        "status": "no_video",
        "reason": "no_video_manifest",
        "case": case,
        "recording": recording,
        "recording_id": rec.id,
        "recording_fingerprint": rec.fingerprint,
        "recording_duration_seconds": rec.duration,
        "synthetic": rec.provenance.is_synthetic,
        "sync_id": None,
        "manifest_name": None,
        "manifest_fingerprint_bound": False,
        "source": None,
        "segments": [],
        "gaps": [],
        "eeg_gaps": [{"eeg_start_seconds": a, "eeg_end_seconds": b} for a, b in rec.gaps()],
        "warnings": [],
    }


def _no_video_mapping(
    case: str,
    recording: str,
    rec: RecordingSpec,
    *,
    direction: str,
    eeg_seconds: float | None = None,
    video_seconds: float | None = None,
) -> dict[str, Any]:
    return {
        "available": False,
        "status": "no_video",
        "reason": "no_video_manifest",
        "direction": direction,
        "case": case,
        "recording": recording,
        "recording_fingerprint": rec.fingerprint,
        "sync_id": None,
        "segment_id": None,
        "video_path": None,
        "media_type": None,
        "eeg_seconds": eeg_seconds,
        "video_seconds": video_seconds,
        "offset_seconds": None,
        "drift_ppm": None,
        "gap": None,
    }


def load_video_sync(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    expected_fingerprint: str | None = None,
) -> VideoSyncIndex | None:
    """Load and verify the adjacent read-only *.video.json manifest, or return None if absent."""
    rec = store.load_recording(case, recording)
    _check_expected_fingerprint(rec, expected_fingerprint)
    located = _locate_manifest(rec)
    if located is None:
        return None
    root, manifest = located
    doc, manifest_sha = _read_strict_json(manifest)
    _require(isinstance(doc, dict), "Video sync manifest root must be a JSON object.")
    schema_version = doc.get("schema_version")
    _require(not isinstance(schema_version, bool) and schema_version == 1, "Expected video sync schema_version 1.")
    source = doc.get("source")
    _require(isinstance(source, str) and bool(source.strip()), "Video sync manifest requires a non-empty 'source' provenance note.")

    manifest_fingerprint_bound = False
    if "recording_fingerprint" in doc:
        declared_fp = doc["recording_fingerprint"]
        _require(isinstance(declared_fp, str) and bool(declared_fp.strip()), "recording_fingerprint must be a non-empty string.")
        if declared_fp != rec.fingerprint:
            raise ToolkitError(
                "video_fingerprint_mismatch",
                "Video manifest recording_fingerprint does not match the registered recording.",
                expected_fingerprint=rec.fingerprint,
                manifest_fingerprint=declared_fp,
            )
        manifest_fingerprint_bound = True

    if "recording_sha256" in doc:
        declared_rec_sha = doc["recording_sha256"]
        _require(
            isinstance(declared_rec_sha, str) and bool(_SHA256_RE.fullmatch(declared_rec_sha)),
            "recording_sha256 must be a 64-character lowercase hex digest.",
        )
        actual_rec_sha = rec.source_sha256
        if actual_rec_sha is None:
            rec_file = Path(rec.path)
            if not rec_file.is_file():
                raise ToolkitError("source_recording_missing", f"Source recording file no longer exists: {rec.path}")
            actual_rec_sha = file_sha256(rec_file)
        if declared_rec_sha != actual_rec_sha:
            raise ToolkitError(
                "video_fingerprint_mismatch",
                "Video manifest recording_sha256 does not match the registered recording content.",
            )

    default_max_error = (
        _positive_number(doc["max_anchor_error_seconds"], "max_anchor_error_seconds")
        if doc.get("max_anchor_error_seconds") is not None
        else DEFAULT_MAX_ANCHOR_ERROR_SECONDS
    )
    _require(default_max_error <= _MAX_ALLOWED_ANCHOR_ERROR_SECONDS, "max_anchor_error_seconds exceeds allowed verification ceiling.")
    default_max_drift = (
        _positive_number(doc["max_drift_ppm"], "max_drift_ppm")
        if doc.get("max_drift_ppm") is not None
        else DEFAULT_MAX_DRIFT_PPM
    )
    _require(default_max_drift <= _MAX_ALLOWED_DRIFT_PPM, "max_drift_ppm exceeds allowed drift ceiling.")

    has_segments = "segments" in doc
    has_single = "video" in doc
    _require(has_segments != has_single, "Specify either top-level 'video' or 'segments', not both.")

    eeg_gaps = list(rec.gaps())
    top_gaps = _parse_gap_entries(doc.get("gaps"), rec.duration)

    raw_segments: list[dict[str, Any]]
    if has_segments:
        segs_raw = doc["segments"]
        _require(isinstance(segs_raw, list) and len(segs_raw) > 0, "'segments' must be a non-empty list.")
        raw_segments = []
        for idx, item in enumerate(segs_raw):
            _require(isinstance(item, dict), f"segments[{idx}] must be an object.")
            raw_segments.append(item)
    else:
        single = {
            "id": doc.get("id", "seg-1"),
            "video": doc.get("video"),
            "anchors": doc.get("anchors"),
            "offset_seconds": doc.get("offset_seconds"),
            "drift_ppm": doc.get("drift_ppm"),
            "eeg_start_seconds": doc.get("eeg_start_seconds"),
            "eeg_end_seconds": doc.get("eeg_end_seconds"),
            "max_anchor_error_seconds": doc.get("max_anchor_error_seconds"),
            "max_drift_ppm": doc.get("max_drift_ppm"),
            "gaps": [],
        }
        raw_segments = [single]

    built: list[tuple[VideoSegment, list[tuple[float, float, str]]]] = []
    seen_ids: set[str] = set()
    file_meta: dict[str, tuple[float, str | None, float]] = {}

    for idx, raw_seg in enumerate(raw_segments):
        seg, seg_gaps = _build_segment(
            raw_seg,
            default_id=f"seg-{idx + 1}",
            root=root,
            rec=rec,
            eeg_gaps=eeg_gaps,
            default_max_error=default_max_error,
            default_max_drift=default_max_drift,
        )
        if seg.id in seen_ids:
            raise ToolkitError("invalid_video_manifest", f"Duplicate video segment id: {seg.id!r}.")
        seen_ids.add(seg.id)

        if built:
            prev_seg = built[-1][0]
            if seg.eeg_start_seconds < prev_seg.eeg_end_seconds:
                raise ToolkitError(
                    "non_monotonic_video_sync",
                    f"Segment {seg.id!r} EEG start ({seg.eeg_start_seconds}) overlaps or precedes segment "
                    f"{prev_seg.id!r} EEG end ({prev_seg.eeg_end_seconds}).",
                )

        if seg.video_path in file_meta:
            prev_dur, prev_sha, prev_v_end = file_meta[seg.video_path]
            if abs(prev_dur - seg.video_duration_seconds) > _BOUNDARY_EPS:
                raise ToolkitError(
                    "invalid_video_manifest",
                    f"Conflicting duration_seconds for shared video file {seg.video_path!r}.",
                )
            if prev_sha and seg.video_sha256 and prev_sha != seg.video_sha256:
                raise ToolkitError(
                    "invalid_video_manifest",
                    f"Conflicting sha256 digests for shared video file {seg.video_path!r}.",
                )
            if seg.video_start_seconds <= prev_v_end:
                raise ToolkitError(
                    "non_monotonic_video_sync",
                    f"Segment {seg.id!r} video range overlaps or precedes an earlier segment in {seg.video_path!r} "
                    f"({seg.video_start_seconds} <= {prev_v_end}).",
                )
            file_meta[seg.video_path] = (prev_dur, prev_sha or seg.video_sha256, seg.video_end_seconds)
        else:
            file_meta[seg.video_path] = (seg.video_duration_seconds, seg.video_sha256, seg.video_end_seconds)

        built.append((seg, seg_gaps))

    # Merge top-level and segment-level explicit gaps; forbid overlaps between them.
    all_explicit_gaps = sorted(
        [(a, b, reason) for a, b, reason in top_gaps]
        + [(a, b, reason) for _, sg in built for a, b, reason in sg],
        key=lambda item: (item[0], item[1]),
    )
    dedup_explicit_gaps: list[tuple[float, float, str]] = []
    for a, b, reason in all_explicit_gaps:
        if dedup_explicit_gaps:
            pa, pb, _ = dedup_explicit_gaps[-1]
            if abs(pa - a) <= _BOUNDARY_EPS and abs(pb - b) <= _BOUNDARY_EPS:
                continue
            if a < pb:
                raise ToolkitError(
                    "non_monotonic_video_sync",
                    f"Explicit video gaps overlap: [{pa}, {pb}] and [{a}, {b}].",
                )
        dedup_explicit_gaps.append((a, b, reason))

    # Split each segment into active intervals after removing explicit gaps and EEG acquisition gaps.
    final_segments: list[VideoSegment] = []
    warnings: list[str] = []
    explicit_cuts = [(a, b) for a, b, _ in dedup_explicit_gaps]

    for seg, _ in built:
        for anchor in seg.anchors:
            for g_start, g_end, _ in dedup_explicit_gaps:
                if g_start < anchor.eeg_seconds < g_end:
                    raise ToolkitError(
                        "video_anchor_in_gap",
                        f"Anchor {anchor.label!r} at EEG {anchor.eeg_seconds}s lies inside explicit gap [{g_start}, {g_end}].",
                    )

        raw_active = _subtract_intervals(seg.eeg_start_seconds, seg.eeg_end_seconds, explicit_cuts + eeg_gaps)
        if not raw_active:
            raise ToolkitError(
                "invalid_video_manifest",
                f"Segment {seg.id!r} has no remaining active coverage after applying gaps.",
            )
        active_intervals = tuple(
            VideoInterval(
                eeg_start_seconds=a,
                eeg_end_seconds=b,
                video_start_seconds=_clamp_boundary(seg.eeg_to_video_raw(a), seg.video_start_seconds, seg.video_end_seconds),
                video_end_seconds=_clamp_boundary(seg.eeg_to_video_raw(b), seg.video_start_seconds, seg.video_end_seconds),
            )
            for a, b in raw_active
        )
        for anchor in seg.anchors:
            if not any(
                iv.eeg_start_seconds - _BOUNDARY_EPS <= anchor.eeg_seconds <= iv.eeg_end_seconds + _BOUNDARY_EPS
                for iv in active_intervals
            ):
                raise ToolkitError(
                    "video_anchor_in_gap",
                    f"Anchor {anchor.label!r} at EEG {anchor.eeg_seconds}s is excluded by an explicit gap.",
                )

        seg_duration = seg.eeg_end_seconds - seg.eeg_start_seconds
        if seg_duration > 0.0 and (seg.anchor_span_seconds / seg_duration) < 0.1:
            warnings.append(
                f"Segment {seg.id!r} anchors span only {seg.anchor_span_seconds:.3f}s of {seg_duration:.3f}s; "
                "drift extrapolation outside the anchor span has lower confidence."
            )

        final_segments.append(
            VideoSegment(
                id=seg.id,
                video_path=seg.video_path,
                resolved_path=seg.resolved_path,
                media_type=seg.media_type,
                file_size_bytes=seg.file_size_bytes,
                stat_signature=seg.stat_signature,
                video_sha256=seg.video_sha256,
                video_duration_seconds=seg.video_duration_seconds,
                fps=seg.fps,
                eeg_start_seconds=seg.eeg_start_seconds,
                eeg_end_seconds=seg.eeg_end_seconds,
                video_start_seconds=seg.video_start_seconds,
                video_end_seconds=seg.video_end_seconds,
                offset_seconds=seg.offset_seconds,
                drift_ppm=seg.drift_ppm,
                clock_rate=seg.clock_rate,
                parameter_source=seg.parameter_source,
                fitted_offset_seconds=seg.fitted_offset_seconds,
                fitted_drift_ppm=seg.fitted_drift_ppm,
                anchor_span_seconds=seg.anchor_span_seconds,
                max_abs_error_seconds=seg.max_abs_error_seconds,
                rms_error_seconds=seg.rms_error_seconds,
                max_anchor_error_seconds=seg.max_anchor_error_seconds,
                max_drift_ppm=seg.max_drift_ppm,
                anchors=seg.anchors,
                active_intervals=active_intervals,
            )
        )

    # Assemble unified gap descriptors for both EEG->video and video->EEG lookups.
    gaps_out: list[VideoGap] = []

    def _video_span_for_eeg_gap(a: float, b: float) -> tuple[float | None, float | None, str | None, str | None]:
        overlaps: list[tuple[VideoSegment, float, float]] = []
        for seg in final_segments:
            clip_a = max(a, seg.eeg_start_seconds)
            clip_b = min(b, seg.eeg_end_seconds)
            if clip_b > clip_a:
                va = _clamp_boundary(seg.eeg_to_video_raw(clip_a), seg.video_start_seconds, seg.video_end_seconds)
                vb = _clamp_boundary(seg.eeg_to_video_raw(clip_b), seg.video_start_seconds, seg.video_end_seconds)
                overlaps.append((seg, va, vb))
        if len(overlaps) == 1:
            seg, va, vb = overlaps[0]
            return va, vb, seg.id, seg.video_path
        if len(overlaps) > 1 and len({seg.video_path for seg, _, _ in overlaps}) == 1:
            vpath = overlaps[0][0].video_path
            return min(va for _, va, _ in overlaps), max(vb for _, _, vb in overlaps), None, vpath
        for prev_seg, next_seg in zip(final_segments, final_segments[1:]):
            if (
                a <= prev_seg.eeg_end_seconds + _BOUNDARY_EPS
                and b >= next_seg.eeg_start_seconds - _BOUNDARY_EPS
                and prev_seg.video_path == next_seg.video_path
            ):
                return prev_seg.video_end_seconds, next_seg.video_start_seconds, None, prev_seg.video_path
        return None, None, None, None

    for a, b, reason in dedup_explicit_gaps:
        va, vb, seg_id, vpath = _video_span_for_eeg_gap(a, b)
        gaps_out.append(
            VideoGap(
                kind="explicit_video_gap",
                eeg_start_seconds=a,
                eeg_end_seconds=b,
                video_start_seconds=va,
                video_end_seconds=vb,
                segment_id=seg_id,
                video_path=vpath,
                reason=reason,
            )
        )

    for prev_seg, next_seg in zip(final_segments, final_segments[1:]):
        if next_seg.eeg_start_seconds > prev_seg.eeg_end_seconds:
            covered = any(
                g.eeg_start_seconds <= prev_seg.eeg_end_seconds + _BOUNDARY_EPS
                and g.eeg_end_seconds >= next_seg.eeg_start_seconds - _BOUNDARY_EPS
                for g in gaps_out
            )
            if not covered:
                same_file = prev_seg.video_path == next_seg.video_path
                gaps_out.append(
                    VideoGap(
                        kind="between_segments",
                        eeg_start_seconds=prev_seg.eeg_end_seconds,
                        eeg_end_seconds=next_seg.eeg_start_seconds,
                        video_start_seconds=prev_seg.video_end_seconds if same_file else None,
                        video_end_seconds=next_seg.video_start_seconds if same_file else None,
                        segment_id=None,
                        video_path=prev_seg.video_path if same_file else None,
                        reason="between_segments",
                    )
                )

    for a, b in eeg_gaps:
        va, vb, seg_id, vpath = _video_span_for_eeg_gap(a, b)
        gaps_out.append(
            VideoGap(
                kind="eeg_acquisition_gap",
                eeg_start_seconds=a,
                eeg_end_seconds=b,
                video_start_seconds=va,
                video_end_seconds=vb,
                segment_id=seg_id,
                video_path=vpath,
                reason="eeg_acquisition_gap",
            )
        )

    gaps_out.sort(key=lambda g: (g.eeg_start_seconds, g.eeg_end_seconds, g.kind))

    sync_id = canonical_digest(
        {
            "recording_fingerprint": rec.fingerprint,
            "manifest_name": manifest.name,
            "manifest_sha256": manifest_sha,
            "media": [
                {
                    "id": seg.id,
                    "video_path": seg.video_path,
                    "stat": seg.stat_signature,
                    "sha256": seg.video_sha256,
                }
                for seg in final_segments
            ],
        }
    )

    return VideoSyncIndex(
        case=case,
        recording=recording,
        recording_id=rec.id,
        recording_fingerprint=rec.fingerprint,
        recording_duration_seconds=rec.duration,
        synthetic=rec.provenance.is_synthetic,
        sync_id=sync_id,
        manifest_name=manifest.name,
        manifest_fingerprint_bound=manifest_fingerprint_bound,
        source=source.strip(),
        root_dir=root,
        segments=tuple(final_segments),
        gaps=tuple(gaps_out),
        eeg_gaps=tuple(eeg_gaps),
        warnings=tuple(warnings),
    )


def video_sync_info(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Return read-only video synchronization metadata, clearly distinguishing missing video data."""
    rec = store.load_recording(case, recording)
    _check_expected_fingerprint(rec, expected_fingerprint)
    index = load_video_sync(store, case, recording, expected_fingerprint=rec.fingerprint)
    if index is None:
        return _no_video_info(case, recording, rec)
    return index.info()


def map_eeg_to_video(
    store: WorkbenchStore,
    case: str,
    recording: str,
    eeg_seconds: float,
    *,
    expected_fingerprint: str | None = None,
    sync_id: str | None = None,
) -> dict[str, Any]:
    """Map recording-relative EEG seconds to synchronized local video seconds."""
    rec = store.load_recording(case, recording)
    _check_expected_fingerprint(rec, expected_fingerprint)
    t = _finite_number(eeg_seconds, "eeg_seconds", code="video_sync_out_of_bounds")
    if t < 0.0 or t > rec.duration:
        raise ToolkitError(
            "video_sync_out_of_bounds",
            f"eeg_seconds ({t}) is outside recording bounds [0, {rec.duration}].",
            eeg_seconds=t,
            recording_duration_seconds=rec.duration,
        )
    index = load_video_sync(store, case, recording, expected_fingerprint=rec.fingerprint)
    if index is None:
        if sync_id is not None:
            raise ToolkitError("stale_video_sync", "Synchronized video manifest is no longer available.")
        return _no_video_mapping(case, recording, rec, direction="eeg_to_video", eeg_seconds=t)
    if sync_id is not None and index.sync_id != sync_id:
        raise ToolkitError("stale_video_sync", "Video synchronization metadata changed; reload before mapping.")
    return index.map_eeg_to_video(t)


def map_video_to_eeg(
    store: WorkbenchStore,
    case: str,
    recording: str,
    video_seconds: float,
    *,
    video_path: str | None = None,
    segment_id: str | None = None,
    expected_fingerprint: str | None = None,
    sync_id: str | None = None,
) -> dict[str, Any]:
    """Map synchronized local video seconds back to recording-relative EEG seconds."""
    rec = store.load_recording(case, recording)
    _check_expected_fingerprint(rec, expected_fingerprint)
    v = _finite_number(video_seconds, "video_seconds", code="video_sync_out_of_bounds")
    if v < 0.0:
        raise ToolkitError(
            "video_sync_out_of_bounds",
            f"video_seconds ({v}) must be non-negative.",
            video_seconds=v,
        )
    index = load_video_sync(store, case, recording, expected_fingerprint=rec.fingerprint)
    if index is None:
        if sync_id is not None:
            raise ToolkitError("stale_video_sync", "Synchronized video manifest is no longer available.")
        return _no_video_mapping(case, recording, rec, direction="video_to_eeg", video_seconds=v)
    if sync_id is not None and index.sync_id != sync_id:
        raise ToolkitError("stale_video_sync", "Video synchronization metadata changed; reload before mapping.")
    return index.map_video_to_eeg(v, video_path=video_path, segment_id=segment_id)


def resolve_video_media(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    segment_id: str | None = None,
    video_path: str | None = None,
    expected_fingerprint: str | None = None,
    sync_id: str | None = None,
) -> ResolvedVideoMedia:
    """Resolve and verify a local video file within the recording directory for read-only playback."""
    rec = store.load_recording(case, recording)
    _check_expected_fingerprint(rec, expected_fingerprint)
    index = load_video_sync(store, case, recording, expected_fingerprint=rec.fingerprint)
    if index is None:
        if sync_id is not None:
            raise ToolkitError("stale_video_sync", "Synchronized video manifest is no longer available.")
        raise ToolkitError("video_not_available", "No synchronized video manifest exists for this recording.")
    if sync_id is not None and index.sync_id != sync_id:
        raise ToolkitError("stale_video_sync", "Video synchronization metadata changed; reload before opening video.")
    return index.resolve_media(segment_id=segment_id, video_path=video_path)
