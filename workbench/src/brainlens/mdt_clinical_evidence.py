"""Recording-bound registered imaging and saved recruitment evidence for MDT exports."""

from __future__ import annotations

import base64
import io
import math
from collections import Counter
from dataclasses import dataclass

from .evidence_map import get_latest_ei
from .deid import shared_frame_name
from .imaging import imaging_info, imaging_slices, recorded_surface
from .models import RecordingSpec, ToolkitError, canonical_digest
from .storage import WorkbenchStore

_IMAGING_ISSUES = {
    "imaging_source_changed": "Registered image contents have changed since registration.",
    "imaging_source_unavailable": "The registered image could not be read for verification.",
    "invalid_imaging_registration": "The registered image or its registration is missing or invalid.",
    "stale_imaging_registration": "The registration belongs to an earlier recording or contact mapping.",
}


@dataclass
class ClinicalSnapshot:
    imaging_lines: list[str]
    pictures: dict[str, str]
    timing_lines: list[str]
    timing_points: dict[int, tuple[str, float]]
    surface_lines: list[str]
    imaging_issue: str | None = None

    def sections(self, include_missing=False):
        if self.surface_lines:
            yield ("Contact-to-surface coordinates", self.surface_lines, {})
        if self.imaging_lines or include_missing:
            yield ("Registered MRI / CT", self.imaging_lines or ["No MRI/CT registration saved for this recording."], self.pictures)
        if self.timing_lines or include_missing:
            yield ("Ictal recruitment timing", self.timing_lines or ["No ictal recruitment analysis cached for this recording."], {})


def _saved_sources(store: WorkbenchStore, case: str, rec: RecordingSpec):
    try:
        info = imaging_info(store, case, rec.slug, verify_sources=True)
    except ToolkitError as exc:
        if exc.code not in _IMAGING_ISSUES:
            raise
        info = {"available": False, "recording_fingerprint": rec.fingerprint, "imaging_issue": exc.code,
                "recorded_surface": recorded_surface(rec)}
    timing = get_latest_ei(store, case, rec.slug)
    if info["recording_fingerprint"] != rec.fingerprint or (timing and (
        timing.get("case") != case or timing.get("recording_id") != rec.slug
        or timing.get("recording_fingerprint") != rec.fingerprint
        or timing.get("source_sha256") != rec.source_sha256 or timing.get("reference") != rec.reference
    )):
        raise ToolkitError("case_evidence_changed", "Registered imaging or cached ictal timing belongs to another recording.")
    return info, timing


def _binding(info, timing):
    if not (info["available"] or info.get("imaging_issue") or info.get("recorded_surface") or timing):
        return None
    binding = {"recording_fingerprint": info["recording_fingerprint"], "registration_id": info.get("registration_id"),
               "ei_digest": canonical_digest(timing) if timing else None}
    if info.get("imaging_issue"):
        binding["imaging_issue"] = info["imaging_issue"]
    if info.get("recorded_surface"):
        binding["surface_digest"] = canonical_digest(info["recorded_surface"])
    return binding


def clinical_evidence_signatures(store: WorkbenchStore, case: str):
    signatures = {}
    for name in store.list_recordings(case):
        binding = _binding(*_saved_sources(store, case, store.load_recording(case, name)))
        if binding:
            signatures[name] = binding
    return signatures


def capture_clinical_evidence(store: WorkbenchStore, case: str, recordings, reviewed_intervals, *, deidentify: bool):
    snapshots, signatures = {}, {}
    for name, rec in recordings.items():
        info, timing = _saved_sources(store, case, rec)
        binding = _binding(info, timing)
        if binding:
            signatures[name] = binding
        preferred = [row["channel"] for row in reviewed_intervals if row["recording"] == name]
        lines, pictures = _imaging_evidence(store, case, rec, info, preferred) if info["available"] else ([], {})
        issue = info.get("imaging_issue")
        if issue:
            lines = ["Imaging unavailable. " + _IMAGING_ISSUES[issue]]
        timing_lines, points = _ei_evidence(timing, rec) if timing else ([], {})
        surface = info.get("recorded_surface")
        surface_lines = []
        if surface:
            space = "Template coordinates" if surface["template"] else "Recorded coordinates"
            origin, destination = surface["contact_coordinate_system"], surface["coordinate_system"]
            if deidentify:
                origin = shared_frame_name(origin, "recorded contact frame")
                destination = shared_frame_name(destination, "recorded surface frame")
            surface_lines = [f"{space} · {origin} ({surface['contact_units']}) → "
                             f"{destination} ({surface['units'] or 'units unspecified'})"]
            if surface["alignment"]:
                surface_lines.append("Contact-to-surface matrix")
                surface_lines.extend("   ".join(str(float(value)) for value in row)
                                     for row in surface["alignment"]["matrix"])
            else:
                surface_lines.append("No explicit matrix supplied.")
        snapshots[name] = ClinicalSnapshot(lines, pictures, timing_lines, points, surface_lines, issue)
    return snapshots, signatures


def _contact_patch(plane: dict, modality: str) -> str:
    """Crop a 24-mm axial field centered on the registered contact; strip source metadata."""
    from PIL import Image, ImageDraw

    x, y = (round(v) for v in plane["crosshair"])
    radius = max(1, math.ceil(12 / plane["pixel_mm"]))
    with Image.open(
        io.BytesIO(base64.b64decode(plane[f"{modality}_png"], validate=True))
    ) as image:
        region = image.crop(
            (
                max(0, x - radius),
                max(0, y - radius),
                min(image.width, x + radius + 1),
                min(image.height, y + radius + 1),
            )
        ).convert("RGBA")
    # The crop may abut the field edge so preserve the true contact location.
    cx, cy = min(x, radius), min(y, radius)
    d = ImageDraw.Draw(region)
    tick = max(1, min(4, radius // 3))
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        d.line(
            (cx + dx, cy + dy, cx + tick * dx, cy + tick * dy), fill=(255, 120, 30, 255)
        )
    out = io.BytesIO()
    region.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _imaging_evidence(
    store, case: str, rec: RecordingSpec, info: dict, preferred: list[str]
) -> tuple[list[str], dict[str, str]]:
    ref = info["reference"]
    frame = shared_frame_name(ref["frame"], "registered reference")
    space = "template coordinates" if ref["template"] else "native coordinates"
    if info.get("synthetic"):
        space = f"synthetic data · {space}"
    lines = [f"{frame} · {ref['axes']} · {ref['units']} · {space}"]
    for modality in ("mri", "ct"):
        asset = info["images"][modality]
        shape = " × ".join(map(str, asset["shape"]))
        lines.append(
            f"{modality.upper()}   {shape} voxels · SHA-256 {asset['sha256'][:16]}…"
        )
    landmarks = info["landmarks"]
    errors = sorted(
        r["error_mm"] for r in landmarks["rows"] if r["error_mm"] is not None
    )
    lines.append(
        f"Reference landmarks   {landmarks['reference_count']} · failed checks {landmarks['failure_count']} · "
        f"without reference {landmarks['unreferenced_count']}"
    )
    if errors:
        lines.append(
            f"Mean landmark error   {sum(errors) / len(errors):.2f} mm · maximum {errors[-1]:.2f} mm (n={len(errors)})"
        )
    channels = [*preferred, *(ch.name for ch in rec.channels)]
    contacts = info["contacts"]
    contact = next(
        (
            c
            for c in channels
            if c in contacts and all(contacts[c][m]["inside"] for m in ("mri", "ct"))
        ),
        None,
    )
    if contact is None:
        lines.append("No registered acquisition contact lies inside both images.")
        return lines, {}
    slices = imaging_slices(
        store,
        case,
        rec.slug,
        registration_id=info["registration_id"],
        contact=contact,
    )
    plane = next(p for p in slices["planes"] if p["plane"] == "axial")
    lines.append(
        f"{contact} · axial contact detail · left L / right R / top A / bottom P"
    )
    return lines, {mod: _contact_patch(plane, mod) for mod in ("mri", "ct")}


def _ei_evidence(result: dict, rec: RecordingSpec) -> tuple[list[str], dict[int, tuple[str, float]]]:
    onset = result["onset_seconds"]
    rows = result["channels"]
    lines = [
        f"Selected seizure onset   {onset:.3f} s · acquired reference {result['reference']}",
        (f"{sum(row['state'] == 'unassessed' for row in rows)} unassessed · "
         f"{sum(row['state'] == 'quiet_measured' for row in rows)} measured without recruitment"),
    ]
    channel_counts = Counter(channel.name for channel in rec.channels)
    coverage = [(p.onset_seconds, p.time_at(p.stop_sample, rec.sfreq)) for p in rec.pieces] or [(0, rec.duration)]
    def valid_point(row):
        ts = row.get("detection_seconds")
        return (row["state"] == "measured" and channel_counts[row.get("channel")] == 1
                and type(ts) in (int, float) and math.isfinite(ts) and any(a <= ts < b for a, b in coverage)
                and type(row.get("ei")) in (int, float) and math.isfinite(row["ei"]))

    recruited = sorted(
        (
            r
            for r in rows
            if valid_point(r)
        ),
        key=lambda row: (row["detection_seconds"], row["channel"]),
    )
    if not recruited:
        lines.append("No measured recruitment times in this cached analysis.")
    points = {}
    for row in recruited:
        ts = row["detection_seconds"]
        if rec.source_sha256:
            points[len(lines)] = (row["channel"], ts)
        lines.append(
            f"{row['channel']}   {ts:.3f} s · {ts - onset:+.3f} s from onset · EI {row['ei']:.3f}"
        )
    return lines, points
