"""Local inspection of externally registered MRI, CT and intracranial contacts."""

from __future__ import annotations

import base64
import hashlib
import io
import itertools
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock
from pydantic import ValidationError
from scipy.ndimage import map_coordinates

from .models import RecordingSpec, SpatialAlignment, ToolkitError, atomic_write_json, canonical_digest, read_json
from .storage import WorkbenchStore

_UNITS_MM = {"m": 1000., "cm": 10., "mm": 1.}
_HEADER_UNITS = {"meter": 1000., "mm": 1., "micron": 0.001}
_PLANES = {"axial": (0, 1, 2), "coronal": (0, 2, 1), "sagittal": (1, 2, 0)}
_AXIS_LABELS = (("L", "R"), ("P", "A"), ("I", "S"))
_MAX_VOXELS = 128 * 1024**2


def _require(condition, message):
    if not condition:
        raise ToolkitError("invalid_imaging_registration", message)


def _point(value) -> np.ndarray:
    try:
        xyz = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ToolkitError("invalid_imaging_registration", "Coordinates must be finite XYZ triples.") from exc
    _require(xyz.shape == (3,) and np.isfinite(xyz).all(), "Coordinates must be finite XYZ triples.")
    return xyz


def _transform(affine, points):
    return np.asarray(points) @ affine[:3, :3].T + affine[:3, 3]


def _to_reference(source: dict, reference: dict):
    _require(isinstance(source, dict) and isinstance(source.get("frame"), str) and source["frame"].strip(),
             "Every spatial source requires a frame.")
    _require(isinstance(source.get("template"), bool) and source["template"] == reference["template"],
             "Template and patient-native sources cannot be overlaid.")
    for frame in (source["frame"], reference["frame"]):
        if frame.lower().startswith(("fsaverage", "fslr", "mni152", "icbm152")):
            _require(reference["template"], "Standard template coordinates require explicit template status.")
    transform = source.get("to_reference")
    if transform is None:
        _require(source["frame"] == reference["frame"], "Different spatial frames require an explicit transform.")
        return np.eye(4)
    try:
        aligned = SpatialAlignment.model_validate(transform)
    except ValidationError as exc:
        raise ToolkitError("invalid_imaging_registration", "Invalid spatial transform or provenance.") from exc
    _require((aligned.from_frame, aligned.to_frame, aligned.from_units, aligned.to_units)
             == (source["frame"], reference["frame"], "mm", "mm"), "Transform must map source RAS mm to reference RAS mm.")
    return np.asarray(aligned.matrix)


def _asset(root, relative):
    _require(isinstance(relative, str) and relative and not Path(relative).is_absolute() and
             ".." not in Path(relative).parts, "An image must be relative to the recording directory.")
    path = (root / relative).resolve()
    _require(path.is_relative_to(root) and path.name.lower().endswith((".nii", ".nii.gz")) and path.is_file(),
             "The registered NIfTI image is missing or outside the recording directory.")
    return path


def _signature(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=16)
def _digest(path, signature):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if signature != _signature(path):
        raise ToolkitError("imaging_source_changed", "Image changed during verification.")
    return digest


@lru_cache(maxsize=2)
def _volume(path, signature, affine_choice, unit_hint):
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ToolkitError("imaging_dependency_missing", "Install the BrainLens imaging extra to open NIfTI images.") from exc
    try:
        image = nib.load(path)
        _require(len(image.shape) == 3 and min(image.shape) >= 2 and math.prod(image.shape) <= _MAX_VOXELS,
                 "Expected a three-dimensional NIfTI image with at most 128 Mi voxels.")
        _require(np.dtype(image.get_data_dtype()).kind in "iuf", "Expected real NIfTI intensities.")
        header_unit = image.header.get_xyzt_units()[0]
        factor = _HEADER_UNITS.get(header_unit)
        if unit_hint is not None:
            _require(unit_hint in _UNITS_MM and (factor is None or factor == _UNITS_MM[unit_hint]),
                     "Declared image units disagree with its NIfTI header.")
            factor = _UNITS_MM[unit_hint]
        _require(factor is not None, "NIfTI spatial units are missing; provide a documented spatial_unit override.")
        sform, scode = image.get_sform(coded=True)
        qform, qcode = image.get_qform(coded=True)
        if affine_choice is None:
            _require(not (scode and qcode) or np.allclose(sform, qform, rtol=1e-5, atol=1e-4),
                     "NIfTI sform and qform disagree; explicitly select the registered affine.")
            affine_choice = "sform" if scode else "qform"
        _require(affine_choice in ("qform", "sform"), "Choose qform or sform for the NIfTI affine.")
        affine = sform if affine_choice == "sform" else qform
        _require(affine is not None, "The selected NIfTI affine has no coordinate-system code.")
        affine = np.array(affine, dtype=np.float64, copy=True)
        affine[:3] *= factor
        _require(np.isfinite(affine).all() and np.allclose(affine[3], [0, 0, 0, 1]) and
                 np.linalg.cond(affine[:3, :3]) < 1e10, "Invalid or singular NIfTI affine.")
        data = image.get_fdata(dtype=np.float32, caching="unchanged")
    except (OSError, ValueError, EOFError, nib.filebasedimages.ImageFileError) as exc:
        raise ToolkitError("invalid_imaging_registration", "Could not decode the NIfTI image and its geometry.") from exc
    if signature != _signature(path):
        raise ToolkitError("imaging_source_changed", "Image changed while loading voxels.")
    flat = data.ravel(order="K")
    sample = flat[::max(1, len(flat) // 1_000_000)]
    finite = sample[np.isfinite(sample)]
    _require(finite.size, "Image has no finite intensity samples.")
    lo, hi = np.percentile(finite, (1, 99.5))
    if hi <= lo:
        lo, hi = finite.min(), finite.max()
    return data, affine, [float(lo), float(hi) if hi > lo else float(lo) + 1.]


def _verified_asset(root, record):
    try:
        path = _asset(root, record["path"])
        signature = _signature(path)
        digest = _digest(path, signature)
    except (FileNotFoundError, PermissionError) as exc:
        raise ToolkitError("imaging_source_unavailable", "The registered image is unavailable for verification.") from exc
    if record.get("sha256") is not None and digest != record["sha256"]:
        raise ToolkitError("imaging_source_changed", "Image SHA-256 differs from the registered source.")
    return path, signature, digest


def _image(root, record):
    path, signature, digest = _verified_asset(root, record)
    return digest, _volume(path, signature, record.get("affine"), record.get("spatial_unit"))


def _contact_source(doc, rec, reference):
    source = doc.get("contacts")
    from_recording = source is None
    if from_recording:
        _require(rec.spatial is not None, "A contact table or registered recording coordinates are required.")
        spatial = rec.spatial
        source = {"frame": spatial.coordinate_system, "units": spatial.units, "template": spatial.template,
                  "positions": spatial.positions, "to_reference": doc.get("contact_to_reference")}
    affine = _to_reference(source, reference)
    _require(isinstance(source.get("units"), str) and source["units"] in _UNITS_MM,
             "Contact units must be m, cm or mm.")
    positions = source.get("positions")
    _require(isinstance(positions, dict) and 0 < len(positions) <= 8192, "Expected a non-empty table of up to 8192 contacts.")
    axes = source.get("axes", "RAS")
    _require(axes in ("RAS", "LPS"), "Provide contact coordinates in identified RAS or LPS axes.")
    directions = np.array([-1., -1., 1.]) if axes == "LPS" else np.ones(3)
    result = {}
    for label, coords in positions.items():
        _require(isinstance(label, str) and 0 < len(label.strip()) <= 128, "Invalid contact identifier.")
        match = [c.name for c in rec.channels if label in (c.name, c.id)]
        if not match:
            match = [c.name for c in rec.channels if c.contacts == [label]]
        native_point = _point(coords)
        xyz = _transform(affine, native_point * _UNITS_MM[source["units"]] * directions)
        _require(np.isfinite(xyz).all(), "Transformed coordinates must be finite.")
        result[label] = {"xyz_mm": xyz.tolist(), "source_xyz": native_point.tolist(),
                         "channel": match[0] if len(match) == 1 else None}
    geometry = {k: source.get(k) for k in ("frame", "units", "template", "to_reference")}
    geometry["axes"] = axes
    geometry["origin"] = "recording_spatial" if from_recording else "imaging_manifest"
    return result, geometry


def _voxel(affine, xyz, shape):
    voxel = _transform(np.linalg.inv(affine), xyz)
    inside = bool(np.all(voxel >= -1e-5) and np.all(voxel <= np.asarray(shape) - 1 + 1e-5))
    return voxel.tolist(), inside


def _registration_path(store, case, recording):
    return store.recording_dir(case, recording) / "imaging.json"


def _spatial_fingerprint(rec: RecordingSpec):
    return canonical_digest(rec.spatial.model_dump(mode="json") if rec.spatial else None)


def register_imaging(store: WorkbenchStore, case: str, recording: str) -> dict:
    """Import only the named recording's adjacent .imaging.json and its relative NIfTI files."""
    rec = store.load_recording(case, recording)
    root = Path(rec.path).resolve().parent
    manifest = Path(rec.path).with_suffix(".imaging.json").resolve()
    if not manifest.is_relative_to(root) or not manifest.is_file():
        raise ToolkitError("imaging_manifest_missing", "Place <recording>.imaging.json beside the registered recording.")
    _require(manifest.stat().st_size < 8 * 1024**2, "Imaging manifest exceeds 8 MiB.")
    try:
        doc = read_json(manifest)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ToolkitError("invalid_imaging_registration", "Cannot read the imaging JSON manifest.") from exc
    _require(isinstance(doc, dict) and doc.get("schema_version") == 1, "Expected imaging schema_version 1.")
    if "recording_fingerprint" in doc:
        _require(doc["recording_fingerprint"] == rec.fingerprint, "Manifest specifies a different recording fingerprint.")
    if "participant_id" in doc:
        _require(bool(rec.provenance.participant_id) and doc["participant_id"] == rec.provenance.participant_id,
                 "Manifest subject does not match the recording's documented participant ID.")
    source = doc.get("source")
    _require(isinstance(source, str) and source.strip(), "Provide the provenance of the external registration.")
    ref = doc.get("reference")
    _require(isinstance(ref, dict) and ref.get("axes") == "RAS" and ref.get("units") == "mm"
             and isinstance(ref.get("frame"), str) and ref["frame"].strip() and isinstance(ref.get("template"), bool),
             "The reference requires a named RAS-mm frame and explicit template flag.")
    images = doc.get("images")
    _require(isinstance(images, dict) and set(images) == {"mri", "ct"}, "The registration requires MRI and CT images.")
    contacts, contact_geometry = _contact_source(doc, rec, ref)
    inherited = contact_geometry["origin"] == "recording_spatial"
    records = {}
    for modality, spec in images.items():
        transform = _to_reference(spec, ref)
        _require(spec.get("axes", "RAS") == "RAS", "NIfTI world coordinates are RAS; check the supplied image axes.")
        _require(spec.get("affine") in (None, "sform", "qform") and spec.get("spatial_unit") in (None, "mm", "cm", "m"),
                 "Invalid NIfTI affine selection or spatial units.")
        digest, (data, affine, window) = _image(root, spec)
        into_ref = transform @ affine
        record = {"path": spec["path"], "sha256": digest, "shape": list(data.shape),
                  "affine": spec.get("affine"), "spatial_unit": spec.get("spatial_unit"),
                  "voxel_to_reference_mm": into_ref.tolist(), "window": window, "frame": spec["frame"],
                  "to_reference": spec.get("to_reference")}
        if "window" in spec:
            try:
                lo, hi = map(float, spec["window"])
            except (TypeError, ValueError) as exc:
                raise ToolkitError("invalid_imaging_registration", "Display window must contain two intensities.") from exc
            _require(np.isfinite([lo, hi]).all() and hi > lo, "Display window bounds must be finite and increasing.")
            record["window"] = [lo, hi]
        records[modality] = record
        for contact in contacts.values():
            voxel, inside = _voxel(into_ref, contact["xyz_mm"], data.shape)
            contact[modality] = {"voxel": voxel, "inside": inside}
    manual = doc.get("reference_contacts_mm", {})
    _require(isinstance(manual, dict), "Reference contacts must be recorded in the declared RAS-mm reference frame.")
    tolerance = doc.get("reference_tolerance_mm")
    if tolerance is not None:
        _require(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance >= 0,
                 "Reference tolerance must be a finite nonnegative distance in mm.")
    rows = []
    for label in sorted(set(contacts) | set(manual)):
        contact = contacts.get(label)
        ref_xyz = _point(manual[label]) if label in manual else None
        error = float(np.linalg.norm(contact["xyz_mm"] - ref_xyz)) if contact and ref_xyz is not None else None
        status = "checked"
        if not contact:
            status = "missing_contact"
        elif not all(contact[m]["inside"] for m in records):
            status = "outside_image"
        elif ref_xyz is None:
            status = "no_manual_reference"
        elif tolerance is not None and error > tolerance:
            status = "above_declared_tolerance"
        rows.append({"contact": label, "reference_xyz_mm": ref_xyz.tolist() if ref_xyz is not None else None,
                     "error_mm": error, "status": status})
    payload = {"recording_fingerprint": rec.fingerprint, "source": source, "reference": ref, "images": records,
               "manifest_digest": canonical_digest(doc), "contact_geometry": contact_geometry,
               "contacts": contacts, "landmarks": {"rows": rows, "reference_count": len(manual),
               "reference_tolerance_mm": tolerance,
               "failure_count": sum(r["status"] in ("outside_image", "missing_contact", "above_declared_tolerance") for r in rows),
               "unreferenced_count": sum(r["status"] == "no_manual_reference" for r in rows)},
               "spatial_fingerprint": _spatial_fingerprint(rec) if inherited else None}
    # Bind publication to the same recording and spatial mapping read at the start.
    with FileLock(str(store.case_dir(case) / ".case.lock")):
        current = store.load_recording(case, recording)
        if current.fingerprint != rec.fingerprint or (inherited and _spatial_fingerprint(current) != payload["spatial_fingerprint"]):
            raise ToolkitError("stale_imaging_registration", "Recording or contact mapping changed during registration.")
        atomic_write_json(_registration_path(store, case, recording), {"registration_id": canonical_digest(payload), **payload})
    return imaging_info(store, case, recording)


def _registered(store, case, recording):
    rec = store.load_recording(case, recording)
    path = _registration_path(store, case, recording)
    if not path.is_file():
        return rec, None
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("registration_id") != canonical_digest(
            {k: v for k, v in doc.items() if k != "registration_id"}):
        raise ToolkitError("invalid_imaging_registration", "Stored registration is damaged. Import the local manifest again.")
    if doc["recording_fingerprint"] != rec.fingerprint or (
            doc.get("spatial_fingerprint") and doc["spatial_fingerprint"] != _spatial_fingerprint(rec)):
        raise ToolkitError("stale_imaging_registration", "The recording or its contact mapping has changed. Register images again.")
    return rec, doc


def recorded_surface(rec: RecordingSpec) -> dict | None:
    spatial = rec.spatial
    if spatial is None or not spatial.surface_coordinate_system:
        return None
    alignment = spatial.alignment
    return {
        "contact_coordinate_system": spatial.coordinate_system, "contact_units": spatial.units,
        "coordinate_system": spatial.surface_coordinate_system, "units": spatial.surface_units,
        "template": spatial.template,
        "alignment": alignment.model_dump(mode="json", exclude={"template_surface_paths"}) if alignment else None,
    }


def imaging_info(store: WorkbenchStore, case: str, recording: str, *, verify_sources: bool = False) -> dict:
    rec, doc = _registered(store, case, recording)
    base = {"available": bool(doc), "recording": recording, "case": case, "recording_fingerprint": rec.fingerprint,
            "synthetic": rec.provenance.is_synthetic}
    surface = recorded_surface(rec)
    if surface:
        base["recorded_surface"] = surface
    if not doc:
        return base
    if verify_sources:
        root = Path(rec.path).resolve().parent
        for asset in doc["images"].values():
            _verified_asset(root, asset)
    base.update({k: doc[k] for k in ("registration_id", "source", "reference", "contacts", "landmarks",
                                      "manifest_digest", "contact_geometry")})
    base["images"] = {name: {k: info[k] for k in ("shape", "sha256", "voxel_to_reference_mm", "frame", "to_reference")}
                      for name, info in doc["images"].items()}
    return base


def _bounds(shape, affine):
    corners = list(itertools.product(*[(0., n - 1.) for n in shape]))
    xyz = _transform(affine, corners)
    return np.stack([xyz.min(axis=0), xyz.max(axis=0)])


def _sample(data, voxels):
    last = np.asarray(data.shape) - 1
    # Tolerate floating point error on the boundary after rotating/reflection.
    voxels = np.where(np.abs(voxels) < 1e-6, 0, voxels)
    voxels = np.where(np.abs(voxels - last) < 1e-6, last, voxels)
    return map_coordinates(data, np.moveaxis(voxels, -1, 0), order=1, mode="constant", cval=np.nan,
                           prefilter=False)


def _png(values, window):
    from PIL import Image

    lo, hi = window
    present = np.isfinite(values)
    gray = np.clip((np.where(present, values, lo) - lo) / (hi - lo), 0, 1)
    pixels = np.stack([(gray * 255).round().astype("uint8"), present.astype("uint8") * 255], axis=-1)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def imaging_slices(store: WorkbenchStore, case: str, recording: str, *, registration_id: str,
                   contact: str | None = None, world_mm=None) -> dict[str, Any]:
    """Sample both external volumes on the same three orthogonal RAS-mm planes."""
    rec, doc = _registered(store, case, recording)
    if not doc or doc["registration_id"] != registration_id:
        raise ToolkitError("stale_imaging_registration", "Open the current registration before requesting slices.")
    if contact is not None and contact not in doc["contacts"]:
        raise ToolkitError("unknown_imaging_contact", "No mapped location exists for that contact.")
    _require((world_mm is None) != (contact is None), "Select exactly one contact or world coordinate.")
    xyz = _point(world_mm if world_mm is not None else doc["contacts"][contact]["xyz_mm"])
    origin = Path(rec.path).resolve().parent
    images = {}
    readouts = {}
    for name, record in doc["images"].items():
        _, (data, _, _) = _image(origin, record)
        affine = np.asarray(record["voxel_to_reference_mm"])
        inverse = np.linalg.inv(affine)
        images[name] = (data, inverse, record["window"])
        voxels = _transform(inverse, xyz[None, :])
        intensity = float(_sample(data, voxels)[0])
        readouts[name] = {"voxel": voxels[0].tolist(), "intensity": intensity if math.isfinite(intensity) else None}

    mri = doc["images"]["mri"]
    mri_affine = np.asarray(mri["voxel_to_reference_mm"])
    bounds = _bounds(mri["shape"], mri_affine)
    # Align all modalities on an isotropic reference grid, independently of
    # voxel permutations, handedness, anisotropy or obliquity of the input.
    spans = bounds[1] - bounds[0]
    pixel_mm = max(np.min(np.linalg.norm(mri_affine[:3, :3], axis=0)), max(spans) / 319)
    planes = []
    for name, (h, v, fixed) in _PLANES.items():
        width = max(2, math.ceil(spans[h] / pixel_mm) + 1)
        height = max(2, math.ceil(spans[v] / pixel_mm) + 1)
        horizontal = bounds[0, h] + np.arange(width) * pixel_mm
        vertical = bounds[1, v] - np.arange(height) * pixel_mm
        coords = np.empty((height, width, 3), dtype=np.float64)
        coords[..., h] = horizontal[None, :]
        coords[..., v] = vertical[:, None]
        coords[..., fixed] = xyz[fixed]
        plane = {"plane": name, "width": width, "height": height, "pixel_mm": float(pixel_mm),
                 "axes": [h, v, fixed], "origin_uv_mm": [float(horizontal[0]), float(vertical[0])],
                 "crosshair": [float((xyz[h] - horizontal[0]) / pixel_mm), float((vertical[0] - xyz[v]) / pixel_mm)],
                 "edges": {"left": _AXIS_LABELS[h][0], "right": _AXIS_LABELS[h][1],
                           "top": _AXIS_LABELS[v][1], "bottom": _AXIS_LABELS[v][0]}}
        for modality, (data, inverse, window) in images.items():
            plane[modality + "_png"] = _png(_sample(data, _transform(inverse, coords)), window)
        planes.append(plane)
    # A slow first read can finish after another registration was published.
    _, latest = _registered(store, case, recording)
    if not latest or latest["registration_id"] != registration_id:
        raise ToolkitError("stale_imaging_registration", "Image registration changed while rendering.")
    for record in doc["images"].values():
        path = _asset(origin, record["path"])
        if _digest(path, _signature(path)) != record["sha256"]:
            raise ToolkitError("imaging_source_changed", "Image changed while rendering.")
    return {"case": case, "recording": recording, "recording_fingerprint": rec.fingerprint,
            "registration_id": registration_id, "reference": doc["reference"], "contact": contact,
            "world_mm": xyz.tolist(), "readouts": readouts, "planes": planes}
