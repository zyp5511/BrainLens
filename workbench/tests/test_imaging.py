"""Ground truth for externally registered, differently oriented NIfTI volumes."""

import base64
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brainlens.imaging import imaging_info, imaging_slices, register_imaging
from brainlens.io_readers import inspect_case
from brainlens.models import SpatialSpec, ToolkitError
from brainlens.storage import WorkbenchStore
from test_browser_cdp import _reader_wait, reader_cdp

nib = pytest.importorskip("nibabel")
FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_seeg.edf"


def _phantom(root, workspace):
    root.mkdir()
    recording = root / "Phantom.edf"
    shutil.copy(FIXTURE, recording)
    shutil.copy(FIXTURE.with_suffix(".json"), recording.with_suffix(".json"))
    inspected = inspect_case(str(recording), workspace_dir=workspace)
    case, rec = inspected["case"], inspected["recordings"][0]["recording"]
    shape = (9, 9, 9)
    mri = np.array([[-2, 0, 0, 8], [0, 3, 0, -12], [0, 0, 4, -16], [0, 0, 0, 1.]])
    ct = np.array([[0, 0, 2, -10], [0, 3, 0, -12], [4, 0, 0, -16], [0, 0, 0, 1.]])
    vox = np.indices(shape).transpose(1, 2, 3, 0)
    for name, affine in (("mri", mri), ("ct", ct)):
        world = nib.affines.apply_affine(affine, vox)
        if name == "ct":
            world[..., 0] += 2
        x, y, z = world.transpose(3, 0, 1, 2)
        values = 150 + x + 2 * y + 3 * z
        if name == "ct":
            values += (x == 6) * (y == 3) * (z == 0) * 50
        image = nib.Nifti1Image(values.astype(np.float32), affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, root / f"{name}.nii.gz")
    shift = np.eye(4)
    shift[0, 3] = 2
    doc = {
        "schema_version": 1, "source": "Phantom with two independent affines",
        "reference": {"frame": "T1", "axes": "RAS", "units": "mm", "template": False},
        "images": {"mri": {"path": "mri.nii.gz", "frame": "T1", "template": False, "window": [0, 255]},
                   "ct": {"path": "ct.nii.gz", "frame": "CT", "template": False, "window": [0, 255],
                          "to_reference": {"from_frame": "CT", "to_frame": "T1",
                                           "matrix": shift.tolist(), "method": "known phantom translation"}}},
        "contacts": {"frame": "T1", "units": "cm", "template": False,
                     "positions": {"SYN_A1": [.6, .3, 0], "SYN_A2": [-.6, .3, 0], "OUT": [40, 2, 0]}},
        "reference_contacts_mm": {"SYN_A1": [6.3, 3.4, 0], "SYN_A2": [-6, 3, 0], "MISSING": [0, 0, 0]},
    }
    manifest = recording.with_suffix(".imaging.json")
    manifest.write_text(json.dumps(doc))
    return WorkbenchStore(workspace), case, rec, manifest, doc


def test_known_affines_landmarks_left_right_and_grayscale(tmp_path):
    store, case, rec, _, _ = _phantom(tmp_path / "data", tmp_path / "ws")
    assert not imaging_info(store, case, rec)["available"]
    info = register_imaging(store, case, rec)
    assert info["synthetic"]
    right = info["contacts"]["SYN_A1"]
    assert right["channel"] == "SYN_A1" and right["xyz_mm"] == [6, 3, 0]
    np.testing.assert_allclose(right["mri"]["voxel"], [1, 5, 4])
    np.testing.assert_allclose(right["ct"]["voxel"], [4, 5, 7])
    for modality in ("ct", "mri"):
        matrix = info["images"][modality]["voxel_to_reference_mm"]
        np.testing.assert_allclose(nib.affines.apply_affine(matrix, right[modality]["voxel"]), [6, 3, 0])
    metrics = info["landmarks"]
    assert metrics["failure_count"] == 2 and metrics["reference_count"] == 3
    rows = {r["contact"]: r for r in metrics["rows"]}
    assert rows["SYN_A1"]["error_mm"] == pytest.approx(.5)
    assert rows["MISSING"]["error_mm"] is None and rows["OUT"]["status"] == "outside_image"
    first = imaging_slices(store, case, rec, registration_id=info["registration_id"], contact="SYN_A1")
    left = imaging_slices(store, case, rec, registration_id=info["registration_id"], world_mm=[-6, 3, 0])
    assert first["readouts"]["ct"]["intensity"] == pytest.approx(212)
    assert left["readouts"]["ct"]["intensity"] == pytest.approx(150)
    for plane in first["planes"]:
        gray = np.asarray(Image.open(io.BytesIO(base64.b64decode(plane["mri_png"]))))
        assert gray.shape == (plane["height"], plane["width"], 2)
        if plane["plane"] == "axial":
            assert plane["edges"] == {"left": "L", "right": "R", "top": "A", "bottom": "P"}
            assert plane["crosshair"][0] > plane["width"] / 2
            # The crosshair falls half a row from a pixel center (MRI uses 3-mm coronal spacing).
            x, y = np.rint(plane["crosshair"]).astype(int)
            assert gray[y, x, 1] == 255 and abs(int(gray[y, x, 0]) - 162) <= 2


@pytest.mark.parametrize("scenario", ["template", "singular", "wrong_frame", "escape", "malformed_affine", "wrong_unit"])
def test_reject_invalid_enclosing_spaces(tmp_path, scenario):
    store, case, rec, manifest, doc = _phantom(tmp_path / "data", tmp_path / "ws")
    ct = doc["images"]["ct"]
    if scenario == "template":
        ct["template"] = True
    elif scenario == "singular":
        ct["to_reference"]["matrix"][0] = [0, 0, 0, 0]
    elif scenario == "wrong_frame":
        ct["to_reference"]["from_frame"] = "Other"
    elif scenario == "escape":
        link = manifest.parent / "link.nii"
        outside = tmp_path / "outside.nii"
        outside.touch()
        link.symlink_to(outside)
        ct["path"] = link.name
    elif scenario == "wrong_unit":
        ct["spatial_unit"] = "cm"
    else:
        ct["affine"] = ["bogus"]
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ToolkitError, match=".+"):
        register_imaging(store, case, rec)
    assert not imaging_info(store, case, rec)["available"]


def test_registered_sources_and_replacement(tmp_path):
    store, case, rec, manifest, doc = _phantom(tmp_path / "data", tmp_path / "ws")
    first = register_imaging(store, case, rec)
    doc["source"] += " revision 2"
    doc["reference_tolerance_mm"] = .25
    manifest.write_text(json.dumps(doc))
    other = register_imaging(store, case, rec)
    assert first["registration_id"] != other["registration_id"]
    assert other["landmarks"]["failure_count"] == 3
    assert next(r for r in other["landmarks"]["rows"] if r["contact"] == "SYN_A1")["status"] == "above_declared_tolerance"
    with pytest.raises(ToolkitError) as stale:
        imaging_slices(store, case, rec, registration_id=first["registration_id"], contact="SYN_A1")
    assert stale.value.code == "stale_imaging_registration"
    with (manifest.parent / "ct.nii.gz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ToolkitError) as modified:
        imaging_slices(store, case, rec, registration_id=other["registration_id"], contact="SYN_A1")
    assert modified.value.code == "imaging_source_changed"


def test_explicit_nifti_affine_and_documented_units(tmp_path):
    store, case, rec, manifest, doc = _phantom(tmp_path / "data", tmp_path / "ws")
    path = manifest.parent / "mri.nii.gz"
    old = nib.load(path)
    volume = nib.Nifti1Image(old.get_fdata(dtype=np.float32), old.affine)
    translated = old.affine.copy()
    translated[0, 3] += 80
    volume.set_sform(old.affine, code=1)
    volume.set_qform(translated, code=1)
    volume.header.set_xyzt_units("unknown")
    nib.save(volume, path)
    with pytest.raises(ToolkitError, match="units"):
        register_imaging(store, case, rec)
    doc["images"]["mri"]["spatial_unit"] = "mm"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ToolkitError, match="sform and qform disagree"):
        register_imaging(store, case, rec)
    doc["images"]["mri"]["affine"] = "sform"
    manifest.write_text(json.dumps(doc))
    info = register_imaging(store, case, rec)
    assert info["contacts"]["SYN_A1"]["mri"]["inside"]


def test_lps_contacts_and_template_flag(tmp_path):
    store, case, rec, manifest, doc = _phantom(tmp_path / "data", tmp_path / "ws")
    doc["contacts"]["axes"] = "LPS"
    doc["contacts"]["positions"]["SYN_A1"] = [-.6, -.3, 0]
    manifest.write_text(json.dumps(doc))
    info = register_imaging(store, case, rec)
    assert info["contacts"]["SYN_A1"]["xyz_mm"] == [6, 3, 0] and info["contact_geometry"]["axes"] == "LPS"
    for source in (doc["reference"], doc["images"]["mri"], doc["contacts"]):
        source["frame"] = "fsaverage"
    doc["images"]["ct"]["to_reference"]["to_frame"] = "fsaverage"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ToolkitError, match="template"):
        register_imaging(store, case, rec)


def test_spatial_alignment_survives_recording_registration(tmp_path):
    root = Path(__file__).parents[2]
    template = root / "inputs/HUP134/HUP134-fsaverage-template-surface.json"
    expected = json.loads(template.read_text())["spatial"]
    spatial = SpatialSpec.model_validate(expected)
    assert spatial.surface_coordinate_system == "fsaverage"
    assert spatial.alignment.to_frame == "fsaverage" and spatial.alignment.to_units == "mm"
    sample = tmp_path / "example.edf"
    shutil.copy(FIXTURE, sample)
    sample.with_suffix(".json").write_text(json.dumps({"synthetic": True, "spatial": expected}))
    ws = tmp_path / "ws"
    r = inspect_case(str(sample), workspace_dir=ws)
    rec = WorkbenchStore(ws).load_recording(r["case"], r["recordings"][0]["recording"])
    assert rec.spatial.alignment == spatial.alignment and rec.spatial.template
    original = {"coordinate_system": "RAS", "units": "mm", "positions": {}, "source": "original",
                "template": False, "surface_path": None}
    assert SpatialSpec.model_validate(original).model_dump(mode="json") == original


def test_overview_shows_template_surface_without_volume_registration(tmp_path, reader_cdp):
    root = Path(__file__).resolve().parents[2]
    sidecar = root / "inputs/HUP134/HUP134-fsaverage-template-surface.json"
    data = tmp_path / "surface.edf"
    shutil.copyfile(FIXTURE, data)
    store = WorkbenchStore(tmp_path / "ws")
    case = inspect_case(str(data), workspace_dir=store.root, spatial_sidecar=sidecar)["case"]
    recording, = store.list_recordings(case)
    origin = reader_cdp.eval("location.origin")
    reader_cdp.send("Page.navigate", {"url": f"{origin}/?case={case}&recording={recording}&view=overview"})
    _reader_wait(reader_cdp, "document.querySelector('#imagingPanel') && !document.querySelector('#imagingPanel').hidden")
    reader_cdp.eval("document.querySelector('#imagingPanel').open=true")
    _reader_wait(reader_cdp, "document.querySelector('#imagingPanel').innerText.includes('fsaverage (mm)')")
    panel = reader_cdp.eval("document.querySelector('#imagingPanel').innerText")
    assert "Template coordinates" in panel and "fsaverage (mm) → fsaverage (mm)" in panel
    assert reader_cdp.eval("document.querySelector('#imagingPanel pre').innerText") == (
        "1  0  0  0\n0  1  0  0\n0  0  1  0\n0  0  0  1")
    assert "3bxqt" not in panel and reader_cdp.eval("document.querySelectorAll('#imagingPanel canvas').length") == 0


def test_workbench_imaging_contact_and_slice_navigation(tmp_path, reader_cdp):
    cdp = reader_cdp
    _, case, rec, manifest, _ = _phantom(tmp_path / "volume-source", tmp_path / "ws")
    origin = cdp.eval("location.origin")
    cdp.send("Page.navigate", {"url": f"{origin}/?case={case}&recording={rec}&view=overview"})
    _reader_wait(cdp, "document.querySelector('#imagingPanel') && !document.querySelector('#imagingPanel').hidden")
    cdp.eval("document.querySelector('#imagingPanel').open=true")
    _reader_wait(cdp, "document.querySelector('#imagingPanel [role=status]').textContent.includes('.imaging.json')")
    cdp.eval("document.querySelector('#imagingPanel button').click()")
    _reader_wait(cdp, "document.querySelectorAll('#imagingPanel canvas').length===3")
    # Read the displayed world location for either side, not the original voxel indexes.
    cdp.eval("""(() => {
      const s=document.querySelector('#imagingPanel select');
      s.value='SYN_A2'; s.dispatchEvent(new Event('change'));
    })()""")
    _reader_wait(cdp, "document.querySelector('#imagingPanel [role=status]').textContent.includes('SYN_A2 · RAS -6.0, 3.0, 0.0')")
    _reader_wait(cdp, "document.querySelector('#imagingPanel figure figcaption').textContent.includes('L → R')")
    cdp.eval("""(() => {
      const c=document.querySelector('#imagingPanel canvas');
      c.focus(); c.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));
    })()""")
    _reader_wait(cdp, """document.querySelector('#imagingPanel [role=status]').textContent.includes('RAS -4.0, 3.0, 0.0') &&
        document.activeElement===document.querySelector('#imagingPanel canvas')""")
    # An edited NIfTI cannot silently reuse the earlier cached image or leave an old slice visible.
    with (manifest.parent / "ct.nii.gz").open("ab") as f:
        f.write(b"changed")
    cdp.eval("""(() => {
      const s=document.querySelector('#imagingPanel select');
      s.value='SYN_A1'; s.dispatchEvent(new Event('change'));
    })()""")
    _reader_wait(cdp, """document.querySelector('#imagingPanel [role=status]').textContent.includes('SHA-256') &&
        !document.querySelector('#imagingPanel canvas')""")
