"""Opt-in matched human ECoG MRI, CT and contact check using MNE's public tutorial data."""

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from brainlens.imaging import imaging_slices, register_imaging
from brainlens.io_readers import inspect_case
from brainlens.storage import WorkbenchStore
from test_browser_cdp import _reader_wait, reader_cdp

nib = pytest.importorskip("nibabel")
mne = pytest.importorskip("mne")
ROOT = os.environ.get("BRAINLENS_MNE_ECOG")
pytestmark = pytest.mark.skipif(not ROOT, reason="Set BRAINLENS_MNE_ECOG to the public MNE ecog directory.")
FILES = {
    "sample_ecog/mri/T1.mgz": "3feb26485214f2de66247d9817252eaece1b2cb4ba563ebf120b39e5ed787451",
    "sample_ecog_CT.mgz": "3203c874e8b57eb2da66a7f949d2c4b1ef48813f6699b7a14bf04af63cadf528",
    "sample_ecog_ieeg.fif": "81a917ded01065e39cae74476edffdf9b0a73213da9487800aeaaa38d0fc5f36",
    "sample_ecog/mri/transforms/talairach.xfm": "152226fcfd60a41f1676c548f1ae86ec3dcbbc38c39458246781e4f36ccf285b",
}
# MNE tutorial 10_ieeg_localize, v1.3. DIPY samples moving CT from the static T1 grid.
T1_TO_CT = np.array([
    [.99982382, -.00414586, -.01830679, .15413965],
    [.00549597, .99721885, .07432601, -1.54316131],
    [.01794773, -.07441352, .99706595, -1.84162514],
    [0., 0., 0., 1.],
])


def _ct_landmark(ct, data, manual_t1_mm):
    """Intensity check centred on a published contact, independent of BrainLens geometry."""
    manual_ct = nib.affines.apply_affine(T1_TO_CT, manual_t1_mm)
    voxel = nib.affines.apply_affine(np.linalg.inv(ct.affine), manual_ct)
    steps = np.ceil(3.0 * np.linalg.norm(np.linalg.inv(ct.affine)[:3, :3], axis=1)).astype(int)
    voxel_axes = [np.arange(max(0, int(np.floor(v)) - n), min(size, int(np.ceil(v)) + n + 1))
                  for v, n, size in zip(voxel, steps, ct.shape)]
    points = np.array(np.meshgrid(*voxel_axes, indexing="ij")).reshape(3, -1).T
    ct_world = nib.affines.apply_affine(ct.affine, points)
    t1_world = nib.affines.apply_affine(np.linalg.inv(T1_TO_CT), ct_world)
    distances = np.linalg.norm(t1_world - manual_t1_mm, axis=1)
    keep = distances <= 3
    intensities = data[tuple(points[keep].T)]
    at_peak = np.flatnonzero(intensities == np.max(intensities))
    chosen = at_peak[np.argmin(distances[keep][at_peak])]
    return t1_world[keep][chosen], int(intensities[chosen])


def test_mne_ecog_registration_vs_published_contacts(tmp_path, reader_cdp):
    upstream = Path(ROOT)
    for rel, expected in FILES.items():
        with (upstream / rel).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    case_dir = tmp_path / "public-ecog"
    case_dir.mkdir()
    fif = case_dir / "sample_ecog_ieeg.fif"
    shutil.copyfile(upstream / fif.name, fif)
    raw = mne.io.read_raw_fif(fif, verbose=False)
    manual = raw.get_montage()
    assert manual.get_positions()["coord_frame"] == "head"
    manual.apply_trans(mne.coreg.estimate_head_mri_t("sample_ecog", upstream))

    t1, ct = (nib.load(upstream / rel) for rel in ("sample_ecog/mri/T1.mgz", "sample_ecog_CT.mgz"))
    ct_data = np.asarray(ct.dataobj)
    for mgz, name in ((t1, "mri"), (ct, "ct")):
        nii = nib.Nifti1Image(np.asarray(mgz.dataobj), mgz.affine)
        nii.header.set_xyzt_units("mm")
        nii.set_qform(mgz.affine, code=0)
        nii.set_sform(mgz.affine, code=1)
        nib.save(nii, case_dir / f"{name}.nii")

    surface_to_scanner = t1.affine @ np.linalg.inv(t1.header.get_vox2ras_tkr())
    contacts = manual.get_positions()["ch_pos"]
    positions, peaks, intensities = {}, {}, {}
    for label, surface_m in contacts.items():
        world = nib.affines.apply_affine(surface_to_scanner, 1000 * surface_m)
        positions[label] = world.tolist()
        point, intensities[label] = _ct_landmark(ct, ct_data, world)
        peaks[label] = point.tolist()
    doc = {
        "schema_version": 1, "source": "MNE public ECoG tutorial, published contacts and registration",
        "reference": {"frame": "sample-T1", "axes": "RAS", "units": "mm", "template": False},
        "images": {
            "mri": {"path": "mri.nii", "frame": "sample-T1", "template": False},
            "ct": {"path": "ct.nii", "frame": "sample-CT", "template": False,
                   "to_reference": {"from_frame": "sample-CT", "to_frame": "sample-T1",
                                    "matrix": np.linalg.inv(T1_TO_CT).tolist(), "method": "MNE tutorial CT alignment"}},
        },
        "contacts": {"frame": "sample-T1", "units": "mm", "template": False, "positions": positions},
        "reference_contacts_mm": peaks, "reference_tolerance_mm": 2,
    }
    fif.with_suffix(".imaging.json").write_text(json.dumps(doc))
    ws = tmp_path / "ws"
    result = inspect_case(str(fif), modality="ieeg", workspace_dir=ws)
    case, rec = result["case"], result["recordings"][0]["recording"]
    store = WorkbenchStore(ws)
    info = register_imaging(store, case, rec)
    assert not info["synthetic"] and not info["reference"]["template"]
    assert len(positions) == len(raw.ch_names) == len(info["contacts"]) == 394
    rows = info["landmarks"]["rows"]
    assert all(c["channel"] == k and c["mri"]["inside"] and c["ct"]["inside"] for k, c in info["contacts"].items())
    for row in rows:
        label = row["contact"]
        np.testing.assert_allclose(row["error_mm"], np.linalg.norm(np.subtract(positions[label], peaks[label])), atol=1e-8)
        voxel = info["contacts"][label]["ct"]["voxel"]
        recovered_ct = nib.affines.apply_affine(ct.affine, voxel)
        np.testing.assert_allclose(recovered_ct, nib.affines.apply_affine(T1_TO_CT, positions[label]), atol=2e-4)
    if path := os.environ.get("BRAINLENS_MNE_QC_CSV"):
        with Path(path).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["contact", "MNE_R_mm", "MNE_A_mm", "MNE_S_mm", "CT_peak_R_mm", "CT_peak_A_mm",
                             "CT_peak_S_mm", "CT_peak_intensity", "peak_distance_mm", "engineering_flag"])
            for row in rows:
                k = row["contact"]
                writer.writerow([k, *positions[k], *peaks[k], intensities[k], row["error_mm"], row["status"]])
    errors = [r["error_mm"] for r in rows]
    print(f"MNE ECoG n={len(rows)}, median={np.median(errors):.3f}, p95={np.percentile(errors,95):.3f}, "
          f"max={max(errors):.3f} mm, >2 mm={info['landmarks']['failure_count']}")
    assert info["landmarks"]["failure_count"] == sum(e > 2 for e in errors)

    g10 = imaging_slices(store, case, rec, contact="G10", registration_id=info["registration_id"])
    assert {p["plane"] for p in g10["planes"]} == {"axial", "sagittal", "coronal"}
    assert g10["readouts"]["ct"]["intensity"] is not None
    cdp = reader_cdp
    origin = cdp.eval("location.origin")
    cdp.send("Page.navigate", {"url": f"{origin}/?case={case}&recording={rec}&view=overview"})
    _reader_wait(cdp, "document.querySelector('#imagingPanel') && !document.querySelector('#imagingPanel').hidden")
    cdp.eval("document.querySelector('#imagingPanel').open=true")
    _reader_wait(cdp, "document.querySelectorAll('#imagingPanel select option').length===394")
    cdp.eval("""(() => { const s=document.querySelector('#imagingPanel select');
        s.value='G10'; s.dispatchEvent(new Event('change')); })()""")
    _reader_wait(cdp, """document.querySelectorAll('#imagingPanel canvas').length===3 &&
        document.querySelector('#imagingPanel [role=status]').textContent.includes('G10 · RAS')""")
    cdp.eval("document.querySelectorAll('#imagingPanel button')[1].click()")
    _reader_wait(cdp, """performance.getEntriesByType('resource').some(r => {
        const url = new URL(r.name);
        return url.pathname === '/api/triad' && url.searchParams.get('channel') === 'G10';
    }) && window.readerFrame?.plotWidth > 0""")
