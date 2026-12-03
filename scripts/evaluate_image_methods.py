"""Evaluate two offline imaging methods on the pinned, public MNE ECoG example."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


FILES = {
    "sample_ecog/mri/T1.mgz": "3feb26485214f2de66247d9817252eaece1b2cb4ba563ebf120b39e5ed787451",
    "sample_ecog_CT.mgz": "3203c874e8b57eb2da66a7f949d2c4b1ef48813f6699b7a14bf04af63cadf528",
    "sample_ecog_ieeg.fif": "81a917ded01065e39cae74476edffdf9b0a73213da9487800aeaaa38d0fc5f36",
    "sample_ecog/mri/transforms/talairach.xfm": "152226fcfd60a41f1676c548f1ae86ec3dcbbc38c39458246781e4f36ccf285b",
}
# Published fixed T1 to moving CT sampling transform, in scanner RAS mm.
REFERENCE = np.array([
    [.99982382, -.00414586, -.01830679, .15413965],
    [.00549597, .99721885, .07432601, -1.54316131],
    [.01794773, -.07441352, .99706595, -1.84162514],
    [0., 0., 0., 1.],
])
RAS_TO_LPS = np.diag([-1., -1., 1., 1.])


def itk_image(volume):
    image = sitk.GetImageFromArray(np.asarray(volume.dataobj, dtype=np.float32).T)
    affine = RAS_TO_LPS @ volume.affine
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    image.SetSpacing(spacing.tolist())
    image.SetOrigin(affine[:3, 3].tolist())
    image.SetDirection((affine[:3, :3] / spacing).ravel().tolist())
    return image


def register(t1, ct):
    transform = sitk.Euler3DTransform()
    transform.SetCenter(t1.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in t1.GetSize()]))
    fit = sitk.ImageRegistrationMethod()
    fit.SetNumberOfThreads(1)
    fit.SetMetricAsMattesMutualInformation(48)
    fit.SetMetricSamplingStrategy(fit.REGULAR)
    fit.SetMetricSamplingPercentage(.15, 613)
    fit.SetInterpolator(sitk.sitkLinear)
    fit.SetShrinkFactorsPerLevel([4, 2, 1])
    fit.SetSmoothingSigmasPerLevel([2, 1, 0])
    fit.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    fit.SetOptimizerAsRegularStepGradientDescent(1.0, 0.01, 180, gradientMagnitudeTolerance=1e-6)
    fit.SetOptimizerScalesFromPhysicalShift()
    fit.SetInitialTransform(transform)
    return fit.Execute(t1, ct)


def distances(transform, points, reference):
    sampled = np.array([transform.TransformPoint(point.tolist()) for point in points])
    return np.linalg.norm(sampled - reference, axis=1)


def stats(errors):
    if not len(errors):
        return {"count": 0, "median_mm": None, "p95_mm": None, "max_mm": None}
    return dict(count=len(errors), median_mm=float(np.median(errors)),
                p95_mm=float(np.percentile(errors, 95)), max_mm=float(np.max(errors)))


def phantom_check():
    # Shapes share boundaries between modalities, but tissue intensities differ.
    z, y, x = np.ogrid[:80, :80, :80]
    tissue = np.zeros((80, 80, 80), np.uint8)
    for label, (cx, cy, cz, rx, ry, rz) in enumerate([
        (38, 42, 39, 30, 26, 32), (38, 42, 39, 27, 23, 29), (27, 36, 48, 8, 6, 10),
        (47, 48, 29, 11, 5, 7), (35, 49, 57, 7, 9, 5), (52, 33, 43, 4, 8, 9)
    ], 1):
        tissue[((x - cx)/rx)**2 + ((y - cy)/ry)**2 + ((z - cz)/rz)**2 <= 1] = label
    t1 = sitk.GetImageFromArray(np.float32([0, 20, 100, 65, 145, 200, 40])[tissue])
    aligned_ct = sitk.GetImageFromArray(np.float32([-900, 800, 40, 0, 120, 75, 200])[tissue])
    truth = sitk.Euler3DTransform()
    truth.SetCenter((39., 39., 39.))
    truth.SetRotation(*np.deg2rad([3., -4., 5.]))
    truth.SetTranslation((4., -3., 2.))
    moving = sitk.Resample(aligned_ct, t1, truth.GetInverse(), sitk.sitkLinear, -900.)
    landmarks = np.array([(x, y, z) for x in (24., 54.) for y in (26., 54.) for z in (24., 56.)])
    expected = np.array([truth.TransformPoint(p.tolist()) for p in landmarks])
    errors = distances(register(t1, moving), landmarks, expected)
    return {**stats(errors), "above_1mm": int(np.sum(errors > 1))}


def detect(ct):
    voxels = np.asarray(ct.dataobj)
    labels, _ = ndimage.label(voxels == 3071, structure=np.ones((3, 3, 3), bool))
    counts = np.bincount(labels.ravel())
    voxel_mm3 = abs(np.linalg.det(ct.affine[:3, :3]))
    centres = []
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        if not .3 <= counts[label] * voxel_mm3 <= 100:
            continue
        local = np.argwhere(labels[box] == label)
        index = local.mean(axis=0) + [axis.start for axis in box]
        centres.append(nib.affines.apply_affine(ct.affine, index))
    return np.reshape(centres, (-1, 3))


def match_one_to_one(references, candidates, gate_mm):
    distance = cdist(references, candidates)
    n = len(references)
    # One private dummy per reference. Losing one feasible match costs more
    # than the sum of all feasible distances, so cardinality takes priority.
    missing = (n + 1) * gate_mm
    costs = np.full((n, len(candidates) + n), 2 * missing)
    costs[:, :len(candidates)] = np.where(distance <= gate_mm, distance, 2 * missing)
    costs[np.arange(n), len(candidates) + np.arange(n)] = missing
    rows, assigned = linear_sum_assignment(costs)
    picked = assigned < len(candidates)
    result = np.full(n, np.nan)
    result[rows[picked]] = distance[rows[picked], assigned[picked]]
    return result


def evaluate(root, output):
    for filename, digest in FILES.items():
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected upstream file: {filename}")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    phantom = phantom_check()
    t1 = nib.load(root / "sample_ecog/mri/T1.mgz")
    ct = nib.load(root / "sample_ecog_CT.mgz")
    estimate = register(itk_image(t1), itk_image(ct))
    candidates = detect(ct)

    # Load the manual evaluation targets only after both computations finish.
    raw = mne.io.read_raw_fif(root / "sample_ecog_ieeg.fif", verbose=False)
    montage = raw.get_montage()
    montage.apply_trans(mne.coreg.estimate_head_mri_t("sample_ecog", root))
    positions = montage.get_positions()
    if positions["coord_frame"] != "mri":
        raise ValueError("Expected FreeSurfer MRI surface RAS contact coordinates.")
    names = list(positions["ch_pos"])
    surface_mm = np.array(list(positions["ch_pos"].values())) * 1000
    t1_ras = nib.affines.apply_affine(t1.affine @ np.linalg.inv(t1.header.get_vox2ras_tkr()), surface_mm)
    ct_ras = nib.affines.apply_affine(REFERENCE, t1_ras)
    t1_lps = nib.affines.apply_affine(RAS_TO_LPS, t1_ras)
    ct_lps = nib.affines.apply_affine(RAS_TO_LPS, ct_ras)
    reg_err = distances(estimate, t1_lps, ct_lps)
    identity_err = np.linalg.norm(t1_lps - ct_lps, axis=1)
    det_err = match_one_to_one(ct_ras, candidates, 2.)
    matched = np.isfinite(det_err)
    # The published montage assigns two labels to some identical positions.
    sites = np.unique(ct_ras, axis=0)
    matched_sites = np.isfinite(match_one_to_one(sites, candidates, 2.)).sum()
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["contact", "registration_disagreement_mm", "detection_status", "matched_centroid_error_mm"])
        for name, reg, det in zip(names, reg_err, det_err):
            writer.writerow([name, f"{reg:.4f}", "matched" if np.isfinite(det) else "missed",
                             f"{det:.4f}" if np.isfinite(det) else "NA"])
    return {
        "phantom_registration": phantom, "human_identity": stats(identity_err),
        "human_registration": {**stats(reg_err), "above_2mm": int(np.sum(reg_err > 2))},
        "human_detection": {**stats(det_err[matched]), "references": len(names), "candidates": len(candidates),
                            "missed": int(np.sum(~matched)), "unassigned": int(len(candidates) - matched.sum()),
                            "distinct_reference_sites": len(sites), "matched_distinct_sites": int(matched_sites)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mne_ecog", type=Path)
    parser.add_argument("contact_table", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.mne_ecog, args.contact_table), indent=2))
