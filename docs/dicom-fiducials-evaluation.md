# DICOM export of contact points

A synthetic oblique CT slice and its Spatial Fiducials instance passed a file exchange evaluation. A DICOM export for a patient's navigation system still requires the original image identifiers, a verified transform into that patient frame, and an import check on the intended receiver. The registered NIfTI manifest currently supplies a named reference frame and transforms. A name such as `subject-T1` cannot establish the DICOM Frame of Reference UID.

| Fixture | Independent reader | Maximum position error | Above 0.01 mm | Invalid sources or template coordinates |
| --- | --- | ---: | ---: | ---: |
| Four CT markers, two left and two right | GDCM 3.2.6 | 1.78 × 10⁻¹⁵ mm | 0/4 | 4/4 rejected |

The CT contains four distinct marked pixels, unequal pixel spacing and oblique row and column directions. The writer receives known RAS-mm contact locations, changes the signs of the first two coordinates and stores one LPS-mm `POINT` per contact. The fiducial set carries the source Frame of Reference UID and references the source image. Its series reference identifies the original CT series and instance within the same study. The output has its own series and instance identifiers. [Spatial Fiducials IOD](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.40.3.html) · [Fiducial set and point attributes](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.21.2.html) · [Common Instance Reference Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.12.2.html)

GDCM independently reads both files, checks the image, series, study and frame references, and finds the expected marker at each CT pixel. It computes an expected patient-space position from the CT origin, direction cosines and pixel spacing, then measures its distance from the stored point. The writer rejects a source CT without a frame UID, a contact from a different frame, and a contact supplied with only a frame name. It also rejects explicitly template-space contacts carrying the source CT's own frame UID. An additional run with `dicom-validator` 0.9.0 and the 2025e DICOM edition reported zero IOD errors for the valid CT and Spatial Fiducials files. No navigation-system receiver participated in this evaluation. [Image position and orientation](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)

## Reproduce

From the repository root, run the following commands. The output directory must be new. Omitting `--output-dir` validates the files in a temporary directory and removes them when the check finishes.

```sh
uv run --no-project --with pydicom==3.0.2 --with python-gdcm==3.2.6 \
  python scripts/evaluate_dicom_fiducials.py --output-dir /tmp/brainlens-dicom-check
uvx --from dicom-validator==0.9.0 validate_iods --edition 2025e \
  /tmp/brainlens-dicom-check/contacts.dcm /tmp/brainlens-dicom-check/synthetic-ct.dcm
```
