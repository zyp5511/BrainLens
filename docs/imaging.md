# Registered MRI/CT slices

In the local workbench, open **MRI / CT and implanted contacts**. Select a mapped contact to inspect the same RAS-mm location on axial, coronal and sagittal slices of both volumes. The crosshair marks that coordinate. Use the CT opacity control, click a slice or focus a slice and use arrow keys to move the crosshair. **Open waveform** selects the corresponding acquisition channel when its mapping is unambiguous. The contact checks list per-contact reference error in millimetres, missing contacts and points outside either image.

From the repository root, install the optional image reader with `pip install './workbench[imaging]'`. The input is an externally registered pair of three-dimensional NIfTI volumes. Name the manifest after the recording (for example, `run-01.edf` → `run-01.imaging.json`). Keep the two volumes beside the manifest or inside a subdirectory of it and choose **Load local registration**. Point the application at a template only when every spatial source is explicitly declared as template data. The MRI grid sets the field of view.

```json
{
  "schema_version": 1,
  "source": "External T1 / postoperative CT registration, revision 1; reviewed contacts from implantation table",
  "reference": {"frame": "subject-T1", "axes": "RAS", "units": "mm", "template": false},
  "images": {
    "mri": {"path": "anat/T1.nii.gz", "frame": "subject-T1", "template": false},
    "ct": {"path": "anat/CT-in-T1.nii.gz", "frame": "subject-T1", "template": false, "window": [0, 1500]}
  },
  "contacts": {
    "frame": "subject-T1", "units": "mm", "template": false,
    "positions": {"LA1": [-23, 8, -10], "LA2": [-25, 9, -9]}
  },
  "reference_contacts_mm": {"LA1": [-23, 8.5, -10]}
}
```

**Frames and units.** RAS means increasing coordinates point right, anterior and superior. Image voxel indices use zero-based voxel *centres*. NIfTI sform or qform determines the voxel-to-world mapping; if both are coded and differ, specify `"affine": "sform"` or `"qform"` for that image from the registration provenance. An image with unspecified spatial units needs a documented `spatial_unit` such as `"mm"`; conflicting units raise an error. Each volume may include its expected `sha256`. Optional top-level `participant_id` and `recording_fingerprint` are checked against the recording.

**Different source frames.** Put a `to_reference` object in the corresponding image or contacts entry. Its 4×4 homogeneous affine maps a source point in RAS mm to reference RAS mm using column vectors. It requires `from_frame`, `to_frame`, `matrix` and `method`. Raw contact positions may use m, cm or mm and are converted to mm before the affine. A different frame requires a documented transform. For an LPS contact table, declare `axes: LPS` in the contacts object. The loader converts left/posterior to right/anterior before the registration transform. RAS is the default. For another head-coordinate convention, first convert it to an identified frame using the acquisition provenance. Marking two different scanner spaces with identical names defeats the check. The workbench does not estimate a transformation.

**Existing electrode data.** Omitting `contacts` uses the registered recording's spatial positions, frame, units and template status. In this case use top-level `contact_to_reference` if the frames differ. A recording sidecar can also declare a surface frame and a contact-to-surface transform. The imaging panel and MDT exports show the source and destination frames and units, template status and supplied matrix even when no MRI/CT has been registered. The matrix maps contact coordinates to the surface named in the sidecar. Volume overlays use the separately registered volume transforms.

**Checks and provenance.** `reference_contacts_mm` allows an independent reference reader or a known phantom to supply point coordinates in the final RAS-mm frame. Error is the Euclidean distance between the imported contact and its reference. A point outside either volume or a reference without an imported contact counts as a failure. If the protocol specifies a tolerance in advance, set top-level `reference_tolerance_mm`; errors exceeding this value also count as failures. A contact without a manual reference is labelled individually. An in-bounds contact alone does not establish registration accuracy. Volume fingerprints, voxel-to-reference matrices, reference and source space, units and landmark rows are available at `/api/imaging`. The local registration binds to the current recording fingerprint and image SHA-256. A changed volume requires reimport, and a slice request names the registration ID it is meant to render. Images use linear interpolation in world space; outside coordinates and missing intensities are transparent.

The workbench uses externally registered volumes. The engineering evaluation reports rigid registration and blind contact-detection results separately. A synthetic DICOM Spatial Fiducials file was checked by independent readback. Import into a clinical navigation system and clinical localization accuracy remain unverified. [Registration and detection evaluation](imaging-method-evaluation.md) · [DICOM Spatial Fiducials evaluation](dicom-fiducials-evaluation.md)

## Validation

The affine phantom has anisotropic voxels, different MRI and CT axis orders, a reversed left/right axis and a known CT translation. The two in-bounds landmarks measured 0.50 mm and 0.00 mm against their supplied coordinates. The deliberately missing contact and the out-of-image point produced two failure rows. A browser test checks both sides of the volume, keyboard movement of the crosshair and invalidation after a source image changes.

For the public MNE ECoG case, the matched T1, postoperative CT and published montage contain 320 ECoG and 74 sEEG contacts. The test converts the original head-frame contacts to FreeSurfer surface RAS using the same subject-specific head→MRI transform as the tutorial, then to scanner RAS through the T1 header. It applies the inverse of the tutorial's T1→CT sampling matrix to express the original CT in T1 space. All four upstream files are checked by SHA-256. [Public MNE data](https://github.com/mne-tools/mne-misc-data/tree/d8ceb830cf0b05191dbde118e05f39a410567a8b/ecog) · [MNE localization tutorial and CT affine](https://github.com/mne-tools/mne-python/blob/70fdd8972ffd2dfaaaa9d2a1efa6f0621ec4e61b/tutorials/clinical/10_ieeg_localize.py#L354-L375)

The independent image check searches native CT voxel centres within a 3 mm radius of each published contact and takes the closest centre among voxels at the local maximum. All 394 neighbourhoods reached the same CT ceiling of 3071. The resulting distance measures proximity to saturated CT signal. Neighbouring hardware or metal artifacts can contribute. The search uses the published location as its starting point and supplies no estimate of blind clinical localization accuracy.

| Contacts mapped to acquisition channels | Inside both volumes | Median distance | 95th percentile | Maximum | Above 2 mm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 394/394 | 394/394 | 0.415 mm | 0.843 mm | 1.501 mm (AD1) | 0/394 |

In Chrome, selecting G10 displayed all three slices at (34.48, 6.39, 45.56) mm and opened the G10 waveform. This sample recording contains 0.706 s of signal. To reproduce the image and browser checks, place the four files under the same relative paths as the upstream `ecog/` directory, install the imaging extra, and run the command below from the repository root with Chrome available. The CSV includes both points, CT intensity, distance and tolerance status for every contact.

```bash
BRAINLENS_MNE_ECOG=/path/to/ecog BRAINLENS_MNE_QC_CSV="$PWD/mne-ecog-qc.csv" \
  python -m pytest -qs workbench/tests/test_imaging_mne.py
```

<details>
<summary>Per-contact distance to the closest CT maximum (mm)</summary>

| Contact | mm | Contact | mm | Contact | mm | Contact | mm |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| AD1 | 1.501 | AD2 | 0.843 | AD3 | 0.793 | AD4 | 0.621 |
| AD5 | 0.603 | AD6 | 0.606 | AD7 | 0.969 | AD8 | 0.435 |
| AD9 | 0.359 | AD10 | 0.365 | DC1 | 0.581 | DC2 | 0.873 |
| DC3 | 0.122 | DC4 | 0.534 | DC5 | 0.552 | DC6 | 0.431 |
| DC7 | 0.825 | DC8 | 0.306 | DC9 | 0.828 | DC10 | 0.211 |
| DC11 | 0.463 | DC12 | 0.425 | DC13 | 0.475 | DC14 | 0.567 |
| DC15 | 0.664 | DC16 | 0.844 | DC17 | 0.246 | DC18 | 0.118 |
| DC19 | 0.233 | DC20 | 0.205 | FP1 | 0.533 | FP2 | 0.472 |
| FP3 | 0.296 | FP4 | 0.243 | FP5 | 0.531 | FP6 | 0.088 |
| G1 | 0.662 | G2 | 0.364 | G3 | 0.240 | G4 | 0.326 |
| G5 | 0.210 | G6 | 0.319 | G7 | 0.180 | G8 | 0.316 |
| G9 | 0.364 | G10 | 0.304 | G11 | 0.165 | G12 | 0.486 |
| G13 | 0.507 | G14 | 0.502 | G15 | 0.587 | G16 | 0.607 |
| G17 | 0.313 | G18 | 0.469 | G19 | 0.345 | G20 | 0.112 |
| G21 | 0.526 | G22 | 0.502 | G23 | 0.667 | G24 | 0.296 |
| G25 | 0.271 | G26 | 0.385 | G27 | 0.635 | G28 | 0.608 |
| G29 | 0.567 | G30 | 0.271 | G31 | 0.369 | G32 | 0.523 |
| G33 | 0.302 | G34 | 0.269 | G35 | 0.332 | G36 | 0.530 |
| G37 | 0.581 | G38 | 0.581 | G39 | 0.240 | G40 | 0.635 |
| G41 | 0.354 | G42 | 0.507 | G43 | 0.412 | G44 | 0.519 |
| G45 | 0.529 | G46 | 0.216 | G47 | 0.288 | G48 | 0.397 |
| G49 | 0.562 | G50 | 0.274 | G51 | 0.294 | G52 | 0.389 |
| G53 | 0.336 | G54 | 0.431 | G55 | 0.545 | G56 | 0.632 |
| G57 | 0.516 | G58 | 0.376 | G59 | 0.653 | G60 | 0.546 |
| G61 | 0.403 | G62 | 0.633 | G63 | 0.190 | G64 | 0.460 |
| G65 | 0.307 | G66 | 0.561 | G67 | 0.237 | G68 | 0.210 |
| G69 | 0.413 | G70 | 0.322 | G71 | 0.580 | G72 | 0.343 |
| G73 | 0.358 | G74 | 0.265 | G75 | 0.306 | G76 | 0.470 |
| G77 | 0.628 | G78 | 0.390 | G79 | 0.288 | G80 | 0.229 |
| G81 | 0.155 | G82 | 0.633 | G83 | 0.387 | G84 | 0.495 |
| G85 | 0.322 | G86 | 0.467 | G87 | 0.481 | G88 | 0.117 |
| G89 | 0.266 | G90 | 0.293 | G91 | 0.138 | G92 | 0.286 |
| G93 | 0.228 | G94 | 0.607 | G95 | 0.373 | G96 | 0.536 |
| G97 | 0.521 | G98 | 0.499 | G99 | 0.369 | G100 | 0.535 |
| G101 | 0.402 | G102 | 0.626 | G103 | 0.284 | G104 | 0.238 |
| G105 | 0.537 | G106 | 0.437 | G107 | 0.442 | G108 | 0.128 |
| G109 | 0.206 | G110 | 0.226 | G111 | 0.274 | G112 | 0.208 |
| G113 | 0.512 | G114 | 0.456 | G115 | 0.249 | G116 | 0.218 |
| G117 | 0.336 | G118 | 0.195 | G119 | 0.409 | G120 | 0.812 |
| G121 | 0.612 | G122 | 0.340 | G123 | 0.583 | G124 | 0.458 |
| G125 | 0.601 | G126 | 0.547 | G127 | 0.626 | G128 | 0.455 |
| G129 | 0.159 | G130 | 0.131 | G131 | 0.352 | G132 | 0.529 |
| G133 | 0.134 | G134 | 0.308 | G135 | 0.165 | G136 | 0.478 |
| G137 | 0.539 | G138 | 0.512 | G139 | 0.956 | G140 | 0.620 |
| G141 | 0.504 | G142 | 0.404 | G143 | 0.248 | G144 | 0.665 |
| G145 | 0.604 | G146 | 0.291 | G147 | 0.178 | G148 | 0.457 |
| G149 | 0.350 | G150 | 0.575 | G151 | 0.427 | G152 | 0.194 |
| G153 | 0.441 | G154 | 0.372 | G155 | 0.270 | G156 | 0.323 |
| G157 | 0.683 | G158 | 0.698 | G159 | 0.218 | G160 | 0.270 |
| G161 | 0.423 | G162 | 0.347 | G163 | 0.265 | G164 | 0.631 |
| G165 | 0.248 | G166 | 0.240 | G167 | 0.187 | G168 | 0.565 |
| G169 | 0.356 | G170 | 0.310 | G171 | 0.279 | G172 | 0.304 |
| G173 | 0.142 | G174 | 0.297 | G175 | 0.106 | G176 | 0.242 |
| G177 | 0.219 | G178 | 0.677 | G179 | 0.429 | G180 | 0.878 |
| G181 | 0.336 | G182 | 0.423 | G183 | 0.239 | G184 | 0.243 |
| G185 | 0.337 | G186 | 0.504 | G187 | 0.441 | G188 | 0.485 |
| G189 | 0.459 | G190 | 0.255 | G191 | 0.579 | G192 | 0.188 |
| G193 | 0.395 | G194 | 0.447 | G195 | 0.759 | G196 | 0.487 |
| G197 | 0.689 | G198 | 0.691 | G199 | 0.278 | G200 | 0.482 |
| G201 | 0.440 | G202 | 0.287 | G203 | 0.317 | G204 | 0.215 |
| G205 | 0.311 | G206 | 0.594 | G207 | 0.614 | G208 | 0.522 |
| G209 | 0.598 | G210 | 0.541 | G211 | 0.531 | G212 | 0.356 |
| G213 | 0.315 | G214 | 0.276 | G215 | 0.168 | G216 | 0.512 |
| G217 | 0.635 | G218 | 0.308 | G219 | 0.351 | G220 | 0.088 |
| G221 | 0.569 | G222 | 0.162 | G223 | 0.381 | G224 | 0.228 |
| G225 | 0.595 | G226 | 0.532 | G227 | 0.606 | G228 | 0.634 |
| G229 | 0.588 | G230 | 0.325 | G231 | 0.418 | G232 | 0.251 |
| G233 | 0.486 | G234 | 0.530 | G235 | 0.685 | G236 | 0.503 |
| G237 | 0.459 | G238 | 0.170 | G239 | 0.309 | G240 | 0.370 |
| G241 | 0.213 | G242 | 0.384 | G243 | 0.436 | G244 | 0.192 |
| G245 | 0.403 | G246 | 0.652 | G247 | 0.465 | G248 | 0.377 |
| G249 | 0.239 | G250 | 0.314 | G251 | 0.185 | G252 | 0.274 |
| G253 | 0.579 | G254 | 0.338 | G255 | 0.214 | G256 | 0.519 |
| HD1 | 0.930 | HD2 | 0.409 | HD3 | 1.003 | HD4 | 0.548 |
| HD5 | 1.067 | HD6 | 0.581 | HD7 | 1.011 | HD8 | 0.624 |
| HD9 | 0.331 | HD10 | 1.040 | ID1 | 0.463 | ID2 | 0.425 |
| ID3 | 0.475 | ID4 | 0.567 | ID5 | 0.664 | ID6 | 0.844 |
| ID7 | 0.246 | ID8 | 0.118 | ID9 | 0.233 | ID10 | 0.205 |
| LT1 | 0.378 | LT2 | 0.861 | LT3 | 0.314 | LT4 | 0.555 |
| LT5 | 0.544 | LT6 | 0.305 | MST1 | 0.366 | MST2 | 0.337 |
| MST3 | 0.729 | MST4 | 0.919 | OFMG1 | 0.298 | OFMG2 | 0.235 |
| OFMG3 | 0.441 | OFMG4 | 0.672 | OFMG5 | 0.570 | OFMG6 | 0.710 |
| OFMG7 | 0.265 | OFMG8 | 0.244 | OFMG9 | 1.115 | OFMG10 | 0.411 |
| OFMG11 | 0.677 | OFMG12 | 0.273 | OFMG13 | 0.155 | OFMG14 | 0.580 |
| OFMG15 | 0.178 | OFMG16 | 0.129 | OFMG17 | 0.335 | OFMG18 | 0.392 |
| OFMG19 | 0.337 | OFMG20 | 0.289 | OFMG21 | 0.225 | OFMG22 | 0.240 |
| OFMG23 | 0.442 | OFMG24 | 0.711 | OFMG25 | 0.274 | OFMG26 | 0.254 |
| OFMG27 | 0.253 | OFMG28 | 0.332 | OFMG29 | 0.514 | OFMG30 | 0.435 |
| OFMG31 | 0.510 | OFMG32 | 0.715 | OFMG33 | 0.723 | OFMG34 | 0.136 |
| OFMG35 | 0.579 | OFMG36 | 0.559 | OFMG37 | 0.497 | OFMG38 | 0.397 |
| OFMG39 | 0.403 | OFMG40 | 0.885 | OFMG41 | 0.254 | OFMG42 | 0.368 |
| OFMG43 | 0.245 | OFMG44 | 0.543 | OFMG45 | 0.424 | OFMG46 | 0.713 |
| OFMG47 | 1.243 | OFMG48 | 0.780 | OFMG49 | 0.509 | OFMG50 | 0.498 |
| OFMG51 | 0.649 | OFMG52 | 0.399 | OFMG53 | 0.353 | OFMG54 | 0.386 |
| OFMG55 | 0.408 | OFMG56 | 0.367 | OFMG57 | 0.770 | OFMG58 | 0.232 |
| OFMG59 | 0.545 | OFMG60 | 0.205 | OFMG61 | 0.749 | OFMG62 | 0.661 |
| OFMG63 | 0.280 | OFMG64 | 1.204 | PST1 | 0.479 | PST2 | 0.899 |
| PST3 | 0.930 | PST4 | 0.178 | TP1 | 0.417 | TP2 | 0.599 |
| TP3 | 0.426 | TP4 | 0.502 |  |  |  |  |

</details>
