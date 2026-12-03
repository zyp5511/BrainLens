# MRI/CT registration and contact detection evaluation

These engineering checks evaluate a rigid registration and an unseeded contact detector separately. The BrainLens Reader and case sheet use externally supplied coordinates.

## Protocol fixed before running

* **Rigid registration.** Estimate a six-parameter CT sampling transform from T1 and CT intensities alone. Begin at identity in physical space. First compare the estimate with a known rigid motion on an asymmetric multimodal phantom. Then compare the estimated T1→CT mapping with the published MNE tutorial mapping at all published contact positions. Report median, 95th percentile, maximum and count above 2 mm. The prespecified engineering checks are maximum 1 mm on the phantom and 95th percentile 2 mm on the public pair. A pass supports further offline evaluation. A failure keeps the externally supplied registration as the only supported registration. Agreement with the tutorial measures transform reproduction.
* **Unseeded detection.** Find 26-connected components at the public CT saturation value of 3071, keeping components of 0.3–100 mm³. Generate all centroids before loading contact coordinates. Use the published registration, independently of the registration fit above. Match the centroids one to one with published contacts within 2 mm, maximizing match count before minimizing distance. Report the matched count, missed contacts, unassigned candidates, and distance distribution. A sensitivity and apparent positive predictive value of at least 95% each on this case would justify testing the method on another cohort. A failure leaves labels and positions supplied externally. Unmatched components can include hardware absent from the montage.

The 1 mm and 2 mm tolerances and the 95% cutoffs apply to these engineering decisions only. Clinical use requires validation for the intended population and task.

## Results

| Method | Comparison | Median | 95th percentile | Maximum | Outside tolerance |
| --- | --- | ---: | ---: | ---: | ---: |
| Intensity-only rigid fit | Eight held-out phantom landmarks vs. known transform | 1.983 mm | 2.243 mm | 2.252 mm | 6/8 above 1 mm |
| Identity transform | Published MNE transform at 394 contact positions | 2.442 mm | 5.233 mm | 6.125 mm | — |
| Intensity-only rigid fit | Published MNE transform at the same positions | 2.392 mm | 3.812 mm | 4.561 mm | 243/394 above 2 mm |
| Unseeded CT detector | 109 matched candidates vs. manual contacts | 1.204 mm | 1.775 mm | 1.950 mm | 285/394 contacts unmatched |

The rigid fit missed both prespecified checks. Its human result measures disagreement with another registration at the contact positions. The unseeded detector found 363 candidates, of which 109 matched a published contact (30.0%) and 254 remained unassigned. It recovered 27.7% of the 394 contacts. The matched-only distance distribution excludes the 285 misses. Based on these results, BrainLens continues to use external registrations and electrode labels for review. [Per-contact distances and misses](imaging-method-contact-errors.tsv)

Ten pairs of channel labels in the published montage share coordinates exactly (DC11 through DC20 coincide with ID1 through ID10 in order). As a secondary check, one-to-one matching over the 384 distinct physical positions recovered 109 sites (28.4%). The release decision is the same under either denominator. The saturation threshold is specific to this CT acquisition.

The fixed MRI and moving CT retain their native voxel spacing, direction and origin. The optimizer receives physical LPS millimetres. For evaluation, the published head-frame montage is transformed to FreeSurfer surface RAS, converted from metres to millimetres, and mapped through the T1 header into scanner RAS. Separately, the published reference maps scanner T1 RAS into scanner CT RAS. The fixed-to-moving convention is the same for the two transforms. Registration estimation and CT candidate generation finish before the montage is read. [MNE tutorial with reference transform](https://github.com/mne-tools/mne-python/blob/70fdd8972ffd2dfaaaa9d2a1efa6f0621ec4e61b/tutorials/clinical/10_ieeg_localize.py#L354-L375) · [SimpleITK transform convention](https://simpleitk.readthedocs.io/en/master/registrationOverview.html)

## Reproduce

Download the four files listed in the script from the pinned MNE dataset, preserving directory structure. The script checks each input's SHA-256. Running it saves one row per contact and prints the aggregate results. The dependencies are for this evaluation only. [Pinned data](https://github.com/mne-tools/mne-misc-data/tree/d8ceb830cf0b05191dbde118e05f39a410567a8b/ecog) · [Evaluation script](../scripts/evaluate_image_methods.py)

```sh
uv run --python 3.12 --no-project --with SimpleITK==2.5.8 --with mne==1.13.2 \
  --with nibabel==5.5.0 --with numpy==2.5.5 --with scipy==1.18.1 \
  scripts/evaluate_image_methods.py /path/to/ecog imaging-contact-errors.tsv
```
