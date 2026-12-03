# MDT presentation export

Open a registered case with a saved analysis, go to **Case Sheet**, and select **MDT slides** beside the BIDS and EDF exports. When the background job finishes, select **Download MDT slides**. The presentation uses the active primary run, comparison run, discussion questions and review evidence. Text, tables and speaker notes are editable in PowerPoint. Evidence figures are embedded PNGs.

## Identity and sharing

The default deck keeps local case and recording names and participant identity for in-hospital discussion. Select **De-identify for sharing** to mask native header identity and use a pseudonym. The default pseudonym is `shared`. For multiple recordings a pseudonym such as `P001` produces recording labels `P001-01`, `P001-02` in the same order as the case sheet. The case-sheet disclosure rules also apply to figure labels, external anatomy and overlay sources, clinical questions, reader names, notes and the export filename. Explicitly declared public participant labels follow those same rules.

Both versions are written to the case's `exports/` directory. The local filename is `<case>_<run>_mdt_slides.pptx`. The sharing filename is `<pseudonym>_<run>_mdt_slides.shared.pptx`, with the disclosure filter applied to the run label. A repeat export replaces the same file only after the new deck is complete.

## Evidence in the deck

When a reader reviews a morphology match, the Case Sheet, editable deck and offline package retain the Pearson score and the template used for that particular decision. Each template has its own recording label, channel, reference and time window. In the local Case Sheet or the offline package, **Open template** reopens the matching source when its recording and montage can still be verified. Reviewing the same target against two templates keeps both scores with the corresponding reader decisions.

- The standalone Case Sheet and PowerPoint include each recording's saved MRI/CT registration and latest cached ictal recruitment analysis when available. The imaging section shows paired axial contact crops, coordinate frame, units, image digests and landmark error statistics. Recruitment times include the selected seizure onset, acquired reference and measured channel times. Registering images or selecting a different saved EI result invalidates the prior local sheet for display. The ZIP also identifies recordings that have no saved imaging or EI.
- If a registered source image becomes unavailable or its SHA-256 changes, the local sheet cache expires. Fresh standalone exports identify the unavailable imaging and retain independently verified evidence, including saved EI. Restore or re-register the images to export a ZIP that includes the registration.
- The title gives the analysis date and clinical scope. The discussion summary identifies the focal leader and widespread-burst fraction for each recording, with pairwise top-five overlap and branch sensitivity when available. Each recording retains its own rates and denominators.
- A spatial projection appears when mapped coordinates are available. Template coordinates carry the non-patient-native warning. The leading focal contacts table shows up to five channels per recording, their rates and separate confirm, artifact and uncertain tallies for clinicians, researchers, engineering rehearsal and agents. External SOZ and resection tags retain their source. External anatomy labels identify their source, atlas and patient-native status.
- Each selected Clinical Triad has a slide with the recording, run, channel, window, peak frequency when available and role-specific verdicts. Selection starts with reviewed intervals and clips, then focal examples and a widespread-burst example. The budget reserves room for a candidate-free control when one is available, except when a single card is used for an explicitly reviewed interval. A budget of zero omits triads.
- A cached evidence map for the primary run appears with its descriptive convergence caveat. Export does not compute a map or ictal EI. Inter-rater agreement appears for human reader pairs with shared primary-run events, separately for each recording, with shared event count, agreement and Cohen’s κ with 95% CI when estimable.
- QC, coverage, reference and spatial limitations precede per-recording provenance, fingerprint, BrainLens version and analysis generation IDs. Speaker notes contain the supporting numbers. The deck is a snapshot of the saved evidence at export.

## CLI, MCP and HTTP

```sh
brainlens export-slides CASE --primary-run baseline
brainlens export-slides CASE --primary-run baseline --comparison-run sensitivity \
  --question "Which focal contacts recur across recordings?" --max-cards 6 \
  --deidentify --pseudonym P001
```

A supplied question is saved with the case's open discussion questions, as for case-sheet export. Omitting the comparison run uses the case-sheet default. The Python entry point is `brainlens.export_mdt_slides`. It takes `clinical_question`, `deidentify=False`, `pseudonym=None` and `max_cards=6`, and returns the local slide path, slide and image counts, run names, case label and warnings.

Use the existing MCP tool `export_or_protocol(action="export_mdt_slides", case="CASE", primary_run="baseline", deidentify=True, pseudonym="P001")`. For loopback HTTP clients, send the same fields (without `action`) in an authenticated JSON `POST /api/export-slides`. The response is HTTP 202 with a `job_id`. Poll `GET /api/jobs/<job_id>` until the job completes, then download the PPTX attachment from `result.download_url`.

Export requires `python-pptx>=1.0,<2`. BrainLens loads this dependency when slide export starts.

## Offline MDT package

Extract the package and open `index.html` in a browser. The HTML includes the selected waveforms and available spatial projection as embedded images. Open `slides.pptx` in PowerPoint to edit text, tables and speaker notes. Both files capture the same case revision and work offline.

The package includes a table of reviewed morphology matches and manually marked intervals. Each row identifies its recording, channel, time interval, reference and channel space, with the latest verdict for each named reader. The result can retain disagreements. The slide deck also lists these intervals. A positive figure budget prioritizes reviewed intervals, with a candidate-free control when the budget permits. The detector candidate counts and blind-review sample still come from the saved analysis.

Package export defaults to de-identification. The archive is written to the case's `exports/` directory as `<pseudonym>_<run>_mdt_package.shared.zip`. Choosing an identified export produces `<case>_<run>_mdt_package.local.zip` for local discussion. BrainLens publishes the archive after both documents are complete and the saved evidence revision has been checked.

The optional “Open original waveforms” links work on the exporting machine with the same workspace open. Each link contains a randomised lookup token and item number. The workbench verifies the original recording and the applicable saved analysis before opening Reader at the selected interval. A measured EI recruitment time links to a single instant on the original acquisition channel, including when the export contains zero waveform cards. The acquired reference label comes from the recording and can be unknown. Surface-coordinate provenance is also available in the Case Sheet, editable slides and package when the recording declares it. The archive includes no raw recording files, local filesystem links or executable scripts.

In Python, call `brainlens.mdt_package.export_mdt_package(case, workspace_dir=workspace, pseudonym="P001")`. It returns `package_path`, the displayed case label, the disclosure mode, recording/card/slide counts and export warnings. Use `workbench_port` when the originating server uses a loopback port other than 8765.

The **Share MDT ZIP** button always creates a de-identified package. The optional pseudonym field is available when **De-identify for sharing** is selected. With a registered MRI/CT pair, the package gives the coordinate frame, axes and units, template status, volume dimensions and shortened SHA-256 digests, landmark error statistics, and one contact-centred axial detail per modality. It selects an in-bounds reviewed contact first. It includes previously measured recruitment times for each recording with its seizure onset and acquired reference. Absent registrations and absent cached analyses are labelled separately.

```sh
brainlens export-package CASE --pseudonym P001
brainlens export-package CASE --identified-local --workbench-port 8765
```

The MCP action is `export_or_protocol(action="export_mdt_package", case="CASE", pseudonym="P001")`. Use `identified_local=True` for an identified MCP package. An authenticated `POST /api/export-package` accepts the same export fields and returns a job ID. Poll `GET /api/jobs/<job_id>` and download the ZIP from `result.download_url`. The local Reader links in a web export use the actual port that handled the request.
