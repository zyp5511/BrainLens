# BrainLens

**Review EEG and SEEG with your own AI agent.** Ask a question from the waveform reader. Your agent can follow it across recordings, bring the original tracings back to the screen, and prepare an editable case presentation.

<a name="conference-demo"></a>

> “I’m taking this patient to epilepsy conference tomorrow. What should we put up on the screen, and what do we still need to settle?”

https://github.com/user-attachments/assets/6e7f3f78-eeed-4435-8ed3-f4b3723b86cf

**Tomorrow’s epilepsy conference** · 1 min 24 s · English audio and captions. [Download the video](docs/demo/readme/brainlens.mp4?raw=true) · [Download the case packet](docs/demo/readme/conference-packet.zip?raw=true) · [Try the sample recording](#quick-start)

<a name="why-brainlens"></a>

## Inside the Workbench

**[Overview](docs/images/workbench-overview.png)** shows where to start. Follow seizure annotations across 42 scalp EEG files in the CHB-MIT example, or separate local HFO candidates from detections that occurred together across electrode shafts.

**[Waveform Reader](docs/images/workbench-reader.png)** opens the selected channel and time window. Change the montage, compare a candidate with quiet activity at the same scale, or ask your agent a question with the recording and interval attached.

**[3D & Report](docs/images/workbench-sheet.png)** connects each contact on the electrode map to its waveform. Carry reviewed intervals, signal quality and each reader’s judgment into the case discussion.

<p>
  <a href="docs/images/workbench-overview.png"><img src="docs/images/workbench-overview.png" width="410" alt="Overview grouping HUP134 detections by synchrony and comparing local candidates across recordings" /></a>
  <a href="docs/images/workbench-sheet.png"><img src="docs/images/workbench-sheet.png" width="410" alt="3D &amp; Report showing the same case on a template electrode map alongside its discussion sheet" /></a>
</p>

In the five-minute HUP134 recording above, 1,147 of 1,150 HFO detections fell in five synchronous groups. Three local candidates remained for review. The electrode map uses template coordinates.

<a name="try-asking-your-agent"></a>

## From a question to a reviewed case

In the demo, the physician asks for help preparing a conference. The open Reader is on LB10 between seizures. Codex picks up the question there, checks the other recordings for the same patient, and comes back with two items for the meeting.

| What the team will discuss | What the agent prepares |
| --- | --- |
| **What changes during the seizure?** | LC7 and LC8 on the same 30-second time axis. The timing analysis marks them 4.75 and 20.75 seconds after the annotated onset. The team can inspect both traces before interpreting the 16-second difference. |
| **Which finding still needs a second read?** | In the first interictal recording, 1,147 of 1,150 detections fall in five multi-shaft groups. The three remaining marks occur within 32.3 ms. Both local marks in the second recording are on LB10. Its saved review in the first recording stays **Uncertain**. |

The physician chooses to open the meeting with the seizure traces and leave LB10 as a question. The agent exports an offline case sheet and 24 editable PowerPoint slides. In the final shot, a link in the case sheet reopens the original LC7 tracing at **124.750 s** in the recording workspace.

<p>
  <a href="docs/demo/readme/seizure-traces.png"><img src="docs/demo/readme/seizure-traces.png" width="410" alt="Acquired LC7 and LC8 seizure tracings displayed together from 117 to 147 seconds" /></a>
  <a href="docs/demo/readme/conference-slide.png"><img src="docs/demo/readme/conference-slide.png" width="410" alt="Exported PowerPoint slide asking the team to compare LC7 and LC8 and independently review LB10" /></a>
</p>

[Open the conference packet](docs/demo/readme/conference-packet.zip?raw=true) · [Case notes, data credits and English captions](docs/demo/readme/README.md)

For a study across patients, save a reviewed run’s analysis settings as a group protocol and batch it across a cohort. For an independent second read, freeze an event set, collect separate ratings and inspect the cases where readers disagree. [Reader agreement](docs/reader-agreement.md)

<a name="quick-start-claude-code--codex--cursor--antigravity"></a>

## Quick Start

BrainLens runs locally with Python 3.11–3.13. To try the bundled synthetic SEEG recording, paste this into **Claude Code, Codex, Cursor or Antigravity**:

```text
Clone https://github.com/zyp5511/BrainLens and install ./workbench.
Install the agent skill from skills/brainlens/SKILL.md and connect the
brainlens-mcp server to ./workbench_results. Open inputs/synthetic_seeg.edf
in the local workbench and show me the acquired waveform.
```

<details>
<summary><strong>Install manually and connect your MCP client</strong></summary>

```bash
# 1) Clone & install BrainLens (Python 3.11–3.13)
git clone https://github.com/zyp5511/BrainLens.git
cd BrainLens
pip install ./workbench

# 2) Install the neurophysiology review skill (auto-detects Claude Code, Codex, Cursor, Antigravity)
npx skills add zyp5511/BrainLens

# 3) Register the 7-tool MCP server in your agent
claude mcp add brainlens -- brainlens-mcp --workspace ./workbench_results   # Claude Code
# Codex loads .codex/config.toml when this checkout is trusted.
cp .mcp.json.example .mcp.json                                              # Antigravity / Cursor / generic MCP
```

In a trusted Codex checkout, the project launcher binds to `workbench_results` at the repository root. Set `BRAINLENS_WORKSPACE` to use the same results directory as a separately launched Workbench. Start a fresh Codex session after changing its MCP configuration.

In the Reader, **Ask agent** queues the question with the displayed recording, channel and time window. **Agent listening** means a consumer is waiting for questions in this case. If a question stays queued, use **Copy for agent** on that question and paste the request into the connected chat. Its reply appears under the original question.

</details>

To browse the sample, the base installation is enough. For automatic HFO detection or ONNX scoring, add the optional PyHFO engine. [Detection setup](#pyhfo-detection-and-classification)

<details>
<summary><strong>Example agent requests</strong></summary>

- *"Inspect `inputs/synthetic_seeg.edf`, run screening, and open the top focal candidate in the waveform reader."*
- *"Screen `inputs/HUP134`, separate focal HFOs from widespread multi-shaft bursts, and check whether the leading contact is consistent across `run-01` and `run-02`."*
- *"Create a sensitivity branch excluding `0–60 s`, compare rank shifts against `baseline`, and export an MDT Case Discussion Sheet."*

> Without PyHFO installed, signal inspection, full QC, Pro Waveform Viewer, Triad verification, and case sheets work immediately with `--no-detector` (`detector_enabled=False`).

</details>

<a name="two-ways-to-use-brainlens"></a>
<details>
<summary><strong>Compare this repository with BrainLens Desktop</strong></summary>

| | **BrainLens** (this repository) | **BrainLens Desktop** |
| --- | --- | --- |
| Agent | Your own agent over MCP: **Claude Code**, **Codex**, **Cursor** or **Antigravity** | Built into the app; add a model API key in its settings |
| Runs as | Python package with a local browser workbench and the `brainlens-mcp` server | Electron desktop app |
| Best for | Co-reviewing a case with the agent you already use, through to MDT case sheets and slides | A standalone review app with the agent inside |
| Engine | PyHFO 4 (optional `brainlens[pyhfo]` extra) | PyHFO 4, bundled |
| Get it | [Quick Start](#quick-start-claude-code--codex--cursor--antigravity) below | [roychowdhuryresearch/BrainLens-Desktop](https://github.com/roychowdhuryresearch/BrainLens-Desktop) |

</details>

<a name="7-orthogonal-mcp-tools"></a>

## Agent tools

Connect one MCP server, `brainlens-mcp`, to the client you already use. Its seven tools share the same local workspace as the Reader. The accompanying skill describes how to interpret signal quality, reference, sampling limits and reviewer attribution. [Agent skill](skills/brainlens/SKILL.md)

<details>
<summary><strong>Show the seven MCP tools</strong></summary>

| Tool | Purpose |
| :--- | :--- |
| `inspect_case` | Discover workspace cases/inputs, PyHFO engine health, recording headers, shafts, 3D coordinates, and per-recording provenance; import external anatomy sidecars (with source & patient-native flag) for registered cases. |
| `analyze_case` | Run full-coverage QC, zero-phase SOS prep, PyHFO detection (`STE`/`MNI`/`HIL`), cross-shaft synchrony stratification, and optional ONNX scoring with immutable stage caching. |
| `query_evidence` | Retrieve focal vs burst rankings, symmetric branch sensitivity diffs, unpooled cross-recording concordance, quiet control windows, overlay concordance, cohort summaries, per-contact evidence maps (descriptive convergence), ictal EI (`epileptogenicity`), reader agreement over frozen review sets, waveform similarity searches (`similar_waveforms`), per-channel trend overviews (`trends`) and the admission timeline across files (`timeline`). |
| `render_evidence_card` | Export publication-grade 3-panel Clinical Triad PNGs (`top_focal`, `top_burst`, `control`, or explicit `ev_XXXX`), 2-panel 3D/Axial SEEG spatial figures, per-contact evidence-map heatmaps, and ictal EI figures. |
| `open_workbench` | Launch/focus the local Workbench UI, navigate open tabs via SSE, read/resolve clinician annotations on the MDT Case Sheet, or wait in Co-Review standby (`wait_action`). |
| `record_judgment` | Persist deduplicated, role-attributed verdicts (`clinician` / `researcher` / `engineering_rehearsal` / `agent`), clips, clinical questions, source-cited external SOZ/Resected overlays, and external anatomy labels. |
| `export_or_protocol` | Export per-run MDT Case Discussion Sheets (HTML/PDF), MDT slide decks (PPTX), offline MDT case packages, BIDS `*_events.tsv`, or annotated EDF+ and CSV for EEG readers — with optional de-identification (`deidentify` / `pseudonym`) for sharing. Save Group Protocols, run Multi-Patient Cohorts, freeze review sets, and export reader-agreement reports. |

</details>

## Documentation

**Read recordings** · [Large files and admission timelines](docs/long-recordings.md) · [Native vendor formats](docs/vendor-formats.md) · [Reader controls and calibration](docs/reader-conventions.md) · [Synchronized video](docs/video-sync.md)

**Review evidence** · [HFO, IED and ictal evidence maps](docs/evidence-map.md) · [MRI and CT views](docs/imaging.md) · [Anatomical labels](docs/anatomy-labels.md) · [Independent reader agreement](docs/reader-agreement.md) · [Case slides and offline packages](docs/mdt-slides.md)

**Run BrainLens** · [Local, Docker and offline installation](docs/deployment.md) · [Display language](docs/i18n.md) · [Release history](CHANGELOG.md)

<a name="supported-formats--signal-guardrails"></a>
<details>
<summary><strong>Supported formats, references and signal limits</strong></summary>

| Capability | Behavior |
| :--- | :--- |
| **Recording formats** | `.edf`, `.bdf`, `.fif` / `.fif.gz`, BrainVision (`.vhdr`/`.eeg`/`.vmrk`), and BIDS iEEG/EEG directories with `*_channels.tsv` & `*_brainlens.json` (legacy `*_braintoolkit.json` supported). |
| **Vendor recordings** | Opened natively with companion files bound into integrity checks: Nihon Kohden (`.EEG`), Persyst (`.lay`), EEGLAB (`.set`), Neuroscan (`.cnt`), Compumedics Curry 7/8, GDF and Nicolet (`.data`); Micromed (`.TRC`) with `pip install "brainlens[micromed]"`. Natus/XLTEK: export EDF+ from NeuroWorks. See [`docs/vendor-formats.md`](docs/vendor-formats.md). |
| **Long and discontinuous recordings** | Multi-gigabyte files are hashed once and read by window; EDF+D / BDF+D gaps are kept in true time and never bridged by filters or detectors. A trend overview, an admission timeline across files and multi-segment analysis help you choose what to review. See [`docs/long-recordings.md`](docs/long-recordings.md). |
| **Fast Ripple (`250–450 Hz`) physics** | Enabled only when both recording Nyquist (`0.92 × fs/2`) **and** documented hardware lowpass support `≥265 Hz` (`fs ≥ 577 Hz`); honestly reported unavailable otherwise. |
| **ONNX `eHFO` (`model_e`) physics** | Requires `[10, 500] Hz` spectrogram support (`fs ≥ 2000 Hz`). At `1024 Hz`, `artifact` and `spike` run normally while `ehfo` is explicitly reported as `unavailable` (`null`, never `0`). |
| **Reference & ranking honesty** | Guards against double-differencing already-bipolar recordings; excludes 0-event channels from top rankings; never pools rates across separate recordings. |
| **Role & provenance separation** | Clinician verdicts, researcher notes, rehearsal clicks, and AI agent assessments are tracked separately; per-recording provenance is never cross-contaminated across datasets. |

</details>

<a name="pyhfo-detection-and-classification"></a>
<details>
<summary><strong>PyHFO detection and classification</strong></summary>

PyHFO 4.x is the PyHFO team's packaged engine. BrainLens detects it in the active interpreter and runs it in a separate process. To install detection and prepare all three ONNX classifiers in the active BrainLens environment, run this once with network access.

```bash
pip install "brainlens[pyhfo]" && brainlens configure-engine --fetch-models
```

If you obtained the PyHFO 4 wheel separately, install it from the repository root with `pip install "./workbench[pyhfo]" /path/to/pyhfo-4.0.0-py3-none-any.whl`, then run `brainlens configure-engine --fetch-models`. The [source-checkout instructions](#advanced--manual-setup) cover the pinned upstream alternative.

The fetch command uses PyHFO's registry to verify the pinned model and spec files. Detection works without classifier weights. After fetching, `brainlens inspect "*"` shows the engine mode, version and available models. Analysis workers use the cache offline. To select a separate PyHFO 4.x environment, use `brainlens configure-engine --python /path/to/venv/bin/python --fetch-models`.

</details>

<a name="advanced--manual-setup"></a>
<details>
<summary><strong>Advanced / legacy PyHFO source checkout</strong></summary>

<br />

For deployments using the legacy source layout, pin the upstream checkout to commit `c1c7d3fec990e8661604080664766dc1297cbfdc` and register its interpreter and model directory.

```bash
# 1) Clone pinned upstream PyHFO
git clone https://github.com/roychowdhuryresearch/pyHFO.git ~/pyHFO
git -C ~/pyHFO checkout c1c7d3fec990e8661604080664766dc1297cbfdc

# 2) Create a dedicated Python 3.12 engine virtualenv
python3.12 -m venv ~/pyhfo-venv
~/pyhfo-venv/bin/pip install \
  "HFODetector>=0.0.23,<0.1" "mne>=1.7,<2" "numpy>=1.26,<2" "scipy>=1.11,<2" \
  "pandas>=2,<3" "p_tqdm>=1.4,<2" "onnxruntime>=1.18,<2" "matplotlib>=3.8,<4" "openpyxl>=3.1,<4"

# 3) (Optional) Download pinned ONNX classifier weights (artifact, spike, eHFO)
mkdir -p ~/pyhfo-onnx-models/{model_a,model_s,model_e}
curl -fsSL "https://huggingface.co/roychowdhuryresearch/HFO-artifact/resolve/7f95298b60deff4aae8b1ddfe64acda32a1c1fa7/model.onnx" -o ~/pyhfo-onnx-models/model_a/model.onnx
curl -fsSL "https://huggingface.co/roychowdhuryresearch/HFO-artifact/resolve/7f95298b60deff4aae8b1ddfe64acda32a1c1fa7/model.spec.json" -o ~/pyhfo-onnx-models/model_a/model.spec.json
curl -fsSL "https://huggingface.co/roychowdhuryresearch/HFO-spkHFO/resolve/de371a79569e81921e0174a4e440df2383dfdb8b/model.onnx" -o ~/pyhfo-onnx-models/model_s/model.onnx
curl -fsSL "https://huggingface.co/roychowdhuryresearch/HFO-spkHFO/resolve/de371a79569e81921e0174a4e440df2383dfdb8b/model.spec.json" -o ~/pyhfo-onnx-models/model_s/model.spec.json
curl -fsSL "https://huggingface.co/roychowdhuryresearch/HFO-eHFO/resolve/2e59449dd81f588bf1a49bde647cd0e6d1db0a8c/model.onnx" -o ~/pyhfo-onnx-models/model_e/model.onnx
curl -fsSL "https://huggingface.co/roychowdhuryresearch/HFO-eHFO/resolve/2e59449dd81f588bf1a49bde647cd0e6d1db0a8c/model.spec.json" -o ~/pyhfo-onnx-models/model_e/model.spec.json

# 4) Register engine in ~/.brainlens/engine.json (or via BRAINLENS_PYHFO_* env vars)
brainlens configure-engine \
  --source ~/pyHFO \
  --python ~/pyhfo-venv/bin/python \
  --model-cache ~/pyhfo-onnx-models

# 5) Verify live engine import probe
brainlens inspect "*"
```

For CI / containers, set `BRAINLENS_PYHFO_SOURCE`, `BRAINLENS_PYHFO_PYTHON`, and `BRAINLENS_PYHFO_MODEL_CACHE`.

</details>

<details>
<summary><strong>Standalone CLI Reference &amp; Workspace Layout</strong></summary>

<br />

```bash
# Launch the interactive local Workbench UI
brainlens-workbench

# Inspect recordings, registered cases, and engine health
brainlens inspect "*"

# Run baseline screening (add --no-detector without PyHFO, or --classifier for ONNX)
brainlens analyze inputs/synthetic_seeg.edf --run-name baseline

# Sensitivity branch: excluded spans are masked before zero-phase filtering, so QC, prep & detection rerun
brainlens analyze HUP134/run-01 --run-name excl_0s_60s --exclude-interval 0:60

# Downstream-only branch (e.g. ONNX scoring) reuses the cached QC, prep & detection stages
brainlens analyze HUP134/run-02 --run-name onnx_clf --classifier

# Compare runs, render a Clinical Triad card, or export MDT Case Sheet / BIDS TSV
brainlens query HUP134 --mode compare_runs --recording run-01 --run-a baseline --run-b excl_0s_60s
brainlens card HUP134 --recording run-02 --channel LB10 --event top_focal
brainlens export HUP134 --primary-run baseline
brainlens export-bids HUP134 --recording run-02 --run-name baseline
brainlens export-edf HUP134 --recording run-02 --run-name baseline
```

**Export EDF+ for EEG reader** in the MDT Case Sheet pane exports the selected recording and run. The clinical copy preserves the original EDF patient and recording fields, date, time, channel calibration, and annotations. BrainLens verifies every digital sample before publishing the copy.

Select **De-identify for sharing** to export an EDF/CSV, BIDS events, or MDT case sheet for collaborators. Shared files use the label `shared` or a pseudonym you supply, such as `P001`. Multiple recordings receive separate numbered labels. Sharing masks native header identity and replaces the EDF start date while keeping the time of day. BIDS and sidecar-declared participant IDs stay visible. The equivalent CLI options are `--deidentify --pseudonym P001` on `export-edf`, `export-bids`, and `export`. Local review retains clinical provenance. MCP responses mask native header identity in both modes.

For every supported input format, `export-edf` writes an annotation CSV and a provenance JSON. It also writes a signal copy for continuous EDF and EDF+C inputs. Use `--only-confirmed` to filter HFO events to those confirmed by a clinician. Burst episodes remain available as context. Add `--exclude-bursts` to omit both widespread HFOs and burst episodes.

The default workspace is `./workbench_results` (override via `--workspace` or `BRAINLENS_WORKSPACE`).

```text
workbench_results/
├── cases/<case>/
│   ├── case.json
│   ├── judgments.jsonl                   # Append-only, role-attributed verdicts & notes
│   ├── clinical_overlay.json             # Optional source-cited external SOZ / Resected labels
│   ├── cards/*.png                       # Clinical Triad & 3D Spatial PNGs
│   ├── exports/                          # MDT sheets, BIDS events, EDF+ copies & annotation CSV/JSON
│   └── recordings/<rec>/
│       ├── recording.json                # Verified units, shafts, coordinates & provenance
│       ├── _stage_cache/{qc,prepare,detect}/
│       └── runs/<run_name>/
│           ├── channel_rates.csv         # Direct Pandas / R / MATLAB import
│           ├── epoch_rates.csv
│           ├── events.csv
│           └── generations/<gen_id>/     # Immutable MVCC snapshot
├── cohorts/<cohort>/cohort_{summary,channels}.csv
└── protocols/<protocol>.json
```

</details>

<details>
<summary><strong>Included Datasets, Security Model &amp; Backward Compatibility</strong></summary>

<br />

**Included Datasets & Provenance**
- `inputs/synthetic_seeg.edf` (`940 KB`, CC0, bundled) — 6-channel `2000 Hz` synthetic engineering recording for deterministic Ripple, Fast-Ripple, bipolar, and 3-stage ONNX verification.
- `inputs/HUP134/` (sidecars, fsaverage coordinates & `PROVENANCE.json` bundled) — Public CC0 clinical SEEG (`sub-HUP134`, OpenNeuro [`ds004100`](https://openneuro.org/datasets/ds004100) v1.1.3, `1024 Hz`, 83 SEEG + 2 EKG). Raw `.edf` binaries (`~50 MB` each) are excluded via `.gitignore`.
- `inputs/ZurichHFO/` (sidecars, published bipolar pairs, `.vhdr`/`.vmrk` & `PROVENANCE.json` bundled) — Public CC0 iEEG (`sub-01`, OpenNeuro [`ds003498`](https://openneuro.org/datasets/ds003498), `2000 Hz` BrainVision). Raw `.eeg` binary (`114 MB`) is excluded via `.gitignore`.

**Security & Scale Guidance**
- **Single-user loopback (`127.0.0.1`)**: Mutating `POST` routes require a per-session CSRF token (`X-BrainLens-Token`), while read-only `GET` endpoints on loopback are unauthenticated—do not expose the workbench port to a network or run on an untrusted multi-user host.
- **Untrusted workspace protection**: Workspace-local `<workspace>/engine.json` files are ignored unless `BRAINLENS_ALLOW_WORKSPACE_ENGINE=1` is explicitly set; exported MDT case sheets are signed against an out-of-workspace HMAC-SHA256 trust store (`~/.brainlens/`).
- **Interactive file size guidance**: Because the Waveform Reader performs SHA-256 source integrity verification around disk reads, interactive browsing is tuned for review segments **≤ ~1 GB per recording**.
- **Legacy compatibility**: Existing `BTK_*` / `BRAINTOOLKIT_*` environment variables, `~/.braintoolkit/engine.json`, `*_braintoolkit.json` sidecars, and `X-BTK-Token` headers remain supported as fallbacks.

</details>

## Clinical Scope & License

> **Research & Clinical Decision-Support Scope**: BrainLens is **not a medical device** and does not establish seizure onset zones (SOZ) or surgical resection boundaries. All automated counts and classifier scores require visual verification alongside ictal EEG, MRI/PET anatomy, neuropsychology, and electrode coverage by qualified clinicians.

Released under the [MIT License](LICENSE). Bundled example fixtures retain their documented CC0 dedications.
