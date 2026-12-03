"""Focused real-API and JS UI tests for exact-label filtering and occurrence navigation."""

from __future__ import annotations

import http.client
import json
import subprocess
from pathlib import Path

import edfio
import numpy as np
import pytest

from brainlens.io_readers import inspect_case
from brainlens.review_annotations import create_review_annotation
from brainlens.storage import WorkbenchStore
from brainlens.workbench_http import WorkbenchHTTPServer


def _write_edf(
    path: Path,
    *,
    labels: tuple[str, ...] = ("LA1", "LA2", "LB1"),
    sfreq: float = 200.0,
    duration_seconds: int = 30,
    annotations: list[edfio.EdfAnnotation] | None = None,
    seed: int = 17,
) -> Path:
    rng = np.random.default_rng(seed)
    n_samples = int(sfreq * duration_seconds)
    signals = [
        edfio.EdfSignal(
            rng.normal(0.0, 20.0, n_samples),
            sampling_frequency=sfreq,
            label=lbl,
            physical_dimension="uV",
        )
        for lbl in labels
    ]
    edf = edfio.Edf(signals, annotations=annotations or [])
    edf.write(path)
    path.with_suffix(".json").write_text(
        json.dumps({"synthetic": True, "reference": "common"}),
        encoding="utf-8",
    )
    return path


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store = WorkbenchStore(tmp_path / "store")

    # Case 1: rec_a (with acquisition markers + interleaved local annotations), rec_b, rec_empty
    src1 = tmp_path / "CaseAlpha"
    src1.mkdir()
    _write_edf(
        src1 / "rec_a.edf",
        labels=("LA1", "LA2", "LB1"),
        duration_seconds=30,
        annotations=[
            edfio.EdfAnnotation(11.0, 0.5, "stim"),
            edfio.EdfAnnotation(3.0, 0.0, "stim"),
            edfio.EdfAnnotation(19.0, 1.0, "acq_only"),
        ],
        seed=1,
    )
    _write_edf(
        src1 / "rec_b.edf",
        labels=("RC1", "RC2"),
        duration_seconds=20,
        annotations=[edfio.EdfAnnotation(4.5, 0.0, "rec_b_marker")],
        seed=2,
    )
    _write_edf(
        src1 / "rec_empty.edf",
        labels=("E1", "E2"),
        duration_seconds=15,
        annotations=[],
        seed=3,
    )
    case_a = inspect_case(str(src1), workspace_dir=store.root)["case"]

    # Case 2: distinct case for case-switch reset testing
    src2 = tmp_path / "CaseBeta"
    src2.mkdir()
    _write_edf(
        src2 / "rec_c.edf",
        labels=("C1", "C2"),
        duration_seconds=20,
        annotations=[edfio.EdfAnnotation(6.0, 0.0, "beta_marker")],
        seed=4,
    )
    case_b = inspect_case(str(src2), workspace_dir=store.root)["case"]

    rec_a = store.load_recording(case_a, "rec_a")
    rec_b = store.load_recording(case_a, "rec_b")
    rec_empty = store.load_recording(case_a, "rec_empty")
    rec_c = store.load_recording(case_b, "rec_c")

    # Seed 5 local "stim" annotations interleaved with 3 local "artifact" annotations,
    # inserted out of time order and including two "stim" items at the exact same onset (10.0s).
    seed_rows = [
        (16.0, 0.5, "stim", "LB1"),
        (4.0, 1.0, "artifact", "LA1"),
        (10.0, 0.5, "stim", "LA2"),
        (1.5, 0.0, "stim", "LA1"),
        (12.0, 0.25, "artifact", None),
        (10.0, 0.0, "stim", "LA1"),
        (22.0, 0.0, "stim", None),
        (20.0, 0.5, "artifact", "LB1"),
    ]
    for onset, duration, label, channel in seed_rows:
        create_review_annotation(
            store,
            case_a,
            "rec_a",
            onset=onset,
            duration=duration,
            trial_type=label,
            channel=channel,
            expected_fingerprint=rec_a.fingerprint,
        )

    # Seed 1 local annotation on rec_b
    create_review_annotation(
        store,
        case_a,
        "rec_b",
        onset=7.0,
        duration=0.0,
        trial_type="rec_b_local",
        channel="RC1",
        expected_fingerprint=rec_b.fingerprint,
    )

    return store, {
        "case_a": case_a,
        "case_b": case_b,
        "rec_a": {"recording": "rec_a", "fingerprint": rec_a.fingerprint, "channels": [{"id": c.id, "name": c.name} for c in rec_a.channels]},
        "rec_b": {"recording": "rec_b", "fingerprint": rec_b.fingerprint, "channels": [{"id": c.id, "name": c.name} for c in rec_b.channels]},
        "rec_empty": {"recording": "rec_empty", "fingerprint": rec_empty.fingerprint, "channels": [{"id": c.id, "name": c.name} for c in rec_empty.channels]},
        "rec_c": {"recording": "rec_c", "fingerprint": rec_c.fingerprint, "channels": [{"id": c.id, "name": c.name} for c in rec_c.channels]},
    }


def test_label_navigation_markup_lives_in_annotation_panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, _ = _setup_workspace(tmp_path, monkeypatch)
    srv = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    srv.start()
    try:
        con = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
        try:
            con.request("GET", "/")
            resp = con.getresponse()
            html = resp.read().decode("utf-8")
            assert resp.status == 200
        finally:
            con.close()

        panel_start = html.index('id="reviewAnnotationsPanel"')
        panel_end = html.index("</details>", panel_start)
        panel_html = html[panel_start:panel_end]
        for token in (
            'id="annLabelNav"',
            'id="annLabelFilter"',
            'id="annLabelPrevBtn"',
            'id="annLabelPos"',
            'id="annLabelNextBtn"',
            'id="annNewBtn"',
            'id="annImportBtn"',
            'id="annExportBtn"',
            'id="annForm"',
            'id="annList"',
        ):
            assert token in panel_html, f"Expected {token} inside #reviewAnnotationsPanel"

        # Ensure label navigation controls are not duplicated in overview
        overview_html = html[:panel_start]
        assert 'id="annLabelNav"' not in overview_html
        assert 'id="annLabelFilter"' not in overview_html
    finally:
        srv.stop()


def test_label_navigation_end_to_end_real_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run real review_annotations.js in Node against the live WorkbenchHTTPServer."""
    store, meta = _setup_workspace(tmp_path, monkeypatch)
    srv = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    srv.start()
    js_path = Path(__file__).resolve().parents[1] / "src" / "brainlens" / "assets" / "review_annotations.js"
    config = {
        "baseUrl": f"http://127.0.0.1:{srv.port}",
        "token": srv.auth_token,
        "meta": meta,
    }

    node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const jsPath = process.argv[1];
const cfg = JSON.parse(process.argv[2]);

function makeEl(tag = "div", id = "") {
  const attrs = {};
  const el = {
    tagName: String(tag).toUpperCase(),
    id,
    hidden: false,
    open: false,
    disabled: false,
    value: "",
    textContent: "",
    className: "",
    title: "",
    style: {},
    dataset: {},
    files: [],
    children: [],
    listeners: {},
    attrs,
    replaceChildren(...nodes) { this.children = nodes; },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children || []) {
          if (sel === "button" && c.tagName === "BUTTON") out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    },
    async dispatch(ev, evtObj = {}) {
      if (ev === "click" && this.disabled) return;
      for (const fn of this.listeners[ev] || []) {
        await fn({ preventDefault() {}, target: this, ...evtObj });
      }
    },
    focus() {},
    click() {},
    remove() {},
  };
  return el;
}

const ids = [
  "reviewAnnotationsPanel","reviewAnnCount","annStatus","annForm","annLabelInput",
  "annOnsetInput","annDurationInput","annChannelSelect","annSaveBtn","annCancelBtn",
  "annNewBtn","annImportBtn","annExportBtn","annImportFile","annImportBox",
  "annImportText","annChooseFileBtn","annImportSubmitBtn","annImportCancelBtn",
  "annExportLinkWrap","annList",
  "annLabelNav","annLabelFilter","annLabelPrevBtn","annLabelPos","annLabelNextBtn",
];
const els = Object.fromEntries(ids.map(id => [id, makeEl(id.includes("Btn") ? "button" : id.includes("Select") || id.includes("Filter") ? "select" : "div", id)]));

const globalKeyListeners = [];
const sandbox = {
  window: {
    brainlensI18n: { language: "en" },
    addEventListener(ev, fn) { if (ev === "keydown" || ev === "keyup") globalKeyListeners.push(ev); },
  },
  Option: function(text, value) { const o = makeEl("option"); o.textContent = text; o.value = value; return o; },
  document: {
    getElementById: id => els[id] || null,
    createElement: tag => makeEl(tag),
    body: makeEl("body", "body"),
    addEventListener(ev, fn) { if (ev === "keydown" || ev === "keyup") globalKeyListeners.push(ev); },
  },
};
vm.runInNewContext(fs.readFileSync(jsPath, "utf8"), sandbox);

// Real HTTP client against live WorkbenchHTTPServer
async function getJSON(path, params = {}) {
  const url = new URL(path, cfg.baseUrl);
  for (const [k, v] of Object.entries(params)) {
    if (v != null) url.searchParams.set(k, String(v));
  }
  const resp = await fetch(url, { headers: { Origin: cfg.baseUrl } });
  const body = await resp.json();
  if (!resp.ok) throw new Error(body.message || `HTTP ${resp.status}`);
  return body;
}
async function postJSON(path, payload) {
  const url = new URL(path, cfg.baseUrl);
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      Origin: cfg.baseUrl,
      "Content-Type": "application/json",
      "X-BrainLens-Token": cfg.token,
    },
    body: JSON.stringify(payload),
  });
  const body = await resp.json();
  if (!resp.ok) throw new Error(body.message || `HTTP ${resp.status}`);
  return body;
}

const jumps = [];
let activeCtx = {
  case: cfg.meta.case_a,
  recording: cfg.meta.rec_a.recording,
  fingerprint: cfg.meta.rec_a.fingerprint,
  channels: cfg.meta.rec_a.channels,
};

const api = sandbox.window.createReviewAnnotations({
  getJSON,
  postJSON,
  t: (k, p = {}) => k.replace(/\{(\w+)\}/g, (_, n) => String(p[n])),
  context: () => activeCtx,
  selection: () => null,
  jump: (time, channel) => {
    // Mirrors app.js: jumpFromNavigation(st.recording, time, channel, Boolean(channel))
    jumps.push({
      recording: activeCtx?.recording || null,
      time,
      channel,
      sourceSignal: Boolean(channel),
    });
  },
  onChange: () => {},
});

// Verify no global keyboard shortcut hijack was registered
assert.strictEqual(globalKeyListeners.length, 0, "Must not register global keyboard shortcuts");

(async () => {
  // 1) Initial load of rec_a (5 local stim interleaved with 3 local artifact + 2 source stim + 1 source acq_only)
  await api.sync();
  assert.strictEqual(els.reviewAnnotationsPanel.hidden, false);
  assert.strictEqual(els.annLabelFilter.disabled, false);
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);
  assert.strictEqual(els.annLabelPos.textContent, "—");
  assert.strictEqual(jumps.length, 0);

  const optionTexts = els.annLabelFilter.children.map(o => o.textContent);
  assert.deepStrictEqual(optionTexts, [
    "All labels",
    "Local · artifact (3)",
    "Local · stim (5)",
    "Source · acq_only (1)",
    "Source · stim (2)",
  ]);

  // 2) Select Local · stim (5): opens 1/5 immediately and jumps to earliest stim
  const localStimKey = JSON.stringify(["local", "stim"]);
  els.annLabelFilter.value = localStimKey;
  await els.annLabelFilter.dispatch("change");

  assert.strictEqual(els.annLabelPos.textContent, "1 / 5");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, false);

  // Filtered list shows only the 5 local stim items, retaining Edit & Delete buttons
  const stimRows = els.annList.children.filter(el => el.className.includes("review-ann-item"));
  assert.strictEqual(stimRows.length, 5);
  assert.strictEqual(stimRows[0].dataset.active, "true");
  assert.strictEqual(stimRows[0].children[0].getAttribute("aria-current"), "true");
  const rowButtons = stimRows[0].querySelectorAll("button").map(b => b.textContent);
  assert(rowButtons.includes("Edit") && rowButtons.includes("Delete"), "Must retain Edit/Delete controls");

  // 3) +4 Next clicks -> ends at 5/5 with Next disabled, deterministic order incl. same timestamp 10.0s
  for (let step = 0; step < 4; step++) {
    await els.annLabelNextBtn.dispatch("click");
  }
  assert.strictEqual(els.annLabelPos.textContent, "5 / 5");
  assert.strictEqual(els.annLabelPrevBtn.disabled, false);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);

  // Exact jump sequence: 1.5 (LA1) -> 10.0 dur 0 (LA1) -> 10.0 dur 0.5 (LA2) -> 16.0 (LB1) -> 22.0 (null)
  assert.deepStrictEqual(jumps, [
    { recording: "rec_a", time: 1.5, channel: "LA1", sourceSignal: true },
    { recording: "rec_a", time: 10, channel: "LA1", sourceSignal: true },
    { recording: "rec_a", time: 10, channel: "LA2", sourceSignal: true },
    { recording: "rec_a", time: 16, channel: "LB1", sourceSignal: true },
    { recording: "rec_a", time: 22, channel: null, sourceSignal: false },
  ]);

  // Extra Next at 5/5 is disabled / no-op
  await els.annLabelNextBtn.dispatch("click");
  assert.strictEqual(jumps.length, 5);

  // Prev steps back to 4/5 and re-enables Next
  await els.annLabelPrevBtn.dispatch("click");
  assert.strictEqual(els.annLabelPos.textContent, "4 / 5");
  assert.strictEqual(els.annLabelNextBtn.disabled, false);
  assert.deepStrictEqual(jumps[jumps.length - 1], { recording: "rec_a", time: 16, channel: "LB1", sourceSignal: true });

  // 4) Select Source · stim (2): distinct state from Local · stim
  const sourceStimKey = JSON.stringify(["source", "stim"]);
  els.annLabelFilter.value = sourceStimKey;
  await els.annLabelFilter.dispatch("change");
  assert.strictEqual(els.annLabelPos.textContent, "1 / 2");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, false);
  assert.deepStrictEqual(jumps[jumps.length - 1], { recording: "rec_a", time: 3, channel: null, sourceSignal: false });
  await els.annLabelNextBtn.dispatch("click");
  assert.strictEqual(els.annLabelPos.textContent, "2 / 2");
  assert.strictEqual(els.annLabelNextBtn.disabled, true);
  assert.deepStrictEqual(jumps[jumps.length - 1], { recording: "rec_a", time: 11, channel: null, sourceSignal: false });

  // 5) Bilingual ZH switch preserves group & position without extra jump, updates labels & ARIA
  const jumpCountBeforeLang = jumps.length;
  sandbox.window.brainlensI18n.language = "zh-CN";
  api.renderLanguage();
  assert.strictEqual(jumps.length, jumpCountBeforeLang);
  assert.strictEqual(els.annLabelPos.textContent, "2 / 2");
  assert.strictEqual(els.annLabelPrevBtn.getAttribute("aria-label"), "上一处");
  assert.strictEqual(els.annLabelNextBtn.getAttribute("aria-label"), "下一处");
  assert.strictEqual(els.annLabelNav.getAttribute("aria-label"), "按标签导航");
  assert.strictEqual(els.annLabelPos.getAttribute("aria-label"), "第 2 / 2 处");
  assert(els.annLabelFilter.children.some(o => o.textContent === "本地 · stim (5)"));
  assert(els.annLabelFilter.children.some(o => o.textContent === "采集 · stim (2)"));
  sandbox.window.brainlensI18n.language = "en";
  api.renderLanguage();
  assert.strictEqual(els.annLabelPrevBtn.getAttribute("aria-label"), "Previous occurrence");
  assert.strictEqual(els.annLabelNextBtn.getAttribute("aria-label"), "Next occurrence");

  // 6) Edit, Import, Delete, and Reload reconciliation on Local · stim
  els.annLabelFilter.value = localStimKey;
  await els.annLabelFilter.dispatch("change");
  assert.strictEqual(els.annLabelPos.textContent, "1 / 5");

  // Edit first stim (onset 1.5 -> 25.0): moves from index 0 to index 4 (5/5)
  const firstRowEditBtn = els.annList.children
    .filter(el => el.className.includes("review-ann-item"))[0]
    .querySelectorAll("button")
    .find(b => b.textContent === "Edit");
  await firstRowEditBtn.dispatch("click");
  assert.strictEqual(els.annForm.hidden, false);
  els.annOnsetInput.value = "25";
  await els.annForm.dispatch("submit");
  assert.strictEqual(els.annLabelPos.textContent, "5 / 5");
  assert.strictEqual(els.annLabelNextBtn.disabled, true);
  assert.strictEqual(els.annLabelPrevBtn.disabled, false);

  // Import another stim at onset 28.0: count becomes 6 and Next becomes enabled (5/6)
  els.annImportText.value = "onset\tduration\ttrial_type\tchannel\n28.0\t0\tstim\tLA2\n";
  await els.annImportSubmitBtn.dispatch("click");
  assert.strictEqual(els.annLabelPos.textContent, "5 / 6");
  assert.strictEqual(els.annLabelNextBtn.disabled, false);

  // Force reload on same recording preserves reconciled group & position
  await api.sync(true);
  assert.strictEqual(els.annLabelFilter.value, localStimKey);
  assert.strictEqual(els.annLabelPos.textContent, "5 / 6");

  // Delete active occurrence (row index 4): clamps cleanly to 5/5 with Next disabled
  const activeDelBtn = els.annList.children
    .filter(el => el.className.includes("review-ann-item"))[4]
    .querySelectorAll("button")
    .find(b => b.textContent === "Delete");
  await activeDelBtn.dispatch("click");
  assert.strictEqual(els.annLabelPos.textContent, "5 / 5");
  assert.strictEqual(els.annLabelNextBtn.disabled, true);

  // 7) Recording change resets label filter cleanly (no leakage to rec_b)
  activeCtx = {
    case: cfg.meta.case_a,
    recording: cfg.meta.rec_b.recording,
    fingerprint: cfg.meta.rec_b.fingerprint,
    channels: cfg.meta.rec_b.channels,
  };
  await api.sync();
  assert.strictEqual(els.annLabelFilter.value, "");
  assert.strictEqual(els.annLabelPos.textContent, "—");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);
  assert.deepStrictEqual(els.annLabelFilter.children.map(o => o.textContent), [
    "All labels",
    "Local · rec_b_local (1)",
    "Source · rec_b_marker (1)",
  ]);

  // Select rec_b_local (1/1): both Prev and Next disabled
  els.annLabelFilter.value = JSON.stringify(["local", "rec_b_local"]);
  await els.annLabelFilter.dispatch("change");
  assert.strictEqual(els.annLabelPos.textContent, "1 / 1");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);

  // Delete the only occurrence of rec_b_local -> clears filter cleanly back to All labels
  const onlyDelBtn = els.annList.children
    .filter(el => el.className.includes("review-ann-item"))[0]
    .querySelectorAll("button")
    .find(b => b.textContent === "Delete");
  await onlyDelBtn.dispatch("click");
  assert.strictEqual(els.annLabelFilter.value, "");
  assert.strictEqual(els.annLabelPos.textContent, "—");

  // 8) Empty recording -> disabled filter & 0 / 0 empty state
  activeCtx = {
    case: cfg.meta.case_a,
    recording: cfg.meta.rec_empty.recording,
    fingerprint: cfg.meta.rec_empty.fingerprint,
    channels: cfg.meta.rec_empty.channels,
  };
  await api.sync();
  assert.strictEqual(els.annLabelFilter.disabled, true);
  assert.deepStrictEqual(els.annLabelFilter.children.map(o => o.textContent), ["No labels"]);
  assert.strictEqual(els.annLabelPos.textContent, "0 / 0");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);

  // 9) Case switch resets active label filter
  activeCtx = {
    case: cfg.meta.case_a,
    recording: cfg.meta.rec_a.recording,
    fingerprint: cfg.meta.rec_a.fingerprint,
    channels: cfg.meta.rec_a.channels,
  };
  await api.sync();
  els.annLabelFilter.value = localStimKey;
  await els.annLabelFilter.dispatch("change");
  assert.strictEqual(els.annLabelPos.textContent, "1 / 5");

  api.reset();
  assert.strictEqual(els.reviewAnnotationsPanel.hidden, true);
  assert.strictEqual(els.annLabelFilter.value, "");
  assert.strictEqual(els.annLabelFilter.disabled, true);
  assert.strictEqual(els.annLabelPos.textContent, "0 / 0");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);

  activeCtx = {
    case: cfg.meta.case_b,
    recording: cfg.meta.rec_c.recording,
    fingerprint: cfg.meta.rec_c.fingerprint,
    channels: cfg.meta.rec_c.channels,
  };
  await api.sync();
  assert.strictEqual(els.annLabelFilter.value, "");
  assert.strictEqual(els.annLabelPos.textContent, "—");
  assert.deepStrictEqual(els.annLabelFilter.children.map(o => o.textContent), [
    "All labels",
    "Source · beta_marker (1)",
  ]);

  // 10) Blind mode toggle (context() -> null, sync() called) resets and hides panel; unblinding starts clean
  els.annLabelFilter.value = JSON.stringify(["source", "beta_marker"]);
  await els.annLabelFilter.dispatch("change");
  assert.strictEqual(els.annLabelPos.textContent, "1 / 1");

  const savedCtx = activeCtx;
  activeCtx = null; // blinded
  await api.sync();
  assert.strictEqual(els.reviewAnnotationsPanel.hidden, true);
  assert.strictEqual(els.annLabelFilter.value, "");
  assert.strictEqual(els.annLabelFilter.disabled, true);
  assert.strictEqual(els.annLabelPos.textContent, "0 / 0");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);

  // Unblind -> panel reappears with clean unfiltered state
  activeCtx = savedCtx;
  await api.sync();
  assert.strictEqual(els.reviewAnnotationsPanel.hidden, false);
  assert.strictEqual(els.annLabelFilter.value, "");
  assert.strictEqual(els.annLabelPos.textContent, "—");
  assert.strictEqual(els.annLabelPrevBtn.disabled, true);
  assert.strictEqual(els.annLabelNextBtn.disabled, true);
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""

    try:
        res = subprocess.run(
            ["node", "-e", node_script, str(js_path), json.dumps(config)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert res.returncode == 0, f"Node label navigation test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    finally:
        srv.stop()
