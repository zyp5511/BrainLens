"""Tests for analog voltage trigger-onset extraction and Reader UI controller."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import edfio
import mne
import numpy as np
import pytest

import brainlens.trigger_events as te_mod
from brainlens.io_readers import inspect_case
from brainlens.models import ToolkitError
from brainlens.review_annotations import list_review_annotations
from brainlens.storage import WorkbenchStore
from brainlens.trigger_events import MAX_WINDOW_SECONDS, trigger_events


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_1khz_pulse_edf(
    path: Path,
    pulse_times_s: list[float],
    *,
    duration_seconds: int = 25,
    sfreq: int = 1000,
    pulse_width_ms: int = 20,
    pulse_uv: float = 1000.0,
    baseline_uv: float = 0.0,
    extra_nonvoltage: bool = False,
) -> Path:
    n_samples = duration_seconds * sfreq
    rng = np.random.default_rng(7)
    eeg = rng.normal(0.0, 20.0, n_samples)
    trig = np.full(n_samples, baseline_uv, dtype=np.float64)
    width_samples = max(1, int(round(pulse_width_ms * sfreq / 1000.0)))
    for t_s in pulse_times_s:
        idx = int(round(t_s * sfreq))
        trig[idx : min(n_samples, idx + width_samples)] = pulse_uv
    signals = [
        edfio.EdfSignal(eeg, sampling_frequency=sfreq, label="LA1", physical_dimension="uV"),
        edfio.EdfSignal(trig, sampling_frequency=sfreq, label="TRIG1", physical_dimension="uV"),
    ]
    if extra_nonvoltage:
        signals.append(
            edfio.EdfSignal(
                np.linspace(0.0, 100.0, n_samples),
                sampling_frequency=sfreq,
                label="TEMP1",
                physical_dimension="degC",
            )
        )
    edfio.Edf(signals, data_record_duration=1.0).write(path)
    path.with_suffix(".json").write_text(
        json.dumps({"synthetic": True, "reference": "common"}),
        encoding="utf-8",
    )
    return path


def _write_minimal_bdf(
    path: Path,
    *,
    labels: list[str],
    units: list[str],
    sfreq: int = 100,
    duration_seconds: int = 4,
    data_rows: list[np.ndarray],
) -> Path:
    """Write a minimal valid 24-bit BDF file (e.g. with a BioSemi Status channel)."""
    ns = len(labels)
    n_records = duration_seconds
    spr = sfreq
    hdr_bytes = 256 + 256 * ns

    def pad(text: str, width: int) -> bytes:
        return text.encode("ascii")[:width].ljust(width, b" ")

    fixed = bytearray()
    fixed += b"\xffBIOSEMI"
    fixed += pad("X X X X", 80)
    fixed += pad("Startdate 01-JAN-2025 X X X", 80)
    fixed += pad("01.01.25", 8)
    fixed += pad("00.00.00", 8)
    fixed += pad(str(hdr_bytes), 8)
    fixed += pad("24BIT", 44)
    fixed += pad(str(n_records), 8)
    fixed += pad("1", 8)
    fixed += pad(str(ns), 4)
    assert len(fixed) == 256

    pmins = [-10000.0] * ns
    pmaxs = [10000.0] * ns
    dmins = [-8388608] * ns
    dmaxs = [8388607] * ns

    ch_hdr = bytearray()
    for lbl in labels:
        ch_hdr += pad(lbl, 16)
    for _ in range(ns):
        ch_hdr += pad("Analog", 80)
    for unit in units:
        ch_hdr += pad(unit, 8)
    for v in pmins:
        ch_hdr += pad(f"{v:g}", 8)
    for v in pmaxs:
        ch_hdr += pad(f"{v:g}", 8)
    for v in dmins:
        ch_hdr += pad(str(v), 8)
    for v in dmaxs:
        ch_hdr += pad(str(v), 8)
    for _ in range(ns):
        ch_hdr += pad("", 80)
    for _ in range(ns):
        ch_hdr += pad(str(spr), 8)
    for _ in range(ns):
        ch_hdr += pad("", 32)
    assert len(ch_hdr) == 256 * ns

    body = bytearray()
    for rec_i in range(n_records):
        s0, s1 = rec_i * spr, (rec_i + 1) * spr
        for ch_i in range(ns):
            phys = np.asarray(data_rows[ch_i][s0:s1], dtype=np.float64)
            gain = (pmaxs[ch_i] - pmins[ch_i]) / (dmaxs[ch_i] - dmins[ch_i])
            dig = np.rint((phys - pmins[ch_i]) / gain + dmins[ch_i]).astype(np.int32)
            dig = np.clip(dig, -8388608, 8388607)
            u24 = np.where(dig < 0, dig + 0x1000000, dig).astype(np.uint32)
            b0 = (u24 & 0xFF).astype(np.uint8)
            b1 = ((u24 >> 8) & 0xFF).astype(np.uint8)
            b2 = ((u24 >> 16) & 0xFF).astype(np.uint8)
            body += np.column_stack((b0, b1, b2)).tobytes()

    path.write_bytes(bytes(fixed) + bytes(ch_hdr) + bytes(body))
    return path


def _inspect(tmp_path: Path, rec_path: Path) -> tuple[WorkbenchStore, str, str, str]:
    store = WorkbenchStore(tmp_path / "ws")
    inspected = inspect_case(str(rec_path), workspace_dir=store.root)
    case = inspected["case"]
    rec_slug = store.list_recordings(case)[0]
    rec = store.load_recording(case, rec_slug)
    return store, case, rec_slug, rec.fingerprint


def test_1khz_20_exact_pulses_save_recording_wide_and_duplicate_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    expected = [round(1.0 + i * 1.123, 3) for i in range(20)]
    edf_path = _write_1khz_pulse_edf(tmp_path / "pulses_1khz.edf", expected, duration_seconds=25, sfreq=1000)
    sha_before = _file_sha256(edf_path)

    store, case, rec_slug, fp = _inspect(tmp_path, edf_path)
    req = {
        "case": case,
        "recording": rec_slug,
        "fingerprint": fp,
        "channel": "TRIG1",
        "threshold_uv": 500.0,
        "start": 0.0,
        "end": 25.0,
        "label": "stim_pulse",
    }

    prev = trigger_events(store, req, save=False)
    assert prev["mode"] == "preview"
    assert prev["count"] == 20
    assert prev["onsets_seconds"] == expected
    assert prev["channel"]["name"] == "TRIG1"
    assert prev["channel"]["sfreq_hz"] == 1000.0
    assert prev["channel"]["native_rate"] is True
    assert prev["annotation_scope"] == "recording"
    assert isinstance(prev["preview_digest"], str) and len(prev["preview_digest"]) == 64

    # Preview must not write annotations or clinical judgments.
    assert list_review_annotations(store, case, rec_slug)["annotations"] == []
    assert not (store.case_dir(case) / "judgments.jsonl").exists()

    saved1 = trigger_events(store, {**req, "preview_digest": prev["preview_digest"]}, save=True)
    assert saved1["mode"] == "save"
    assert saved1["count"] == 20
    assert saved1["saved"] == 20
    assert saved1["skipped_duplicates"] == 0
    assert saved1["total_annotations"] == 20
    rev1 = saved1["revision"]

    listed = list_review_annotations(store, case, rec_slug)
    assert len(listed["annotations"]) == 20
    assert [row["onset"] for row in listed["annotations"]] == expected
    for row in listed["annotations"]:
        # A stimulus trigger is recording-wide, never scoped to a single EEG channel.
        assert row["channel"] is None
        assert row["channel_id"] is None
        assert row["channel_space"] is None
        assert row["reference"] is None
        assert row["duration"] == 0.0
        assert row["trial_type"] == "stim_pulse"

    # Second import with identical preview is deterministic and adds zero rows.
    saved2 = trigger_events(store, {**req, "preview_digest": prev["preview_digest"]}, save=True)
    assert saved2["saved"] == 0
    assert saved2["skipped_duplicates"] == 20
    assert saved2["total_annotations"] == 20
    assert saved2["revision"] == rev1
    assert len(list_review_annotations(store, case, rec_slug)["annotations"]) == 20

    # Source recording and clinical judgments remain untouched.
    assert _file_sha256(edf_path) == sha_before
    assert not (store.case_dir(case) / "judgments.jsonl").exists()


def test_gap_already_high_and_recording_start_high_suppressed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    path = tmp_path / "gapped_trig.edf"
    sfreq = 200
    # 4 records of 1s each: records 0..1 at [0, 2) s, gap [2, 8) s, records 2..3 at [8, 10) s.
    trig = np.zeros(4 * sfreq, dtype=np.float64)
    # Piece 1 starts already high at t=0.0..0.3 (must NOT manufacture a start edge).
    trig[0 : int(0.3 * sfreq)] = 1000.0
    # Real rising edge at t=1.25s (sample 250).
    trig[int(1.25 * sfreq) : int(1.5 * sfreq)] = 1000.0
    # Piece 1 ends LOW (1.5..2.0 is 0), while Piece 2 starts ALREADY HIGH at t=8.0..8.4 (samples 400..480).
    # Must NOT count an edge across the gap even though piece 1 ended low!
    trig[2 * sfreq : int(2.4 * sfreq)] = 1000.0
    # Real rising edge on Piece 2 at t=9.1s (relative sample 220 -> file sample 620).
    trig[int(3.1 * sfreq) : int(3.3 * sfreq)] = 1000.0

    edfio.Edf(
        [
            edfio.EdfSignal(np.zeros(4 * sfreq), sampling_frequency=sfreq, label="LA1", physical_dimension="uV"),
            edfio.EdfSignal(trig, sampling_frequency=sfreq, label="TRIG1", physical_dimension="uV"),
        ],
        data_record_duration=1.0,
        annotations=[edfio.EdfAnnotation(0, 0, "Start")],
    ).write(path)
    content = path.read_bytes().replace(b"EDF+C", b"EDF+D")
    for old, new in ((b"+2\x14\x14", b"+8\x14\x14"), (b"+3\x14\x14", b"+9\x14\x14")):
        assert content.count(old) == 1
        content = content.replace(old, new)
    path.write_bytes(content)

    store, case, rec_slug, fp = _inspect(tmp_path, path)
    full = trigger_events(
        store,
        {
            "case": case,
            "recording": rec_slug,
            "fingerprint": fp,
            "channel": "TRIG1",
            "threshold_uv": 500.0,
            "start": 0.0,
            "end": 10.0,
            "label": "gap_stim",
        },
        save=False,
    )
    assert full["onsets_seconds"] == [1.25, 9.1]
    assert full["pieces_scanned"] == 2
    assert full["gaps_in_window"] == [{"start_seconds": 2.0, "end_seconds": 8.0}]

    # Bounded window starting right at Piece 2 onset (8.0s) must also suppress already-high 8.0s.
    piece2_only = trigger_events(
        store,
        {
            "case": case,
            "recording": rec_slug,
            "fingerprint": fp,
            "channel": "TRIG1",
            "threshold_uv": 500.0,
            "start": 8.0,
            "end": 10.0,
            "label": "gap_stim",
        },
        save=False,
    )
    assert piece2_only["onsets_seconds"] == [9.1]

    # Window strictly inside the gap returns 0 onsets without error.
    in_gap = trigger_events(
        store,
        {
            "case": case,
            "recording": rec_slug,
            "fingerprint": fp,
            "channel": "TRIG1",
            "threshold_uv": 500.0,
            "start": 3.0,
            "end": 7.0,
            "label": "gap_stim",
        },
        save=False,
    )
    assert in_gap["count"] == 0
    assert in_gap["pieces_scanned"] == 0


def test_bounded_start_predecessor_and_end_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    edf_path = _write_1khz_pulse_edf(
        tmp_path / "bounds.edf",
        [2.0, 3.0, 4.0, 5.0],
        duration_seconds=8,
        sfreq=1000,
        pulse_width_ms=50,
    )
    store, case, rec_slug, fp = _inspect(tmp_path, edf_path)
    base = {
        "case": case,
        "recording": rec_slug,
        "fingerprint": fp,
        "channel": "TRIG1",
        "threshold_uv": 500.0,
        "label": "edge_test",
    }

    # Window starts right on the real rising edge at 2.0s (predecessor at 1.999s is low -> included)
    # and ends right at 5.0s (edge at end is excluded).
    res = trigger_events(store, {**base, "start": 2.0, "end": 5.0}, save=False)
    assert res["onsets_seconds"] == [2.0, 3.0, 4.0]

    # Window starts mid-plateau at 2.010s (predecessor at 2.009s is already high -> suppressed).
    mid = trigger_events(store, {**base, "start": 2.01, "end": 5.0}, save=False)
    assert mid["onsets_seconds"] == [3.0, 4.0]


def test_stale_preview_changed_args_and_modified_source_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    edf_path = _write_1khz_pulse_edf(tmp_path / "stale.edf", [1.0, 2.0, 3.0], duration_seconds=6, sfreq=1000)
    store, case, rec_slug, fp = _inspect(tmp_path, edf_path)
    req = {
        "case": case,
        "recording": rec_slug,
        "fingerprint": fp,
        "channel": "TRIG1",
        "threshold_uv": 500.0,
        "start": 0.0,
        "end": 6.0,
        "label": "stim_a",
    }
    prev = trigger_events(store, req, save=False)
    digest = prev["preview_digest"]

    # Missing preview_digest is rejected.
    with pytest.raises(ToolkitError) as exc_missing:
        trigger_events(store, req, save=True)
    assert exc_missing.value.code == "preview_required"

    # Changing any parameter invalidates the preview digest.
    for mutated in (
        {**req, "threshold_uv": 400.0, "preview_digest": digest},
        {**req, "label": "stim_b", "preview_digest": digest},
        {**req, "start": 0.5, "preview_digest": digest},
        {**req, "end": 5.0, "preview_digest": digest},
        {**req, "channel": "LA1", "preview_digest": digest},
    ):
        with pytest.raises(ToolkitError) as exc:
            trigger_events(store, mutated, save=True)
        assert exc.value.code == "stale_trigger_preview"

    # Wrong recording fingerprint rejected.
    with pytest.raises(ToolkitError) as exc_fp:
        trigger_events(store, {**req, "fingerprint": "0" * 64, "preview_digest": digest}, save=True)
    assert exc_fp.value.code == "run_recording_mismatch"

    # Nothing was saved by any rejected call.
    assert list_review_annotations(store, case, rec_slug)["annotations"] == []

    # Modifying the source file on disk after preview must block save.
    raw_bytes = bytearray(edf_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    edf_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(ToolkitError) as exc_mod:
        trigger_events(store, {**req, "preview_digest": digest}, save=True)
    assert exc_mod.value.code == "source_recording_modified"
    assert list_review_annotations(store, case, rec_slug)["annotations"] == []


def test_native_lower_rate_bounded_read_and_nonvoltage_digital_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))

    # 1) Mixed-rate EDF (LA1 1000 Hz, TRIG_LOW 100 Hz) + nonvoltage TEMP1 (degC).
    mixed_path = tmp_path / "mixed.edf"
    dur = 12
    trig_low = np.zeros(dur * 100, dtype=np.float64)
    for t_s in (1.05, 5.20, 5.80, 10.50):
        idx = int(round(t_s * 100))
        trig_low[idx : idx + 5] = 800.0
    edfio.Edf(
        [
            edfio.EdfSignal(np.zeros(dur * 1000), sampling_frequency=1000, label="LA1", physical_dimension="uV"),
            edfio.EdfSignal(trig_low, sampling_frequency=100, label="TRIG_LOW", physical_dimension="uV"),
            edfio.EdfSignal(np.zeros(dur * 100), sampling_frequency=100, label="TEMP1", physical_dimension="degC"),
        ],
        data_record_duration=1.0,
    ).write(mixed_path)

    store, case, rec_slug, fp = _inspect(tmp_path, mixed_path)

    # Spy on native slice calls to prove we only read the bounded window (+1 predecessor), not the full file.
    native_spans: list[tuple[int, int]] = []
    orig_native = te_mod._read_edf_bdf_native_slice

    def spy_native(path, sig, ns0, ns1, **kwargs):
        native_spans.append((ns0, ns1))
        return orig_native(path, sig, ns0, ns1, **kwargs)

    monkeypatch.setattr(te_mod, "_read_edf_bdf_native_slice", spy_native)
    res = trigger_events(
        store,
        {
            "case": case,
            "recording": rec_slug,
            "fingerprint": fp,
            "channel": "TRIG_LOW",
            "threshold_uv": 500.0,
            "start": 5.0,
            "end": 6.0,
            "label": "low_rate_stim",
        },
        save=False,
    )
    assert res["channel"]["sfreq_hz"] == 100.0
    assert res["onsets_seconds"] == [5.2, 5.8]
    # Bounded read for [5.0, 6.0) at 100 Hz with 1 predecessor sample: [499, 600), far smaller than 1200.
    assert native_spans == [(499, 600)]

    # Non-voltage channel explicitly rejected.
    with pytest.raises(ToolkitError) as exc_nv:
        trigger_events(
            store,
            {
                "case": case,
                "recording": rec_slug,
                "fingerprint": fp,
                "channel": "TEMP1",
                "threshold_uv": 500.0,
                "start": 0.0,
                "end": 6.0,
                "label": "bad_unit",
            },
            save=False,
        )
    assert exc_nv.value.code == "unsupported_trigger_channel"
    assert exc_nv.value.details.get("reason") == "nonvoltage_channel"

    # 2) Digital BDF Status channel rejected even if header writes uV.
    bdf_path = _write_minimal_bdf(
        tmp_path / "biosemi.bdf",
        labels=["EXG1", "Status"],
        units=["uV", "uV"],
        sfreq=100,
        duration_seconds=4,
        data_rows=[np.zeros(400), np.full(400, 1000.0)],
    )
    bstore, bcase, brec, bfp = _inspect(tmp_path / "bdf_ws", bdf_path)
    with pytest.raises(ToolkitError) as exc_bdf:
        trigger_events(
            bstore,
            {
                "case": bcase,
                "recording": brec,
                "fingerprint": bfp,
                "channel": "Status",
                "threshold_uv": 500.0,
                "start": 0.0,
                "end": 4.0,
                "label": "bdf_status",
            },
            save=False,
        )
    assert exc_bdf.value.code == "unsupported_trigger_channel"
    assert exc_bdf.value.details.get("reason") == "digital_bdf_status"

    # 3) Packed digital FIF stim channel (STI 014) explicitly rejected.
    fif_path = tmp_path / "packed_stim_raw.fif"
    info = mne.create_info(["LA1", "STI 014"], 500.0, ["seeg", "stim"])
    raw_fif = mne.io.RawArray(np.zeros((2, 1000)), info, verbose="ERROR")
    raw_fif.save(fif_path, overwrite=True, verbose="ERROR")
    fstore, fcase, frec, ffp = _inspect(tmp_path / "fif_ws", fif_path)
    with pytest.raises(ToolkitError) as exc_fif:
        trigger_events(
            fstore,
            {
                "case": fcase,
                "recording": frec,
                "fingerprint": ffp,
                "channel": "STI 014",
                "threshold_uv": 500.0,
                "start": 0.0,
                "end": 2.0,
                "label": "packed_stim",
            },
            save=False,
        )
    assert exc_fif.value.code == "unsupported_trigger_channel"
    assert exc_fif.value.details.get("reason") == "digital_packed_trigger"


def test_limits_reported_explicitly_without_silent_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    pulses = [round(0.2 + i * 0.2, 3) for i in range(12)]
    edf_path = _write_1khz_pulse_edf(tmp_path / "limits.edf", pulses, duration_seconds=5, sfreq=1000)
    store, case, rec_slug, fp = _inspect(tmp_path, edf_path)
    base = {
        "case": case,
        "recording": rec_slug,
        "fingerprint": fp,
        "channel": "TRIG1",
        "threshold_uv": 500.0,
        "start": 0.0,
        "end": 5.0,
        "label": "stim_limit",
    }

    # Event limit exceeded reports explicit error instead of truncating.
    monkeypatch.setattr(te_mod, "MAX_TRIGGER_EVENTS", 5)
    with pytest.raises(ToolkitError) as exc_events:
        trigger_events(store, base, save=False)
    assert exc_events.value.code == "too_many_trigger_events"
    assert exc_events.value.details["limit"] == 5

    # Window duration limit exceeded reports explicit error instead of clipping.
    monkeypatch.setattr(te_mod, "MAX_WINDOW_SECONDS", 2.0)
    with pytest.raises(ToolkitError) as exc_win:
        trigger_events(store, base, save=False)
    assert exc_win.value.code == "trigger_window_too_large"
    assert exc_win.value.details["max_window_seconds"] == 2.0
    assert MAX_WINDOW_SECONDS == 600.0


def test_trigger_events_js_ui_contract_and_guards():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    js_path = Path(__file__).resolve().parents[1] / "src" / "brainlens" / "assets" / "trigger_events.js"
    script = f"""
const fs = require("fs");
const vm = require("vm");

function makeEl(tag) {{
  const listeners = new Map();
  const el = {{
    tagName: tag.toUpperCase(),
    children: [],
    className: "",
    textContent: "",
    value: "",
    hidden: false,
    open: false,
    disabled: false,
    required: false,
    placeholder: "",
    style: {{}},
    attrs: {{}},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    append(...nodes) {{
      for (const n of nodes) {{
        this.children.push(n);
        if (this.tagName === "SELECT" && !this.value && n.value) this.value = n.value;
      }}
    }},
    replaceChildren(...nodes) {{
      this.children = [];
      this.append(...nodes);
    }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, evt = {{ preventDefault() {{}} }}) {{
      for (const fn of (listeners.get(type) || [])) fn(evt);
    }},
  }};
  return el;
}}

const sandbox = {{
  window: {{ brainlensI18n: {{ language: "en" }} }},
  document: {{ createElement: makeEl }},
  Option: function(text, value) {{ return {{ tagName: "OPTION", textContent: text, value }}; }},
  console,
  Promise,
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(fs.readFileSync({json.dumps(str(js_path))}, "utf8"), sandbox);

(async () => {{
  const host = makeEl("div");
  let activeCtx = null;
  let savedCalls = 0;
  const requests = [];
  let pendingResolve = null;

  const ctrl = sandbox.window.createTriggerEvents({{
    host,
    context: () => activeCtx,
    postJSON: (url, body) => {{
      requests.push({{ url, body }});
      if (url.endsWith("/preview")) {{
        if (pendingResolve === "defer") {{
          return new Promise(resolve => {{ pendingResolve = resolve; }});
        }}
        return Promise.resolve({{
          mode: "preview",
          case: body.case,
          recording: body.recording,
          recording_fingerprint: body.fingerprint,
          channel: {{ id: "ch0001", name: body.channel, sfreq_hz: 1000 }},
          threshold_uv: body.threshold_uv,
          window: {{ start_seconds: body.start, end_seconds: body.end, duration_seconds: 20 }},
          label: body.label,
          count: 2,
          onsets_seconds: [1.0, 2.5],
          preview_digest: "abc123digest",
          gaps_in_window: [],
        }});
      }}
      return Promise.resolve({{
        mode: "save",
        case: body.case,
        recording: body.recording,
        recording_fingerprint: body.fingerprint,
        saved: 2,
        skipped_duplicates: 0,
        total_annotations: 2,
        revision: 1,
      }});
    }},
    onSaved: () => {{ savedCalls += 1; }},
  }});

  // Blind / inaccessible context hides host.
  ctrl.sync();
  if (!host.hidden) throw new Error("Expected hidden when context is null");

  activeCtx = {{
    case: "c1",
    recording: "r1",
    fingerprint: "fp1",
    run_name: null,
    focus: "LA1",
    start: 1,
    seconds: 5,
    duration: 20,
    channels: [
      {{ id: "ch0", name: "LA1", unit: "V", kind: "seeg", source_sfreq: 1000 }},
      {{ id: "ch1", name: "TRIG1", unit: "V", kind: "seeg", source_sfreq: 1000 }},
      {{ id: "ch2", name: "TEMP1", unit: "unknown", kind: "misc", source_sfreq: 100 }},
      {{ id: "ch3", name: "Status", unit: "V", kind: "misc", source_sfreq: 1000 }},
      {{ id: "ch4", name: "STI 014", unit: "V", kind: "stim", source_sfreq: 1000 }},
    ],
  }};
  ctrl.sync();
  if (host.hidden) throw new Error("Expected visible when context is active");

  const details = host.children[0];
  const bodyDiv = details.children[1];
  const form = bodyDiv.children[2];
  const select = form.children[0].children[1];
  const thresholdLabel = form.children[1].children[0].textContent;
  const thresholdInput = form.children[1].children[1];
  const startInput = form.children[2].children[1];
  const endInput = form.children[3].children[1];
  const labelInput = form.children[4].children[1];
  const actionRow = form.children[5];
  const saveBtn = actionRow.children[2];
  const previewBox = bodyDiv.children[3];
  const previewList = previewBox.children[2];

  if (!thresholdLabel.includes("µV")) throw new Error("Threshold label must include µV");
  const optValues = select.children.map(o => o.value).filter(Boolean);
  if (JSON.stringify(optValues) !== JSON.stringify(["LA1", "TRIG1"])) {{
    throw new Error("Unexpected analog channel options: " + JSON.stringify(optValues));
  }}
  if (!saveBtn.disabled) throw new Error("Save must start disabled");

  // Preview works and displays count and times before save.
  select.value = "TRIG1";
  thresholdInput.value = "500";
  startInput.value = "0";
  endInput.value = "10";
  labelInput.value = "stim_onset";
  form.dispatch("submit");
  await new Promise(r => setImmediate(r));
  if (previewBox.hidden || previewList.children.length !== 2) throw new Error("Expected 2 previewed onsets");
  if (saveBtn.disabled) throw new Error("Save should be enabled after matching preview");

  // Editing an input invalidates preview and disables Save.
  thresholdInput.value = "600";
  thresholdInput.dispatch("input");
  if (!previewBox.hidden || !saveBtn.disabled) throw new Error("Parameter edit must invalidate preview");

  // Stale in-flight preview response is ignored if parameters change mid-request.
  pendingResolve = "defer";
  form.dispatch("submit");
  const finishStale = pendingResolve;
  pendingResolve = null;
  labelInput.value = "changed_label";
  labelInput.dispatch("input");
  finishStale({{
    mode: "preview", case: "c1", recording: "r1", recording_fingerprint: "fp1",
    channel: {{ id: "ch1", name: "TRIG1", sfreq_hz: 1000 }}, threshold_uv: 600,
    window: {{ start_seconds: 0, end_seconds: 10, duration_seconds: 20 }}, label: "stim_onset",
    count: 2, onsets_seconds: [1.0, 2.5], preview_digest: "stale_digest", gaps_in_window: [],
  }});
  await new Promise(r => setImmediate(r));
  if (!previewBox.hidden || !saveBtn.disabled) throw new Error("Stale response must not populate preview");

  // Fresh preview then Save sends preview_digest and triggers onSaved().
  form.dispatch("submit");
  await new Promise(r => setImmediate(r));
  saveBtn.dispatch("click");
  await new Promise(r => setImmediate(r));
  const saveReq = requests[requests.length - 1];
  if (saveReq.url !== "/api/trigger-events/save" || saveReq.body.preview_digest !== "abc123digest") {{
    throw new Error("Save request missing preview_digest");
  }}
  if (savedCalls !== 1) throw new Error("Expected onSaved to be called once");

  // Bilingual zh-CN labels update cleanly via sync().
  sandbox.window.brainlensI18n.language = "zh-CN";
  ctrl.sync();
  if (!form.children[1].children[0].textContent.includes("µV") || !form.children[1].children[0].textContent.includes("阈值")) {{
    throw new Error("Expected bilingual Chinese threshold label");
  }}
  ctrl.reset();
  if (!host.hidden) throw new Error("reset() must hide host");
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS contract test failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
