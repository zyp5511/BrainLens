"""Reader power spectrum: acquired Welch PSD per contiguous piece, native low-rate reads, saved QC and UI replay."""

import json
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import welch

from test_browser_cdp import _find_chrome, _reader_change, _reader_wait, reader_cdp  # noqa: F401 (fixture)
from test_long_recordings import _register, _synthetic_segment_case

from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
import brainlens.reader_spectrum as spectrum_module
from brainlens.reader_spectrum import reader_spectrum
from brainlens.workbench_http import WorkbenchHTTPServer

ASSETS = Path(__file__).resolve().parents[1] / "src" / "brainlens" / "assets"


def _write_edf(path, signals, fs, onsets, labels):
    """Packed EDF+D: one row per signal (µV), one 1 s record per onset, independent TAL clock."""
    signals = np.asarray(signals, dtype=np.float64)
    n_ch, n_total = signals.shape
    assert n_total == len(onsets) * fs
    maximum = 2 ** 15
    ns = n_ch + 1
    header = bytearray(b" " * 256)
    header[:8] = b"0       "
    header[8:88] = b"X X X Synthetic".ljust(80)
    header[88:168] = b"Startdate 01-JAN-2000 X X Synthetic".ljust(80)
    header[168:184] = b"01.01.2000.00.00"
    header[184:192] = f"{256 + ns * 256:<8}".encode()
    header[192:236] = b"EDF+D".ljust(44)
    header[236:244] = f"{len(onsets):<8}".encode()
    header[244:252] = b"1       "
    header[252:256] = f"{ns:<4}".encode()
    groups = [labels + ["EDF Annotations"], [""] * ns, ["uV"] * n_ch + [""],
              ["-1000"] * n_ch + ["-1"], ["1000"] * n_ch + ["1"], [str(-maximum)] * ns, [str(maximum - 1)] * ns,
              [""] * ns, [str(fs)] * n_ch + ["48"], [""] * ns]
    for fields, width in zip(groups, [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]):
        for field in fields:
            header.extend(field.encode().ljust(width))
    digital = np.clip(np.round(signals * (maximum - 1) / 1000), -maximum, maximum - 1).astype("<i2")
    with path.open("wb") as out:
        out.write(header)
        for index, onset in enumerate(onsets):
            out.write(digital[:, index * fs:(index + 1) * fs].tobytes())
            out.write(f"+{onset:.12g}\x14\x14\0".encode().ljust(48 * 2, b"\0"))   # 48 sixteen-bit TAL samples
    path.with_suffix(".json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    return path


def _line_noise_case(tmp_path):
    fs = 1000
    time = np.arange(20 * fs) / fs
    background = 10 * np.sin(2 * np.pi * 8 * time)
    signals = np.vstack([background + 40 * np.sin(2 * np.pi * 60 * time),      # LN60
                         background + 20 * np.sin(2 * np.pi * 50 * time),      # LN50
                         background])                                          # CLEAN
    path = _write_edf(tmp_path / "synthetic.edf", signals, fs, list(range(20)), ["LN60", "LN50", "CLEAN"])
    return _register(path, tmp_path / "ws")


def test_injected_line_noise_dominates_within_half_hz_in_uv_squared_per_hz(tmp_path):
    store, case, rec = _line_noise_case(tmp_path)
    doc = reader_spectrum(store, case, rec.slug, start_seconds=2, end_seconds=12, channels="LN60,CLEAN")
    assert doc["units"] == "µV²/Hz" and doc["recording_fingerprint"] == rec.fingerprint
    assert doc["method"] == {"estimate": "welch", "window": "hann", "overlap": 0.5, "detrend": "constant",
                             "scaling": "density", "combination": "segment-weighted mean over contiguous pieces"}
    assert doc["run_name"] is None and doc["qc"]["status"] == "no_run"
    rows = {row["channel_name"]: row for row in doc["channels"]}
    assert [row["channel_name"] for row in doc["channels"]] == ["LN50", "LN60", "CLEAN"]   # reader display order
    assert rows["LN60"]["status"] == "ok" and rows["LN60"]["channel_space"] == "acquired"
    assert rows["LN60"]["sfreq_hz"] == 1000 and rows["LN60"]["native_rate"] and rows["LN60"]["nyquist_hz"] == 500
    assert rows["LN60"]["analyzed_seconds"] == 10 and rows["LN60"]["nonfinite_samples"] == 0
    assert abs(rows["LN60"]["peak"]["hz"] - 60) <= 0.5 and abs(rows["LN50"]["peak"]["hz"] - 50) <= 0.5
    assert abs(rows["CLEAN"]["peak"]["hz"] - 8) <= 0.5
    # Center mean ±1 Hz over the median of both 2–5 Hz flanks: the same definition as the saved QC.
    assert rows["LN60"]["line_noise"]["60"] > 20 and rows["LN50"]["line_noise"]["50"] > 20
    assert rows["CLEAN"]["line_noise"]["60"] < 3 and rows["CLEAN"]["line_noise"]["50"] < 3
    spectra = {s["channel_name"]: s for s in doc["spectra"]}
    assert set(spectra) == {"LN60", "CLEAN"}
    spectrum = spectra["LN60"]
    assert spectrum["segments"] == 9 and spectrum["resolution_hz"] == 0.5
    assert len(spectrum["freqs_hz"]) == 1001 and spectrum["freqs_hz"][-1] == 500
    freqs, psd = np.array(spectrum["freqs_hz"]), np.array(spectrum["psd"])
    band = (freqs >= 58) & (freqs <= 62)
    # A 40 µV sinusoid carries A²/2 = 800 µV²; the density in µV²/Hz integrates back to it.
    assert np.trapezoid(psd[band], freqs[band]) == pytest.approx(40**2 / 2, rel=0.03)
    assert doc["resolution"] == {"requested_hz": 0.5, "allowed_hz": [0.25, 0.5, 1.0, 2.0, 4.0], "reduced": False}
    assert doc["limits"] == {"max_window_seconds": 60.0, "max_overlay_channels": 2, "max_points": 4096}


def test_gap_split_never_bridges_and_reports_each_piece(tmp_path):
    fs = 1000
    # Three acquired seconds, a five second clock gap, then three more with a 90° phase step across it.
    first = 40 * np.sin(2 * np.pi * 60 * np.arange(3 * fs) / fs)
    second = 40 * np.sin(2 * np.pi * 60 * np.arange(3 * fs) / fs + np.pi / 2)
    path = _write_edf(tmp_path / "gap.edf", np.concatenate([first, second])[None, :], fs, [0, 1, 2, 8, 9, 10], ["G60"])
    store, case, rec = _register(path, tmp_path / "ws")
    assert rec.gaps() == [(3.0, 8.0)]
    doc = reader_spectrum(store, case, rec.slug, start_seconds=0, end_seconds=11, channels="G60")
    assert [(p["start_seconds"], p["end_seconds"], p["samples"]) for p in doc["pieces"]] == [(0.0, 3.0, 3000), (8.0, 11.0, 3000)]
    assert doc["gaps"] == [{"start_seconds": 3.0, "end_seconds": 8.0, "duration_seconds": 5.0}]
    assert doc["acquired_seconds"] == 6 and doc["window"]["clipped"] is False
    spectrum = doc["spectra"][0]
    # Two 3 s pieces of 2000-sample segments with 50 % overlap: 2 + 2 segments, never one spanning the gap.
    assert [piece["segments"] for piece in spectrum["pieces"]] == [2, 2] and spectrum["segments"] == 4
    assert spectrum["analyzed_seconds"] == 6
    assert abs(doc["channels"][0]["peak"]["hz"] - 60) <= 0.5
    freqs, psd = np.array(spectrum["freqs_hz"]), np.array(spectrum["psd"])
    _, bridged = welch(np.concatenate([first, second]), fs=fs, window="hann", nperseg=2000, noverlap=1000)
    flank = (freqs >= 40) & (freqs <= 55)
    # Splicing the phase step would smear the tone across its flanks.
    assert psd[flank].max() < bridged[flank].max() / 10
    inside = reader_spectrum(store, case, rec.slug, start_seconds=3.5, end_seconds=7.5)
    assert inside["pieces"] == [] and inside["spectra"] == [] and inside["acquired_seconds"] == 0
    assert inside["channels"][0]["status"] == "no_acquired_samples"
    assert inside["gaps"] == [{"start_seconds": 3.5, "end_seconds": 7.5, "duration_seconds": 4.0}]
    sliver = reader_spectrum(store, case, rec.slug, start_seconds=2.995, end_seconds=3.0)
    assert (sliver["channels"][0]["status"], sliver["channels"][0]["reason"]) == ("insufficient_data", "too_short")
    assert sliver["spectra"] == []


def test_lower_rate_channel_uses_its_acquired_samples(tmp_path):
    import edfio

    rng = np.random.default_rng(0)
    fast = 30 * np.sin(2 * np.pi * 60 * np.arange(10 * 256) / 256) + rng.normal(0, 1, 10 * 256)
    native = 8 * np.sin(2 * np.pi * 20 * np.arange(10 * 64) / 64 + 0.3)
    path = tmp_path / "mixed.edf"
    edfio.Edf([
        edfio.EdfSignal(fast, sampling_frequency=256, label="F1", physical_dimension="uV"),
        edfio.EdfSignal(native, sampling_frequency=64, label="DC1", physical_dimension="uV"),
        edfio.EdfSignal(np.full(10 * 32, 5.0), sampling_frequency=32, label="SLOW", physical_dimension="uV"),
    ], data_record_duration=1, annotations=[edfio.EdfAnnotation(0, 0, "Synthetic")]).write(path)
    path.with_suffix(".json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    store, case, rec = _register(path, tmp_path / "ws")
    assert rec.sfreq == 256
    doc = reader_spectrum(store, case, rec.slug, start_seconds=1, end_seconds=9, channels="F1,DC1")
    rows = {row["channel_name"]: row for row in doc["channels"]}
    # The reader cache only offers DC1 resampled to 256 Hz; its spectrum comes from the 64 Hz samples as acquired.
    assert rows["DC1"]["sfreq_hz"] == 64 and rows["DC1"]["source_sfreq_hz"] == 64 and rows["DC1"]["native_rate"]
    assert rows["DC1"]["nyquist_hz"] == 32 and rows["DC1"]["line_noise"] == {"50": None, "60": None}
    assert abs(rows["DC1"]["peak"]["hz"] - 20) <= 0.5 and abs(rows["F1"]["peak"]["hz"] - 60) <= 0.5
    assert rows["F1"]["sfreq_hz"] == 256 and rows["F1"]["native_rate"] and rows["F1"]["line_noise"]["60"] > 20
    assert rows["SLOW"]["status"] == "ok" and rows["SLOW"]["sfreq_hz"] == 32
    spectra = {s["channel_name"]: s for s in doc["spectra"]}
    assert spectra["F1"]["freqs_hz"][-1] == 128 and len(spectra["F1"]["freqs_hz"]) == 257
    assert spectra["DC1"]["freqs_hz"][-1] == 32 and len(spectra["DC1"]["freqs_hz"]) == 65
    assert spectra["DC1"]["nperseg"] == 128 and spectra["DC1"]["segments"] == 7
    stored = edfio.read_edf(path).get_signal("DC1").data           # the acquired 64 Hz samples as stored, in µV
    assert stored.shape == (640,)
    _, expected = welch(stored[64:512], fs=64, window="hann", nperseg=128, noverlap=64, detrend="constant")
    np.testing.assert_allclose(spectra["DC1"]["psd"], expected, rtol=2e-4, atol=1e-12)


def test_nonfinite_runs_are_split_counted_and_never_bridged(tmp_path):
    import mne

    fs = 256
    time = np.arange(10 * fs) / fs
    tone = 20 * np.sin(2 * np.pi * 60 * time) + 5 * np.sin(2 * np.pi * 9 * time)
    dropped = tone.copy()
    dropped[4 * fs:5 * fs] = np.nan
    file = tmp_path / "nan.fif"
    mne.io.RawArray(np.vstack([dropped, np.full(time.size, np.nan)]) * 1e-6,
                    mne.create_info(["A", "B"], fs, ["seeg", "seeg"]), verbose=False).save(file, overwrite=True, verbose=False)
    file.with_suffix(".json").write_text('{"synthetic": true}')
    store, case, rec = _register(file, tmp_path / "ws")
    doc = reader_spectrum(store, case, rec.slug, start_seconds=0, end_seconds=10, channels="A,B")
    rows = {row["channel_name"]: row for row in doc["channels"]}
    assert rows["A"]["status"] == "ok" and rows["A"]["nonfinite_samples"] == 256
    assert abs(rows["A"]["peak"]["hz"] - 60) <= 0.5
    # Finite runs of 4 s and 5 s give 3 + 4 two-second segments with 50 % overlap; none spans the dropped second.
    assert rows["A"]["segments"] == 7 and rows["A"]["acquired_seconds"] == 10
    assert rows["A"]["analyzed_seconds"] == pytest.approx(9.0)
    assert rows["B"]["status"] == "insufficient_data" and rows["B"]["reason"] == "no_segment"
    assert rows["B"]["nonfinite_samples"] == 10 * fs
    assert [s["channel_name"] for s in doc["spectra"]] == ["A"]


def test_saved_qc_table_sort_flags_stale_run_and_source_guard(tmp_path):
    from brainlens.reader_spectrum import _table

    store, case, rec = _synthetic_segment_case(tmp_path)
    analyze_case(f"{case}/{rec.slug}", workspace_dir=store.root, run_name="bipolar",
                 overrides={"reference_mode": "bipolar", "detector_enabled": False})
    qc_path = Path(store.load_run(case, rec.slug, "bipolar", reconcile=False)["meta"]["qc_json_path"])
    unassessed = reader_spectrum(store, case, rec.slug, run_name="absent", start_seconds=4, end_seconds=14)
    assert unassessed["run_name"] is None and unassessed["qc"]["status"] == "no_run"
    # Without a run the acquired spectrum still exists and nothing is invented for QC.
    assert unassessed["spectra"] and unassessed["channels"][0]["status"] == "ok"
    assert all(row["assessed"] is False and row["flat"] is None and row["amplitude_warning"] is None
               and row["line_noise_saved"] is None and row["line_noise_saved_ratio"] is None for row in unassessed["table"])

    doc = reader_spectrum(store, case, rec.slug, run_name="bipolar", start_seconds=4, end_seconds=14, channels="SYN_A1")
    qc = doc["qc"]
    assert qc["status"] == "available" and qc["source"] == "qc.json" and qc["reference_mode"] == "bipolar"
    assert qc["assessed_seconds"] == [0.0, 40.0] and qc["unmapped_channel_count"] == 0
    # A derived run keeps its identity; the spectrum and its QC stay acquired contacts.
    assert doc["montage"] == {"mode": "acquired", "run_name": "bipolar", "run_reference_mode": "bipolar"}
    assert doc["spectra"][0]["channel_space"] == "acquired"
    saved = json.loads(qc_path.read_text())
    worst = {row["channel_id"]: max(v for v in row["ratios"].values() if v is not None)
             for row in saved["line_noise"]["channels"] if any(v is not None for v in row["ratios"].values())}
    expected = sorted(worst, key=lambda cid: -worst[cid])
    assert [row["channel_id"] for row in doc["table"]] == expected
    assert [row["line_noise_saved_ratio"] for row in doc["table"]] == [worst[cid] for cid in expected]
    by_id = {row["channel_id"]: row for row in doc["table"]}
    assert by_id["ch0000"]["flat"] is False and by_id["ch0005"]["flat"] is True
    assert by_id["ch0001"]["invalid_seconds_in_window"] == 2.0 and by_id["ch0000"]["invalid_seconds_in_window"] == 0.0
    assert all(row["assessed"] and row["valid_seconds"] is not None for row in doc["table"])

    # A channel whose saved ratio is missing sorts after every measured one, in display order.
    for row in saved["line_noise"]["channels"]:
        if row["channel_id"] == expected[0]:
            row["ratios"] = {"50": None, "60": None}
    qc_path.write_text(json.dumps(saved))
    demoted = reader_spectrum(store, case, rec.slug, run_name="bipolar")
    assert [row["channel_id"] for row in demoted["table"]] == expected[1:] + expected[:1]
    last = demoted["table"][-1]
    assert last["assessed"] is True and last["line_noise_saved_ratio"] is None
    assert last["line_noise_saved"] == {"50": None, "60": None}
    reports = [
        {"channel_id": "x", "channel_name": "X", "status": "ok", "reason": None, "analyzed_seconds": 1, "peak": None,
         "line_noise": {"50": None, "60": 4.0}},
        {"channel_id": "y", "channel_name": "Y", "status": "ok", "reason": None, "analyzed_seconds": 1, "peak": None, "line_noise": None},
        {"channel_id": "z", "channel_name": "Z", "status": "no_acquired_samples", "reason": "no_acquired_samples",
         "analyzed_seconds": 0, "peak": None, "line_noise": None},
    ]
    synthetic = {"channels": {"x": {"assessed": True, "line_noise": {"60": 1.5, "50": None}, "line_noise_peak_hz": 60.0,
                                     "line_noise_saved_ratio": 1.5, "flat": False, "amplitude_warning": True, "valid_seconds": 9.0,
                                     "invalid_seconds_in_window": 0.0}}}
    table = _table(reports, synthetic, [50.0, 60.0])
    assert [row["channel_id"] for row in table] == ["x", "y", "z"]
    assert table[0]["line_noise_window_ratio"] == 4.0 and table[1]["assessed"] is False and table[1]["flat"] is None

    with pytest.raises(ToolkitError) as exc:
        reader_spectrum(store, case, rec.slug, run_name="bipolar", channels="SYN_A1-SYN_A2")
    assert exc.value.code == "channel_not_acquired"

    # The source changes on disk: nothing is read under the earlier registration.
    source = tmp_path / "synthetic.edf"
    data = bytearray(source.read_bytes())
    data[-1] ^= 0xFF
    source.write_bytes(data)
    with pytest.raises(ToolkitError) as stale:
        reader_spectrum(store, case, rec.slug, run_name="bipolar")
    assert stale.value.code == "source_recording_modified"
    # Re-registered: the acquired spectrum is current again while the earlier run's QC is withheld.
    new_case, changed = _register(source, store.root)[1:]
    assert new_case == case and changed.slug == rec.slug and changed.fingerprint != rec.fingerprint
    rebound = reader_spectrum(store, case, rec.slug, run_name="bipolar")
    assert rebound["recording_fingerprint"] == changed.fingerprint and rebound["channels"][0]["status"] == "ok"
    assert rebound["qc"]["status"] == "run_recording_mismatch" and rebound["qc"]["source"] == "qc.json"
    assert all(row["assessed"] is False and row["line_noise_saved_ratio"] is None for row in rebound["table"])


def test_window_and_parameter_bounds(tmp_path, monkeypatch):
    store, case, rec = _line_noise_case(tmp_path)
    default = reader_spectrum(store, case, rec.slug)
    assert (default["window"]["start_seconds"], default["window"]["end_seconds"]) == (0.0, 20.0)
    clipped = reader_spectrum(store, case, rec.slug, start_seconds=-5, end_seconds=25)
    assert clipped["window"]["clipped"] is True and clipped["window"]["requested_start_seconds"] == -5
    assert (clipped["window"]["start_seconds"], clipped["window"]["end_seconds"]) == (0.0, 20.0)
    assert (clipped["spectra"][0]["channel_name"], clipped["resolution"]["reduced"]) == ("LN50", False)
    for query, code in [
        (dict(start_seconds=5, end_seconds=5), "invalid_spectrum_window"),
        (dict(start_seconds=6, end_seconds=5), "invalid_spectrum_window"),
        (dict(start_seconds=float("nan"), end_seconds=5), "invalid_spectrum_window"),
        (dict(resolution_hz=0.3), "invalid_spectrum_resolution"),
        (dict(resolution_hz="fine"), "invalid_spectrum_resolution"),
        (dict(channels="LN60,LN50,CLEAN"), "too_many_spectrum_channels"),
        (dict(channels="NOPE"), "channel_not_acquired"),
    ]:
        with pytest.raises(ToolkitError) as exc:
            reader_spectrum(store, case, rec.slug, **query)
        assert exc.value.code == code, query
    with pytest.raises(ToolkitError) as exc:
        reader_spectrum(store, case, "missing")
    assert exc.value.code == "recording_not_found"
    assert reader_spectrum(store, case, rec.slug, channels="ln60")["spectra"][0]["channel_name"] == "LN60"
    # The bound is applied after clipping to the recording and echoed back with the limits.
    monkeypatch.setattr(spectrum_module, "MAX_WINDOW_SECONDS", 5.0)
    for query in (dict(end_seconds=6), dict(end_seconds=80)):
        with pytest.raises(ToolkitError) as exc:
            reader_spectrum(store, case, rec.slug, **query)
        assert exc.value.code == "spectrum_window_too_large" and exc.value.details["max_window_seconds"] == 5.0
    with pytest.raises(ToolkitError) as exc:
        reader_spectrum(store, case, rec.slug, start_seconds=30, end_seconds=40)   # clips to an empty window
    assert exc.value.code == "invalid_spectrum_window"
    bounded = reader_spectrum(store, case, rec.slug, start_seconds=19, end_seconds=40)
    assert (bounded["window"]["start_seconds"], bounded["window"]["end_seconds"]) == (19.0, 20.0)
    assert bounded["window"]["clipped"] is True and bounded["limits"]["max_window_seconds"] == 5.0
    assert bounded["pieces"][0]["samples"] == 1000
    monkeypatch.undo()
    coarse = reader_spectrum(store, case, rec.slug, start_seconds=0, end_seconds=20, resolution_hz=1)
    assert coarse["spectra"][0]["resolution_hz"] == 1 and coarse["resolution"]["reduced"] is False
    # A window shorter than one requested segment falls back to the longest piece and says so.
    tiny = reader_spectrum(store, case, rec.slug, start_seconds=0, end_seconds=0.3)
    assert tiny["resolution"]["reduced"] is True and tiny["spectra"][0]["resolution_hz"] > 0.5
    assert tiny["spectra"][0]["segments"] == 1
    ln60 = {row["channel_name"]: row for row in tiny["channels"]}["LN60"]
    assert abs(ln60["peak"]["hz"] - 60) <= tiny["spectra"][0]["resolution_hz"]


def _get(base, route):
    try:
        with urllib.request.urlopen(base + route) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def test_http_route_serves_spectrum_validates_and_honours_blinded_review(tmp_path, monkeypatch):
    store, case, rec = _line_noise_case(tmp_path)
    monkeypatch.setattr(spectrum_module, "MAX_WINDOW_SECONDS", 5.0)
    server = WorkbenchHTTPServer(store.root, port=0)
    base = server.start()
    try:
        target = f"/api/spectrum?case={case}&recording={rec.slug}"
        status, doc = _get(base, f"{target}&start_seconds=2&end_seconds=6&channels=LN60,CLEAN&resolution_hz=1")
        assert status == 200
        assert doc == reader_spectrum(store, case, rec.slug, start_seconds=2, end_seconds=6, channels="LN60,CLEAN", resolution_hz=1)
        assert doc["case"] == case and doc["recording"] == rec.slug and len(doc["spectra"]) == 2
        assert "NaN" not in json.dumps(doc, allow_nan=False)
        for query, expected in [("start_seconds=5&end_seconds=5", (400, "invalid_spectrum_window")),
                                ("start_seconds=0&end_seconds=6", (400, "spectrum_window_too_large")),
                                ("start_seconds=abc&end_seconds=5", (400, "invalid_spectrum_window")),
                                ("start_seconds=0&end_seconds=5&resolution_hz=0.3", (400, "invalid_spectrum_resolution")),
                                ("start_seconds=0&end_seconds=5&channels=NOPE", (400, "channel_not_acquired")),
                                ("start_seconds=0&end_seconds=5&channels=LN60,LN50,CLEAN", (400, "too_many_spectrum_channels")),
                                ("start_seconds=0&end_seconds=5&blind_for=clinician", (403, "blinded_review"))]:
            status, error = _get(base, f"{target}&{query}")
            assert (status, error["error"]["code"]) == expected, query
        with urllib.request.urlopen(base + "/index.html") as resp:
            page = resp.read().decode("utf-8")
        assert page.index('id="spectrumPanel"') < page.index('id="morphologyReview"')
        assert page.index("/reader_spectrum.js") < page.index("/app.js")
        with urllib.request.urlopen(base + "/reader_spectrum.js") as resp:
            assert resp.read() == (ASSETS / "reader_spectrum.js").read_bytes()
    finally:
        server.stop()


PANEL_PREAMBLE = r"""
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert');
class Element {
  constructor(tag) {
    this.tagName = tag; this.children = []; this.listeners = {}; this.dataset = {}; this.hidden = false;
    this._text = ''; this.value = ''; this.clientWidth = 0;
    const names = new Set();
    this.classList = {toggle(name, force) { if (force ?? !names.has(name)) names.add(name); else names.delete(name); },
                      add(...added) { added.forEach(n => names.add(n)); }, remove(...removed) { removed.forEach(n => names.delete(n)); },
                      contains(name) { return names.has(name); }};
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  dispatch(type, event = {}) { for (const fn of this.listeners[type] || []) fn({preventDefault() {}, stopPropagation() {}, ...event}); }
  setAttribute() {} getBoundingClientRect() { return {left: 0, width: 400}; }
  reportValidity() { return !(this.required && this.value === ''); }
  getContext() { return new Proxy({}, {get: () => () => {}}); }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text; }
  get valueAsNumber() { return Number(this.value); }
}
const elements = {};
const document = {
  getElementById(id) { return elements[id] ||= new Element(id); },
  createElement(tag) { return new Element(tag); },
  addEventListener() {},
};
const window = {devicePixelRatio: 1, brainlensI18n: {
  language: 'en', t: (key, params = {}) => key.replace(/\{(\w+)\}/g, (token, name) => name in params ? String(params[name]) : token)}};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), {
  window, document, Option: class {constructor(text, value) { this.textContent = text; this.value = value; }},
  getComputedStyle: () => ({getPropertyValue: () => ''}), ResizeObserver: class {observe() {}},
});
const requests = [], jumps = [];
let current = null;
const getJSON = (path, params) => new Promise((resolve, reject) => requests.push({path, params, resolve, reject}));
// The reader centres its window on the requested time and focuses the requested channel.
const panel = window.createReaderSpectrumPanel({context: () => current, getJSON,
  jump: async (channel, seconds) => { jumps.push([channel, seconds]);
    current = {...current, start: Math.max(0, seconds - current.seconds / 2), focus: channel}; return true; }});
const tick = () => new Promise(resolve => setTimeout(resolve, 0));
const el = id => elements[id];
const text = node => node.children.length ? node.children.map(text).join('|') : node.textContent;
const rows = () => el('spectrumQcBody').children.map(row => row.children[0].children[0].textContent);
const cell = (row, index) => text(el('spectrumQcBody').children[row].children[index]);
const spectrum = name => ({channel_id: name, channel_name: name, channel_space: 'acquired', units: 'µV²/Hz',
  sfreq_hz: 1000, resolution_hz: 0.5, nperseg: 2000, segments: 9, analyzed_seconds: 10, nonfinite_samples: 0,
  nyquist_hz: 500, lowpass_hz: 300, freqs_hz: [0, 0.5, 1], psd: [0, 1e-3, 2e-3],
  pieces: [{start_seconds: 2, end_seconds: 12, samples: 10000, segments: 9}]});
const channel = name => ({channel_id: name, channel_name: name, status: 'ok', reason: null, analyzed_seconds: 10, peak: {hz: 60, psd: 1}});
const tableRow = (name, extra = {}) => ({channel_id: name, channel_name: name, position: 0, status: 'ok', reason: null,
  analyzed_seconds: 10, peak_hz: 60, assessed: false, line_noise_saved: null, line_noise_saved_peak_hz: null,
  line_noise_saved_ratio: null, line_noise_window: {'50': 1.1, '60': 2.2}, line_noise_window_ratio: 2.2,
  flat: null, amplitude_warning: null, valid_seconds: null, invalid_seconds_in_window: null, ...extra});
const response = (params, extra = {}) => ({case: params.case, recording: params.recording, recording_fingerprint: current.fingerprint,
  run_name: null, units: 'µV²/Hz', method: {}, window: {start_seconds: params.start_seconds, end_seconds: params.end_seconds, clipped: false},
  pieces: [{start_seconds: params.start_seconds, end_seconds: params.end_seconds, samples: 10000, sfreq_hz: 1000}], gaps: [],
  acquired_seconds: params.end_seconds - params.start_seconds, resolution: {requested_hz: 0.5, allowed_hz: [0.25, 0.5, 1, 2, 4], reduced: false},
  montage: {mode: 'acquired', run_name: null, run_reference_mode: null},
  channels: params.channels.split(',').map(channel),
  spectra: params.channels.split(',').map(spectrum),
  table: params.channels.split(',').map((name, position) => tableRow(name, {position})),
  qc: {status: 'no_run', run_name: 'baseline', source: null, reason: 'no_run', line_noise_frequencies_hz: [50, 60],
       assessed_seconds: null, unmapped_channel_count: 0},
  limits: {max_window_seconds: 60, max_overlay_channels: 2, max_points: 4096}, ...extra});
const plain = value => JSON.parse(JSON.stringify(value));
for (const [id, value] of [['spectrumResolution', '0.5'], ['spectrumWindowMode', 'visible'], ['spectrumRange', 'line'],
                           ['spectrumSort', 'saved']]) el(id).value = value;   // Defaults declared by index.html.
el('spectrumStart').required = el('spectrumEnd').required = true;
"""


def _replay_panel(scenario):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to replay reader_spectrum.js")
    program = PANEL_PREAMBLE + "(async () => {\n" + scenario + "\n})().catch(err => { console.error(err); process.exitCode = 1; });\n"
    run = subprocess.run([node, "-e", program, str(ASSETS / "reader_spectrum.js")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_panel_requests_overlay_window_and_row_click_route():
    _replay_panel(r"""
  current = {case: 'case', recording: 'rec', run_name: null, fingerprint: 'fp', duration: 40, start: 8, seconds: 8, focus: 'A2',
             channels: [{id: 'ch0000', name: 'A1', unit: 'V'}, {id: 'ch0001', name: 'A2', unit: 'V'},
                        {id: 'ch0002', name: 'X1', unit: 'unknown'}]};
  await panel.sync();                                   // Discoverable in the normal reader, silent while closed.
  assert.equal(el('spectrumPanel').hidden, false);
  assert.equal(requests.length, 0);
  assert.deepEqual(plain(el('spectrumChannelA').children.map(o => o.value)), ['A1', 'A2']);   // No unverified unit offered.
  assert.deepEqual(plain(el('spectrumChannelB').children.map(o => o.value)), ['', 'A1', 'A2']);
  el('spectrumPanel').open = true;
  el('spectrumPanel').dispatch('toggle');
  assert.equal(requests.length, 1);
  assert.equal(requests[0].path, '/api/spectrum');
  assert.equal(plain(requests[0].params).channels, 'A2');                                     // The reader's focus channel.
  assert.deepEqual(plain([requests[0].params.case, requests[0].params.recording, requests[0].params.run_name]),
                   ['case', 'rec', null]);
  assert.deepEqual(plain([requests[0].params.start_seconds, requests[0].params.end_seconds,
                          requests[0].params.resolution_hz]), [8, 16, '0.5']);                 // The visible reader window.
  assert.equal(el('spectrumStatus').textContent, 'Loading spectrum…');
  assert.equal(el('spectrumContent').hidden, true);
  requests[0].resolve(response(requests[0].params));
  await tick();
  assert.equal(el('spectrumContent').hidden, false);
  assert.equal(el('spectrumStatus').textContent, '');
  assert.deepEqual(plain(rows()), ['A2']);
  assert.ok(el('spectrumQcBody').children[0].classList.contains('is-current'));
  const notes = text(el('spectrumContext'));
  assert.ok(notes.includes('Acquired · Welch · Hann · 50% overlap · 0.5 Hz'));
  assert.ok(notes.includes('8–16 s · 8 s acquired in 1 piece(s)'));
  assert.ok(notes.includes('No saved QC for run baseline.'));
  assert.equal(cell(0, 1), 'Not assessed');                 // Never fabricated without a run.
  assert.equal(cell(0, 2), '2.2× at 60 Hz');
  assert.equal(el('spectrumSummary').textContent, 'Acquired spectra · no saved line-noise QC');
  await panel.sync();
  assert.equal(requests.length, 1);                        // Same context and window: no repeat request.

  // The reader pans: the spectrum follows the visible window.
  current = {...current, start: 20};
  const panned = panel.sync();
  assert.equal(requests.length, 2);
  assert.deepEqual(plain([requests[1].params.start_seconds, requests[1].params.end_seconds]), [20, 28]);
  requests[1].resolve(response(requests[1].params));
  await panned;

  // Overlay of a second user-selected channel, with piece and gap context spelled out.
  el('spectrumChannelB').value = 'A1';
  el('spectrumChannelB').dispatch('change');
  assert.equal(requests[2].params.channels, 'A2,A1');
  const overlay = response(requests[2].params);
  overlay.spectra[0].pieces[0].segments = 0;
  overlay.spectra[0].nonfinite_samples = 12;
  Object.assign(overlay.resolution, {reduced: true});
  Object.assign(overlay.window, {clipped: true});
  overlay.gaps = [{start_seconds: 24, end_seconds: 25, duration_seconds: 1}];
  requests[2].resolve(overlay);
  await tick();
  const context = text(el('spectrumContext'));
  assert.ok(context.includes('Gap 24–25 s'));
  assert.ok(context.includes('Resolution reduced to fit the longest recorded piece.'));
  assert.ok(context.includes('1 piece(s) shorter than one segment excluded'));
  assert.ok(context.includes('12 nonfinite samples excluded') && context.includes('Window clipped to the recording.'));

  // Custom window: bounds are checked before any request; a valid one replaces the visible window.
  el('spectrumWindowMode').value = 'custom';
  el('spectrumWindowMode').dispatch('change');
  assert.equal(el('spectrumCustomWindow').hidden, false);
  assert.deepEqual(plain([el('spectrumStart').value, el('spectrumEnd').value]), ['20', '28']);   // Prefilled.
  el('spectrumStart').value = '30';
  el('spectrumEnd').value = '100';
  el('spectrumEnd').dispatch('change');
  assert.equal(requests.length, 3);
  assert.equal(el('spectrumStatus').textContent, 'Enter a window inside 0–40 s that is at most 60 s long.');
  el('spectrumEnd').value = '36';
  el('spectrumEnd').dispatch('change');
  assert.equal(requests.length, 4);
  assert.deepEqual(plain([requests[3].params.start_seconds, requests[3].params.end_seconds]), [30, 36]);
  el('spectrumResolution').value = '1';
  el('spectrumResolution').dispatch('change');
  assert.equal(requests[4].params.resolution_hz, '1');
  requests[3].resolve(response(requests[3].params));
  requests[4].resolve(response(requests[4].params));
  await tick();
  assert.equal(el('spectrumStatus').textContent, '');

  // Row click navigates the acquired channel at the window centre, then plots that channel.
  el('spectrumQcBody').children[1].dispatch('click');
  await tick();
  assert.deepEqual(plain(jumps), [['A1', 33]]);
  assert.equal(el('spectrumChannelA').value, 'A1');
  assert.equal(requests[5].params.channels, 'A1');          // B was A1 already: no duplicate request.
  assert.deepEqual(plain([requests[5].params.start_seconds, requests[5].params.end_seconds]), [30, 36]);
  requests[5].resolve(response(requests[5].params));
  await tick();
  assert.deepEqual(plain(rows()), ['A1']);
  // Channel A keeps the explicit choice rather than following the reader focus.
  el('spectrumChannelB').value = 'A2';
  current = {...current, focus: 'A2', start: 0};
  el('spectrumWindowMode').value = 'visible';
  el('spectrumWindowMode').dispatch('change');
  assert.equal(requests[6].params.channels, 'A1,A2');
  assert.deepEqual(plain([requests[6].params.start_seconds, requests[6].params.end_seconds]), [0, 8]);
  requests[6].resolve(response(requests[6].params));
  await tick();

  // A custom window belongs to its recording: another recording falls back to the visible window.
  el('spectrumWindowMode').value = 'custom';
  el('spectrumWindowMode').dispatch('change');
  assert.deepEqual(plain([el('spectrumStart').value, el('spectrumEnd').value]), ['30', '36']);   // Earlier choice kept
  assert.deepEqual(plain([requests[7].params.start_seconds, requests[7].params.end_seconds]), [30, 36]);
  el('spectrumStart').value = '2';
  el('spectrumEnd').value = '6';
  el('spectrumEnd').dispatch('change');
  assert.deepEqual(plain([requests[8].params.start_seconds, requests[8].params.end_seconds]), [2, 6]);
  requests[8].resolve(response(requests[8].params));
  await tick();
  current = {...current, recording: 'rec-2', fingerprint: 'fp-2', start: 12};
  const rebased = panel.sync();
  assert.equal(el('spectrumWindowMode').value, 'visible');
  assert.equal(el('spectrumCustomWindow').hidden, true);
  assert.deepEqual(plain([requests[9].params.recording, requests[9].params.start_seconds, requests[9].params.end_seconds]),
                   ['rec-2', 12, 20]);
  requests[9].resolve(response(requests[9].params));
  await rebased;

  // An incomplete custom form is stated rather than leaving a blank panel.
  el('spectrumWindowMode').value = 'custom';
  el('spectrumWindowMode').dispatch('change');
  await tick();
  const before = requests.length;
  el('spectrumEnd').value = '';
  el('spectrumEnd').dispatch('change');
  assert.equal(el('spectrumStatus').textContent, 'Enter both a window start and an end.');
  assert.equal(requests.length, before);
""")


def test_panel_drops_stale_responses_and_shows_error_and_empty_states():
    _replay_panel(r"""
  const scope = {case: 'case', recording: 'rec-a', run_name: 'base', fingerprint: 'fp-a', duration: 40, start: 0, seconds: 8,
                 focus: 'A1', channels: [{id: 'ch0000', name: 'A1', unit: 'V'}, {id: 'ch0001', name: 'A2', unit: 'V'}]};
  current = scope;
  el('spectrumPanel').open = true;
  panel.sync();                                           // rec-a request in flight, deliberately not awaited.
  await tick();
  assert.equal(requests.length, 1);
  assert.equal(el('spectrumStatus').textContent, 'Loading spectrum…');

  // The reader moves to another recording and run while the first response is still in flight.
  current = {...scope, recording: 'rec-b', run_name: null, fingerprint: 'fp-b', start: 4};
  const switched = panel.sync();
  await tick();
  assert.equal(requests.length, 2);
  assert.deepEqual(plain([requests[1].params.recording, requests[1].params.run_name, requests[1].params.start_seconds]),
                   ['rec-b', null, 4]);
  requests[0].resolve(response(requests[0].params));      // The late rec-a answer.
  await tick();
  assert.equal(el('spectrumContent').hidden, true, 'a stale document must not render');
  assert.equal(el('spectrumSummary').textContent, '');
  assert.equal(el('spectrumQcBody').children.length, 0);

  // A response bound to another recording snapshot is rejected.
  requests[1].resolve({...response(requests[1].params), recording_fingerprint: 'fp-a'});
  await switched;
  assert.equal(el('spectrumContent').hidden, true);
  assert.equal(el('spectrumStatus').textContent, 'The recording changed. Reload the reader.');

  // A failed request shows the server's reason and a later open retries it.
  el('spectrumPanel').dispatch('toggle');
  await tick();
  assert.equal(requests.length, 3);
  requests[2].reject(new Error('Source recording changed on disk.'));
  await tick();
  assert.equal(el('spectrumStatus').textContent, 'Source recording changed on disk.');
  assert.equal(el('spectrumContent').hidden, true);

  // A window inside a recording gap is an explicit empty state, not a blank plot.
  el('spectrumPanel').dispatch('toggle');
  await tick();
  const gap = requests[3];
  const empty = response(gap.params);
  Object.assign(empty, {pieces: [], spectra: [], acquired_seconds: 0, gaps: [{start_seconds: 4, end_seconds: 8, duration_seconds: 4}]});
  empty.channels = empty.channels.map(c => ({...c, status: 'no_acquired_samples', reason: 'no_acquired_samples', analyzed_seconds: 0}));
  empty.table = empty.table.map(r => ({...r, status: 'no_acquired_samples', reason: 'no_acquired_samples',
                                       line_noise_window: {}, line_noise_window_ratio: null}));
  gap.resolve(empty);
  await tick();
  assert.equal(el('spectrumContent').hidden, false);
  assert.equal(el('spectrumStatus').textContent, 'No acquired samples in this window: it lies inside a recording gap.');
  assert.ok(text(el('spectrumContext')).includes('Gap 4–8 s'));
  assert.equal(cell(0, 2), 'No acquired samples');
  assert.equal(cell(0, 4), '—');

  // Re-opening without any change keeps the shown document (no duplicate request).
  el('spectrumPanel').dispatch('toggle');
  await tick();
  assert.equal(requests.length, 4);
  // Saved QC context, derived-montage identity, flags and sorting on a new visible window.
  current = {...current, start: 16};
  const moved = panel.sync();
  await tick();
  assert.equal(requests.length, 5);
  const withQc = requests[4];
  const doc = response(withQc.params, {run_name: 'bipolar', table: [
    tableRow('A2', {position: 0, assessed: true, line_noise_saved_ratio: 3.4, line_noise_saved_peak_hz: 50, amplitude_warning: true,
                    line_noise_saved: {'50': 3.4, '60': null}, valid_seconds: 38}),
    tableRow('A1', {position: 1, assessed: true, line_noise_saved_ratio: 1.2, line_noise_saved_peak_hz: 60, flat: true,
                    line_noise_saved: {'50': 1.1, '60': 1.2}, valid_seconds: 40, invalid_seconds_in_window: 2,
                    line_noise_window: {'50': 5, '60': 5}, line_noise_window_ratio: 5}),
  ]});
  doc.qc = {status: 'available', run_name: 'bipolar', source: 'qc.json', reason: null, reference_mode: 'bipolar',
            line_noise_frequencies_hz: [50, 60], assessed_seconds: [0, 40], unmapped_channel_count: 1};
  doc.montage = {mode: 'acquired', run_name: 'bipolar', run_reference_mode: 'bipolar'};
  withQc.resolve(doc);
  await moved;
  assert.deepEqual(plain(rows()), ['A2', 'A1']);         // Server order (saved line noise worst first) is preserved.
  assert.equal(el('spectrumSummary').textContent, 'A2 · 3.4× at 50 Hz');
  assert.equal(cell(0, 1), '3.4× at 50 Hz');
  assert.equal(cell(0, 2), '2.2× at 60 Hz');
  assert.equal(cell(0, 3), 'Amplitude warning');
  assert.equal(cell(1, 1), '1.2× at 60 Hz');
  assert.equal(cell(1, 3), 'Flat|Invalid 2 s');
  assert.equal(cell(1, 4), '10');
  const notes = text(el('spectrumContext'));
  assert.ok(notes.includes('Saved QC · run bipolar · qc.json · assessed 0–40 s'));
  assert.ok(notes.includes('Run bipolar analyzed a bipolar montage. Spectra and QC here are acquired contacts only.'));
  assert.ok(notes.includes('1 saved QC entries match no acquired channel and are not shown.'));
  el('spectrumSort').value = 'window';
  el('spectrumSort').dispatch('change');
  assert.deepEqual(plain(rows()), ['A1', 'A2']);         // Measured in this window: 5 > 2.2.
  el('spectrumSort').value = 'name';
  el('spectrumSort').dispatch('change');
  assert.deepEqual(plain(rows()), ['A2', 'A1']);         // Display order.

  // Blinded review or leaving the reader withdraws the context: the panel hides and keeps nothing.
  current = null;
  await panel.sync();
  assert.equal(el('spectrumPanel').hidden, true);
  assert.equal(el('spectrumContent').hidden, true);
  assert.equal(el('spectrumQcBody').children.length, 0);
  assert.equal(el('spectrumSummary').textContent, '');
""")


@pytest.mark.skipif(_find_chrome() is None, reason="Google Chrome / Chromium not installed")
def test_browser_reader_spectrum_panel_follows_window_navigates_and_respects_blinding(reader_cdp):
    """Real app.js wiring in headless Chrome: discoverable band, visible-window request, row click, i18n, blinding."""
    cdp = reader_cdp
    latest = """(() => {
        const url = performance.getEntriesByType('resource').map(r => new URL(r.name)).filter(u => u.pathname === '/api/spectrum').at(-1);
        return url ? Object.fromEntries(url.searchParams) : null; })()"""
    # Present in the normal reader as a collapsed band inside the reader column; silent until opened.
    assert cdp.eval("document.getElementById('spectrumPanel').hidden") is False
    assert cdp.eval("document.getElementById('spectrumPanel').open") is False
    assert cdp.eval("document.querySelector('.reader-main #spectrumPanel') !== null")
    assert cdp.eval("document.getElementById('spectrumChannelA').options.length") == 24
    assert cdp.eval(latest) is None
    cdp.eval("document.getElementById('spectrumPanel').open = true")
    _reader_wait(cdp, "document.querySelectorAll('#spectrumQcBody tr').length === 24 && !document.getElementById('spectrumContent').hidden")
    request = cdp.eval(latest)
    assert (request["case"], request["recording"], request["run_name"], request["start_seconds"], request["end_seconds"]) == (
        "CaseA", "CaseA", "baseline", "0", "8")
    assert cdp.eval("document.getElementById('spectrumChannelA').value") == request["channels"]
    assert cdp.eval("document.getElementById('spectrumStatus').textContent") == ""
    width, client_width = cdp.eval("[document.getElementById('spectrumCanvas').width, document.getElementById('spectrumCanvas').clientWidth]")
    assert client_width > 200 and width == round(client_width * 2)
    context = cdp.eval("document.getElementById('spectrumContext').textContent")
    assert "Saved QC · run baseline · qc.json" in context and "Acquired · Welch · Hann · 50% overlap" in context
    assert re.search(r"× at \d+ Hz", cdp.eval("document.getElementById('spectrumSummary').textContent"))
    assert re.search(r"^\d+(\.\d+)?× at \d+ Hz$", cdp.eval("document.querySelector('#spectrumQcBody tr').children[1].textContent"))

    # A custom window replaces the visible one; a row click opens that acquired contact at the window centre.
    _reader_change(cdp, "spectrumWindowMode", "custom")
    assert cdp.eval("[document.getElementById('spectrumStart').value, document.getElementById('spectrumEnd').value]") == ["0", "8"]
    cdp.eval("""(() => { const end = document.getElementById('spectrumEnd');
        document.getElementById('spectrumStart').value = '12'; end.value = '18'; end.dispatchEvent(new Event('change', {bubbles: true})); })()""")
    _reader_wait(cdp, f"(() => {{ const r = {latest}; return r && r.start_seconds === '12' && r.end_seconds === '18'"
                      " && !document.getElementById('spectrumContent').classList.contains('is-loading'); })()")
    target = cdp.eval("""(() => { const button = document.querySelectorAll('#spectrumQcBody .evidence-contact')[5];
        const name = button.textContent; button.click(); return name; })()""")
    _reader_wait(cdp, "Number(readerRequest()?.get('start_seconds')) === 11")     # 15 s centred in the 8 s page
    assert cdp.eval("document.getElementById('readerStartInput').value") == "11.0"
    assert cdp.eval("document.getElementById('spectrumChannelA').value") == target

    # Display language covers the panel's own text and its rebuilt option and header labels.
    cdp.eval("document.getElementById('languageBtn').click()")
    _reader_wait(cdp, "document.documentElement.lang === 'zh-CN' && document.getElementById('spectrumContext').textContent.includes('采集信号')")
    assert "功率谱与质量控制" in cdp.eval("document.querySelector('#spectrumPanel > summary').textContent")
    assert cdp.eval("document.getElementById('spectrumChannelB').options[0].textContent") == "无"
    assert cdp.eval("document.querySelector('#spectrumPanel thead').textContent").count("工频噪声") == 2
    cdp.eval("document.getElementById('languageBtn').click()")
    _reader_wait(cdp, "document.documentElement.lang === 'en' && document.getElementById('spectrumContext').textContent.includes('Acquired')")

    # Blinded review withdraws the panel and the server refuses the shared view.
    cdp.eval("document.getElementById('blindedToggle').click()")
    _reader_wait(cdp, "document.getElementById('spectrumPanel').hidden === true")
    assert cdp.eval("fetch('/api/spectrum?case=CaseA&recording=CaseA&blind_for=clinician').then(r => r.status)") == 403
    cdp.eval("document.getElementById('blindedToggle').click()")
    _reader_wait(cdp, "!document.getElementById('spectrumPanel').hidden && !document.getElementById('spectrumContent').hidden")
    # The custom window belonged to the earlier context: the panel follows the reader's visible window again.
    assert cdp.eval("document.getElementById('spectrumWindowMode').value") == "visible"
    assert cdp.eval("document.getElementById('spectrumCustomWindow').hidden") is True
    # Overlapping reader reloads can briefly leave the spectrum one request behind; it converges on the visible window.
    _reader_wait(cdp, f"""(() => {{ const u = {latest}; const page = readerRequest();
        return u && page && u.start_seconds === page.get('start_seconds') && !document.getElementById('spectrumContent').hidden
               && !document.getElementById('spectrumContent').classList.contains('is-loading'); }})()""")
    request = cdp.eval(latest)
    assert float(request["end_seconds"]) == float(request["start_seconds"]) + 8
    assert "blind_for" not in cdp.eval("""performance.getEntriesByType('resource').map(r => new URL(r.name))
        .filter(u => u.pathname === '/api/spectrum').at(-1).search""")
