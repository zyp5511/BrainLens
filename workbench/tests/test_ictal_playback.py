"""Exercise the peri-ictal cursor with a real acquisition and the shipped browser UI."""
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
from urllib.parse import urlencode

import mne
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from brainlens.evidence_map import get_epileptogenicity
from brainlens.ictal import resolve_onset, seizure_onset_markers
from brainlens.io_readers import inspect_case
from brainlens.io_integrity import verify_source_recording_integrity
from brainlens.io_sidecars import read_bids_events
from brainlens.models import MarkerSpec, ToolkitError
from brainlens.storage import WorkbenchStore
from brainlens.workbench_http import WorkbenchHTTPServer
from test_browser_cdp import _find_chrome, _MiniCDP, _reader_wait


def test_marker_selection_and_automatic_onset_share_rules():
    def marker(t, label, channels=()):
        return MarkerSpec(start=t, end=t, label=label, source="EDF annotation", channels=list(channels))

    markers = [marker(45, "EEG sz start"), marker(20, "Comment/ictal_onset"), marker(21, "seizure off"),
               marker(22, "post seizure"), marker(16, "sz 1", ["A1"]), marker(48, "EEG seizure end")]
    assert [m.start for m in seizure_onset_markers(markers)] == [20, 45]
    assert resolve_onset(None, markers) == 20


@pytest.fixture
def playback_case(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    folder = tmp_path / "signals"
    folder.mkdir()
    fs = 256
    t = np.arange(90 * fs) / fs
    rng = np.random.default_rng(89)
    names = ["A1", "A2", "B1", "B2"]
    data = rng.normal(0, 1e-6, (len(names), len(t))) + 3e-6 * np.sin(2 * np.pi * 6 * t)
    fast = sosfiltfilt(butter(4, [30, 80], btype="bandpass", fs=fs, output="sos"), rng.normal(0, 1, len(t)))
    for i, onset in [(0, 30), (1, 30), (2, 38)]:
        data[i] += 9e-6 * np.clip((t - onset) / 2, 0, 1) * fast
    raw = mne.io.RawArray(data, mne.create_info(names, fs, "seeg"), verbose="ERROR")
    raw.set_annotations(mne.Annotations([30, 53], [0, 0], ["eeg sz start", "sz end"]))
    path = folder / "sub-01_task-example_run-01_ieeg_raw.fif"
    raw.save(path, overwrite=True, verbose="ERROR")
    events = folder / "sub-01_task-example_run-01_events.tsv"
    events.write_text("onset\tduration\ttrial_type\tchannel\n30\t0\teeg sz start\tn/a\n"
                      "45\t0\tsz\tA1|A2\n66\t0\tsz2\tn/a\n", encoding="utf-8-sig")
    events.with_suffix(".json").write_text(json.dumps({"channel": {"Delimiter": "|"}}))
    (folder / "sub-01_task-example_run-02_events.tsv").write_text("onset\tduration\ttrial_type\n2\t0\tsz3\n")
    path.with_suffix(".json").write_text(json.dumps({
        "synthetic": True, "reference": "common",
        "spatial": {"coordinate_system": "example-template", "units": "mm", "source": "synthetic contacts",
                    "template": True, "positions": {"A1": [3, 2, 1], "A2": [3, 2, 3], "B1": [6, 3, 1]}},
    }))
    store = WorkbenchStore(tmp_path / "workspace")
    case = inspect_case(str(path), workspace_dir=store.root)["case"]
    recording, = store.list_recordings(case)
    return store, case, recording


def test_matching_bids_events_are_bound_to_registered_source_and_ei_cache(playback_case):
    store, case, recording = playback_case
    spec = store.load_recording(case, recording)
    onsets = seizure_onset_markers(spec.markers)
    assert [(m.start, m.source) for m in onsets] == [(30, "recording_annotation"), (66, "bids_events_tsv")]
    assert next(m for m in spec.markers if m.start == 45).channels == ["ch0000", "ch0001"]
    get_epileptogenicity(store, case, recording, onset_seconds=66)
    verify_source_recording_integrity(spec)
    events = next(key for key in spec.companion_files if key.endswith("_events.tsv"))
    events = Path(events)
    events.write_text(events.read_text().replace("66\t0", "67\t0"))
    with pytest.raises(ToolkitError) as exc:
        get_epileptogenicity(store, case, recording, onset_seconds=66, cached_only=True)
    assert exc.value.code == "source_recording_modified"


def test_bids_unknown_channel_cannot_become_global_and_missing_timing_is_explained(tmp_path):
    events = tmp_path / "events.tsv"
    events.write_text("onset\tduration\ttrial_type\tchannel\n1\tn/a\tsz onset\tA1,A2\n"
                      "n/a\t0\tsz\tn/a\n-3\t9\tsz\tn/a\n4\t20\tsleep\tn/a\n")
    markers, warnings = read_bids_events(events, 15, {"A1": "ch0000", "A2": "ch0001"})
    assert [(m.start, m.end) for m in markers] == [(1, 1), (4, 15)]
    assert markers[0].channels == ["A1,A2"] and not seizure_onset_markers(markers)
    assert len(warnings) == 2


@pytest.mark.skipif(not _find_chrome(), reason="Google Chrome / Chromium unavailable")
def test_recruitment_cursor_real_waveform_and_reader(playback_case, tmp_path):
    store, case, recording = playback_case
    result = get_epileptogenicity(store, case, recording, onset_seconds=30)
    times = {row["channel"]: row["detection_seconds"] for row in result["channels"]}
    assert 28 < times["A1"] < 32 and 36 < times["B1"] < 41
    server = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    base = server.start().rstrip("/")
    profile = tmp_path / "chrome"
    args = [_find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
            f"--user-data-dir={profile}", "about:blank"]
    chrome = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cdp = None
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.monotonic() + 15
        while not port_file.is_file() and chrome.poll() is None and time.monotonic() < deadline:
            time.sleep(.05)
        port = port_file.read_text().splitlines()[0]
        with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
            tab = next(item for item in json.load(response) if item["type"] == "page")
        cdp = _MiniCDP(tab["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Page.navigate", {"url": base + "/?" + urlencode({
            "case": case, "recording": recording, "view": "overview",
        })})
        _reader_wait(cdp, "document.querySelector('#ictalSeizure')?.options.length === 3")
        cdp.eval("ictalSeizure.selectedIndex=1; ictalSeizure.dispatchEvent(new Event('change')); loadEpileptogenicity.click()")
        _reader_wait(cdp, "document.querySelector('#ictalTime') && ictalSpaceLabel.textContent.includes('example-template')")
        assert "eeg sz start" in cdp.eval("evidenceStatus.textContent")
        assert cdp.eval("ictalSpaceLabel.textContent.includes('TEMPLATE')")
        cdp.eval("ictalTime.value='34'; ictalTime.dispatchEvent(new Event('input'))")
        assert cdp.eval("ictalSpace.querySelector('[data-contact=A1]').dataset.recruited") == "true"
        assert cdp.eval("ictalSpace.querySelector('[data-contact=B1]').dataset.recruited") == "false"
        cdp.eval("document.querySelector('[data-ictal-contact=B1]').click()")
        _reader_wait(cdp, "ictalWaveLabel.textContent.startsWith('B1') && !ictalWave.hidden")
        assert float(cdp.eval("ictalTime.value")) == pytest.approx(times["B1"])
        assert cdp.eval("ictalSpace.querySelector('[data-contact=B1]').dataset.recruited") == "true"
        cdp.eval("ictalPlay.click()")
        _reader_wait(cdp, f"Number(ictalTime.value) > {times['B1'] + .1}")
        cdp.eval("ictalPlay.click()")
        cursor = float(cdp.eval("ictalTime.value"))
        cdp.eval("ictalOpenReader.click()")
        triad_time = _reader_wait(cdp, """(() => {
          const urls = performance.getEntriesByType('resource').map(entry => new URL(entry.name));
          const q = urls.findLast(u => u.pathname === '/api/triad' && u.searchParams.get('channel') === 'B1');
          return q?.searchParams.get('center_seconds')
        })()""")
        assert float(triad_time) == pytest.approx(cursor, abs=.01)
        start = float(cdp.eval("readerStartInput.value"))
        assert start <= cursor <= start + float(cdp.eval("readerDurSelect.value"))
        cdp.eval("""document.querySelector('.view-tab[data-view="overview"]').click()""")
        cdp.eval("ictalSeizure.selectedIndex=2; ictalSeizure.dispatchEvent(new Event('change')); loadEpileptogenicity.click()")
        _reader_wait(cdp, "document.querySelector('#ictalTime')?.value === '66'")
        assert "bids_events_tsv" in cdp.eval("evidenceStatus.textContent")
        cdp.eval("eiOnsetSeconds.value=1; eiOnsetSeconds.dispatchEvent(new Event('input')); loadEpileptogenicity.click()")
        _reader_wait(cdp, "document.querySelector('#ictalTime')?.value === '1'")
        assert cdp.eval("ictalSpace.querySelectorAll('[data-recruited=true]').length") == 0
        assert "insufficient_valid_baseline" in cdp.eval("evidenceResult.textContent")
        cdp.eval("""document.querySelector('.view-tab[data-view="reader"]').click(); blindedToggle.click()""")
        _reader_wait(cdp, "blindedToggle.checked && !document.querySelector('#ictalTime')")
        assert not cdp.exceptions
    finally:
        if cdp:
            cdp.close()
        chrome.terminate()
        try:
            chrome.wait(timeout=4)
        except subprocess.TimeoutExpired:
            chrome.kill()
            chrome.wait()
        server.stop()
