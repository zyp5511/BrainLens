"""Shaft-to-contact navigation on a discontinuous SEEG with an injected burst."""

import json
from pathlib import Path

import edfio
import numpy as np
import pytest

from brainlens.io_readers import inspect_case
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from brainlens.trends import recording_trends
from test_browser_cdp import _reader_change, _reader_wait, reader_cdp


def _seed_recording(directory: Path, ws: Path, *, extra_contacts=False):
    source = directory / "ShaftFixture.edf"
    names = ["RB2", "LA2", "RB1", "LA1", "SC1", "SC2", "LA1-RB1"]
    if extra_contacts:
        names.extend(f"LA{i}" for i in range(3, 36))
    fs = 1024
    t = np.arange(48 * fs) / fs
    signals = []
    for name in names:
        v = 30 * np.sin(2 * np.pi * 8 * t)
        if name.startswith("LA"):
            v += 4 * np.sin(2 * np.pi * 170 * t)
        if name == "RB2":
            v += 350 * np.sin(2 * np.pi * 175 * t) * ((t >= 14) & (t < 16))
        signals.append(edfio.EdfSignal(v, sampling_frequency=fs, label=name, physical_dimension="uV",
                                       prefiltering="LP:100Hz" if name == "RB1" else "LP:400Hz"))
    # EDF+ writes a timekeeping TAL in each one-second record. Simulate a real
    # acquisition pause by moving the second piece ahead on the elapsed clock.
    edfio.Edf(signals, data_record_duration=1, annotations=[
        edfio.EdfAnnotation(0, 0, "Synthetic acquisition for shaft navigation")
    ]).write(source)
    raw = bytearray(source.read_bytes())
    ns = len(names) + 1
    header = int(raw[184:192])
    ann_samples = int(raw[256 + 216 * ns + 8*(ns-1):256 + 216 * ns + 8*ns])
    block_bytes = (fs * len(names) + ann_samples) * 2
    raw[192:197] = b"EDF+D"
    for i in range(12, 48):
        offset = header + i * block_bytes + fs * len(names) * 2
        raw[offset:offset + ann_samples * 2] = f"+{i + 208}\x14\x14".encode().ljust(ann_samples * 2, b"\0")
    source.write_bytes(raw)
    source.with_suffix(".json").write_text(json.dumps({
        "synthetic": True, "reference": "common", "markers": [
            {"start": 2, "end": 3, "label": "BAD_lead", "source": "test", "channels": ["LA1"]}
        ]
    }))
    report = inspect_case(str(source), workspace_dir=ws, modality="seeg")
    return report["case"], report["recordings"][0]["recording"]


def test_group_peak_and_coverage_computed_before_compaction(tmp_path):
    store = WorkbenchStore(tmp_path / "ws")
    case, rec = _seed_recording(tmp_path, store.root, extra_contacts=True)
    full = recording_trends(store, case, rec, measure="ripple", epoch_seconds=2)
    compact = recording_trends(store, case, rec, measure="ripple", epoch_seconds=2, compact=True)
    groups = {g["name"]: g for g in full["shaft_groups"]}
    by_id = {ch["id"]: ch["name"] for ch in full["channels"]}
    assert list(groups) == ["LA", "RB", "SC"]
    assert not any(by_id[c] == "LA1-RB1" for g in groups.values() for c in g["member_ids"])
    rb = groups["RB"]
    col = full["times_seconds"].index(222)
    assert by_id[rb["peak_channel_ids"][col]] == "RB2" and rb["available_counts"][col] == 1
    assert rb["values"][col] == pytest.approx(10*np.log10(350**2/2), abs=.05)
    assert groups["LA"]["available_counts"][:2] == [35, 34]
    assert all(rb["values"][i] is None and rb["peak_channel_ids"][i] is None
               and rb["available_counts"][i] == 0 for i in range(6, 110))
    assert compact["channel_count"] > len(compact["channels"])
    assert not any(ch["name"].startswith("SC") for ch in compact["channels"])
    small = {g["name"]: g for g in compact["shaft_groups"]}
    assert small.keys() == groups.keys()
    assert small["SC"]["member_ids"] == groups["SC"]["member_ids"]
    assert compact["epochs_per_column"] == 2
    assert small["RB"]["values"][col // 2] == rb["values"][col]
    assert small["RB"]["peak_epoch_seconds"][col // 2] == 222
    assert "shaft_groups" not in recording_trends(store, case, rec, measure="line_length")
    scalp = inspect_case(str(tmp_path / "ShaftFixture.edf"), workspace_dir=store.root, modality="scalp", case_name="Scalp")
    scalp_trends = recording_trends(store, scalp["case"], scalp["recordings"][0]["recording"], epoch_seconds=2)
    assert not scalp_trends["shaft_groups"]


def _click_cell(cdp, row, time):
    xy = cdp.eval(f"""(() => {{
      const canvas = document.querySelector('#trendHeatmap');
      canvas.scrollIntoView({{block:'center'}});
      const b = canvas.getBoundingClientRect();
      return {{x:b.left+88+{time}/256*(b.width-88), y:b.top+20*{row}+10}};
    }})()""")
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        cdp.send("Input.dispatchMouseEvent", {
            "type": kind, **xy, "button": "none" if kind == "mouseMoved" else "left", "clickCount": 1,
        })


def test_browser_shaft_drilldown_opens_injected_raw_window(tmp_path, reader_cdp):
    cdp = reader_cdp
    case, recording = _seed_recording(tmp_path, tmp_path / "ws")
    analyze_case(f"{case}/{recording}", workspace_dir=tmp_path / "ws", run_name="bipolar",
                 overrides={"reference_mode": "bipolar", "detector_enabled": False})
    origin = cdp.eval("location.origin")
    cdp.send("Page.navigate", {"url": f"{origin}/?case={case}&recording={recording}&run=bipolar&view=overview"})
    _reader_wait(cdp, f"document.querySelector('#caseSelect')?.value === '{case}'")
    cdp.eval("document.querySelector('#trendEpoch').value='2'; document.querySelector('#trendPanel').open=true")
    _reader_wait(cdp, "document.querySelector('#trendGrouping button')?.getAttribute('aria-pressed')==='true'")
    _click_cell(cdp, 1, 223)
    _reader_wait(cdp, "document.querySelector('#trendGrouping strong')?.textContent.includes('RB')")
    assert "RB2" in cdp.eval("document.querySelector('#trendReadout').textContent")
    _click_cell(cdp, 1, 223)
    _reader_wait(cdp, """window.readerRequest()?.get('focus_channel')==='RB2'""")
    bounds = cdp.eval("Object.fromEntries(window.readerRequest())")
    assert bounds["recording"] == recording and bounds["source_only"] in {"true", "1"}
    assert float(bounds["start_seconds"]) < 222 < 224 < float(bounds["start_seconds"]) + float(bounds["duration_seconds"])
    # Keep a real response from this Reader open until a later jump has selected a new time.
    cdp.eval("""(() => {
        const original = window.fetch.bind(window);
        window.fetch = async (...args) => {
            const response = await original(...args);
            const url = new URL(args[0], location.href);
            if (url.pathname === '/api/multichannel' && url.searchParams.get('start_seconds') === '215') {
                await new Promise(resolve => { window.releasePriorWave = resolve; });
            } else if (url.pathname === '/api/queue' && window.holdShaftQueue) {
                window.holdShaftQueue = false;
                await new Promise(resolve => { window.releaseShaftQueue = resolve; });
            }
            return response;
        };
        readerStartInput.value = '215';
        readerStartInput.dispatchEvent(new Event('change'));
    })()""")
    _reader_wait(cdp, "typeof window.releasePriorWave === 'function'")
    cdp.eval("document.querySelector('[data-view=overview]').click()")
    _reader_wait(cdp, "document.querySelector('#trendGrouping strong').textContent.includes('RB')")
    cdp.eval("document.querySelector('#trendGrouping button').click()")
    assert "RB2" in cdp.eval("document.querySelector('#trendReadout').textContent")
    cdp.eval("document.querySelector('#trendHeatmap').focus()")
    cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter"})
    _reader_wait(cdp, "document.querySelector('#trendGrouping strong').textContent.includes('RB')")
    # Move away from the original 222–224 s injection before opening the Reader again.
    cdp.eval("window.holdShaftQueue = true")
    _click_cell(cdp, 1, 231)
    _reader_wait(cdp, "typeof window.releaseShaftQueue === 'function'")
    cdp.eval("""(async () => {
        window.releasePriorWave();
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        window.releaseShaftQueue();
    })()""")
    _reader_wait(cdp, """(() => {
        const q = window.readerRequest();
        return q?.get('focus_channel') === 'RB2' &&
          Math.abs(Number(q.get('start_seconds')) + Number(q.get('duration_seconds')) / 2 - 231) < 0.5;
    })()""")
    cdp.eval("document.querySelector('[data-view=overview]').click()")
    _reader_wait(cdp, "document.querySelector('#trendGrouping strong').textContent.includes('RB')")
    cdp.eval("document.querySelector('#trendGrouping button').click()")
    readout = cdp.eval("document.querySelector('#trendReadout').textContent")
    assert "RB" in readout and "00:03:50" in readout
    cdp.eval("document.querySelector('#trendHeatmap').focus()")
    cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter"})
    _reader_wait(cdp, "document.querySelector('#trendGrouping strong').textContent.includes('RB')")
    cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "ArrowRight", "code": "ArrowRight"})
    cdp.eval("document.querySelector('#trendGrouping button').click()")
    readout = cdp.eval("document.querySelector('#trendReadout').textContent")
    assert "RB" in readout and "00:03:52" in readout


def test_switch_case_discards_late_shaft_response(reader_cdp):
    cdp = reader_cdp
    cdp.eval("""(() => {
      const fetchOriginal = window.fetch.bind(window);
      window.fetch = async (...args) => {
        const response = await fetchOriginal(...args);
        const url = new URL(args[0], location.href);
        if (url.pathname === '/api/trends' && url.searchParams.get('case')==='CaseA') {
          await new Promise(resolve => { window.finishCaseA = resolve; });
        }
        return response;
      };
      document.querySelector('[data-view=overview]').click();
      document.querySelector('#trendPanel').open = true;
    })()""")
    _reader_wait(cdp, "typeof window.finishCaseA === 'function'")
    _reader_change(cdp, "caseSelect", "CaseB")
    _reader_wait(cdp, """document.querySelector('#caseSelect').value==='CaseB' &&
      document.querySelector('#trendGrouping button')?.getAttribute('aria-pressed')==='true' &&
      !document.querySelector('#trendPlot').hidden""")
    cdp.eval("""document.querySelector('#trendHeatmap').focus();
      document.querySelector('#trendHeatmap').dispatchEvent(new KeyboardEvent('keydown', {key:'Enter'}))""")
    _reader_wait(cdp, "document.querySelector('#trendGrouping strong').textContent.includes('RA')")
    cdp.eval("window.finishCaseA(); new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert "RA" in cdp.eval("document.querySelector('#trendGrouping strong').textContent")
