"""Exercise actual Reader selections and the durable reviewed-interval transaction."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from brainlens.io_readers import inspect_case
from brainlens.manual_events import save_manual_events
from brainlens.morphology import search_similar
from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from brainlens.workbench_http import WorkbenchHTTPServer
from test_browser_cdp import _reader_wait, reader_cdp
from test_morphology import FS, REPEATS, _write


@pytest.fixture
def waves(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    src = tmp_path / "MorphReview"
    src.mkdir()
    _write(src / "first.edf")
    _write(src / "second.edf", labels=("LA2", "LA1"), starts=[1500], seed=5)
    _write(src / "undocumented.edf", reference="unknown", description=None)
    store = WorkbenchStore(tmp_path / "morph_workspace")
    case = inspect_case(str(src), workspace_dir=store.root)["case"]
    return store, case


def _selection(store, case):
    return {"recording": "first", "channel": "LA1", "channel_id": "ch0000", "channel_space": "acquired",
            "reference": "common", "recording_fingerprint": store.load_recording(case, "first").fingerprint,
            "run_name": None, "analysis_signature": None, "start_seconds": .5, "end_seconds": .62,
            "verdict": "confirm", "role": "researcher", "author": "reader", "operation_id": "selection-op",
            "source": "manual_selection"}


def test_batch_atomic_retry_and_binding(waves):
    store, case = waves
    item = _selection(store, case)
    for change in [dict(recording_fingerprint="stale"), dict(reference="wrong"), dict(channel_id="ch0001"),
                   dict(start_seconds=-.1), dict(end_seconds=9), dict(role="typo"), dict(candidate_id="fake"),
                   dict(source="morphology_search", job_id="expired"), dict(blind_for="reader")]:
        with pytest.raises(ToolkitError):
            save_manual_events(store, case, [item, {**item, "operation_id": "other", **change}], jobs={})
        assert store.load_judgments(case) == []
    with ThreadPoolExecutor(max_workers=3) as pool:
        counts = list(pool.map(lambda _: save_manual_events(store, case, [item], jobs={})["created"], range(3)))
    assert sorted(counts) == [0, 0, 1]
    row, = store.load_judgments(case)
    assert row["kind"] == "manual_event" and row["binding"] == "recording" and not row.get("event_id")
    assert row["role"] == "researcher" and row["interval_seconds"] == [.5, .62]
    with pytest.raises(ToolkitError) as err:
        save_manual_events(store, case, [{**item, "verdict": "artifact"}], jobs={})
    assert err.value.code == "operation_conflict"


def test_candidate_verifies_both_template_and_target(waves, tmp_path):
    store, case = waves
    result = search_similar(store, case, "first", channel="LA1", start_seconds=.5, end_seconds=.625,
                            target_recordings=["second"], min_score=.99)
    row, = result["candidates"]
    job = {"match": {"kind": "similar_waveforms", "status": "complete", "result": result}}
    item = {**_selection(store, case), **row, "candidate_id": row["id"], "source": "morphology_search", "job_id": "match"}
    with pytest.raises(ToolkitError, match="differs"):
        save_manual_events(store, case, [{**item, "score": .12}], jobs=job)
    (tmp_path / "MorphReview" / "first.edf").unlink()
    with pytest.raises(ToolkitError):
        save_manual_events(store, case, [item], jobs=job)
    assert not store.load_judgments(case)


def _drag(cdp, start, end):
    rect = cdp.eval("""(() => {
        const el = document.querySelector('#mcCanvas');
        el.scrollIntoView({block:'center'});
        const r=el.getBoundingClientRect(), data=window.morphCanvas;
        return {x:r.left+84, y:r.top+32, width:r.width-100, start:data.start_seconds,
                span:data.end_seconds-data.start_seconds};
    })()""")
    x1, x2 = [rect["x"] + (time - rect["start"]) / rect["span"] * rect["width"] for time in [start, end]]
    cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x1, "y": rect["y"], "modifiers": 8,
                                          "button": "left", "clickCount": 1})
    cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x2, "y": rect["y"], "buttons": 1, "modifiers": 8})
    cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x2, "y": rect["y"], "modifiers": 8,
                                          "button": "left", "clickCount": 1})
    _reader_wait(cdp, "!document.querySelector('#selectionBar').classList.contains('hidden') && !document.querySelector('#findSimilarBtn').disabled")

def _capture_wave(cdp):
    cdp.eval("""(async()=>{const u=performance.getEntriesByType('resource').map(r=>new URL(r.name))
                .filter(u=>u.pathname==='/api/multichannel').at(-1);
                window.morphCanvas=await(await fetch(u)).json(); return true;})()""")


def test_reader_morphology_and_manual_review(waves, reader_cdp):
    store, case = waves
    server = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    base = server.start().rstrip("/")
    cdp = reader_cdp
    try:
        cdp.send("Page.navigate", {"url": f"{base}/?case={case}&recording=first&view=reader"})
        _reader_wait(cdp, "location.port === " + json.dumps(base.rsplit(":", 1)[1]) +
                     " && window.readerFrame?.plotWidth && readerRequest()?.get('recording') === 'first'")
        _capture_wave(cdp)
        _drag(cdp, .51, .61)
        panel = "#morphologyReview"
        cdp.eval("document.querySelector('#findSimilarBtn').click()")
        _reader_wait(cdp, f"document.querySelectorAll('{panel} tbody tr').length === 2")
        assert not store.load_judgments(case)
        cdp.eval(f"""(()=>{{const p=document.querySelector('{panel}');p.querySelector('details').open=true;
                 for(const key of ['second','undocumented'])p.querySelector('input[value="'+key+'"]').click();
                 [...p.querySelectorAll('button')].find(b=>b.textContent==='Search again').click()}})()""")
        _reader_wait(cdp, f"document.querySelectorAll('{panel} tbody tr').length === 3")
        assert cdp.eval(f"document.querySelector('{panel}').textContent.includes('undocumented')")
        assert cdp.eval(f"document.querySelectorAll('{panel} svg').length") == 4
        cdp.eval(f"document.querySelector('{panel} thead input').click()")
        cdp.eval(f"document.querySelector('{panel} [data-verdict=confirm]').click()")
        _reader_wait(cdp, f"document.querySelector('{panel} [data-morph-status]')?.textContent.includes('Saved 3')")
        rows = store.load_judgments(case)
        assert len(rows) == 3 and all(r["verdict"] == "confirm" and r.get("morphology_candidate_id") for r in rows)
        assert sorted(r["channel_id"] for r in rows) == ["ch0000", "ch0000", "ch0001"]
        assert sorted(r["interval_seconds"][0] for r in rows if r["recording"] == "first") == pytest.approx(
            [i / FS + .01 for i in REPEATS], abs=.02)
        assert all(r["morphology_template"]["recording"] == "first" for r in rows)
        # The reader can mark the original source without a detector or search job.
        cdp.eval("document.querySelector('#manualEventBtn').click()")
        cdp.eval(f"document.querySelector('{panel} [data-verdict=uncertain]').click()")
        _reader_wait(cdp, f"document.querySelector('{panel} [data-morph-status]')?.textContent.includes('Saved 1')")
        manual = store.load_judgments(case)[-1]
        assert manual["source"] == "manual_selection" and not manual.get("morphology_candidate_id")
        assert manual["verdict"] == "uncertain" and manual["run_name"] is None
        cdp.eval("document.querySelector('#languageBtn').click()")
        _reader_wait(cdp, f"document.querySelector('{panel} [data-verdict=artifact]')?.textContent === '伪迹'")
        cdp.eval("document.querySelector('#languageBtn').click()")
        cdp.eval("document.querySelector('#findSimilarBtn').click()")
        _reader_wait(cdp, f"document.querySelectorAll('{panel} tbody tr').length === 2")
        cdp.eval(f"""(()=>{{const p=document.querySelector('{panel}');p.querySelector('details').open=true;
                 p.querySelector('input[value=second]').click();
                 [...p.querySelectorAll('button')].find(b=>b.textContent==='Search again').click()}})()""")
        _reader_wait(cdp, f"document.querySelectorAll('{panel} tbody tr').length === 3")
        cdp.eval(f"[...document.querySelectorAll('{panel} tbody button')].find(b=>b.textContent.startsWith('second · LA1')).click()")
        row = next(r for r in rows if r["recording"] == "second")
        center = sum(row["interval_seconds"]) / 2
        _reader_wait(cdp, f"""performance.getEntriesByType('resource').map(r=>new URL(r.name))
            .some(u=>u.pathname==='/api/triad' && u.searchParams.get('recording')==='second'
            && u.searchParams.get('channel')==='LA1'
            && Math.abs(Number(u.searchParams.get('center_seconds'))-{center})<.001)""")
        _reader_wait(cdp, f"document.querySelector('{panel} strong')?.textContent === 'Review matched waveform'")
        assert cdp.eval(f"document.querySelectorAll('{panel} tbody tr').length") == 1
        cdp.eval(f"document.querySelector('{panel} [data-verdict=artifact]').click()")
        _reader_wait(cdp, f"document.querySelector('{panel} [data-morph-status]')?.textContent.includes('Saved 1')")
        focused = store.load_judgments(case)[-1]
        assert focused["recording"] == "second" and focused["verdict"] == "artifact"
        assert focused["morphology_candidate_id"] == row["morphology_candidate_id"]
        # Hold the search acknowledgment while switching identity to blinded review.
        _reader_wait(cdp, "readerRequest()?.get('recording') === 'second'")
        _capture_wave(cdp)
        _drag(cdp, .51, .61)
        cdp.eval("""(()=>{const fetchNormally=window.fetch; window.fetch=async(...args)=>{
            const response=await fetchNormally(...args);
            if(args[0]==='/api/jobs/similar-waveforms') await new Promise(r=>window.releaseSearch=r);
            return response;
        }})()""")
        cdp.eval("document.querySelector('#findSimilarBtn').click()")
        _reader_wait(cdp, "typeof window.releaseSearch === 'function'")
        cdp.eval("document.querySelector('#blindedToggle').click()")
        cdp.eval("releaseSearch()")
        _reader_wait(cdp, f"document.querySelector('{panel}').hidden && document.querySelector('#findSimilarBtn').hidden")
        assert cdp.eval(f"document.querySelector('{panel}').textContent") == ""
    finally:
        server.stop()


def test_saved_bipolar_selection_has_its_own_source(waves, reader_cdp):
    store, case = waves
    analyze_case(f"{case}/first", workspace_dir=store.root, run_name="pairs", overrides={
        "reference_mode": "bipolar", "detector_enabled": False, "highpass": 5, "lowpass": 190})
    server = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    base = server.start().rstrip("/")
    cdp = reader_cdp
    try:
        cdp.send("Page.navigate", {"url": f"{base}/?case={case}&recording=first&run=pairs&view=reader"})
        _reader_wait(cdp, "location.port === " + json.dumps(base.rsplit(":", 1)[1]) +
                     " && window.readerFrame?.plotWidth && readerRequest()?.get('run_name') === 'pairs'")
        _capture_wave(cdp)
        _drag(cdp, .51, .61)
        cdp.eval("document.querySelector('#manualEventBtn').click()")
        cdp.eval("document.querySelector('#morphologyReview [data-verdict=artifact]').click()")
        _reader_wait(cdp, "document.querySelector('#morphologyReview [data-morph-status]')?.textContent.includes('Saved 1')")
        row, = store.load_judgments(case)
        assert (row["run_name"], row["channel"], row["channel_space"], row["reference"]) == (
            "pairs", "LA1-LA2", "run_derived", "bipolar")
        assert row["analysis_signature"] and row["channel_id"].startswith("drv_") and row["binding"] == "run"
        assert not store.load_run(case, "first", "pairs")["events"]
    finally:
        server.stop()
