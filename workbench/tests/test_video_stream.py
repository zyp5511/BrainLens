"""Real WebM seeking, held-out flash events, and Reader navigation."""

import hashlib
import json
import shutil
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlencode

import mne
import numpy as np
import pytest
from brainlens.io_readers import inspect_case
from brainlens.storage import WorkbenchStore
from brainlens.video_sync import video_manifest_path
from brainlens.workbench_http import WorkbenchHTTPServer
from test_browser_cdp import _reader_wait, reader_cdp

__all__ = ["reader_cdp"]
MEDIA = Path(__file__).parent / "fixtures" / "video_sync_flashes.webm"
# Measured EEG recording times. The separately encoded camera flashes begin on frames 76 and 227 (25 fps).
EVENTS = (2.02, 8.02)


@pytest.fixture
def video_case(tmp_path):
    spec_path = tmp_path / "Pulse.fif"
    fs = 200
    volts = np.zeros((1, fs * 11))
    for sec in EVENTS:
        first = round(fs * sec)
        volts[0, first : first + 8] = 100e-6
    raw = mne.io.RawArray(volts, mne.create_info(["A1"], fs, "seeg"), verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(EVENTS, [0.04, 0.04], ["green pulse", "red pulse"])
    )
    raw.save(spec_path, verbose="ERROR")
    spec_path.with_suffix(".json").write_text('{"synthetic":true,"reference":"common"}')
    store = WorkbenchStore(tmp_path / "ws-video")
    case = inspect_case(str(spec_path), workspace_dir=store.root)["case"]
    (rec,) = store.list_recordings(case)
    spec = store.load_recording(case, rec)
    shutil.copyfile(MEDIA, tmp_path / "camera.webm")
    manifest = video_manifest_path(spec)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "Artificial light and EEG pulse",
                "recording_fingerprint": spec.fingerprint,
                "video": {
                    "path": "camera.webm",
                    "duration_seconds": 12,
                    "fps": 25,
                    "sha256": hashlib.sha256(MEDIA.read_bytes()).hexdigest(),
                },
                "eeg_start_seconds": 0,
                "eeg_end_seconds": 10,
                "anchors": [
                    {"eeg_seconds": 0, "video_seconds": 1},
                    {"eeg_seconds": 10, "video_seconds": 11.08},
                ],
                "gaps": [
                    {
                        "eeg_start_seconds": 5,
                        "eeg_end_seconds": 6,
                        "reason": "camera paused",
                    }
                ],
            }
        )
    )
    return store, case, rec, spec.fingerprint, manifest


def test_real_video_http_ranges_and_bound_media(video_case):
    store, case, rec, fp, manifest = video_case
    server = WorkbenchHTTPServer(store.root)
    server.start()

    def request(url, headers=None, method="GET"):
        conn = HTTPConnection("127.0.0.1", server.port, timeout=5)
        try:
            conn.request(method, url, headers=headers or {})
            rsp = conn.getresponse()
            return rsp.status, rsp.headers, rsp.read()
        finally:
            conn.close()

    try:
        target = {"case": case, "recording": rec, "recording_fingerprint": fp}
        status, _, body = request("/api/video-sync?" + urlencode(target))
        info = json.loads(body)
        assert (
            status == 200
            and info["available"]
            and info["segments"][0]["anchor_count"] == 2
        )
        bound = {
            **target,
            "sync_id": info["sync_id"],
            "segment_id": info["segments"][0]["id"],
        }
        url = "/api/video-media?" + urlencode(bound)
        full = MEDIA.read_bytes()
        status, h, _ = request(url, method="HEAD")
        assert (
            status == 200
            and int(h["Content-Length"]) == len(full)
            and h["Accept-Ranges"] == "bytes"
        )
        assert request(url)[2] == full
        for header, first, end in [
            ("bytes=0-63", 0, 64),
            ("bytes=100-", 100, len(full)),
            ("bytes=-32", len(full) - 32, len(full)),
            ("bytes=10-9000000", 10, len(full)),
        ]:
            status, h, data = request(url, {"Range": header})
            assert status == 206 and data == full[first:end]
            assert (
                h["Content-Type"] == "video/webm"
                and h["Content-Range"] == f"bytes {first}-{end - 1}/{len(full)}"
            )
        for header in (
            "bytes=999999-",
            "bytes=15-3",
            "bytes=-0",
            "bytes=0-5,10-20",
            "other=0-3",
        ):
            status, h, body = request(url, {"Range": header})
            assert (
                status == 416
                and h["Content-Range"] == f"bytes */{len(full)}"
                and not body
            )
        assert request(url + "&blind_for=reviewer")[0] == 403
        assert request(url, {"Origin": "https://example.invalid"})[0] == 403
        assert request("/api/video-media?" + urlencode(target))[0] == 400
        for times, code in [
            ({"eeg_seconds": "5.5"}, "gap"),
            ({"eeg_seconds": "2.02"}, "mapped"),
            ({"video_seconds": "9.08"}, "mapped"),
        ]:
            status, _, data = request(
                "/api/video-sync/map?" + urlencode({**bound, **times})
            )
            assert status == 200 and json.loads(data)["status"] == code
        manifest.write_text(manifest.read_text() + " ")
        assert request(url)[0] == 409
        manifest.unlink()
        assert (
            json.loads(request("/api/video-sync?" + urlencode(target))[2])["status"]
            == "no_video"
        )
    finally:
        server.stop()


def test_browser_decoded_flashes_against_two_independent_eeg_events(
    video_case, reader_cdp
):
    store, case, rec, _, _ = video_case
    server = WorkbenchHTTPServer(store.root)
    base = server.start().rstrip("/")
    cdp = reader_cdp
    try:
        spec = store.load_recording(case, rec)
        with mne.io.read_raw_fif(spec.path, verbose="ERROR") as raw:
            ch = raw.get_data()[0]
            measured = np.flatnonzero((ch[1:] > 50e-6) & (ch[:-1] < 50e-6)) + 1
            np.testing.assert_allclose(measured / raw.info["sfreq"], EVENTS)
        cdp.send(
            "Page.navigate",
            {
                "url": base
                + "/?"
                + urlencode(
                    {
                        "case": case,
                        "recording": rec,
                        "channel": "A1",
                        "view": "reader",
                        "center_seconds": EVENTS[0],
                    }
                )
            },
        )
        _reader_wait(
            cdp,
            "document.querySelector('#videoSyncPanel') && !videoSyncPanel.hidden && window.readerRequest()?.get('case')",
        )
        cdp.eval("videoSyncPanel.open = true")
        _reader_wait(
            cdp,
            "syncVideo.readyState >= 2 && !syncVideo.seeking && !videoToEeg.disabled",
        )
        assert float(cdp.eval("syncVideo.currentTime")) == pytest.approx(
            1 + 1.008 * EVENTS[0], abs=0.01
        )
        assert "8000.0 ppm" in cdp.eval("videoClockDetails.textContent")
        # Seek through successive decoded frames, read the patch colour, find its optical onset
        # independently of the clock fit. Each probe lies one quarter-frame after its start.
        cdp.eval("""window.opticalOnset = async (first, last, component) => {
           const canvas=document.createElement('canvas'); canvas.width=80; canvas.height=64;
           const ctx=canvas.getContext('2d',{willReadFrequently:true});
           for (let n=first;n<=last;n++) {
             await new Promise(resolve => {syncVideo.addEventListener('seeked',resolve,{once:true});
               syncVideo.currentTime=(n+0.25)/25});
             ctx.drawImage(syncVideo,0,0,80,64);
             const p=ctx.getImageData(40,32,1,1).data;
             if (p[component]>160 && p[1-component]<70) return n/25;
           }
           return null;
        }""")
        seen = [cdp.eval("opticalOnset(72,81,1)"), cdp.eval("opticalOnset(222,232,0)")]
        assert seen == pytest.approx([3.04, 9.08])
        mapped = [(v - 1) / 1.008 for v in seen]
        assert max(abs(t - e) for t, e in zip(mapped, EVENTS, strict=True)) <= 1 / 25
        cdp.eval("videoToEeg.click()")
        center = _reader_wait(
            cdp,
            """(() => {const req=performance.getEntriesByType('resource')
          .map(x=>new URL(x.name)).findLast(u=>u.pathname==='/api/triad' && Number(u.searchParams.get('center_seconds'))>7);
          return req?.searchParams.get('center_seconds')})()""",
        )
        assert float(center) == pytest.approx(EVENTS[1], abs=1 / 25)
        cdp.eval("syncVideo.muted=true; syncVideo.play()")
        _reader_wait(
            cdp,
            "syncVideo.currentTime > 9.2 && !syncVideo.paused && videoSyncStatus.textContent.includes('EEG')",
        )
        cdp.eval("syncVideo.pause(); syncVideo.currentTime=6.5")
        _reader_wait(
            cdp,
            "videoToEeg.disabled && videoSyncStatus.textContent.includes('No synchronized EEG')",
        )
        cdp.eval("videoSyncPanel.open=false")
        _reader_wait(cdp, "!syncVideo.getAttribute('src')")
    finally:
        server.stop()
