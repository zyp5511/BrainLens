"""Exercise the Reader's trigger-preview, annotation-save and averaging routes together."""

import json
from urllib.request import Request, urlopen

import edfio
import numpy as np

from brainlens.io_readers import inspect_case
from brainlens.workbench_http import WorkbenchHTTPServer


def test_previewed_edges_become_local_epoch_onsets(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    fs = 1000
    starts = (750, 1750, 2750)
    pulse = np.zeros(4000)
    eeg = np.zeros_like(pulse)
    for number, index in enumerate(starts, 1):
        pulse[index:index + 10] = 500
        eeg[index + 40] = 12 * number
    source = tmp_path / "trials.edf"
    edfio.Edf([
        edfio.EdfSignal(samples, fs, label=name, physical_dimension="uV")
        for samples, name in ((pulse, "DC1"), (eeg, "A1"))
    ]).write(source)
    server = WorkbenchHTTPServer(tmp_path / "ws")
    case = inspect_case(str(source), workspace_dir=server.store.root)["case"]
    recording, = server.store.list_recordings(case)
    rec = server.store.load_recording(case, recording)
    target = {"case": case, "recording": recording, "fingerprint": rec.fingerprint}
    base = server.start().rstrip("/")

    def post(route, body):
        req = Request(base + route, data=json.dumps({**target, **body}).encode(),
                      headers={"X-BrainLens-Token": server.auth_token, "Content-Type": "application/json"})
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    try:
        trigger = {"channel": "DC1", "threshold_uv": 250, "start": 0, "end": 3.5, "label": "Stim"}
        preview = post("/api/trigger-events/preview", trigger)
        assert preview["window"] == {"start_seconds": 0, "end_seconds": 3.5, "duration_seconds": 3.5}
        np.testing.assert_array_equal(preview["onsets_seconds"], np.array(starts) / fs)
        average = {"source": "local", "label": "Stim", "channels": ["A1"],
                   "pre_ms": 20, "post_ms": 60, "baseline": True}
        assert post("/api/event-average", average)["n_events"] == 0
        save = {**trigger, "preview_digest": preview["preview_digest"]}
        assert post("/api/trigger-events/save", save)["saved"] == 3
        assert post("/api/trigger-events/save", save)["saved"] == 0
        curve, = post("/api/event-average", average)["series"]
        assert curve["n_included"] == 3
        peak = np.argmax(curve["mean_uv"])
        assert curve["times_ms"][peak] == 40
        np.testing.assert_allclose(curve["mean_uv"][peak], 24, atol=0.001)
        np.testing.assert_allclose(curve["sem_uv"][peak], 12 / np.sqrt(3), atol=0.001)
    finally:
        server.stop()
