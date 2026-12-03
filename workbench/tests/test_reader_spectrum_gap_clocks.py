"""Cross-check the acquired sample clock and saved QC against an independent synthetic EDF+."""
import json

import edfio
import numpy as np
import pytest

from brainlens.pipeline import analyze_case
from brainlens.reader_spectrum import reader_spectrum
from brainlens.storage import WorkbenchStore


def test_discontinuous_native_rate_spectrum_and_qc_use_the_selected_clock(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    path = tmp_path / "gap.edf"
    native_fs = 64
    t = np.arange(2 * native_fs) / native_fs
    tones = np.concatenate([50 * np.sin(2 * np.pi * f * t) for f in (5, 19)])
    edfio.Edf([
        edfio.EdfSignal(np.zeros(1024), sampling_frequency=256, label="LA1", physical_dimension="uV"),
        edfio.EdfSignal(tones, sampling_frequency=native_fs, label="LA2", physical_dimension="uV"),
    ], data_record_duration=1, annotations=[edfio.EdfAnnotation(0, 0, "Synthetic")]).write(path)
    content = path.read_bytes().replace(b"EDF+C", b"EDF+D")
    for old, new in ((b"+2\x14\x14", b"+8\x14\x14"), (b"+3\x14\x14", b"+9\x14\x14")):
        assert content.count(old) == 1
        content = content.replace(old, new)
    path.write_bytes(content)
    store = WorkbenchStore(tmp_path / "ws")
    analyze_case(str(path), workspace_dir=store.root, run_name="review", overrides={
        "detector_enabled": False,
        "exclude_intervals": [{"start": 8.5, "end": 9, "channels": ["LA2"], "reason": "synthetic QC"}],
    })

    def spectrum(a, b):
        return reader_spectrum(store, "gap", "gap", run_name="review", channels=["LA2"],
                               start_seconds=a, end_seconds=b)

    # The persisted common-grid estimate contains a finite 60 Hz ratio above LA2's 32 Hz Nyquist.
    qc_file = store.resolve_workspace_artifact_path(store.load_run("gap", "gap", "review")["meta"]["qc_json_path"])
    with qc_file.open(encoding="utf-8") as source:
        saved_rows = json.load(source)["line_noise"]["channels"]
    assert next(row for row in saved_rows if row["channel_name"] == "LA2")["ratios"]["60"] is not None

    for a, b, frequency in ((0, 2, 5), (8, 10, 19)):
        doc = spectrum(a, b)
        row, = doc["spectra"]
        assert row["freqs_hz"][np.argmax(row["psd"])] == frequency
        assert row["sfreq_hz"] == native_fs and row["pieces"][0]["samples"] == 128
        assert doc["qc"]["assessed_spans_seconds"] == [[0, 2], [8, 10]]
        channel = next(r for r in doc["table"] if r["channel_name"] == "LA2")
        assert channel["line_noise_saved"] == {"50": None, "60": None}
        assert channel["line_noise_saved_ratio"] is None
        assert channel["invalid_seconds_in_window"] == (0.5 if a else 0)
    combined, = spectrum(0, 10)["spectra"]
    assert combined["segments"] == 2
    bins = dict(zip(combined["freqs_hz"], combined["psd"]))
    assert bins[5] == pytest.approx(bins[19], rel=1e-3)
