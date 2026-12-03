"""Validate CAR reference membership and target traces independently through the Reader path."""
import mne
import numpy as np
import pytest

from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from brainlens.triad_views import compute_multichannel_batch


def test_branch_qc_and_reference_subset_apply_to_all_eligible_targets(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    channels = ["LA1", "LA2", "LB1", "LB2"]
    sfreq = 256
    times = np.arange(4 * sfreq) / sfreq
    source = np.array([(35 + 10 * i) * np.sin(2 * np.pi * f * times) for i, f in enumerate((23, 7, 13, 17))])
    raw = mne.io.RawArray(source * 1e-6, mne.create_info(channels, sfreq, ch_types="seeg"), verbose=False)
    path = tmp_path / "study_raw.fif"
    raw.save(path, fmt="double", verbose=False)
    store = WorkbenchStore(tmp_path / "ws")
    result = analyze_case(str(path), workspace_dir=store.root, run_name="qc", overrides={
        "detector_enabled": False, "exclude_channels": ["LA1"],
        "exclude_intervals": [{"start": 2.0, "end": 2.2, "channels": ["LB1"]}],
    })
    name = result["case"]

    def read(pool=None):
        return compute_multichannel_batch(store, name, name, run_name="qc", start_seconds=0,
                                          duration_seconds=1, montage="average", reference_pool=pool)

    auto = read()
    assert auto["montage_details"]["reference_pool"] == ["LA2", "LB1", "LB2"]
    assert auto["montage_options"]["average"]["good_channels"] == 3
    assert {r["channel"] for r in auto["montage_details"]["excluded"]} == {"LA1"}
    subset = read("LA2,LB1")
    assert subset["montage_details"]["reference_pool"] == ["LA2", "LB1"]
    assert {row["channel_name"] for row in subset["traces"]} == {"LA2", "LB1", "LB2"}
    for doc, reference in [(auto, source[1:].mean(axis=0)), (subset, source[1:3].mean(axis=0))]:
        for row in doc["traces"]:
            idx = channels.index(row["channel_name"])
            np.testing.assert_allclose(row["values_uv"], (source[idx] - reference)[:sfreq], rtol=0, atol=1e-4)
    with pytest.raises(ToolkitError) as exc:
        read("LA1,LA2")
    assert exc.value.code == "montage_channel_not_good"
