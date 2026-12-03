from brainlens.event_average import event_average
from test_long_recordings import _register, _synthetic_edf


def test_pre_only_epochs_require_an_observed_trigger_sample(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    path = _synthetic_edf(tmp_path / "clock_ieeg.edf", [0, 1, 8, 9])
    table = path.with_name("clock_events.tsv")
    table.write_text("onset\tduration\ttrial_type\n"
                     "0.5\t0\tprobe\n2\t0\tprobe\n4\t0\tprobe\n8.5\t0\tprobe\n10\t0\tprobe\n"
                     "1.9999\t0\trounded\n9.9999\t0\trounded\n")
    store, case, rec = _register(path, tmp_path / "ws")
    body = dict(case=case, recording=rec.slug, fingerprint=rec.fingerprint, source="acquisition",
                channels=["LA1"], pre_ms=50, post_ms=0, baseline=False)
    row, = event_average(store, {**body, "label": "probe"})["series"]
    assert (row["n_total"], row["n_included"]) == (5, 2)
    assert (row["rejected"]["gap"], row["rejected"]["edge"]) == (2, 1)
    rounded, = event_average(store, {**body, "label": "rounded"})["series"]
    assert rounded["n_included"] == 0
    assert (rounded["rejected"]["gap"], rounded["rejected"]["edge"]) == (1, 1)
