import json

import edfio
import numpy as np
import pytest
from brainlens import morphology
from brainlens.io_readers import inspect_case
from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from test_long_recordings import _register, _synthetic_edf, _synthetic_segment_case

FS = 512
WIDTH = 64
SOURCE = 256
REPEATS = (1024, 2340)
PATTERN = np.random.default_rng(9).normal(0, 65, WIDTH)


def _signal(length, starts, seed):
    signal = np.random.default_rng(seed).normal(0, 5, length)
    for start in starts:
        signal[start : start + WIDTH] = PATTERN
    return signal


def _write(
    path,
    labels=("LA1", "LA2"),
    *,
    starts=(SOURCE, *REPEATS),
    reference="common",
    description="Cz acquisition",
    seed=2,
):
    data = _signal(8 * FS, starts, seed)
    data[2900 : 2900 + WIDTH] = -PATTERN
    data[3200 : 3200 + WIDTH] = PATTERN[::-1]
    other = _signal(len(data), (), seed + 1)
    signals = [
        edfio.EdfSignal(
            data if label == "LA1" else other,
            sampling_frequency=FS,
            label=label,
            physical_dimension="uV",
            physical_range=(-500, 500),
        )
        for label in labels
    ]
    edfio.Edf(signals, data_record_duration=1).write(path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "reference": reference,
                "reference_description": description,
                "channels": {
                    f"ch{i:04}": {"kind": "seeg", "contacts": [label]} for i, label in enumerate(labels)
                },
                "markers": [
                    {
                        "label": "BAD movement",
                        "start": 5,
                        "end": 5.6,
                        "channels": ["LA1"],
                        "source": "synthetic",
                    }
                ],
            }
        )
    )


def _search(store, case, slug, **opts):
    return morphology.search_similar(
        store,
        case,
        slug,
        channel="LA1",
        start_seconds=SOURCE / FS,
        end_seconds=(SOURCE + WIDTH) / FS,
        min_score=0.97,
        **opts,
    )


def test_true_repeats_at_block_edges_and_distractors(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.edf"
    _write(path, starts=(SOURCE, *REPEATS, 2650))  # last occurrence inside BAD movement
    store, case, rec = _register(path, tmp_path / "ws")
    monkeypatch.setattr(morphology, "_BLOCK_STARTS", 127)
    found = _search(store, case, rec.slug)
    assert {round(c["start_seconds"] * FS) for c in found["candidates"]} == set(REPEATS)
    assert [r["id"] for r in found["candidates"]] == [
        r["id"] for r in _search(store, case, rec.slug)["candidates"]
    ]
    assert len({r["id"] for r in found["candidates"]}) == len(REPEATS)
    for row in found["candidates"]:
        assert row["score"] > 0.9999 and row["recording_fingerprint"] == rec.fingerprint
        assert row["channel"] == "LA1" and row["channel_space"] == "acquired"
        assert row["preview_uv"] == pytest.approx(PATTERN, abs=0.02)
    assert not np.isfinite(
        morphology._scores(np.zeros(WIDTH + 2), PATTERN - PATTERN.mean(), PATTERN.var() * WIDTH)
    ).any()
    invalid = PATTERN.copy()
    invalid[3] = np.nan
    assert np.isneginf(morphology._scores(invalid, PATTERN - PATTERN.mean(), PATTERN.var() * WIDTH)).all()


def test_gaps_follow_record_clock_and_never_bridge(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.edf"
    onsets = [0, 1, 4.25, 5.25]
    _synthetic_edf(path, onsets, fs=FS)
    data = _signal(len(onsets) * FS, [SOURCE, 2 * FS + 131, 2 * FS - WIDTH // 2], 7)
    with path.open("r+b") as f:
        for index in range(len(onsets)):
            f.seek(768 + index * (FS + 48) * 2)
            f.write(np.rint(data[index * FS : (index + 1) * FS] * 32767 / 1000).astype("<i2").tobytes())
    store, case, rec = _register(path, tmp_path / "ws")
    assert rec.gaps() == [(2, 4.25)]
    for a, b in [(1.95, 4.3), (3.99, 4.33), (1.93, 2.1)]:
        with pytest.raises(ToolkitError, match="gap|piece"):
            morphology.search_similar(store, case, rec.slug, channel="LA1", start_seconds=a, end_seconds=b)
    monkeypatch.setattr(morphology, "_BLOCK_STARTS", 113)
    found = _search(store, case, rec.slug)
    assert [r["start_seconds"] for r in found["candidates"]] == [4.25 + 131 / FS]


def test_cross_recording_matches_contacts_in_reordered_montage(tmp_path):
    directory = tmp_path / "case"
    directory.mkdir()
    _write(directory / "r1.edf", seed=1)
    _write(directory / "r2.edf", ("LA2", "LA1"), starts=[1500], seed=4)
    _write(directory / "r3.edf", reference="unknown", description=None)
    _write(directory / "r4.edf", description="Mastoid reference")
    store = WorkbenchStore(tmp_path / "ws")
    doc = inspect_case(str(directory), workspace_dir=store.root)
    found = _search(store, doc["case"], "r1", target_recordings=["r2", "r3", "r4"])
    assert found["searched_recordings"] == ["r2"]
    assert [r["reason"] for r in found["skipped_recordings"]] == ["unknown_reference", "reference_mismatch"]
    assert len(found["candidates"]) == 1
    row = found["candidates"][0]
    assert row["channel_id"] == "ch0001" and row["recording"] == "r2"
    assert row["start_seconds"] == 1500 / FS and row["score"] == pytest.approx(1)


def test_derived_search_uses_run_weights_validity_and_source_only_is_explicit(tmp_path):
    store, case, rec = _synthetic_segment_case(tmp_path)
    analyze_case(
        f"{case}/{rec.slug}",
        workspace_dir=store.root,
        run_name="bp",
        overrides={"reference_mode": "bipolar", "detector_enabled": False},
    )
    options = {"start_seconds": 8, "end_seconds": 8.05, "min_score": 0.85}
    with pytest.raises(ToolkitError, match="unique electrode"):
        morphology.search_similar(store, case, rec.slug, channel="SYN_A1", run_name="bp", **options)
    out = morphology.search_similar(store, case, rec.slug, channel="SYN_A1-SYN_A2", run_name="bp", **options)
    template = out["template"]
    assert template["channel_id"].startswith("drv_") and template["channel_space"] == "run_derived"
    assert (
        template["reference"] == "bipolar" and template["run_name"] == "bp" and template["analysis_signature"]
    )
    raw = [
        morphology.search_similar(store, case, rec.slug, channel=ch, **options)["template"]["preview_uv"]
        for ch in ("SYN_A1", "SYN_A2")
    ]
    assert template["preview_uv"] == pytest.approx(np.array(raw[0]) - np.array(raw[1]))
    with pytest.raises(ToolkitError, match="flat|unavailable|excluded"):
        morphology.search_similar(
            store, case, rec.slug, channel="SYN_A1-SYN_A2", run_name="bp", start_seconds=4.3, end_seconds=4.5
        )


def test_template_search_with_different_target_sampling_rate(tmp_path):
    from scipy.signal import resample_poly

    directory = tmp_path / "inputs"
    directory.mkdir()
    _write(directory / "original.edf")
    low_rate = FS // 2
    target = np.random.default_rng(22).normal(0, 1, 4 * low_rate)
    resampled = resample_poly(PATTERN, 1, 2, padtype="line")
    start = 440
    target[start : start + len(resampled)] = resampled
    target_path = directory / "lowrate.edf"
    edfio.Edf(
        [
            edfio.EdfSignal(
                target,
                sampling_frequency=low_rate,
                label="LA1",
                physical_dimension="uV",
                physical_range=(-500, 500),
            )
        ]
    ).write(target_path)
    target_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "reference": "common",
                "reference_description": "Cz acquisition",
                "channels": {"ch0000": {"kind": "seeg", "contacts": ["LA1"]}},
            }
        )
    )
    store = WorkbenchStore(tmp_path / "ws")
    doc = inspect_case(str(directory), workspace_dir=store.root)
    found = _search(store, doc["case"], "original", target_recordings=["lowrate"])
    assert found["searched_recordings"] == ["lowrate"]
    assert len(found["candidates"]) == 1
    row = found["candidates"][0]
    assert row["start_seconds"] == start / low_rate
    assert row["end_seconds"] == (start + len(resampled)) / low_rate
    assert row["preview_uv"] == pytest.approx(resampled, abs=0.02)


def test_cross_recording_bipolar_parent_polarity_and_row_order(tmp_path):
    directory = tmp_path / "inputs"
    directory.mkdir()
    _write(directory / "first.edf")
    _write(directory / "second.edf", ("LA2", "LA1"), starts=[1500], seed=4)
    _write(directory / "reverse.edf", starts=[1500], seed=5)
    store = WorkbenchStore(tmp_path / "ws")
    case = inspect_case(str(directory), workspace_dir=store.root)["case"]
    for slug in ("first", "second", "reverse"):
        overrides = {"reference_mode": "bipolar", "detector_enabled": False, "highpass": 5, "lowpass": 190}
        if slug == "reverse":
            overrides["bipolar_pairs"] = [{"anode": "LA2", "cathode": "LA1", "name": "LA1-LA2"}]
        analyze_case(f"{case}/{slug}", workspace_dir=store.root, run_name="pairs", overrides=overrides)
    out = morphology.search_similar(
        store,
        case,
        "first",
        channel="LA1-LA2",
        run_name="pairs",
        start_seconds=2,
        end_seconds=2 + WIDTH / FS,
        min_score=0.9,
        target_recordings=["reverse", "second"],
    )
    assert out["searched_recordings"] == ["second"] and len(out["candidates"]) == 1
    assert [r["reason"] for r in out["skipped_recordings"]] == ["unmatched_channel"]
    candidate = out["candidates"][0]
    assert candidate["channel"] == "LA1-LA2" and candidate["start_seconds"] == 1500 / FS
    assert candidate["channel_id"] != out["template"]["channel_id"]
    assert candidate["analysis_signature"] and candidate["channel_space"] == "run_derived"
