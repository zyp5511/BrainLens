"""Focused tests for event-locked mean and SEM on the true acquisition clock."""

from __future__ import annotations

import json
import math

import edfio
import numpy as np
import pytest

from brainlens.event_average import event_average
from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
from brainlens.review_annotations import create_review_annotation
from brainlens.storage import WorkbenchStore


def _make_discontinuous_edf(path, fs: int = 200):
    """Create a 50-record EDF+D with a 10 s clock gap after record 20.

    Piece 1: true time [0, 20) s (records 0..19, packed samples 0..4000)
    Gap:     [20, 30) s
    Piece 2: true time [30, 60) s (records 20..49, packed samples 4000..10000)

    40 'STIM' events:
      - 19 in piece 1 at t = 1.0, 2.0, ..., 19.0 s
      - 1 at t = 19.9 s (post window 300 ms crosses the gap at 20.0 s -> rejected as gap)
      - 20 in piece 2 at t = 31.0, 32.0, ..., 50.0 s
    """
    n_records = 50
    n_total = n_records * fs
    rng = np.random.default_rng(42)

    ch1 = rng.normal(0.0, 5.0, size=n_total)
    ch2 = rng.normal(0.0, 5.0, size=n_total)

    pre_ms, post_ms = 100.0, 300.0
    n_pre = int(round(pre_ms * fs / 1000.0))
    n_post = int(round(post_ms * fs / 1000.0))
    t_rel = np.arange(-n_pre, n_post) / fs
    template = np.where(t_rel >= 0.0, 80.0 * np.sin(2.0 * np.pi * 5.0 * t_rel), 0.0)

    # True-time onsets
    piece1_onsets = [float(k) for k in range(1, 20)]  # 19 valid
    gap_onset = 19.9  # 1 gap-bridging (19.9 + 0.3 = 20.2 > 20.0)
    piece2_onsets = [float(30 + k) for k in range(1, 21)]  # 20 valid
    all_onsets = piece1_onsets + [gap_onset] + piece2_onsets
    assert len(all_onsets) == 40

    # Inject known evoked response + per-trial baseline offset into ch1 (and ch2)
    for idx, onset in enumerate(all_onsets):
        if onset < 20.0:
            center = int(round(onset * fs))
            piece_stop = 20 * fs
        else:
            center = 20 * fs + int(round((onset - 30.0) * fs))
            piece_stop = n_total
        lo = center - n_pre
        hi = min(piece_stop, center + n_post)
        length = hi - lo
        if lo >= 0 and length > 0:
            offset_uv = 10.0 * ((idx % 5) - 2)
            ch1[lo:hi] += template[:length] + offset_uv
            ch2[lo:hi] += 0.5 * template[:length]

    # EDF+D annotations: start with contiguous onsets, then shift records 20..49 by +10 s
    # EdfAnnotation onsets are in file/true time; we write them at the shifted times after patching TALs.
    annotations = [edfio.EdfAnnotation(onset, 0.0, "STIM") for onset in all_onsets]
    annotations.append(edfio.EdfAnnotation(1.0, 0.0, "SINGLE"))
    annotations.append(edfio.EdfAnnotation(19.95, 0.0, "ALL_BAD_EDGE"))

    edfio.Edf(
        [
            edfio.EdfSignal(ch1, sampling_frequency=fs, label="LA1", physical_dimension="uV"),
            edfio.EdfSignal(ch2, sampling_frequency=fs, label="LA2", physical_dimension="uV"),
        ],
        data_record_duration=1,
        annotations=annotations,
    ).write(path)

    # Patch EDF+C -> EDF+D and shift data record TAL onsets for records 20..49 by +10 s
    content = path.read_bytes().replace(b"EDF+C", b"EDF+D")
    for sec in range(49, 19, -1):
        old = f"+{sec}\x14\x14".encode("ascii")
        new = f"+{sec + 10}\x14\x14".encode("ascii")
        assert content.count(old) == 1
        content = content.replace(old, new)
    path.write_bytes(content)

    return {
        "fs": fs,
        "pre_ms": pre_ms,
        "post_ms": post_ms,
        "n_pre": n_pre,
        "n_post": n_post,
        "valid_onsets": piece1_onsets + piece2_onsets,
    }


def test_event_average_40_events_with_gap_rejection_matches_numpy(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    edf_path = tmp_path / "evoked.edf"
    meta = _make_discontinuous_edf(edf_path)

    store = WorkbenchStore(tmp_path / "ws")
    analyze_case(str(edf_path), workspace_dir=store.root, run_name="baseline", overrides={"detector_enabled": False})
    rec = store.load_recording("evoked", "evoked")

    resp = event_average(
        store,
        {
            "case": "evoked",
            "recording": "evoked",
            "fingerprint": rec.fingerprint,
            "source": "acquisition",
            "label": "STIM",
            "channels": ["LA1"],
            "pre_ms": meta["pre_ms"],
            "post_ms": meta["post_ms"],
            "baseline": True,
        },
    )

    assert resp["n_events"] == 40
    assert len(resp["series"]) == 1
    s = resp["series"][0]
    assert s["status"] == "ok"
    assert s["n_total"] == 40
    assert s["n_included"] == 39
    assert s["n_rejected"] == 1
    assert s["rejected"] == {"edge": 0, "gap": 1, "bad_marker": 0, "qc_invalid": 0, "nonfinite": 0}
    assert s["sem_defined"] is True

    # Independent numpy reference from raw EDF signal (quantized to EDF 16-bit ints)
    edf_read = edfio.read_edf(edf_path)
    raw_ch1_uv = np.asarray(edf_read.signals[0].data, dtype=np.float64)
    fs = meta["fs"]
    n_pre, n_post = meta["n_pre"], meta["n_post"]
    ref_trials = []
    for onset in meta["valid_onsets"]:
        center = int(round(onset * fs)) if onset < 20.0 else 20 * fs + int(round((onset - 30.0) * fs))
        seg = raw_ch1_uv[center - n_pre : center + n_post].copy()
        seg -= np.mean(seg[:n_pre])
        ref_trials.append(seg)
    ref_stack = np.vstack(ref_trials)
    ref_mean = np.mean(ref_stack, axis=0)
    ref_sem = np.std(ref_stack, axis=0, ddof=1) / math.sqrt(len(ref_trials))

    assert np.max(np.abs(np.asarray(s["mean_uv"]) - ref_mean)) < 0.001
    assert np.max(np.abs(np.asarray(s["sem_uv"]) - ref_sem)) < 0.001


def test_event_average_no_usable_epochs_and_single_trial_sem_undefined(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    edf_path = tmp_path / "evoked.edf"
    _make_discontinuous_edf(edf_path)

    store = WorkbenchStore(tmp_path / "ws")
    analyze_case(str(edf_path), workspace_dir=store.root, run_name="baseline", overrides={"detector_enabled": False})
    rec = store.load_recording("evoked", "evoked")

    # No usable epochs: ALL_BAD_EDGE is at 19.95 s, post_ms=300 crosses gap at 20.0 s
    empty_resp = event_average(
        store,
        {
            "case": "evoked",
            "recording": "evoked",
            "fingerprint": rec.fingerprint,
            "source": "acquisition",
            "label": "ALL_BAD_EDGE",
            "channels": ["LA1"],
            "pre_ms": 100.0,
            "post_ms": 300.0,
            "baseline": True,
        },
    )
    s0 = empty_resp["series"][0]
    assert s0["n_total"] == 1
    assert s0["n_included"] == 0
    assert s0["status"] == "no_usable_epochs"
    assert s0["mean_uv"] is None
    assert s0["sem_uv"] is None
    assert s0["sem_defined"] is False
    assert s0["rejected"]["gap"] == 1

    # Single usable epoch: SEM must be undefined (None)
    one_resp = event_average(
        store,
        {
            "case": "evoked",
            "recording": "evoked",
            "fingerprint": rec.fingerprint,
            "source": "acquisition",
            "label": "SINGLE",
            "channels": ["LA1"],
            "pre_ms": 100.0,
            "post_ms": 300.0,
            "baseline": True,
        },
    )
    s1 = one_resp["series"][0]
    assert s1["n_included"] == 1
    assert s1["status"] == "ok"
    assert s1["mean_uv"] is not None
    assert len(s1["mean_uv"]) == 80
    assert s1["sem_uv"] is None
    assert s1["sem_defined"] is False


def test_event_average_local_annotations_and_channel_scoped_bad_and_qc(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    edf_path = tmp_path / "evoked.edf"
    _make_discontinuous_edf(edf_path)

    store = WorkbenchStore(tmp_path / "ws")
    analyze_case(
        str(edf_path),
        workspace_dir=store.root,
        run_name="qc_run",
        overrides={
            "detector_enabled": False,
            "exclude_intervals": [{"start": 4.8, "end": 5.4, "channels": ["LA1"], "reason": "qc artifact"}],
        },
    )
    rec = store.load_recording("evoked", "evoked")

    # Add a channel-scoped BAD_artifact marker on LA1 only at [2.8, 3.4] s
    from brainlens.models import MarkerSpec

    rec.markers.append(MarkerSpec(start=2.8, end=3.4, label="BAD_artifact", source="edf", channels=["LA1"]))
    store.save_recording("evoked", "evoked", rec)

    # Create 3 local free-label annotations at 3.0 s (overlaps BAD_artifact on LA1),
    # 5.0 s (overlaps QC invalid on LA1), and 7.0 s (clean on both).
    for onset in (3.0, 5.0, 7.0):
        create_review_annotation(
            store,
            "evoked",
            "evoked",
            onset=onset,
            duration=0.0,
            trial_type="LOCAL_SPIKE",
            expected_fingerprint=rec.fingerprint,
        )

    resp = event_average(
        store,
        {
            "case": "evoked",
            "recording": "evoked",
            "fingerprint": rec.fingerprint,
            "run_name": "qc_run",
            "source": "local",
            "label": "LOCAL_SPIKE",
            "channels": ["LA1", "LA2"],
            "pre_ms": 100.0,
            "post_ms": 200.0,
            "baseline": True,
        },
    )

    by_name = {s["channel_name"]: s for s in resp["series"]}
    # LA1 loses 1 to channel-scoped BAD_artifact and 1 to channel-scoped QC invalid -> N=1
    assert by_name["LA1"]["n_included"] == 1
    assert by_name["LA1"]["rejected"]["bad_marker"] == 1
    assert by_name["LA1"]["rejected"]["qc_invalid"] == 1
    assert by_name["LA1"]["sem_uv"] is None

    # LA2 is unaffected by LA1-scoped BAD_artifact and LA1-scoped QC invalid -> N=3
    assert by_name["LA2"]["n_included"] == 3
    assert by_name["LA2"]["rejected"]["bad_marker"] == 0
    assert by_name["LA2"]["rejected"]["qc_invalid"] == 0
    assert by_name["LA2"]["sem_uv"] is not None

    # Older or incomplete QC artifacts must make their coverage visible to the Reader.
    assert resp["qc"]["status"] == "available"
    bundle = store.load_run("evoked", "evoked", "qc_run")
    qc_path = store.resolve_workspace_artifact_path(bundle["meta"].get("qc_json_path"))
    if qc_path is None or not qc_path.is_file():
        qc_path = bundle["generation_dir"] / "qc_summary.json"
    saved_qc = json.loads(qc_path.read_text())
    intervals = saved_qc.pop("invalid_intervals")
    request = {
        "case": "evoked", "recording": "evoked", "run_name": "qc_run", "source": "local",
        "label": "LOCAL_SPIKE", "channels": ["LA1"], "pre_ms": 100, "post_ms": 200,
    }
    channel_id = rec.channels[0].id
    cases = (
        (None, "unavailable", 0),
        ({"unknown": []}, "unavailable", 0),
        ({channel_id: intervals[channel_id]}, "partial", 1),
    )
    for legacy_map, expected_status, excluded in cases:
        doc = dict(saved_qc)
        if legacy_map is not None:
            doc["invalid_intervals"] = legacy_map
        qc_path.write_text(json.dumps(doc))
        result = event_average(store, request)
        assert result["qc"]["status"] == expected_status
        assert result["series"][0]["rejected"]["qc_invalid"] == excluded

    # Fingerprint mismatch must raise ToolkitError
    with pytest.raises(ToolkitError) as exc_info:
        event_average(
            store,
            {
                "case": "evoked",
                "recording": "evoked",
                "fingerprint": "wrong-fingerprint",
                "source": "local",
                "label": "LOCAL_SPIKE",
                "channels": ["LA1"],
            },
        )
    assert exc_info.value.code == "run_recording_mismatch"
