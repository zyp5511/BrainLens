"""Tests for read-only EEG/local-video time synchronization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pytest

from brainlens.io_readers import inspect_case
from brainlens.models import RecordingPiece, ToolkitError, atomic_write_json, read_json
from brainlens.storage import WorkbenchStore
from brainlens.video_sync import (
    load_video_sync,
    map_eeg_to_video,
    map_video_to_eeg,
    resolve_video_media,
    video_manifest_path,
    video_sync_info,
)


def _create_registered_recording(
    tmp_path: Path,
    *,
    filename: str = "sub-01_task-rest_run-01_ieeg_raw.fif",
    duration_seconds: int = 100,
    sfreq: int = 100,
) -> tuple[WorkbenchStore, str, str, Path]:
    folder = tmp_path / "signals"
    folder.mkdir(exist_ok=True)
    n_samples = duration_seconds * sfreq
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 1e-5, (2, n_samples))
    raw = mne.io.RawArray(data, mne.create_info(["A1", "A2"], sfreq, "seeg"), verbose="ERROR")
    rec_path = folder / filename
    raw.save(rec_path, overwrite=True, verbose="ERROR")
    rec_path.with_name(f"{rec_path.stem.removesuffix('.fif')}.json").write_text(
        json.dumps({"synthetic": True, "reference": "common"}),
        encoding="utf-8",
    )
    store = WorkbenchStore(tmp_path / "workspace")
    inspected = inspect_case(str(rec_path), workspace_dir=store.root)
    case = inspected["case"]
    (recording,) = store.list_recordings(case)
    return store, case, recording, rec_path


def _write_dummy_video(path: Path, content: bytes = b"fake-mp4-media-bytes") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _write_manifest(store: WorkbenchStore, case: str, recording: str, payload: dict) -> Path:
    rec = store.load_recording(case, recording)
    manifest = video_manifest_path(rec)
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest


def _snapshot_tree(root: Path) -> set[tuple[str, int]]:
    return {
        (p.relative_to(root).as_posix(), p.stat().st_size)
        for p in root.rglob("*")
        if p.is_file()
    }


def test_no_video_manifest_is_distinguished_and_readonly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path)
    rec = store.load_recording(case, recording)
    ws_before = _snapshot_tree(store.root)
    sig_before = _snapshot_tree(rec_path.parent)

    assert load_video_sync(store, case, recording) is None
    info = video_sync_info(store, case, recording)
    assert info["available"] is False
    assert info["status"] == "no_video"
    assert info["reason"] == "no_video_manifest"
    assert info["recording_fingerprint"] == rec.fingerprint
    assert info["sync_id"] is None
    assert info["segments"] == []

    fwd = map_eeg_to_video(store, case, recording, 12.5)
    assert fwd["available"] is False
    assert fwd["status"] == "no_video"
    assert fwd["eeg_seconds"] == 12.5
    assert fwd["video_seconds"] is None
    assert fwd["recording_fingerprint"] == rec.fingerprint

    rev = map_video_to_eeg(store, case, recording, 3.0)
    assert rev["available"] is False
    assert rev["status"] == "no_video"
    assert rev["video_seconds"] == 3.0
    assert rev["eeg_seconds"] is None

    with pytest.raises(ToolkitError) as exc_media:
        resolve_video_media(store, case, recording)
    assert exc_media.value.code == "video_not_available"

    with pytest.raises(ToolkitError) as exc_oob:
        map_eeg_to_video(store, case, recording, -0.1)
    assert exc_oob.value.code == "video_sync_out_of_bounds"

    with pytest.raises(ToolkitError) as exc_oob_hi:
        map_eeg_to_video(store, case, recording, rec.duration + 0.1)
    assert exc_oob_hi.value.code == "video_sync_out_of_bounds"

    with pytest.raises(ToolkitError) as exc_v_neg:
        map_video_to_eeg(store, case, recording, -1.0)
    assert exc_v_neg.value.code == "video_sync_out_of_bounds"

    assert _snapshot_tree(store.root) == ws_before
    assert _snapshot_tree(rec_path.parent) == sig_before


def test_bidirectional_mapping_with_offset_drift_and_anchor_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=100)
    rec = store.load_recording(case, recording)
    clip_path = rec_path.parent / "cam01.mp4"
    clip_sha = _write_dummy_video(clip_path)

    offset = 5.0
    drift_ppm = 250.0  # +0.025% clock drift -> +0.025s over 100s
    rate = 1.0 + drift_ppm * 1e-6
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Synthetic clinical sync test fixture",
            "recording_fingerprint": rec.fingerprint,
            "recording_sha256": rec.source_sha256,
            "video": {"path": "cam01.mp4", "duration_seconds": 110.0, "sha256": clip_sha, "fps": 30.0},
            "offset_seconds": offset,
            "drift_ppm": drift_ppm,
            "anchors": [
                {"eeg_seconds": 2.0, "video_seconds": offset + rate * 2.0 + 0.002, "label": "led_start"},
                {"eeg_seconds": 50.0, "video_seconds": offset + rate * 50.0 - 0.003, "label": "led_mid"},
                {"eeg_seconds": 98.0, "video_seconds": offset + rate * 98.0 + 0.001, "label": "led_end"},
            ],
        },
    )

    ws_before = _snapshot_tree(store.root)
    info = video_sync_info(store, case, recording)
    assert info["available"] is True
    assert info["status"] == "available"
    assert info["recording_fingerprint"] == rec.fingerprint
    assert info["manifest_fingerprint_bound"] is True
    assert info["sync_id"]
    seg = info["segments"][0]
    assert seg["parameter_source"] == "declared_verified"
    assert seg["offset_seconds"] == pytest.approx(offset)
    assert seg["drift_ppm"] == pytest.approx(drift_ppm)
    assert seg["anchor_count"] == 3
    assert seg["max_abs_error_seconds"] == pytest.approx(0.003, abs=1e-9)
    assert seg["eeg_start_seconds"] == 0.0
    assert seg["eeg_end_seconds"] == 100.0
    assert seg["video_start_seconds"] == pytest.approx(5.0)
    assert seg["video_end_seconds"] == pytest.approx(offset + rate * 100.0)

    for eeg_t in (0.0, 12.345, 50.0, 99.999, 100.0):
        fwd = map_eeg_to_video(store, case, recording, eeg_t, sync_id=info["sync_id"])
        assert fwd["available"] is True
        assert fwd["status"] == "mapped"
        assert fwd["video_seconds"] == pytest.approx(offset + rate * eeg_t, abs=1e-9)
        rev = map_video_to_eeg(store, case, recording, fwd["video_seconds"], sync_id=info["sync_id"])
        assert rev["available"] is True
        assert rev["status"] == "mapped"
        assert rev["eeg_seconds"] == pytest.approx(eeg_t, abs=1e-9)

    # Pre-roll (video < 5.0s) and post-roll (video > 105.025s) map outside EEG [0, 100] and are rejected.
    with pytest.raises(ToolkitError) as exc_pre:
        map_video_to_eeg(store, case, recording, 4.9)
    assert exc_pre.value.code == "video_sync_out_of_bounds"

    with pytest.raises(ToolkitError) as exc_post:
        map_video_to_eeg(store, case, recording, 106.0)
    assert exc_post.value.code == "video_sync_out_of_bounds"

    media = resolve_video_media(store, case, recording, expected_fingerprint=rec.fingerprint, sync_id=info["sync_id"])
    assert media.resolved_path == clip_path.resolve()
    assert media.media_type == "video/mp4"
    assert media.sha256 == clip_sha
    assert _snapshot_tree(store.root) == ws_before


def test_anchor_fitted_negative_offset_and_drift_verification_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=100)
    _write_dummy_video(rec_path.parent / "late_cam.webm")

    # Video starts 10s after EEG with -500 ppm drift, derived purely from 2 anchors.
    offset = -10.0
    rate = 1.0 - 500.0 * 1e-6
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Anchor-fitted fixture",
            "video": {"path": "late_cam.webm", "duration_seconds": 80.0},
            "anchors": [
                {"eeg_seconds": 15.0, "video_seconds": offset + rate * 15.0},
                {"eeg_seconds": 85.0, "video_seconds": offset + rate * 85.0},
            ],
        },
    )
    info = video_sync_info(store, case, recording)
    seg = info["segments"][0]
    assert seg["parameter_source"] == "anchor_fitted"
    assert seg["offset_seconds"] == pytest.approx(offset, abs=1e-9)
    assert seg["drift_ppm"] == pytest.approx(-500.0, abs=1e-6)
    assert seg["media_type"] == "video/webm"

    # EEG time before video began (and not declared as an explicit gap) is rejected as out-of-bounds.
    with pytest.raises(ToolkitError) as exc_before:
        map_eeg_to_video(store, case, recording, 5.0)
    assert exc_before.value.code == "video_sync_out_of_bounds"

    # Fewer than 2 anchors -> rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "One anchor only",
            "video": {"path": "late_cam.webm", "duration_seconds": 80.0},
            "anchors": [{"eeg_seconds": 20.0, "video_seconds": 10.0}],
        },
    )
    with pytest.raises(ToolkitError) as exc_one:
        video_sync_info(store, case, recording)
    assert exc_one.value.code == "insufficient_video_anchors"

    # Declared offset/drift contradicted by anchors (unmodeled 1s drift) -> rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Unmodeled drift",
            "video": {"path": "late_cam.webm", "duration_seconds": 80.0},
            "offset_seconds": -10.0,
            "drift_ppm": 0.0,
            "anchors": [
                {"eeg_seconds": 15.0, "video_seconds": 5.0},
                {"eeg_seconds": 85.0, "video_seconds": 76.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_verify:
        video_sync_info(store, case, recording)
    assert exc_verify.value.code == "video_sync_verification_failed"

    # 3 anchors with a middle jump (non-linear) -> rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Nonlinear jump",
            "video": {"path": "late_cam.webm", "duration_seconds": 80.0},
            "max_anchor_error_seconds": 0.1,
            "anchors": [
                {"eeg_seconds": 15.0, "video_seconds": 5.0},
                {"eeg_seconds": 50.0, "video_seconds": 41.5},
                {"eeg_seconds": 85.0, "video_seconds": 75.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_jump:
        video_sync_info(store, case, recording)
    assert exc_jump.value.code == "video_sync_verification_failed"

    # Excessive drift (> max_drift_ppm) -> rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Bogus speed",
            "video": {"path": "late_cam.webm", "duration_seconds": 80.0},
            "anchors": [
                {"eeg_seconds": 15.0, "video_seconds": 5.0},
                {"eeg_seconds": 55.0, "video_seconds": 65.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_drift:
        video_sync_info(store, case, recording)
    assert exc_drift.value.code == "video_sync_drift_exceeded"


def test_explicit_gaps_leading_interior_trailing_and_multi_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=100)
    _write_dummy_video(rec_path.parent / "part1.mp4", b"part1")
    _write_dummy_video(rec_path.parent / "part2.mp4", b"part2")

    # Single video with leading, interior, and trailing explicit gaps.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Explicit gaps fixture",
            "video": {"path": "part1.mp4", "duration_seconds": 80.0},
            "offset_seconds": -10.0,
            "drift_ppm": 0.0,
            "eeg_start_seconds": 10.0,
            "eeg_end_seconds": 90.0,
            "anchors": [
                {"eeg_seconds": 15.0, "video_seconds": 5.0},
                {"eeg_seconds": 85.0, "video_seconds": 75.0},
            ],
            "gaps": [
                {"eeg_start_seconds": 0.0, "eeg_end_seconds": 10.0, "reason": "video_not_started"},
                {"eeg_start_seconds": 40.0, "eeg_end_seconds": 55.0, "reason": "camera_occluded"},
                {"eeg_start_seconds": 90.0, "eeg_end_seconds": 100.0, "reason": "video_stopped_early"},
            ],
        },
    )
    info = video_sync_info(store, case, recording)
    assert len(info["gaps"]) == 3
    assert len(info["segments"][0]["active_intervals"]) == 2

    # Leading & trailing gaps return status="gap" instead of raising or producing negative video time.
    lead = map_eeg_to_video(store, case, recording, 0.0)
    assert lead["available"] is False and lead["status"] == "gap" and lead["gap"]["reason"] == "video_not_started"
    trail = map_eeg_to_video(store, case, recording, 95.0)
    assert trail["available"] is False and trail["status"] == "gap" and trail["gap"]["reason"] == "video_stopped_early"

    # Interior gap is respected in BOTH directions, while boundaries map cleanly.
    mid_fwd = map_eeg_to_video(store, case, recording, 47.5)
    assert mid_fwd["available"] is False and mid_fwd["status"] == "gap" and mid_fwd["gap"]["reason"] == "camera_occluded"
    mid_rev = map_video_to_eeg(store, case, recording, 37.5)
    assert mid_rev["available"] is False and mid_rev["status"] == "gap" and mid_rev["gap"]["reason"] == "camera_occluded"

    assert map_eeg_to_video(store, case, recording, 40.0)["video_seconds"] == pytest.approx(30.0)
    assert map_eeg_to_video(store, case, recording, 55.0)["video_seconds"] == pytest.approx(45.0)
    assert map_video_to_eeg(store, case, recording, 0.0)["eeg_seconds"] == pytest.approx(10.0)
    assert map_video_to_eeg(store, case, recording, 80.0)["eeg_seconds"] == pytest.approx(90.0)

    # Multi-segment manifest across two separate video files with a gap in between.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Two-clip fixture",
            "segments": [
                {
                    "id": "clip-a",
                    "video": {"path": "part1.mp4", "duration_seconds": 40.0},
                    "eeg_start_seconds": 0.0,
                    "eeg_end_seconds": 40.0,
                    "anchors": [
                        {"eeg_seconds": 2.0, "video_seconds": 2.0},
                        {"eeg_seconds": 38.0, "video_seconds": 38.0},
                    ],
                },
                {
                    "id": "clip-b",
                    "video": {"path": "part2.mp4", "duration_seconds": 40.0},
                    "eeg_start_seconds": 60.0,
                    "eeg_end_seconds": 100.0,
                    "anchors": [
                        {"eeg_seconds": 62.0, "video_seconds": 2.0},
                        {"eeg_seconds": 98.0, "video_seconds": 38.0},
                    ],
                },
            ],
        },
    )
    between = map_eeg_to_video(store, case, recording, 50.0)
    assert between["available"] is False and between["status"] == "gap" and between["reason"] == "between_segments"
    mapped_b = map_eeg_to_video(store, case, recording, 75.0)
    assert mapped_b["segment_id"] == "clip-b" and mapped_b["video_path"] == "part2.mp4"
    assert mapped_b["video_seconds"] == pytest.approx(15.0)

    with pytest.raises(ToolkitError) as exc_ambig:
        map_video_to_eeg(store, case, recording, 15.0)
    assert exc_ambig.value.code == "ambiguous_video_segment"

    rev_b = map_video_to_eeg(store, case, recording, 15.0, video_path="part2.mp4")
    assert rev_b["eeg_seconds"] == pytest.approx(75.0)
    rev_a = map_video_to_eeg(store, case, recording, 15.0, segment_id="clip-a")
    assert rev_a["eeg_seconds"] == pytest.approx(15.0)


def test_eeg_acquisition_gaps_and_anchor_in_gap_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=90, sfreq=100)
    # Introduce an explicit 10s EEG acquisition gap between 30s and 40s in recording.json (total clock = 100s).
    rec_json = store.recording_path(case, recording)
    doc = read_json(rec_json)
    doc["spec"]["pieces"] = [
        RecordingPiece(start_sample=0, stop_sample=3000, onset_seconds=0.0).model_dump(mode="json"),
        RecordingPiece(start_sample=3000, stop_sample=9000, onset_seconds=40.0).model_dump(mode="json"),
    ]
    atomic_write_json(rec_json, doc)
    _write_dummy_video(rec_path.parent / "continuous.mp4")

    # Anchor placed inside EEG acquisition gap (30, 40) must be rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Anchor inside EEG gap",
            "video": {"path": "continuous.mp4", "duration_seconds": 100.0},
            "anchors": [
                {"eeg_seconds": 35.0, "video_seconds": 35.0},
                {"eeg_seconds": 80.0, "video_seconds": 80.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_anchor_gap:
        video_sync_info(store, case, recording)
    assert exc_anchor_gap.value.code == "video_anchor_in_gap"

    # Valid anchors outside EEG gap: queries inside (30, 40) report eeg_acquisition_gap in both directions.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Valid with EEG gap",
            "video": {"path": "continuous.mp4", "duration_seconds": 100.0},
            "anchors": [
                {"eeg_seconds": 5.0, "video_seconds": 5.0},
                {"eeg_seconds": 85.0, "video_seconds": 85.0},
            ],
        },
    )
    fwd_gap = map_eeg_to_video(store, case, recording, 35.0)
    assert fwd_gap["available"] is False and fwd_gap["status"] == "gap" and fwd_gap["reason"] == "eeg_acquisition_gap"
    rev_gap = map_video_to_eeg(store, case, recording, 35.0)
    assert rev_gap["available"] is False and rev_gap["status"] == "gap" and rev_gap["reason"] == "eeg_acquisition_gap"
    assert map_eeg_to_video(store, case, recording, 30.0)["video_seconds"] == pytest.approx(30.0)
    assert map_eeg_to_video(store, case, recording, 40.0)["video_seconds"] == pytest.approx(40.0)


def test_non_monotonic_and_out_of_bounds_manifests_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=100)
    _write_dummy_video(rec_path.parent / "clip.mp4")

    # Reversed video timestamps on increasing EEG timestamps.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Reversed video",
            "video": {"path": "clip.mp4", "duration_seconds": 100.0},
            "anchors": [
                {"eeg_seconds": 10.0, "video_seconds": 80.0},
                {"eeg_seconds": 90.0, "video_seconds": 20.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_rev:
        video_sync_info(store, case, recording)
    assert exc_rev.value.code == "non_monotonic_video_sync"

    # Duplicate EEG timestamp.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Duplicate EEG",
            "video": {"path": "clip.mp4", "duration_seconds": 100.0},
            "anchors": [
                {"eeg_seconds": 10.0, "video_seconds": 10.0},
                {"eeg_seconds": 10.0, "video_seconds": 20.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_dup:
        video_sync_info(store, case, recording)
    assert exc_dup.value.code == "non_monotonic_video_sync"

    # Overlapping segments sharing the same video file.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Overlapping shared video",
            "segments": [
                {
                    "id": "s1",
                    "video": {"path": "clip.mp4", "duration_seconds": 100.0},
                    "eeg_start_seconds": 0.0,
                    "eeg_end_seconds": 40.0,
                    "anchors": [
                        {"eeg_seconds": 2.0, "video_seconds": 2.0},
                        {"eeg_seconds": 38.0, "video_seconds": 38.0},
                    ],
                },
                {
                    "id": "s2",
                    "video": {"path": "clip.mp4", "duration_seconds": 100.0},
                    "eeg_start_seconds": 50.0,
                    "eeg_end_seconds": 90.0,
                    "anchors": [
                        {"eeg_seconds": 52.0, "video_seconds": 32.0},
                        {"eeg_seconds": 88.0, "video_seconds": 68.0},
                    ],
                },
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_seg_overlap:
        video_sync_info(store, case, recording)
    assert exc_seg_overlap.value.code == "non_monotonic_video_sync"

    # Anchor out of video duration bounds.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Anchor past video end",
            "video": {"path": "clip.mp4", "duration_seconds": 50.0},
            "anchors": [
                {"eeg_seconds": 5.0, "video_seconds": 5.0},
                {"eeg_seconds": 60.0, "video_seconds": 60.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_oob_anchor:
        video_sync_info(store, case, recording)
    assert exc_oob_anchor.value.code == "video_sync_out_of_bounds"

    # Explicit segment end maps beyond video duration.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Segment exceeds video",
            "video": {"path": "clip.mp4", "duration_seconds": 50.0},
            "eeg_start_seconds": 0.0,
            "eeg_end_seconds": 80.0,
            "anchors": [
                {"eeg_seconds": 5.0, "video_seconds": 5.0},
                {"eeg_seconds": 45.0, "video_seconds": 45.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_seg_oob:
        video_sync_info(store, case, recording)
    assert exc_seg_oob.value.code == "video_sync_out_of_bounds"

    # Valid manifest rejects bool / NaN / inf query values.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Valid for bad query checks",
            "video": {"path": "clip.mp4", "duration_seconds": 100.0},
            "anchors": [
                {"eeg_seconds": 5.0, "video_seconds": 5.0},
                {"eeg_seconds": 95.0, "video_seconds": 95.0},
            ],
        },
    )
    for bad in (True, float("nan"), float("inf"), -0.01, 100.01):
        with pytest.raises(ToolkitError) as exc_bad:
            map_eeg_to_video(store, case, recording, bad)  # type: ignore[arg-type]
        assert exc_bad.value.code == "video_sync_out_of_bounds"


def test_local_media_path_confinement_and_manifest_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=60)
    outside = tmp_path / "outside.mp4"
    _write_dummy_video(outside)
    secret_txt = rec_path.parent / "notes.txt"
    secret_txt.write_text("not video", encoding="utf-8")
    escape_link = rec_path.parent / "escape.mp4"
    escape_link.symlink_to(outside)
    disguised_link = rec_path.parent / "disguised.mp4"
    disguised_link.symlink_to(secret_txt)
    fake_dir = rec_path.parent / "dir.mp4"
    fake_dir.mkdir()

    def _manifest_for(vpath: str) -> dict:
        return {
            "schema_version": 1,
            "source": "Path security test",
            "video": {"path": vpath, "duration_seconds": 60.0},
            "anchors": [
                {"eeg_seconds": 2.0, "video_seconds": 2.0},
                {"eeg_seconds": 50.0, "video_seconds": 50.0},
            ],
        }

    bad_paths = [
        "../outside.mp4",
        str(outside.resolve()),
        "https://example.com/clip.mp4",
        "file:///tmp/outside.mp4",
        "notes.txt",
        "escape.mp4",
        "disguised.mp4",
        "dir.mp4",
        "missing.mp4",
    ]
    for bad_path in bad_paths:
        _write_manifest(store, case, recording, _manifest_for(bad_path))
        with pytest.raises(ToolkitError):
            video_sync_info(store, case, recording)

    # Subdirectory within the recording directory is allowed, and video SHA-256 tamper is detected.
    nested = rec_path.parent / "videos" / "cam_front.mp4"
    nested_sha = _write_dummy_video(nested, b"original-video-bytes")
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Nested local media",
            "video": {"path": "videos/cam_front.mp4", "duration_seconds": 60.0, "sha256": nested_sha},
            "anchors": [
                {"eeg_seconds": 2.0, "video_seconds": 2.0},
                {"eeg_seconds": 50.0, "video_seconds": 50.0},
            ],
        },
    )
    info = video_sync_info(store, case, recording)
    assert info["segments"][0]["video_path"] == "videos/cam_front.mp4"

    nested.write_bytes(b"tampered-video-bytes")
    with pytest.raises(ToolkitError) as exc_tamper:
        video_sync_info(store, case, recording)
    assert exc_tamper.value.code == "video_source_changed"

    # Symlink manifest escaping the recording directory must be rejected.
    manifest = video_manifest_path(store.load_recording(case, recording))
    manifest.unlink()
    outside_manifest = tmp_path / "external.video.json"
    outside_manifest.write_text(json.dumps(_manifest_for("videos/cam_front.mp4")), encoding="utf-8")
    manifest.symlink_to(outside_manifest)
    with pytest.raises(ToolkitError) as exc_sym:
        video_sync_info(store, case, recording)
    assert exc_sym.value.code == "invalid_video_manifest"


def test_fingerprint_binding_and_stale_sync_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(
        tmp_path, filename="sub-01_task-rest_ieeg_raw.fif.gz", duration_seconds=60
    )
    rec = store.load_recording(case, recording)
    manifest = video_manifest_path(rec)
    assert manifest.name == "sub-01_task-rest_ieeg_raw.video.json"

    clip = rec_path.parent / "sync.mp4"
    _write_dummy_video(clip, b"v1-bytes")

    # Wrong recording_fingerprint in manifest -> rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Wrong fingerprint",
            "recording_fingerprint": "0" * 64,
            "video": {"path": "sync.mp4", "duration_seconds": 60.0},
            "anchors": [
                {"eeg_seconds": 5.0, "video_seconds": 5.0},
                {"eeg_seconds": 55.0, "video_seconds": 55.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_fp:
        video_sync_info(store, case, recording)
    assert exc_fp.value.code == "video_fingerprint_mismatch"

    # Valid manifest bound to rec.fingerprint.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Bound manifest",
            "recording_fingerprint": rec.fingerprint,
            "video": {"path": "sync.mp4", "duration_seconds": 60.0},
            "anchors": [
                {"eeg_seconds": 5.0, "video_seconds": 5.0},
                {"eeg_seconds": 55.0, "video_seconds": 55.0},
            ],
        },
    )
    info = video_sync_info(store, case, recording, expected_fingerprint=rec.fingerprint)
    sync_id = info["sync_id"]

    # Wrong expected_fingerprint -> stale_video_sync.
    with pytest.raises(ToolkitError) as exc_stale_fp:
        map_eeg_to_video(store, case, recording, 10.0, expected_fingerprint="f" * 64)
    assert exc_stale_fp.value.code == "stale_video_sync"

    # Editing video bytes invalidates sync_id.
    _write_dummy_video(clip, b"v2-bytes-longer")
    with pytest.raises(ToolkitError) as exc_stale_id:
        map_eeg_to_video(store, case, recording, 10.0, sync_id=sync_id)
    assert exc_stale_id.value.code == "stale_video_sync"

    # Removing manifest invalidates an existing sync_id.
    manifest.unlink()
    with pytest.raises(ToolkitError) as exc_gone:
        resolve_video_media(store, case, recording, sync_id=sync_id)
    assert exc_gone.value.code == "stale_video_sync"


def test_same_file_paused_segments_and_strict_manifest_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, recording, rec_path = _create_registered_recording(tmp_path, duration_seconds=100)
    _write_dummy_video(rec_path.parent / "session.mp4")

    # Single video file with two segments separated by a pause in both EEG and video time.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Paused camera single file",
            "segments": [
                {
                    "id": "before-pause",
                    "video": {"path": "session.mp4", "duration_seconds": 90.0},
                    "eeg_start_seconds": 0.0,
                    "eeg_end_seconds": 40.0,
                    "anchors": [
                        {"eeg_seconds": 2.0, "video_seconds": 2.0},
                        {"eeg_seconds": 38.0, "video_seconds": 38.0},
                    ],
                },
                {
                    "id": "after-pause",
                    "video": {"path": "session.mp4", "duration_seconds": 90.0},
                    "eeg_start_seconds": 60.0,
                    "eeg_end_seconds": 100.0,
                    "anchors": [
                        {"eeg_seconds": 62.0, "video_seconds": 52.0},
                        {"eeg_seconds": 98.0, "video_seconds": 88.0},
                    ],
                },
            ],
            "gaps": [{"eeg_start_seconds": 40.0, "eeg_end_seconds": 60.0, "reason": "camera_paused"}],
        },
    )
    # Single video file allows unambiguous video->EEG mapping across segments and gaps.
    assert map_video_to_eeg(store, case, recording, 25.0)["eeg_seconds"] == pytest.approx(25.0)
    assert map_video_to_eeg(store, case, recording, 70.0)["eeg_seconds"] == pytest.approx(80.0)
    gap_v = map_video_to_eeg(store, case, recording, 45.0)
    assert gap_v["available"] is False and gap_v["status"] == "gap" and gap_v["gap"]["reason"] == "camera_paused"

    # Anchor placed inside an explicit video gap must be rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Anchor inside explicit gap",
            "video": {"path": "session.mp4", "duration_seconds": 100.0},
            "anchors": [
                {"eeg_seconds": 10.0, "video_seconds": 10.0},
                {"eeg_seconds": 50.0, "video_seconds": 50.0},
                {"eeg_seconds": 90.0, "video_seconds": 90.0},
            ],
            "gaps": [{"eeg_start_seconds": 40.0, "eeg_end_seconds": 60.0, "reason": "dropout"}],
        },
    )
    with pytest.raises(ToolkitError) as exc_gap_anchor:
        video_sync_info(store, case, recording)
    assert exc_gap_anchor.value.code == "video_anchor_in_gap"

    # drift_ppm without offset_seconds is rejected.
    _write_manifest(
        store,
        case,
        recording,
        {
            "schema_version": 1,
            "source": "Missing offset",
            "video": {"path": "session.mp4", "duration_seconds": 100.0},
            "drift_ppm": 100.0,
            "anchors": [
                {"eeg_seconds": 10.0, "video_seconds": 10.0},
                {"eeg_seconds": 90.0, "video_seconds": 90.0},
            ],
        },
    )
    with pytest.raises(ToolkitError) as exc_partial:
        video_sync_info(store, case, recording)
    assert exc_partial.value.code == "invalid_video_manifest"

    # Non-standard NaN JSON constant is rejected.
    rec = store.load_recording(case, recording)
    video_manifest_path(rec).write_text(
        '{"schema_version": 1, "source": "nan", "video": {"path": "session.mp4", "duration_seconds": NaN}, '
        '"anchors": [{"eeg_seconds": 1, "video_seconds": 1}, {"eeg_seconds": 2, "video_seconds": 2}]}',
        encoding="utf-8",
    )
    with pytest.raises(ToolkitError) as exc_nan:
        video_sync_info(store, case, recording)
    assert exc_nan.value.code == "invalid_video_manifest"
