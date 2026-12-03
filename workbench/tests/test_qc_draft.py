"""Focused regression tests for QC draft staging, single-branch apply, and BIDS channels.tsv export."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import mne
import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from brainlens.io_readers import inspect_case
from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
from brainlens.qc_draft import (
    BIDS_CHANNELS_COLUMNS,
    apply_qc_draft,
    build_qc_branch_request,
    export_bids_channels_tsv,
    normalize_qc_draft,
)
from brainlens.storage import WorkbenchStore
from brainlens.triad_views import compute_multichannel_batch
from brainlens.workbench_http import WorkbenchHTTPServer


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_seeg_fif(
    path: Path,
    *,
    ch_names: list[str] | None = None,
    ch_types: list[str] | str = "seeg",
    sfreq: float = 512.0,
    duration: float = 20.0,
    seed: int = 11,
    bads: list[str] | None = None,
    spike_interval: tuple[float, float] | None = None,
    spike_amp_v: float = 0.0,
    reference: str = "common",
    unitless_channels: set[str] | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    names = ch_names or ["LA1", "LA2", "LA3", "LA4", "LB1", "LB2"]
    n_samples = int(round(sfreq * duration))
    t = np.arange(n_samples) / sfreq
    data = rng.normal(0.0, 25e-6, size=(len(names), n_samples))
    for i in range(len(names)):
        data[i] += 40e-6 * np.sin(2.0 * np.pi * (8.0 + i) * t)
    if spike_interval is not None and spike_amp_v:
        s0 = int(round(spike_interval[0] * sfreq))
        s1 = int(round(spike_interval[1] * sfreq))
        data[:, s0:s1] += spike_amp_v
    info = mne.create_info(names, sfreq=sfreq, ch_types=ch_types)
    if bads:
        info["bads"] = list(bads)
    if unitless_channels:
        for i, name in enumerate(names):
            if name in unitless_channels:
                info["chs"][i]["unit"] = 0
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.save(path, overwrite=True, verbose="ERROR")
    sidecar = path.with_suffix(".json")
    sidecar.write_text(
        json.dumps({"reference": reference, "line_freq": 60.0}),
        encoding="utf-8",
    )
    return path


def _write_gapped_edfd(path: Path, onsets: list[int], *, fs: int = 256) -> Path:
    """Write a small EDF+D recording with 2 SEEG channels and explicit clock gaps."""
    header = bytearray(b" " * 256)
    header[:8] = b"0       "
    header[8:88] = b"X X X Synthetic".ljust(80)
    header[88:168] = b"Startdate 01-JAN-2020 X X Synthetic".ljust(80)
    header[168:184] = b"01.01.2000.00.00"
    ns = 3
    header[184:192] = f"{256 * (ns + 1):<8}".encode()
    header[192:236] = b"EDF+D".ljust(44)
    header[236:256] = f"{len(onsets):<8}1       {ns:<4}".encode()
    maximum = 32768
    for fields, width in [
        (["LA1", "LA2", "EDF Annotations"], 16),
        (["", "", ""], 80),
        (["uV", "uV", ""], 8),
        (["-1000", "-1000", "-1"], 8),
        (["1000", "1000", "1"], 8),
        ([str(-maximum)] * 3, 8),
        ([str(maximum - 1)] * 3, 8),
        (["", "", ""], 80),
        ([str(fs), str(fs), "48"], 8),
        (["", "", ""], 32),
    ]:
        for f in fields:
            header.extend(f.encode().ljust(width))
    with path.open("wb") as fh:
        fh.write(header)
        for onset in onsets:
            t = np.arange(fs) / fs
            s1 = np.round((20.0 * np.sin(2.0 * np.pi * 10.0 * t)) * (maximum - 1) / 1000.0).astype("<i2")
            s2 = np.round((25.0 * np.sin(2.0 * np.pi * 13.0 * t)) * (maximum - 1) / 1000.0).astype("<i2")
            tal = f"+{onset:g}\x14\x14\x00".encode()
            fh.write(s1.tobytes())
            fh.write(s2.tobytes())
            fh.write(tal.ljust(96, b"\x00"))
    path.with_suffix(".json").write_text(json.dumps({"reference": "common", "line_freq": 60.0}), encoding="utf-8")
    return path


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict | None = None,
    token: str | None = None,
) -> tuple[int, dict]:
    headers = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["X-BrainLens-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_qc_draft_single_branch_preserves_parent_options_and_existing_exclusions(tmp_path):
    ws = tmp_path / "ws"
    src = _make_seeg_fif(tmp_path / "sub-01_ieeg.fif", bads=["LA1"])
    sha_before = _sha256(src)

    base_out = analyze_case(
        str(src),
        workspace_dir=ws,
        run_name="baseline",
        overrides={"detector_enabled": False},
    )
    case_slug = base_out["case"]
    rec_slug = base_out["runs"][0]["recording"]

    # Create a parent branch with bipolar reference, branch filters, and an existing exclusion.
    parent_out = analyze_case(
        f"{case_slug}/{rec_slug}",
        workspace_dir=ws,
        run_name="parent_bipolar_filt",
        parent_run="baseline",
        overrides={
            "reference_mode": "bipolar",
            "filters": {"highpass": 1.0, "lowpass": 180.0, "notch": [60.0]},
            "exclude_intervals": [{"start": 1.0, "end": 2.0, "reason": "Existing artifact"}],
        },
    )
    assert parent_out["run_name"] == "parent_bipolar_filt"

    store = WorkbenchStore(ws)
    rec_spec = store.load_recording(case_slug, rec_slug)
    # Derived bipolar channel names must NEVER be accepted as raw bad contacts.
    with pytest.raises(ToolkitError) as exc_info:
        normalize_qc_draft(rec_spec, bad_channels=["LA1-LA2"])
    assert exc_info.value.code == "unknown_channel"

    runs_before = {m["run_name"] for m in store.list_runs(case_slug, rec_slug)}
    applied = apply_qc_draft(
        case_slug,
        rec_slug,
        workspace_dir=ws,
        parent_run="parent_bipolar_filt",
        bad_channels=["LA2", "LA3"],
        bad_intervals=[{"start": 8.0, "end": 10.0, "reason": "Movement artifact"}],
        expected_recording_fingerprint=rec_spec.fingerprint,
    )
    runs_after = {m["run_name"] for m in store.list_runs(case_slug, rec_slug)}
    new_runs = runs_after - runs_before
    assert len(new_runs) == 1
    new_run = next(iter(new_runs))
    assert applied["run_name"] == new_run

    bundle = store.load_run(case_slug, rec_slug, new_run)
    cfg = bundle["config"]["analysis_config"]
    # Existing parent reference, filters, and exclusions are preserved.
    assert cfg["reference"]["mode"] == "bipolar"
    assert cfg["filters"]["highpass"] == 1.0
    assert cfg["filters"]["lowpass"] == 180.0
    assert cfg["filters"]["notch"] == [60.0]
    excl_reasons = [e["reason"] for e in cfg["exclusions"]]
    assert "Existing artifact" in excl_reasons
    assert "Movement artifact" in excl_reasons

    # QC invalidates LA1 (source), LA2 & LA3 (staged), and [8, 10)s on remaining channels.
    qc_by_name = {row["channel_name"]: row for row in bundle["qc"]["per_channel"]}
    assert qc_by_name["LA1"]["valid_samples"] == 0
    assert qc_by_name["LA2"]["valid_samples"] == 0
    assert qc_by_name["LA3"]["valid_samples"] == 0
    assert qc_by_name["LA4"]["valid_samples"] > 0
    assert qc_by_name["LB1"]["valid_samples"] < qc_by_name["LB1"]["covered_samples"]

    # Derived bipolar pairs touching LA2/LA3 have zero valid samples; LB1-LB2 remains valid outside excluded intervals.
    prep = json.loads(Path(bundle["meta"]["prepared_json_path"]).read_text(encoding="utf-8"))
    valid_arr = np.load(prep["valid_path"], allow_pickle=False)
    prep_names = [c["name"] for c in prep["channels"]]
    for affected in ("LA1-LA2", "LA2-LA3", "LA3-LA4"):
        assert not valid_arr[prep_names.index(affected)].any()
    lb_valid = valid_arr[prep_names.index("LB1-LB2")]
    sfreq = rec_spec.sfreq
    assert not lb_valid[int(8.0 * sfreq) : int(10.0 * sfreq)].any()
    assert not lb_valid[int(1.0 * sfreq) : int(2.0 * sfreq)].any()
    assert lb_valid[int(12.0 * sfreq) : int(14.0 * sfreq)].any()

    # Raw recording file was NEVER modified, and judgments WAL stays completely empty.
    assert _sha256(src) == sha_before
    assert store.load_judgments(case_slug) == []


def test_branch_filter_respects_bad_intervals_without_ringing(tmp_path):
    ws = tmp_path / "ws"
    clean_fif = _make_seeg_fif(tmp_path / "clean_case.fif", seed=42, duration=20.0)
    spiky_fif = _make_seeg_fif(
        tmp_path / "spiky_case.fif",
        seed=42,
        duration=20.0,
        spike_interval=(8.0, 10.0),
        spike_amp_v=0.5,  # Giant 500 mV artifact strictly inside the staged BAD interval.
    )

    out_clean = analyze_case(str(clean_fif), workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})
    out_spiky = analyze_case(str(spiky_fif), workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})

    br_clean = apply_qc_draft(
        out_clean["case"],
        out_clean["runs"][0]["recording"],
        workspace_dir=ws,
        parent_run="baseline",
        bad_channels=["LA1", "LA2"],
        bad_intervals=[{"start": 8.0, "end": 10.0}],
        extra_overrides={"filters": {"highpass": 1.0, "lowpass": 120.0, "notch": [60.0]}},
    )
    br_spiky = apply_qc_draft(
        out_spiky["case"],
        out_spiky["runs"][0]["recording"],
        workspace_dir=ws,
        parent_run="baseline",
        bad_channels=["LA1", "LA2"],
        bad_intervals=[{"start": 8.0, "end": 10.0}],
        extra_overrides={"filters": {"highpass": 1.0, "lowpass": 120.0, "notch": [60.0]}},
    )

    store = WorkbenchStore(ws)
    b1 = store.load_run(out_clean["case"], out_clean["runs"][0]["recording"], br_clean["run_name"])
    b2 = store.load_run(out_spiky["case"], out_spiky["runs"][0]["recording"], br_spiky["run_name"])
    p1 = json.loads(Path(b1["meta"]["prepared_json_path"]).read_text(encoding="utf-8"))
    p2 = json.loads(Path(b2["meta"]["prepared_json_path"]).read_text(encoding="utf-8"))
    d1, v1 = np.load(p1["data_path"], allow_pickle=False), np.load(p1["valid_path"], allow_pickle=False)
    d2, v2 = np.load(p2["data_path"], allow_pickle=False), np.load(p2["valid_path"], allow_pickle=False)

    assert np.array_equal(v1, v2)
    sfreq = float(p1["sfreq"])
    assert not v2[:, int(8.0 * sfreq) : int(10.0 * sfreq)].any()
    assert np.isnan(d2[:, int(8.0 * sfreq) : int(10.0 * sfreq)]).all()
    assert v1[2].any()
    # Outside the BAD interval (+ filter edge trim), filtered outputs must be unaffected by the 500 mV spike.
    assert np.allclose(d1[v1], d2[v2], atol=1e-12, rtol=0.0)


def test_clock_gaps_and_montage_identity(tmp_path):
    ws = tmp_path / "ws"
    # Recorded [0, 6)s and [16, 22)s -> gap is [6, 16)s.
    edf = _write_gapped_edfd(tmp_path / "gapped_seeg.edf", [0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20, 21])
    base = analyze_case(str(edf), workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})
    case_slug, rec_slug = base["case"], base["runs"][0]["recording"]
    store = WorkbenchStore(ws)
    rec = store.load_recording(case_slug, rec_slug)
    assert rec.gaps() == [(6.0, 16.0)]

    # Interval strictly inside the recording clock gap must be rejected.
    with pytest.raises(ToolkitError) as exc_info:
        build_qc_branch_request(
            store,
            case_slug,
            rec_slug,
            parent_run="baseline",
            bad_intervals=[{"start": 8.0, "end": 12.0}],
        )
    assert exc_info.value.code == "empty_qc_interval"

    # Valid interval after the gap succeeds and marks true-time samples invalid.
    applied = apply_qc_draft(
        case_slug,
        rec_slug,
        workspace_dir=ws,
        parent_run="baseline",
        bad_intervals=[{"start": 17.0, "end": 19.0, "channels": ["LA2"]}],
    )
    bundle = store.load_run(case_slug, rec_slug, applied["run_name"])
    qc_by_name = {r["channel_name"]: r for r in bundle["qc"]["per_channel"]}
    assert qc_by_name["LA1"]["invalid_samples"] == 0
    assert qc_by_name["LA2"]["invalid_samples"] == int(2.0 * rec.sfreq)

    # Montage identity on /api/multichannel traces: acquired vs adjacent_bipolar vs bipolar run.
    mc_acq = compute_multichannel_batch(store, case_slug, rec_slug, run_name="baseline", montage="acquired")
    assert mc_acq["traces"][0]["raw_channel_names"] == ["LA1"]
    mc_bip = compute_multichannel_batch(store, case_slug, rec_slug, run_name="baseline", montage="adjacent_bipolar")
    assert mc_bip["traces"][0]["display_label"] == "LA1-LA2"
    assert mc_bip["traces"][0]["raw_channel_names"] == ["LA1", "LA2"]

    bip_run = analyze_case(
        f"{case_slug}/{rec_slug}",
        workspace_dir=ws,
        run_name="ref_bipolar",
        parent_run="baseline",
        overrides={"reference_mode": "bipolar"},
    )
    mc_run_bip = compute_multichannel_batch(store, case_slug, rec_slug, run_name=bip_run["run_name"], montage="acquired")
    assert mc_run_bip["traces"][0]["channel_space"] == "run_derived"
    assert mc_run_bip["traces"][0]["raw_channel_names"] == ["LA1", "LA2"]


def test_bids_channels_tsv_authoritative_units_types_and_unmeasured_guard(tmp_path):
    ws = tmp_path / "ws"
    src_dir = tmp_path / "sub-09"
    src_dir.mkdir()
    fif = _make_seeg_fif(
        src_dir / "sub-09_task-rest_ieeg.fif",
        ch_names=["LA1", "LA2", "LA3", "LA4", "EKG1", "TRIG1", "MISC1"],
        ch_types=["seeg", "seeg", "seeg", "seeg", "ecg", "stim", "misc"],
        bads=["LA1"],
        unitless_channels={"TRIG1", "MISC1"},
    )
    # Also attach a source BIDS channels.tsv marking LA2 bad in source metadata.
    (src_dir / "sub-09_task-rest_channels.tsv").write_text(
        "name\ttype\tunits\tstatus\nLA1\tSEEG\tV\tbad\nLA2\tSEEG\tV\tbad\nLA3\tSEEG\tV\tgood\n",
        encoding="utf-8",
    )
    sha_before = _sha256(fif)

    insp = inspect_case(str(fif), workspace_dir=ws)
    case_slug = insp["case"]
    rec_slug = insp["recordings"][0]["recording"]

    # 1) Unmeasured (inspected only, NO applied run) + staged draft LA3:
    # Unmarked channels (LA4, EKG1, TRIG1, MISC1) MUST export as "n/a", NEVER "good"!
    exp_unmeasured = export_bids_channels_tsv(
        case_slug,
        rec_slug,
        run_name=None,
        bad_channels=["LA3"],
        bad_intervals=[{"start": 4.0, "end": 6.0}],
        include_draft=True,
        workspace_dir=ws,
    )
    assert exp_unmeasured["mode"] == "draft"
    assert "_desc-qcdraft_channels.tsv" in exp_unmeasured["filename"]
    rows_unm = list(csv.DictReader(Path(exp_unmeasured["tsv_path"]).open(encoding="utf-8"), delimiter="\t"))
    assert tuple(rows_unm[0].keys()) == BIDS_CHANNELS_COLUMNS
    by_name_unm = {r["name"]: r for r in rows_unm}
    assert list(by_name_unm.keys()) == ["LA1", "LA2", "LA3", "LA4", "EKG1", "TRIG1", "MISC1"]
    assert by_name_unm["LA1"]["type"] == "SEEG" and by_name_unm["LA1"]["units"] == "V"
    assert by_name_unm["LA1"]["status"] == "bad" and "source bad channel" in by_name_unm["LA1"]["status_description"]
    assert by_name_unm["LA2"]["status"] == "bad" and "source bad channel" in by_name_unm["LA2"]["status_description"]
    assert by_name_unm["LA3"]["status"] == "bad" and "draft, unapplied" in by_name_unm["LA3"]["status_description"]
    assert by_name_unm["LA4"]["status"] == "n/a" and "unmeasured" in by_name_unm["LA4"]["status_description"]
    assert by_name_unm["EKG1"]["type"] == "ECG" and by_name_unm["EKG1"]["status"] == "n/a"
    assert by_name_unm["TRIG1"]["type"] == "TRIG" and by_name_unm["TRIG1"]["units"] == "n/a" and by_name_unm["TRIG1"]["status"] == "n/a"
    assert by_name_unm["MISC1"]["type"] == "MISC" and by_name_unm["MISC1"]["units"] == "n/a" and by_name_unm["MISC1"]["status"] == "n/a"
    assert "good" not in {r["status"] for r in rows_unm}

    # 2) After baseline + applied bipolar branch excluding LA3 and [4, 6)s:
    analyze_case(f"{case_slug}/{rec_slug}", workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})
    br = apply_qc_draft(
        case_slug,
        rec_slug,
        workspace_dir=ws,
        parent_run="baseline",
        bad_channels=["LA3"],
        bad_intervals=[{"start": 4.0, "end": 6.0}],
        extra_overrides={"reference_mode": "bipolar"},
    )
    exp_applied = export_bids_channels_tsv(
        case_slug,
        rec_slug,
        run_name=br["run_name"],
        include_draft=False,
        workspace_dir=ws,
    )
    assert exp_applied["mode"] == "applied"
    assert "_desc-qcdraft" not in exp_applied["filename"]
    rows_app = list(csv.DictReader(Path(exp_applied["tsv_path"]).open(encoding="utf-8"), delimiter="\t"))
    by_name_app = {r["name"]: r for r in rows_app}
    # Authoritative recording channels only — NEVER bipolar derived channel names!
    assert list(by_name_app.keys()) == ["LA1", "LA2", "LA3", "LA4", "EKG1", "TRIG1", "MISC1"]
    assert by_name_app["LA1"]["status"] == "bad"
    assert by_name_app["LA2"]["status"] == "bad"
    assert by_name_app["LA3"]["status"] == "bad" and "applied exclusion" in by_name_app["LA3"]["status_description"]
    assert by_name_app["LA4"]["status"] == "good" and "applied bad interval" in by_name_app["LA4"]["status_description"]
    # Auxiliary and unverified-unit channels STILL never exported as good!
    assert by_name_app["EKG1"]["status"] == "n/a"
    assert by_name_app["TRIG1"]["status"] == "n/a" and by_name_app["TRIG1"]["units"] == "n/a"
    assert by_name_app["MISC1"]["status"] == "n/a" and by_name_app["MISC1"]["units"] == "n/a"

    assert _sha256(fif) == sha_before


def test_http_qc_draft_routes_blinding_and_stale_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    ws = tmp_path / "ws"
    src = _make_seeg_fif(tmp_path / "http_case.fif", bads=["LA1"])
    base = analyze_case(str(src), workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})
    case_slug, rec_slug = base["case"], base["runs"][0]["recording"]
    store = WorkbenchStore(ws)
    rec = store.load_recording(case_slug, rec_slug)

    server = WorkbenchHTTPServer(workspace_dir=ws, port=0)
    url = server.start().rstrip("/")
    tok = server.auth_token
    try:
        # Bootstrap exposes qc_state normally, hides it in blinded mode.
        code, boot = _http_json(f"{url}/api/bootstrap?case={case_slug}&recording={rec_slug}&run_name=baseline")
        assert code == 200
        assert boot["active"]["qc_state"]["has_applied_run"] is True
        assert "ch0000" in boot["active"]["qc_state"]["source_bad_channel_ids"]

        code_bl, boot_bl = _http_json(
            f"{url}/api/bootstrap?case={case_slug}&recording={rec_slug}&run_name=baseline&blind_for=reader1"
        )
        assert code_bl == 200
        assert boot_bl["active"]["qc_state"] is None

        # Blinded mode blocks branch & channels.tsv export.
        for route, payload in [
            ("/api/branch", {"target": f"{case_slug}/{rec_slug}", "overrides": {"exclude_channels": ["LA2"]}, "blind_for": "reader1"}),
            ("/api/jobs/branch", {"target": f"{case_slug}/{rec_slug}", "overrides": {"exclude_channels": ["LA2"]}, "blind_for": "reader1"}),
            ("/api/export-bids-channels", {"case": case_slug, "recording": rec_slug, "blind_for": "reader1"}),
        ]:
            st_code, err_body = _http_json(f"{url}{route}", method="POST", body=payload, token=tok)
            assert st_code == 403, (route, err_body)
            assert err_body["error"]["code"] == "blinded_review"

        # Stale recording fingerprint returns 409 on both branch and channels.tsv export.
        st_stale, err_stale = _http_json(
            f"{url}/api/jobs/branch",
            method="POST",
            body={
                "target": f"{case_slug}/{rec_slug}",
                "overrides": {"exclude_channels": ["LA2"]},
                "expected_recording_fingerprint": "stale_fp_0000",
            },
            token=tok,
        )
        assert st_stale == 409 and err_stale["error"]["code"] == "run_recording_mismatch"

        st_exp_stale, err_exp_stale = _http_json(
            f"{url}/api/export-bids-channels",
            method="POST",
            body={"case": case_slug, "recording": rec_slug, "recording_fingerprint": "stale_fp_0000"},
            token=tok,
        )
        assert st_exp_stale == 409 and err_exp_stale["error"]["code"] == "run_recording_mismatch"

        # Export draft channels.tsv via HTTP and download it via /exports/...
        st_exp, exp = _http_json(
            f"{url}/api/export-bids-channels",
            method="POST",
            body={
                "case": case_slug,
                "recording": rec_slug,
                "run_name": "baseline",
                "recording_fingerprint": rec.fingerprint,
                "include_draft": True,
                "bad_channels": ["LA2", "LA3"],
                "bad_intervals": [{"start": 5.0, "end": 7.0}],
            },
            token=tok,
        )
        assert st_exp == 200 and exp["mode"] == "draft"
        with urllib.request.urlopen(f"{url}{exp['tsv_url']}", timeout=15) as resp:
            assert resp.status == 200
            assert "text/tab-separated-values" in (resp.headers.get("Content-Type") or "")
            tsv_text = resp.read().decode("utf-8")
        rows = {r["name"]: r for r in csv.DictReader(io.StringIO(tsv_text), delimiter="\t")}
        assert rows["LA1"]["status"] == "bad"
        assert rows["LA2"]["status"] == "bad" and "draft" in rows["LA2"]["status_description"]
        assert rows["LA3"]["status"] == "bad" and "draft" in rows["LA3"]["status_description"]
        assert rows["LA4"]["status"] == "good"

        # Submit 2 bad channels + 1 bad interval through EXISTING /api/jobs/branch route.
        st_job, job = _http_json(
            f"{url}/api/jobs/branch",
            method="POST",
            body={
                "target": f"{case_slug}/{rec_slug}",
                "run_name": "qc_http_single",
                "parent_run": "baseline",
                "expected_recording_fingerprint": rec.fingerprint,
                "overrides": {
                    "exclude_channels": ["LA2", "LA3"],
                    "exclude_intervals": [{"start": 5.0, "end": 7.0, "reason": "Artifact"}],
                },
            },
            token=tok,
        )
        assert st_job == 202 and job["job_id"]
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            _, cur = _http_json(f"{url}/api/jobs/{job['job_id']}")
            if cur["status"] in {"complete", "failed"}:
                break
            time.sleep(0.1)
        assert cur["status"] == "complete", cur
        assert cur["result"]["run_name"] == "qc_http_single"
        assert sorted(m["run_name"] for m in store.list_runs(case_slug, rec_slug)) == ["baseline", "qc_http_single"]
        assert store.load_judgments(case_slug) == []
    finally:
        server.stop()


from test_browser_cdp import _reader_wait, reader_cdp


def test_browser_cdp_reader_qc_draft_workflow(tmp_path, reader_cdp):
    """Real headless Chrome Reader test: stage 2 bad contacts + 1 bad interval, undo, scope switch, channels.tsv, double-submit guard, single branch."""
    ws = tmp_path / "qc_browser_ws"
    case_a_dir = tmp_path / "CaseA"
    case_a_dir.mkdir()
    _make_seeg_fif(case_a_dir / "rec1.fif", ch_names=["LA1", "LA2", "LA3", "LA4", "LB1", "LB2"], seed=1)
    _make_seeg_fif(case_a_dir / "rec2.fif", ch_names=["LA1", "LA2", "LA3", "LA4", "LB1", "LB2"], seed=2)
    case_b_fif = _make_seeg_fif(tmp_path / "CaseB.fif", ch_names=["RA1", "RA2", "RB1", "RB2"], seed=3)

    out_a = analyze_case(str(case_a_dir), workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})
    out_b = analyze_case(str(case_b_fif), workspace_dir=ws, run_name="baseline", overrides={"detector_enabled": False})
    case_a = out_a["case"]
    case_b = out_b["case"]
    store = WorkbenchStore(ws)

    server = WorkbenchHTTPServer(workspace_dir=ws, port=0)
    base = server.start().rstrip("/")
    cdp = reader_cdp
    try:
        cdp.send("Page.navigate", {"url": f"{base}/?case={case_a}&recording=rec1&view=reader"})
        _reader_wait(
            cdp,
            "location.port === " + json.dumps(base.rsplit(":", 1)[1]) +
            " && window.readerFrame?.plotWidth > 0 && document.querySelector('#qcDraftToggleBtn') && !document.querySelector('#qcDraftHost').classList.contains('hidden')",
        )

        # Wrap fetch to count every branch submit request (verifies zero recompute while staging + single submit on apply!).
        cdp.eval("""(() => {
            window.__qcBranchCalls = [];
            const origFetch = window.fetch.bind(window);
            window.fetch = (input, init) => {
                const url = typeof input === 'string' ? input : (input && input.url) || '';
                if (url.includes('/api/jobs/branch') || url.includes('/api/branch')) {
                    window.__qcBranchCalls.push({ url, body: init && init.body ? JSON.parse(init.body) : null });
                }
                return origFetch(input, init);
            };
            return true;
        })()""")

        # 1) Open QC Draft panel and stage 1st bad raw contact (LA2) via panel picker.
        cdp.eval("document.querySelector('#qcDraftToggleBtn').click()")
        _reader_wait(cdp, "Boolean(document.querySelector('#qcDraftPanel'))")
        cdp.eval("""(() => {
            const sel = document.querySelector('#qcDraftChannelSelect');
            const opt = [...sel.options].find(o => o.textContent.startsWith('LA2'));
            sel.value = opt.value;
            sel.dispatchEvent(new Event('change'));
            document.querySelector('#qcDraftAddChBtn').click();
            return true;
        })()""")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('1 ch')")

        # 2) Stage 2nd bad raw contact (LA3) via channel menu (MNE-style trace label click -> Stage Bad Contact).
        # Verify existing immediate action (#chMarkBadBtn) is also preserved right alongside draft toggle!
        _reader_wait(cdp, "window.readerFrame?.labelPoints?.has('LA3')")
        cdp.eval("""(() => {
            const mc = document.querySelector('#mcCanvas');
            const r = mc.getBoundingClientRect();
            const [x, y] = readerFrame.labelPoints.get('LA3');
            const ev = new MouseEvent('click', { bubbles: true, clientX: r.left + x, clientY: r.top + y });
            mc.dispatchEvent(ev);
            return !document.querySelector('#chMenu').classList.contains('hidden');
        })()""")
        _reader_wait(cdp, "!document.querySelector('#chMenu').classList.contains('hidden')")
        assert cdp.eval("document.querySelector('#chMenuTitle').textContent") == "Channel LA3"
        assert cdp.eval("Boolean(document.querySelector('#chMarkBadBtn'))") is True
        cdp.eval("document.querySelector('#chStageBadGroup button').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('2 ch')")

        # 3) Stage 1 bad interval [6, 9)s (scoped to LA4) via QC Draft interval form.
        cdp.eval("""(() => {
            const setVal = (sel, val) => { const el = document.querySelector(sel); el.value = val; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); };
            setVal('#qcDraftIntStart', '6');
            setVal('#qcDraftIntEnd', '9');
            setVal('#qcDraftIntScope', 'scoped');
            const chSel = document.querySelector('#qcDraftIntChannel');
            const opt = [...chSel.options].find(o => o.textContent === 'LA4');
            setVal('#qcDraftIntChannel', opt.value);
            document.querySelector('#qcDraftAddIntBtn').click();
            return true;
        })()""")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('2 ch') && document.querySelector('#qcDraftCountBadge')?.textContent.includes('1 int')")
        assert cdp.eval("document.querySelector('#qcDraftIntervalList').textContent.includes('Scoped: LA4')") is True

        # ZERO recomputes while staging!
        assert cdp.eval("window.__qcBranchCalls.length") == 0

        # 4) Test Undo & Clear + Undo recovery (all local, zero recomputes).
        cdp.eval("document.querySelector('#qcDraftUndoBtn').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('0 int')")
        # Re-stage [6, 9)s global interval and verify Clear -> Undo restores all 2 ch + 1 int!
        cdp.eval("""(() => {
            const setVal = (sel, val) => { const el = document.querySelector(sel); el.value = val; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); };
            setVal('#qcDraftIntStart', '6');
            setVal('#qcDraftIntEnd', '9');
            setVal('#qcDraftIntScope', 'global');
            document.querySelector('#qcDraftAddIntBtn').click();
            return true;
        })()""")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('1 int')")
        cdp.eval("document.querySelector('#qcDraftClearBtn').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('0 staged')")
        cdp.eval("document.querySelector('#qcDraftUndoBtn').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('2 ch') && document.querySelector('#qcDraftCountBadge')?.textContent.includes('1 int')")
        assert cdp.eval("window.__qcBranchCalls.length") == 0

        # 5) Test scope isolation across recording switch and case switch!
        cdp.eval("""(() => {
            const btn = [...document.querySelectorAll('#recPills button')].find(b => b.textContent.trim() === 'rec2');
            btn.click();
            return true;
        })()""")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('0 staged')")

        cdp.eval(f"""(() => {{
            const sel = document.querySelector('#caseSelect');
            sel.value = {json.dumps(case_b)};
            sel.dispatchEvent(new Event('change'));
            return true;
        }})()""")
        _reader_wait(cdp, f"document.querySelector('#caseSelect').value === {json.dumps(case_b)} && document.querySelector('#qcDraftCountBadge')?.textContent.includes('0 staged')")

        # Switch back to CaseA/rec1/baseline -> original 2 ch + 1 int draft is restored!
        cdp.eval(f"""(() => {{
            const sel = document.querySelector('#caseSelect');
            sel.value = {json.dumps(case_a)};
            sel.dispatchEvent(new Event('change'));
            return true;
        }})()""")
        _reader_wait(cdp, "document.querySelector('#qcDraftCountBadge')?.textContent.includes('2 ch') && document.querySelector('#qcDraftCountBadge')?.textContent.includes('1 int')")

        # 6) Downloadable draft channels.tsv export directly from Reader.
        cdp.eval("document.querySelector('#qcDraftExportBtn').click()")
        _reader_wait(cdp, "Boolean(document.querySelector('#qcDraftExportLinks a[download]'))")
        dl_info = cdp.eval("""(() => {
            const a = document.querySelector('#qcDraftExportLinks a[download]');
            return { href: a.getAttribute('href'), download: a.getAttribute('download'), mode: a.dataset.exportMode };
        })()""")
        assert dl_info["mode"] == "draft"
        assert dl_info["download"].endswith("_channels.tsv")
        with urllib.request.urlopen(f"{base}{dl_info['href']}", timeout=15) as resp:
            tsv_rows = {r["name"]: r for r in csv.DictReader(io.StringIO(resp.read().decode("utf-8")), delimiter="\t")}
        assert tsv_rows["LA2"]["status"] == "bad" and "draft" in tsv_rows["LA2"]["status_description"]
        assert tsv_rows["LA3"]["status"] == "bad" and "draft" in tsv_rows["LA3"]["status_description"]
        assert tsv_rows["LA4"]["status"] == "good"

        # 7) Chinese i18n check + Blinded mode check.
        cdp.eval("document.querySelector('#languageBtn').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftApplyBtn')?.textContent === '合并应用为 1 个分支'")
        cdp.eval("document.querySelector('#languageBtn').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftApplyBtn')?.textContent === 'Apply as 1 Branch'")

        cdp.eval("document.querySelector('#blindedToggle').click()")
        _reader_wait(cdp, "document.querySelector('#qcDraftHost').classList.contains('hidden')")
        cdp.eval("document.querySelector('#blindedToggle').click()")
        _reader_wait(cdp, "!document.querySelector('#qcDraftHost').classList.contains('hidden') && document.querySelector('#qcDraftCountBadge')?.textContent.includes('2 ch')")

        # 8) Apply as ONE branch with rapid double-click (verifies double-submit prevention!).
        runs_before = [m["run_name"] for m in store.list_runs(case_a, "rec1")]
        assert runs_before == ["baseline"]
        cdp.eval("""(() => {
            const btn = document.querySelector('#qcDraftApplyBtn');
            btn.click();
            btn.click();
            return btn.disabled;
        })()""")
        _reader_wait(
            cdp,
            "document.querySelector('#runSelect').value !== 'baseline' && document.querySelector('#qcDraftCountBadge')?.textContent.includes('0 staged')",
        )

        # Exactly ONE branch POST was sent, creating exactly ONE new branch run!
        branch_calls = cdp.eval("window.__qcBranchCalls")
        assert len(branch_calls) == 1
        assert branch_calls[0]["url"].endswith("/api/jobs/branch")
        assert sorted(branch_calls[0]["body"]["overrides"]["exclude_channels"]) == ["LA2", "LA3"]
        assert len(branch_calls[0]["body"]["overrides"]["exclude_intervals"]) == 1

        runs_after = [m["run_name"] for m in store.list_runs(case_a, "rec1")]
        new_runs = [r for r in runs_after if r != "baseline"]
        assert len(new_runs) == 1
        applied_bundle = store.load_run(case_a, "rec1", new_runs[0])
        qc_by_name = {r["channel_name"]: r for r in applied_bundle["qc"]["per_channel"]}
        assert qc_by_name["LA2"]["valid_samples"] == 0
        assert qc_by_name["LA3"]["valid_samples"] == 0
        assert qc_by_name["LA4"]["invalid_samples"] > 0
        assert store.load_judgments(case_a) == []

        assert cdp.exceptions == [], cdp.exceptions
        assert cdp.console_errors == [], cdp.console_errors
    finally:
        server.stop()
