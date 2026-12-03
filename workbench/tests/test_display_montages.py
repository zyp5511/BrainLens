"""Reader display montages (common average, custom bipolar, 10-20 longitudinal) and polarity.

The transforms are checked against analytic signals through the normal Reader batch path, before the
4-decimal display rounding, over the public HTTP API and in the shipped browser UI.
"""

import json
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import mne
import numpy as np
import pytest

from brainlens.display_montages import (
    build_display_montage,
    montage_channels,
    montage_options,
)
from brainlens.io_readers import inspect_case
from brainlens.models import ToolkitError
from brainlens.storage import WorkbenchStore
from brainlens.triad_views import compute_multichannel_batch
from brainlens.workbench_http import WorkbenchHTTPServer
from test_browser_cdp import _find_chrome, _MiniCDP, _reader_wait

TOLERANCE_UV = 1e-4
FS = 256.0
SEEG_NAMES = ["LA1", "LA2", "LA3", "LB1", "EKG", "DC01"]
SCALP_NAMES = ["Fp1", "F7", "T3", "T5", "O1", "F3", "C3", "P3", "Fp2", "F8", "T4", "T6", "O2", "F4", "C4", "P4", "Fz", "Cz", "Pz", "EKG"]


def seeg_signal(name: str, t: np.ndarray) -> np.ndarray:
    """Volts; analytic so every displayed sample has an exact expectation."""
    if name == "LA1":
        return 10e-6 * np.sin(2 * np.pi * 6 * t)
    if name == "LA2":
        return 20e-6 * np.cos(2 * np.pi * 4 * t)
    if name == "LA3":
        return 5e-6 * np.ones_like(t)
    if name == "LB1":
        return -30e-6 * np.sin(2 * np.pi * 2 * t) + 7e-6
    if name == "EKG":
        return 100e-6 * np.sin(2 * np.pi * 1.2 * t)
    return np.ones_like(t)


def _register(raw: mne.io.BaseRaw, tmp_path: Path, sidecar: dict | None = None) -> tuple[WorkbenchStore, str, str]:
    folder = tmp_path / "signals"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sub-01_task-example_run-01_ieeg_raw.fif"
    raw.save(path, overwrite=True, verbose="ERROR")
    if sidecar is not None:
        path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    store = WorkbenchStore(tmp_path / "ws")
    case = inspect_case(str(path), workspace_dir=store.root)["case"]
    recording, = store.list_recordings(case)
    return store, case, recording


@pytest.fixture
def seeg_case(tmp_path):
    t = np.arange(int(2.0 * FS)) / FS
    data = np.vstack([seeg_signal(name, t) for name in SEEG_NAMES])
    info = mne.create_info(SEEG_NAMES, sfreq=FS, ch_types=["seeg"] * 4 + ["ecg", "misc"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.info["bads"] = ["LA3"]
    return _register(raw, tmp_path)


def _expected_uv(trace: dict, names: list[str]) -> dict[str, np.ndarray]:
    """Acquired signal (µV) at the exact returned sample times."""
    times = np.array(trace["times"], dtype=float)
    idx = np.round(times * FS).astype(int)
    assert np.allclose(idx / FS, times, atol=1e-6)
    t = idx / FS
    return {name: seeg_signal(name, t) * 1e6 for name in names}


def _page(store, case, recording, montage, **kwargs):
    return compute_multichannel_batch(
        store, case, recording, start_seconds=0.1, duration_seconds=0.25, shaft="ALL", page_size=64, montage=montage, **kwargs
    )


def test_average_reference_matches_known_signals_before_rounding(seeg_case):
    store, case, recording = seeg_case
    spec = store.load_recording(case, recording)
    pool = ["LA1", "LA2", "LB1"]  # LA3 is marked bad, EKG is auxiliary, DC01 has no verified voltage unit
    assert [ch.name for ch in montage_channels(spec, build_display_montage(spec, "average"))] == pool
    page = _page(store, case, recording, "average")
    assert page["montage"] == "average" and page["polarity"] == "positive_up"
    assert page["montage_details"]["reference_pool"] == pool
    assert {row["channel"] for row in page["montage_details"]["excluded"]} == {"LA3", "EKG", "DC01"}
    assert {row["reason"] for row in page["montage_details"]["excluded"]} == {"bad", "not EEG/SEEG/ECoG", "non-voltage"}
    assert [tr["channel_name"] for tr in page["traces"]] == pool
    acquired_page = _page(store, case, recording, "acquired")
    acquired_shafts = {tr["channel_name"]: tr["display_shaft"] for tr in acquired_page["traces"]}
    for trace in page["traces"]:
        assert trace["channel_space"] == "display" and trace["pair"] is None
        assert trace["source_channel"] == trace["channel_name"] and trace["channel_id"].startswith("ch")
        # Row order and shaft grouping follow the acquired channel exactly as the Acquired montage does.
        assert trace["display_shaft"] == acquired_shafts[trace["channel_name"]]
        assert len(trace["values_uv"]) == 64  # 0.25 s at 256 Hz: every full-rate sample is shown, then rounded
        acquired = _expected_uv(trace, pool)
        mean = sum(acquired.values()) / len(pool)
        error = np.max(np.abs(np.array(trace["values_uv"]) - (acquired[trace["channel_name"]] - mean)))
        assert error < TOLERANCE_UV, (trace["channel_name"], error)
    assert "common average reference over 3 good channel(s)" in page["montage_notice"]
    assert "LA3 (bad)" in page["montage_notice"] and "DC01 (non-voltage)" in page["montage_notice"]
    assert page["events"] == []  # no run: nothing is claimed about saved analysis

    # An explicit pool is honored and reported; it may not smuggle in bad or non-voltage channels.
    explicit = _page(store, case, recording, "average", reference_pool="LA1,LA2")
    assert explicit["montage_details"]["reference_pool"] == ["LA1", "LA2"]
    trace = explicit["traces"][0]
    acquired = _expected_uv(trace, ["LA1", "LA2"])
    assert np.max(np.abs(np.array(trace["values_uv"]) - (acquired["LA1"] - (acquired["LA1"] + acquired["LA2"]) / 2))) < TOLERANCE_UV
    with pytest.raises(ToolkitError) as bad_pool:
        _page(store, case, recording, "average", reference_pool=json.dumps(["LA1", "EKG"]))
    assert bad_pool.value.code == "montage_channel_not_good"
    with pytest.raises(ToolkitError) as bad_channel:
        _page(store, case, recording, "average", reference_pool="LA1,LA3")
    assert bad_channel.value.code == "montage_channel_not_good"


def test_custom_bipolar_matches_known_signals_and_polarity_flips_sign(seeg_case):
    store, case, recording = seeg_case
    pairs = [{"name": "L1-2", "anode": "LA1", "cathode": "LA2"}, {"anode": "LA2", "cathode": "LB1"}]
    page = _page(store, case, recording, "custom_bipolar", montage_json=json.dumps({"pairs": pairs}))
    assert page["montage"] == "custom_bipolar" and page["requested_montage"] == "custom_bipolar"
    assert [(tr["channel_name"], tr["source_channel"], tr["pair"]) for tr in page["traces"]] == [
        ("L1-2", "LA1", ["LA1", "LA2"]), ("LA2-LB1", "LA2", ["LA2", "LB1"]),
    ]
    assert all(tr["channel_space"] == "display" and tr["channel_id"].startswith("dm_") for tr in page["traces"])
    assert "custom bipolar pairs (2 pair(s)" in page["montage_notice"]
    for trace in page["traces"]:
        acquired = _expected_uv(trace, SEEG_NAMES)
        expected = acquired[trace["pair"][0]] - acquired[trace["pair"][1]]
        assert np.max(np.abs(np.array(trace["values_uv"]) - expected)) < TOLERANCE_UV, trace["channel_name"]

    # Negative-up is an exact sign flip applied to the full-rate signal before decimation.
    flipped = _page(store, case, recording, "custom_bipolar", montage_json=json.dumps({"pairs": pairs}), polarity="negative_up")
    assert flipped["polarity"] == "negative_up" and "negative up" in flipped["montage_notice"]
    for up, down in zip(page["traces"], flipped["traces"]):
        assert up["times"] == down["times"]  # the time axis is untouched
        assert down["values_uv"] == [-v for v in up["values_uv"]]
    positive = _page(store, case, recording, "acquired", polarity="negative_up")
    trace = next(tr for tr in positive["traces"] if tr["channel_name"] == "LA1")
    acquired = _expected_uv(trace, SEEG_NAMES)
    assert np.max(np.abs(np.array(trace["values_uv"]) + acquired["LA1"])) < TOLERANCE_UV
    assert positive["montage"] == "acquired" and positive["traces"][0]["channel_space"] == "acquired"

    with pytest.raises(ToolkitError) as invalid:
        _page(store, case, recording, "acquired", polarity="down")
    assert invalid.value.code == "invalid_polarity"


def test_custom_montage_json_roundtrip_binds_exact_identities(seeg_case):
    store, case, recording = seeg_case
    spec = store.load_recording(case, recording)
    source = json.dumps({"pairs": [{"anode": "LA1", "cathode": "LA2"}, {"anode": "LA2", "cathode": "LB1", "name": "cross"}]})
    montage = build_display_montage(spec, "custom_bipolar", montage_json=source)
    exported = montage.document
    assert exported["format"] == "brainlens-display-montage" and exported["kind"] == "custom_bipolar"
    assert exported["recording"] == {"id": spec.id, "fingerprint": spec.fingerprint}
    assert [p["anode_id"] for p in exported["pairs"]] == ["ch0000", "ch0001"]
    assert [p["cathode_id"] for p in exported["pairs"]] == ["ch0001", "ch0003"]
    reloaded = build_display_montage(spec, "custom_bipolar", montage_json=json.dumps(exported))
    assert reloaded.rows == montage.rows and reloaded.digest == montage.digest
    assert montage_channels(spec, reloaded) == montage_channels(spec, montage)
    # The Reader reports the exportable document so the UI can offer it for editing.
    page = _page(store, case, recording, "custom_bipolar", montage_json=json.dumps(exported))
    assert page["montage_details"]["document"] == exported
    assert page["requested_montage_digest"] == montage.digest

    # A saved file that names a different recording or a moved channel identity is refused, not re-bound.
    stale = json.loads(json.dumps(exported))
    stale["pairs"][0]["anode_id"] = "ch0009"
    with pytest.raises(ToolkitError) as moved:
        build_display_montage(spec, "custom_bipolar", montage_json=json.dumps(stale))
    assert moved.value.code == "montage_channel_mismatch" and "ch0009" in moved.value.message
    other = json.loads(json.dumps(exported))
    other["recording"]["fingerprint"] = "0" * 64
    with pytest.raises(ToolkitError) as mismatch:
        build_display_montage(spec, "custom_bipolar", montage_json=json.dumps(other))
    assert mismatch.value.code == "montage_recording_mismatch"
    # Case-insensitive names resolve only when they name exactly one acquired channel.
    upper = build_display_montage(spec, "custom_bipolar", montage_json=json.dumps({"pairs": [{"anode": "la1", "cathode": "lb1"}]}))
    assert [row.pair for row in upper.rows] == [("ch0000", "ch0003")]
    assert upper.document["pairs"][0]["anode"] == "LA1"


@pytest.mark.parametrize(
    "payload, code",
    [
        ("{not json", "invalid_montage"),
        ("", "invalid_montage"),
        ("[]", "invalid_montage"),
        ('{"pairs": "LA1-LA2"}', "invalid_montage"),
        ('{"pairs": [{"anode": "LA1"}]}', "invalid_montage"),
        ('{"format": "other", "pairs": [{"anode": "LA1", "cathode": "LA2"}]}', "invalid_montage"),
        ('{"kind": "average", "pairs": [{"anode": "LA1", "cathode": "LA2"}]}', "invalid_montage"),
        ('{"pairs": [{"anode": "LA1", "cathode": "LA1"}]}', "montage_pair_invalid"),
        ('{"pairs": [{"anode": "ZZ9", "cathode": "LA2"}]}', "montage_channel_not_found"),
        ('{"pairs": [{"anode": "LA", "cathode": "LA2"}]}', "montage_channel_not_found"),
        ('{"pairs": [{"anode": "DC01", "cathode": "LA2"}]}', "montage_channel_not_voltage"),
        ('{"pairs": [{"anode": "LA1", "cathode": "LA2"}, {"anode": "LA2", "cathode": "LA1"}]}', "montage_duplicate_pair"),
        ('{"pairs": [{"anode": "LA1", "cathode": "LA2"}, {"anode": "LA2", "cathode": "LB1", "name": "LA1-LA2"}]}', "montage_duplicate_label"),
        ('{"pairs": [{"anode": "LA1", "cathode": "LA2", "anode_id": "ch0001"}]}', "montage_channel_mismatch"),
    ],
)
def test_invalid_custom_montages_raise_meaningful_errors(seeg_case, payload, code):
    store, case, recording = seeg_case
    with pytest.raises(ToolkitError) as exc:
        _page(store, case, recording, "custom_bipolar", montage_json=payload or None)
    assert exc.value.code == code, exc.value.message
    assert exc.value.message  # a reader-facing explanation, not just a code


def test_ambiguous_and_unsuitable_channels_are_reported_not_guessed(tmp_path):
    t = np.arange(int(1.0 * FS)) / FS
    names = ["LA1", "la1", "LA2", "EKG"]
    info = mne.create_info(names, sfreq=FS, ch_types=["seeg"] * 3 + ["ecg"])
    store, case, recording = _register(mne.io.RawArray(np.vstack([seeg_signal(n, t) for n in names]), info, verbose="ERROR"), tmp_path)
    spec = store.load_recording(case, recording)
    with pytest.raises(ToolkitError) as ambiguous:
        build_display_montage(spec, "custom_bipolar", montage_json=json.dumps({"pairs": [{"anode": "La1", "cathode": "LA2"}]}))
    assert ambiguous.value.code == "montage_channel_ambiguous" and "2 acquired channels" in ambiguous.value.message
    # The exact acquired name or id still resolves it; a unique case-insensitive name resolves to that channel.
    exact = build_display_montage(spec, "custom_bipolar", montage_json=json.dumps({"pairs": [{"anode": "ch0000", "cathode": "LA2"}]}))
    assert exact.rows[0].pair == ("ch0000", "ch0002") and exact.rows[0].label == "LA1-LA2"
    assert build_display_montage(spec, "custom_bipolar", montage_json=json.dumps({"pairs": [{"anode": "la1", "cathode": "LA2"}]})).rows[0].pair == ("ch0001", "ch0002")
    options = montage_options(spec)
    assert options["average"]["good_channels"] == 3 and options["average"]["available"] is True
    assert options["longitudinal_bipolar"] == {"available": False, "reason": "scalp EEG recordings only"}


def test_average_reference_needs_good_channels_and_refuses_bipolar_recordings(tmp_path):
    t = np.arange(int(1.0 * FS)) / FS
    names = ["LA1", "LA2", "EKG"]
    info = mne.create_info(names, sfreq=FS, ch_types=["seeg", "seeg", "ecg"])
    raw = mne.io.RawArray(np.vstack([seeg_signal(n, t) for n in names]), info, verbose="ERROR")
    raw.info["bads"] = ["LA2"]
    store, case, recording = _register(raw, tmp_path)
    spec = store.load_recording(case, recording)
    assert montage_options(spec)["average"] == {"available": False, "reason": "needs at least 2 good EEG/SEEG/ECoG voltage channels", "good_channels": 1}
    with pytest.raises(ToolkitError) as exc:
        _page(store, case, recording, "average")
    assert exc.value.code == "montage_unavailable" and "has 1" in exc.value.message

    bipolar, = [_register(mne.io.RawArray(np.vstack([seeg_signal(n, t) for n in names]), info, verbose="ERROR"), tmp_path / "bipolar", {"reference": "bipolar"})]
    b_store, b_case, b_recording = bipolar
    with pytest.raises(ToolkitError) as already:
        _page(b_store, b_case, b_recording, "average")
    assert already.value.code == "montage_unavailable" and "already bipolar" in already.value.message
    # Custom pairs remain available on any recording with two voltage channels.
    assert montage_options(b_store.load_recording(b_case, b_recording))["custom_bipolar"]["available"] is True


def _scalp_store(tmp_path, names, *, case_name="scalp", bads=()):
    t = np.arange(int(1.0 * FS)) / FS
    rng = np.random.default_rng(7)
    data = rng.normal(0, 20e-6, size=(len(names), len(t)))
    info = mne.create_info(names, sfreq=FS, ch_types=["ecg" if n == "EKG" else "eeg" for n in names])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.info["bads"] = list(bads)
    folder = tmp_path / case_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sub-01_task-example_run-01_eeg_raw.fif"
    raw.save(path, overwrite=True, verbose="ERROR")
    store = WorkbenchStore(tmp_path / f"ws_{case_name}")
    case = inspect_case(str(path), workspace_dir=store.root)["case"]
    recording, = store.list_recordings(case)
    return store, case, recording


LONGITUDINAL = [
    "Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fp1-F3", "F3-C3", "C3-P3", "P3-O1",
    "Fp2-F8", "F8-T4", "T4-T6", "T6-O2", "Fp2-F4", "F4-C4", "C4-P4", "P4-O2", "Fz-Cz", "Cz-Pz",
]


def test_longitudinal_bipolar_matches_only_exact_scalp_labels(tmp_path):
    store, case, recording = _scalp_store(tmp_path, SCALP_NAMES)
    spec = store.load_recording(case, recording)
    montage = build_display_montage(spec, "longitudinal_bipolar")
    assert [row.label for row in montage.rows] == LONGITUDINAL and montage.absent == ()
    assert all(row.pair[0] != row.pair[1] for row in montage.rows)
    page = _page(store, case, recording, "longitudinal_bipolar")
    assert page["montage"] == "longitudinal_bipolar" and "18 pair(s) matched" in page["montage_notice"]
    assert "Absent" not in page["montage_notice"]
    fp1_rows = [tr for tr in page["traces"] if tr["source_channel"] == "Fp1"]
    assert [tr["channel_name"] for tr in fp1_rows] == ["Fp1-F7", "Fp1-F3"]  # one acquired lead, two pairs
    assert all(tr["channel_space"] == "display" for tr in page["traces"])

    # The renamed T7/T8/P7/P8 sites are the same electrodes; the acquired label is what gets displayed.
    renamed = [n for n in SCALP_NAMES if n not in {"T3", "T4", "T5", "T6", "EKG"}]
    r_store, r_case, r_recording = _scalp_store(tmp_path, renamed + ["T7", "T8", "P7", "P8", "EKG"], case_name="renamed")
    r_montage = build_display_montage(r_store.load_recording(r_case, r_recording), "longitudinal_bipolar")
    assert len(r_montage.rows) == 18 and r_montage.absent == ()
    assert "F7-T7" in [row.label for row in r_montage.rows] and "T7-P7" in [row.label for row in r_montage.rows]

    # Both labels for one site, or a referenced label such as F7-REF, are never guessed: the pairs are absent.
    both = _scalp_store(tmp_path, SCALP_NAMES + ["T7", "O9"], case_name="both")
    b_montage = build_display_montage(both[0].load_recording(both[1], both[2]), "longitudinal_bipolar")
    assert "F7-T3" not in [row.label for row in b_montage.rows] and "T3-T5" not in [row.label for row in b_montage.rows]
    assert any(item.startswith("F7-T3 (T3 ambiguous: T3, T7)") for item in b_montage.absent)
    suffixed = [n if n != "F7" else "F7-REF" for n in SCALP_NAMES]
    s_store, s_case, s_recording = _scalp_store(tmp_path, suffixed, case_name="suffixed")
    s_montage = build_display_montage(s_store.load_recording(s_case, s_recording), "longitudinal_bipolar")
    assert "Fp1-F7" not in [row.label for row in s_montage.rows] and "F7-T3" not in [row.label for row in s_montage.rows]
    assert any(item.startswith("Fp1-F7 (F7 missing)") for item in s_montage.absent)
    assert len(s_montage.rows) == 16
    page = _page(s_store, s_case, s_recording, "longitudinal_bipolar")
    assert "16 pair(s) matched" in page["montage_notice"] and "Absent: Fp1-F7 (F7 missing)" in page["montage_notice"]
    assert page["montage_details"]["absent_pairs"] == list(s_montage.absent)

    # Nothing matches a depth recording: the option is reported unavailable with a reason, and the request explains itself.
    t = np.arange(int(1.0 * FS)) / FS
    info = mne.create_info(["LA1", "LA2"], sfreq=FS, ch_types="seeg")
    seeg = _register(mne.io.RawArray(np.vstack([seeg_signal(n, t) for n in ["LA1", "LA2"]]), info, verbose="ERROR"), tmp_path / "depth")
    d_spec = seeg[0].load_recording(seeg[1], seeg[2])
    assert d_spec.modality == "seeg" and montage_options(d_spec)["longitudinal_bipolar"]["available"] is False
    with pytest.raises(ToolkitError) as exc:
        _page(seeg[0], seeg[1], seeg[2], "longitudinal_bipolar")
    assert exc.value.code == "montage_unavailable" and "scalp EEG" in exc.value.message


def _two_channel_edf_with_gap(path: Path) -> None:
    """Two 1 s records, then a clock gap, then two more. LA1 is a 10 µV sine, LA2 a 500 µV offset."""
    fs = 256
    header = bytearray(b" " * 256)
    header[:8] = b"0       "
    header[192:236] = b"EDF+D".ljust(44)
    header[236:256] = b"4       1       3   "
    for fields, n in [
        (["LA1", "LA2", "EDF Annotations"], 16), (["", "", ""], 80), (["uV", "uV", ""], 8),
        (["-1000", "-1000", "-1"], 8), (["1000", "1000", "1"], 8),
        (["-32768"] * 3, 8), (["32767"] * 3, 8), (["", "", ""], 80), ([str(fs), str(fs), "48"], 8), (["", "", ""], 32),
    ]:
        for field in fields:
            header.extend(field.encode().ljust(n))
    header[184:192] = f"{len(header):<8}".encode()  # bytes in header record
    with path.open("wb") as out:
        out.write(header)
        for onset in (0.0, 1.0, 5.125, 6.125):
            t = np.arange(fs) / fs
            la1 = np.round(10 * np.sin(2 * np.pi * 8 * t) * 32766 / 1000).astype("<i2").tobytes()
            la2 = np.round(500 * 32766 / 1000).astype("<i2").tobytes() * fs
            out.write(la1 + la2 + f"+{onset:.12g}\x14\x14\0".encode().ljust(48 * 2, b"\0"))


def test_display_montage_keeps_recording_clock_gaps(tmp_path):
    path = tmp_path / "gapped" / "synthetic.edf"
    path.parent.mkdir(parents=True, exist_ok=True)
    _two_channel_edf_with_gap(path)
    store = WorkbenchStore(tmp_path / "gap_ws")
    case = inspect_case(str(path), workspace_dir=store.root)["case"]
    recording, = store.list_recordings(case)
    spec = store.load_recording(case, recording)
    assert spec.gaps() == [(2.0, 5.125)]
    data = mne.io.read_raw_edf(path, verbose="ERROR").get_data(picks=[0, 1]) * 1e6
    times = np.concatenate([p.onset_seconds + (np.arange(p.start_sample, p.stop_sample) - p.start_sample) / FS for p in spec.pieces])
    expected = (data[0] - data[1]) / 2  # (LA1 - LA2)/2 == LA1 - mean(LA1, LA2)
    page = compute_multichannel_batch(store, case, recording, start_seconds=1.5, duration_seconds=4, montage="average")
    assert page["gaps"] == [{"start_seconds": 2.0, "end_seconds": 5.125, "duration_seconds": 3.125}]
    trace = page["traces"][0]
    assert trace["channel_name"] == "LA1" and any(v is None for v in trace["values_uv"])
    measured = [(t, v) for t, v in zip(trace["times"], trace["values_uv"]) if v is not None]
    assert min(t for t, _ in measured) == 1.5 and 5.125 <= max(t for t, _ in measured) < 5.5
    assert all(t < 2 or t >= 5.125 for t, _ in measured)
    for t, v in measured:
        k = int(np.argmin(np.abs(times - t)))
        assert abs(times[k] - t) < 1e-6 and abs(v - expected[k]) < TOLERANCE_UV
    # A window entirely inside the gap stays an honest empty page.
    empty = compute_multichannel_batch(store, case, recording, start_seconds=3, duration_seconds=1, montage="average")
    assert empty["gaps"] and all(v is None for v in empty["traces"][0]["values_uv"])


def test_display_montages_never_replace_a_derived_run_montage(tmp_path):
    from brainlens.cli import analyze_case

    t = np.arange(int(4.0 * FS)) / FS
    names = ["LA1", "LA2", "LB1", "LB2"]
    info = mne.create_info(names, sfreq=FS, ch_types="seeg")
    store, case, recording = _register(
        mne.io.RawArray(np.vstack([seeg_signal(n, t) for n in names]), info, verbose="ERROR"), tmp_path, {"reference": "common"}
    )
    analyze_case(f"{case}/{recording}", workspace_dir=store.root, run_name="bip", overrides={"reference_mode": "bipolar", "detector_enabled": False})
    spec = store.load_recording(case, recording)
    assert spec.reference == "common"
    acquired = compute_multichannel_batch(store, case, recording, run_name="bip", montage="acquired")
    assert acquired["montage"] == "acquired" and acquired["effective_reference_mode"] == "bipolar"
    assert [tr["channel_name"] for tr in acquired["traces"]] == ["LA1-LA2", "LB1-LB2"]
    for montage in ("average", "custom_bipolar", "longitudinal_bipolar"):
        with pytest.raises(ToolkitError) as exc:
            compute_multichannel_batch(store, case, recording, run_name="bip", montage=montage)
        assert exc.value.code == "montage_unavailable" and "analyzed a bipolar reference" in exc.value.message
    # The acquired signal itself (source navigation) still supports display montages.
    source = compute_multichannel_batch(
        store, case, recording, run_name="bip", montage="custom_bipolar", source_only=True,
        montage_json=json.dumps({"pairs": [{"anode": "LA1", "cathode": "LB1"}]}),
    )
    assert source["montage"] == "custom_bipolar" and source["events"] == []
    assert source["traces"][0]["pair"] == ["LA1", "LB1"] and source["traces"][0]["display_shaft"] is None


@pytest.fixture
def http_case(seeg_case):
    store, case, recording = seeg_case
    server = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    base = server.start().rstrip("/")
    yield base, case, recording
    server.stop()


def _get(base, path):
    try:
        with urlopen(Request(base + path), timeout=15) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_http_reader_path_serves_display_montages_and_errors(http_case):
    base, case, recording = http_case
    query = urlencode({"case": case, "recording": recording, "shaft": "ALL", "page_size": 64, "start_seconds": 0.1, "duration_seconds": 0.25})
    status, average = _get(base, f"/api/multichannel?{query}&montage=average&polarity=negative_up")
    assert status == 200 and average["montage"] == "average" and average["polarity"] == "negative_up"
    assert average["montage_options"]["average"]["available"] is True
    assert average["montage_options"]["longitudinal_bipolar"]["available"] is False
    pool = average["montage_details"]["reference_pool"]
    for trace in average["traces"]:
        acquired = _expected_uv(trace, pool)
        mean = sum(acquired.values()) / len(pool)
        assert np.max(np.abs(np.array(trace["values_uv"]) + (acquired[trace["channel_name"]] - mean))) < TOLERANCE_UV
    pairs = urlencode({"montage_json": json.dumps({"pairs": [{"name": "L1-2", "anode": "LA1", "cathode": "LA2"}]})})
    status, custom = _get(base, f"/api/multichannel?{query}&montage=custom_bipolar&{pairs}")
    assert status == 200 and custom["montage"] == "custom_bipolar"
    trace = custom["traces"][0]
    acquired = _expected_uv(trace, SEEG_NAMES)
    assert np.max(np.abs(np.array(trace["values_uv"]) - (acquired["LA1"] - acquired["LA2"]))) < TOLERANCE_UV
    status, error = _get(base, f"/api/multichannel?{query}&montage=custom_bipolar&" + urlencode({"montage_json": json.dumps({"pairs": [{"anode": "NOPE", "cathode": "LA2"}]})}))
    assert status == 400 and error["error"]["code"] == "montage_channel_not_found" and "NOPE" in error["error"]["message"]
    status, error = _get(base, f"/api/multichannel?{query}&montage=average&polarity=down")
    assert status == 400 and error["error"]["code"] == "invalid_polarity"
    status, error = _get(base, f"/api/multichannel?{query}&montage=longitudinal_bipolar")
    assert status == 400 and error["error"]["code"] == "montage_unavailable"


@pytest.mark.skipif(not _find_chrome(), reason="Google Chrome / Chromium unavailable")
def test_reader_ui_display_montage_json_dialog_and_polarity(seeg_case, tmp_path):
    store, case, recording = seeg_case
    server = WorkbenchHTTPServer(workspace_dir=store.root, port=0)
    base = server.start().rstrip("/")
    profile = tmp_path / "chrome"
    chrome = subprocess.Popen(
        [_find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
         f"--user-data-dir={profile}", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    cdp = None
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.monotonic() + 15
        while not port_file.is_file() and chrome.poll() is None and time.monotonic() < deadline:
            time.sleep(.05)
        port = port_file.read_text().splitlines()[0]
        with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
            tab = next(item for item in json.load(response) if item["type"] == "page")
        cdp = _MiniCDP(tab["webSocketDebuggerUrl"])
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 820, "deviceScaleFactor": 1, "mobile": False})
        cdp.send("Page.navigate", {"url": f"{base}/?" + urlencode({"case": case, "recording": recording, "run": "baseline", "view": "reader"})})
        last_query = "(() => { const u = performance.getEntriesByType('resource').map(e => new URL(e.name)).findLast(u => u.pathname === '/api/multichannel'); return u ? Object.fromEntries(u.searchParams) : null; })()"
        _reader_wait(cdp, "document.querySelector('#mcCanvas') && document.querySelector('#montageNotice') !== null")
        _reader_wait(cdp, f"({last_query})?.montage === 'acquired' && document.querySelector('#montageSelect').value === 'acquired'")
        assert cdp.eval("document.querySelector('#montageSelect option[value=longitudinal_bipolar]').disabled") is True
        assert cdp.eval("document.querySelector('#polarityBadge').classList.contains('hidden')") is True

        # Average reference: request, notice and option state follow the recording.
        cdp.eval("montageSelect.value = 'average'; montageSelect.dispatchEvent(new Event('change'))")
        _reader_wait(cdp, f"({last_query})?.montage === 'average'")
        _reader_wait(cdp, "montageNotice.textContent.includes('common average reference over 3 good channel(s)')")
        assert cdp.eval("pageLabel.textContent") == "Page 1/1"  # 3 average rows fit the default page
        assert cdp.eval("document.querySelector('#montageSelect option[value=average]').disabled") is False

        # Negative-up toggle: the request carries it and the badge shows what is on screen.
        cdp.eval("polarityChk.click()")
        _reader_wait(cdp, f"({last_query})?.polarity === 'negative_up'")
        _reader_wait(cdp, "!document.querySelector('#polarityBadge').classList.contains('hidden')")
        assert cdp.eval("polarityChk.checked && polarityBadge.textContent.includes('negative up')") is True
        assert cdp.eval("montageNotice.textContent.includes('negative up')") is True
        cdp.eval("polarityChk.click()")
        _reader_wait(cdp, f"({last_query})?.polarity === 'positive_up' && document.querySelector('#polarityBadge').classList.contains('hidden')")

        # Custom bipolar without a saved montage opens the JSON dialog; Cancel keeps the current montage.
        cdp.eval("montageSelect.value = 'custom_bipolar'; montageSelect.dispatchEvent(new Event('change'))")
        _reader_wait(cdp, "montageDialog.open === true")
        cdp.eval("montageCancelBtn.click()")
        _reader_wait(cdp, "!montageDialog.open && montageSelect.value === 'average'")  # the close event restores the choice
        assert cdp.eval(f"({last_query})?.montage") == "average"

        # Invalid JSON is explained inline and never reaches the waveform.
        cdp.eval("montageJsonBtn.click()")
        _reader_wait(cdp, "montageDialog.open === true")
        cdp.eval("montageJson.value = '{not json'; montageApplyBtn.click()")
        _reader_wait(cdp, "!montageError.classList.contains('hidden')")
        assert "not valid" in cdp.eval("montageError.textContent")
        cdp.eval("montageJson.value = JSON.stringify({pairs: [{anode: 'LA1', cathode: 'NOPE'}]}); montageApplyBtn.click()")
        _reader_wait(cdp, "montageError.textContent.includes('not an acquired channel')")
        # The rejected document never reaches the waveform: the average-reference page stays rendered.
        assert cdp.eval("montageSelect.value === 'average' && montageDialog.open && montageNotice.textContent.includes('common average reference')") is True

        # A valid document is bound to acquired identities and applied.
        pairs = {"format": "brainlens-display-montage", "version": 1, "kind": "custom_bipolar", "pairs": [{"name": "L1-2", "anode": "LA1", "cathode": "LA2"}, {"anode": "LA2", "cathode": "LB1"}]}
        cdp.eval(f"montageJson.value = {json.dumps(json.dumps(pairs))}; montageApplyBtn.click()")
        _reader_wait(cdp, f"({last_query})?.montage === 'custom_bipolar' && !montageDialog.open")
        _reader_wait(cdp, "montageNotice.textContent.includes('2 pair(s)')")
        sent = cdp.eval(f"JSON.parse(({last_query}).montage_json)")
        assert [p["anode"] for p in sent["pairs"]] == ["LA1", "LA2"]
        assert cdp.eval("montageSelect.value") == "custom_bipolar"
        assert cdp.eval("pageLabel.textContent") == "Page 1/1"

        # Interval search, marking and channel-specific exclusion are withheld on a display pair.
        cdp.eval("document.querySelector('#mcToolModes button[data-tool=\"exclude\"]').click()")
        rect = cdp.eval("(() => { const r = document.getElementById('mcCanvas').getBoundingClientRect(); return {x: r.left + r.width / 2, y: r.top + 40}; })()")
        cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": rect["x"] - 60, "y": rect["y"], "button": "left", "clickCount": 1})
        cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": rect["x"] + 60, "y": rect["y"], "buttons": 1})
        cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": rect["x"] + 60, "y": rect["y"], "button": "left", "clickCount": 1})
        _reader_wait(cdp, "!document.getElementById('selectionBar').classList.contains('hidden')")
        assert cdp.eval("findSimilarBtn.disabled && manualEventBtn.disabled && excludeSelChBtn.disabled") is True
        assert cdp.eval("excludeSelectionBtn.disabled") is False
        cdp.eval("clearSelectionBtn.click()")
        cdp.eval("document.querySelector('#mcToolModes button[data-tool=\"pan\"]').click()")

        # Clicking the pair opens the Triad on its first acquired channel, never on a nonexistent "L1-2" trace.
        cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": rect["x"], "y": rect["y"], "button": "left", "clickCount": 1})
        cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": rect["x"], "y": rect["y"], "button": "left", "clickCount": 1})
        triad_channel = _reader_wait(cdp, """(() => {
          const urls = performance.getEntriesByType('resource').map(entry => new URL(entry.name));
          const q = urls.findLast(u => u.pathname === '/api/triad');
          return q?.searchParams.get('channel');
        })()""")
        assert triad_channel == "LA1"
        assert not cdp.exceptions, cdp.exceptions
    finally:
        if cdp:
            cdp.close()
        chrome.terminate()
        try:
            chrome.wait(timeout=4)
        except subprocess.TimeoutExpired:
            chrome.kill()
            chrome.wait()
        server.stop()
