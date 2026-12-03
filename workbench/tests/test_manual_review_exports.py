import csv
import json
from pathlib import Path

import edfio
import mne
import numpy as np
import pytest

from brainlens.bids_export import export_bids_events
from brainlens.edf_export import export_edf_annotations
from brainlens.manual_events import save_manual_events
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from brainlens.storage_mvcc import append_jsonl_line
from test_mdt_morphology_provenance import matches
from test_morphology import _write


def read_table(path, delimiter):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


@pytest.mark.parametrize("suffix", ["edf", "fif"])
def test_export_source_bound_interval_opinions(tmp_path, suffix):
    case = "source_raw"
    source = tmp_path / (case + "." + suffix)
    if suffix == "edf":
        _write(source)
    else:
        info = mne.create_info(["LA1", "LA2"], 512, ch_types="seeg")
        mne.io.RawArray(np.random.default_rng(4).normal(0, 1e-5, (2, 2048)), info, verbose=False).save(source)
        source.with_suffix(".json").write_text(json.dumps({"reference": "common"}))
    store = WorkbenchStore(tmp_path / "ws")
    analyze_case(str(source), workspace_dir=store.root, run_name="baseline", overrides={"detector_enabled": False})
    rec = store.load_recording(case, case)
    item = {"recording": case, "recording_fingerprint": rec.fingerprint, "channel": "LA1",
            "channel_id": rec.channels[0].id, "channel_space": "acquired", "reference": "common",
            "start_seconds": .5, "end_seconds": .625, "source": "manual_selection",
            "analysis_signature": None, "run_name": None}
    opinions = [
        ("clinician", "NamedClinician", "artifact"), ("researcher", "NamedResearcher", "confirm"),
        ("clinician", "NamedClinician", "confirm"), ("clinician", "SecondClinician", "uncertain"),
    ]
    result = save_manual_events(store, case, [
        dict(item, role=role, author=author, verdict=verdict, operation_id=f"manual-{i}")
        for i, (role, author, verdict) in enumerate(opinions)
    ], jobs={})
    row = result["items"][0]
    for changes in [{"recording_fingerprint": "stale"}, {"run_name": "other"},
                    {"run_name": "baseline", "analysis_signature": "wrong"}, {"recording": "other"}]:
        append_jsonl_line(store.judgments_path(case), {**row, **changes, "author": "WrongSnapshot"})
    opts = {"workspace_dir": store.root}
    out = export_bids_events(case, **opts)
    rows = read_table(out["tsv_path"], "\t")
    assert {(r["reader"], r["review_verdict"]) for r in rows} == {
        ("NamedClinician", "confirm"), ("NamedResearcher", "confirm"), ("SecondClinician", "uncertain")}
    assert rows[1]["clinician_verdict"] == "n/a"
    assert all((float(r["onset"]), float(r["duration"]), r["channel"]) == (.5, .125, "LA1") for r in rows)
    assert {r["event_id"] for r in rows} == {"manual_1"}
    private = export_edf_annotations(case, **opts)
    readers = json.loads(Path(private["json_path"]).read_text())["interval_reviewers"]
    assert {r["reader"] for r in readers.values()} == {"NamedClinician", "NamedResearcher", "SecondClinician"}
    for only, count in [(False, 3), (True, 1)]:
        bids = export_bids_events(case, **opts, only_confirmed=only, deidentify=True)
        edf = export_edf_annotations(case, **opts, only_confirmed=only, deidentify=True)
        rows = read_table(bids["tsv_path"], "\t")
        csv_anns = read_table(edf["csv_path"], ",")
        labels = [a["description"] for a in csv_anns if a["description"].startswith("BL manual ")]
        assert len(labels) == len(rows) == count
        for r in rows:
            assert r["reader"].startswith("R") and r["trial_type"] == "manual_interval"
            assert f"BL manual {r['reader']} {r['reader_role']} {r['review_verdict']} LA1" in labels
        for key in ("csv_path", "json_path", "edf_path"):
            if edf.get(key):
                data = Path(edf[key]).read_bytes()
                assert all(name.encode() not in data for _, name, _ in opinions)
        assert "Named" not in Path(bids["tsv_path"]).read_text()
        if only:
            assert (rows[0]["reader_role"], rows[0]["review_verdict"]) == ("clinician", "confirm")
        if suffix == "edf":
            copied = [a for a in edfio.read_edf(edf["edf_path"]).annotations if a.text in labels]
            assert len(copied) == count and all((a.onset, a.duration) == (.5, .125) for a in copied)
        else:
            assert edf["edf_path"] is None

def test_morphology_opinions_remain_distinct_from_hfo_candidates(matches):
    store, case, _ = matches
    output = export_bids_events(case, recording="Morning", workspace_dir=store.root)
    rows = read_table(output["tsv_path"], "\t")
    morphology = [r for r in rows if r["trial_type"] == "reviewed_morphology"]
    assert {(r["reader_role"], r["reader"], r["review_verdict"]) for r in morphology} == {
        ("clinician", "A", "uncertain"), ("researcher", "B", "artifact")}
    out = export_edf_annotations(case, recording="Morning", workspace_dir=store.root)
    findings = [a.text for a in edfio.read_edf(out["edf_path"]).annotations if a.text.startswith("BL morphology ")]
    assert len(findings) == 2
    assert any("clinician uncertain" in label for label in findings)
    assert any("researcher artifact" in label for label in findings)
