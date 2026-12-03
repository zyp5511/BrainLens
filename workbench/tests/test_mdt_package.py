"""Portable MDT snapshots and provenance-bound local Reader links."""

import base64
import html
import io
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import pytest
from brainlens.case_sheet import export_case_sheet
from brainlens.mdt_package import export_mdt_package, resolve_package_source
from brainlens.models import ToolkitError
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from pptx import Presentation
from test_clinical_workflow import IDENTIFIERS, _analyze, _write_edf

CASE = "LocalTaylor"
RECS = ("TaylorMorning", "TaylorNight")


def _review(store, rec, interval, role, author, verdict, **extra):
    data = {
        "kind": "manual_event",
        "recording": rec,
        "channel": "LA1",
        "interval_seconds": interval,
        "channel_space": "acquired",
        "reference": "original",
        "role": role,
        "author": author,
        "verdict": verdict,
        "binding": "recording",
        **extra,
    }
    return store.record_judgment(CASE, data)


@pytest.fixture
def reviewed(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    inputs = tmp_path / CASE
    inputs.mkdir()
    for rec in RECS:
        _write_edf(inputs / f"{rec}.edf")
    store = WorkbenchStore(tmp_path / "workspace")
    _analyze(inputs, store.root)
    _review(
        store,
        RECS[0],
        [0.25, 0.5],
        "clinician",
        "Reader DOE_JANE",
        "confirm",
        morphology_candidate_id="match_1",
    )
    _review(
        store,
        RECS[0],
        [0.25, 0.5],
        "agent",
        "Assistant",
        "artifact",
        morphology_candidate_id="match_1",
    )
    _review(store, RECS[1], [1.25, 1.5], "researcher", "Observer", "uncertain")
    return store, inputs


def _read(result):
    with ZipFile(result["package_path"]) as archive:
        assert set(archive.namelist()) == {"index.html", "slides.pptx"}
        sheet = archive.read("index.html").decode()
        slides = archive.read("slides.pptx")
    with ZipFile(io.BytesIO(slides)) as deck:
        xml = b"\n".join(
            deck.read(p) for p in deck.namelist() if p.endswith(".xml")
        ).decode()
    return sheet, Presentation(io.BytesIO(slides)), xml


def _links(sheet):
    return [
        parse_qs(urlsplit(html.unescape(url)).query)
        for url in re.findall(
            r'href="(http://127.0.0.1:[0-9]+/api/mdt-package-source[^"]*)"', sheet
        )
    ]


def test_shared_offline_snapshot_figures_roles_and_recording_bindings(reviewed):
    store, _ = reviewed
    result = export_mdt_package(
        CASE, store.root, pseudonym="P012", max_cards=2, workbench_port=9090
    )
    sheet, deck, xml = _read(result)
    assert (
        result["deidentified"]
        and result["recording_count"] == 2
        and result["card_count"] == 2
    )
    assert Path(result["package_path"]).name == "P012_baseline_mdt_package.shared.zip"
    assert (
        "<script" not in sheet.lower()
        and "default-src 'none'" in sheet
        and 'href="slides.pptx"' in sheet
    )
    for content in (sheet, xml):
        assert all(
            native not in content
            for native in [
                CASE,
                *RECS,
                str(store.root),
                *(s.decode() for s in IDENTIFIERS),
            ]
        )
        assert "P012-01" in content and "P012-02" in content
        assert (
            "Reviewed morphology match" in content
            and "Manually marked interval" in content
        )
        assert "0.25000" in content and "1.25000" in content and "original" in content
        assert "confirm" in content and "artifact" in content and "uncertain" in content
    payloads = re.findall(r"data:image/png;base64,([a-zA-Z0-9+/=]+)", sheet)
    assert payloads and all(
        base64.b64decode(s).startswith(b"\x89PNG") for s in payloads
    )
    assert any(slide._element.xpath(".//p:pic") for slide in deck.slides)
    assert result["slide_count"] == len(deck.slides)
    resolved = [
        parse_qs(
            urlsplit(
                resolve_package_source(store, args["token"][0], args["item"][0])
            ).query
        )
        for args in _links(sheet)
    ]
    assert "127.0.0.1:9090" in sheet
    assert {
        (r["recording"][0], r["channel"][0], float(r["center_seconds"][0]))
        for r in resolved
        if r["source_only"] == ["1"]
    } == {(RECS[0], "LA1", 0.375), (RECS[1], "LA1", 1.375)}
    report = export_case_sheet(CASE, store.root, max_cards=0)
    local_html = Path(report["report_path"]).read_text()
    assert (
        "Manually marked interval" in local_html
        and "Reviewed morphology match" in local_html
    )
    assert "data-source-only='1'" in local_html


def test_reopen_requires_exact_workspace_source_and_run(reviewed, tmp_path):
    store, inputs = reviewed
    _review(
        store,
        RECS[0],
        [2, 2.25],
        "clinician",
        "Reviewer",
        "confirm",
        run_name="baseline",
        channel_space="run_derived",
        reference="original",
    )
    result = export_mdt_package(CASE, store.root, deidentify=False, max_cards=0)
    sheet, _, _ = _read(result)
    assert (
        not result["deidentified"]
        and result["package_path"].endswith(".local.zip")
        and "<script" not in sheet
    )
    args = _links(sheet)
    assert len(args) == 3
    token = args[0]["token"][0]
    derived = parse_qs(urlsplit(resolve_package_source(store, token, 2)).query)
    assert (
        derived["source_only"] == ["0"]
        and derived["recording"] == [RECS[0]]
        and "analysis_signature" in derived
    )
    for bad_store, bad_token, bad_item in (
        (WorkbenchStore(tmp_path / "other"), token, 0),
        (store, "../a", 0),
        (store, token, -1),
        (store, token, 99),
    ):
        with pytest.raises(ToolkitError) as err:
            resolve_package_source(bad_store, bad_token, bad_item)
        assert err.value.code == "package_source_unavailable"
    analyze_case(
        str(inputs),
        workspace_dir=store.root,
        run_name="baseline",
        overrides={"detector_enabled": False},
        overwrite=True,
    )
    with pytest.raises(ToolkitError) as err:
        resolve_package_source(store, token, 2)
    assert err.value.code == "stale_package_source"
    replacement = inputs / f"{RECS[0]}.edf"
    replacement.write_bytes(replacement.read_bytes() + b"changed")
    with pytest.raises(ToolkitError) as err:
        resolve_package_source(store, token, 0)
    assert err.value.code == "source_recording_modified"


def test_source_link_does_not_depend_on_local_service_for_snapshot(reviewed, tmp_path):
    store, _ = reviewed
    result = export_mdt_package(CASE, store.root, max_cards=1)
    sheet, deck, _ = _read(result)
    assert result["card_count"] == 1 and len(deck.slides)
    assert (
        "Reviewed morphology match" in sheet
        and "Open editable conference slides" in sheet
    )
    with ZipFile(result["package_path"]) as archive:
        archive.extractall(tmp_path / "offline")
    assert (tmp_path / "offline" / "index.html").read_text() == sheet
    token = _links(sheet)[0]["token"][0]
    (index_file,) = (tmp_path / "trust" / "mdt_sources").rglob(token + ".json")
    assert (index_file.stat().st_mode & 0o777) == 0o600
    index_file.write_text(index_file.read_text().replace(RECS[0], RECS[1]))
    with pytest.raises(ToolkitError) as err:
        resolve_package_source(store, token, 0)
    assert err.value.code == "package_source_unavailable"


def test_review_cells_open_the_corresponding_recording(reviewed, monkeypatch):
    from brainlens import case_sheet

    store, _ = reviewed
    measured = {
        "focal_rank": 1,
        "raw_count": 2,
        "focal_count": 1,
        "analyzed_seconds": 4,
        "focal_rate_per_min": 15,
        "raw_rate_per_min": 30,
    }
    monkeypatch.setattr(
        case_sheet,
        "compare_recordings",
        lambda *args, **kwargs: {
            "pairwise": [],
            "aligned_active_channels": [
                {"channel": "LA1", "by_recording": dict.fromkeys(RECS, measured)}
            ],
        },
    )
    report = export_case_sheet(CASE, store.root, max_cards=0)
    tags = re.findall(
        r"<td data-anchor-type='channel_row'[^>]*data-section='Active Channel Consistency'[^>]*>[^<]*.*?</td>",
        Path(report["report_path"]).read_text(),
        re.DOTALL,
    )
    assert len(tags) == 2
    assert all(
        f"data-recording='{rec}'" in tag and "jump_waveform" in tag
        for rec, tag in zip(RECS, tags, strict=True)
    )


def test_offline_imaging_patches_and_aggregates_exclude_private_fields(
    tmp_path, monkeypatch
):
    import json

    from brainlens.imaging import register_imaging
    from test_imaging import _phantom

    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store, case, rec, manifest, reg = _phantom(
        tmp_path / "assets", tmp_path / "workspace"
    )
    _analyze(Path(store.load_recording(case, rec).path), store.root)
    reg["source"] = "RESTRICTED SOURCE /private/dont-share/ radiology"
    manifest.write_text(json.dumps(reg))
    register_imaging(store, case, rec)
    result = export_mdt_package(case, store.root, max_cards=0, pseudonym="P03")
    sheet, deck, xml = _read(result)
    for content in (sheet, xml):
        assert (
            "RESTRICTED SOURCE" not in content and "/private/dont-share/" not in content
        )
        assert "mri.nii" not in content and "ct.nii" not in content
        assert "0.25 mm" in content and "maximum 0.50 mm" in content
        assert (
            "SHA-256" in content
            and "axial contact detail" in content
            and "T1" in content
        )
        assert "No ictal recruitment analysis cached" in content
    assert re.search(
        r'<img alt="MRI axial contact detail"[^>]*src="data:image/png;base64,', sheet
    )
    assert any(len(slide._element.xpath(".//p:pic")) == 2 for slide in deck.slides)


def test_offline_cached_recruitment_does_not_start_a_measurement(tmp_path, monkeypatch):
    from brainlens import evidence_map
    from test_ictal_playback import playback_case

    store, case, rec = playback_case.__wrapped__(tmp_path, monkeypatch)
    _analyze(Path(store.load_recording(case, rec).path), store.root)
    timing = evidence_map.get_epileptogenicity(store, case, rec, onset_seconds=30)
    monkeypatch.setattr(
        evidence_map,
        "compute_ei",
        lambda *a, **kw: pytest.fail("offline export recomputed EI"),
    )
    result = export_mdt_package(case, store.root, max_cards=0)
    sheet, _, xml = _read(result)
    recruits = [r for r in timing["channels"] if r["state"] == "measured"]
    assert len(recruits) >= 2
    for content in (sheet, xml):
        assert (
            "Ictal recruitment timing" in content
            and "No MRI/CT registration" in content
        )
        assert "30.000 s" in content
        for row in recruits:
            assert f"{row['detection_seconds']:.3f} s" in content
