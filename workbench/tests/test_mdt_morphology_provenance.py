"""A repeated candidate can have different reviewers, templates and Pearson scores."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
import test_morphology as wave
from brainlens.case_sheet import export_case_sheet
from brainlens.io_readers import inspect_case
from brainlens.manual_events import save_manual_events
from brainlens.mdt_package import export_mdt_package, resolve_package_source
from brainlens.mdt_slides import export_mdt_slides
from brainlens.models import ToolkitError
from brainlens.morphology import search_similar
from brainlens.pipeline import analyze_case
from brainlens.storage import WorkbenchStore
from brainlens.workbench_http import WorkbenchHTTPServer
from lxml import html
from pptx import Presentation
from test_mdt_package import _read


@pytest.fixture
def matches(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    folder = tmp_path / "ReviewCase"
    folder.mkdir()
    wave._write(folder / "Morning.edf")
    with monkeypatch.context() as noise:
        noise.setattr(wave, "PATTERN", wave.PATTERN + np.random.default_rng(124).normal(0, 24, wave.WIDTH))
        wave._write(folder / "Night.edf", labels=("LA2", "LA1"), starts=[1500], seed=5)
    store = WorkbenchStore(tmp_path / "ws")
    case = inspect_case(str(folder), workspace_dir=store.root)["case"]
    analyze_case(
        f"{case}/Morning", workspace_dir=store.root, run_name="baseline", overrides={"detector_enabled": False}
    )
    decisions, candidates = [], set()
    for rec, sample, author, role, verdict in (
        ("Morning", wave.SOURCE, "A", "clinician", "confirm"),
        ("Night", 1500, "B", "researcher", "artifact"),
        ("Night", 1500, "A", "clinician", "uncertain"),
    ):
        result = search_similar(
            store,
            case,
            rec,
            channel="LA1",
            start_seconds=sample / wave.FS,
            end_seconds=(sample + wave.WIDTH) / wave.FS,
            target_recordings=["Morning"],
        )
        match = next(c for c in result["candidates"] if c["start_seconds"] == 1024 / wave.FS)
        item = {
            **match,
            "candidate_id": match["id"],
            "operation_id": f"op-{len(decisions)}",
            "author": author,
            "role": role,
            "verdict": verdict,
            "source": "morphology_search",
            "job_id": "match",
        }
        save_manual_events(
            store,
            case,
            [item],
            jobs={"match": {"kind": "similar_waveforms", "status": "complete", "result": result}},
        )
        decisions.append((role, author, verdict, rec, sample, match["score"]))
        candidates.add(match["id"])
    assert len(candidates) == 1 and decisions[0][-1] != decisions[1][-1]
    # A legacy candidate can be reviewed even when its job predates template capture.
    store.record_judgment(
        case,
        {
            "kind": "manual_event",
            "recording": "Morning",
            "channel": "LA1",
            "interval_seconds": [5.6, 5.8],
            "reference": "common",
            "role": "clinician",
            "author": "C",
            "verdict": "confirm",
            "morphology_candidate_id": "older",
        },
    )
    return store, case, decisions


def slide_text(slides):
    return " ".join(
        " ".join(s.text.split()) for slide in slides.slides for s in slide.shapes if s.has_text_frame
    )


def test_template_and_score_follow_each_decision_through_three_exports(matches):
    store, case, decisions = matches
    local = html.parse(export_case_sheet(case, store.root, max_cards=0)["report_path"])
    local_links = [parse_qs(urlsplit(url).query) for url in local.xpath('//a[.="Open template"]/@href')]
    assert [d["recording"][0] for d in local_links] == ["Morning", "Night", "Night"]
    for url in local_links:
        assert url["source_only"] == ["1"] and url["recording_fingerprint"] == [
            store.load_recording(case, url["recording"][0]).fingerprint
        ]
    args = {"max_cards": 0, "pseudonym": "P031", "deidentify": True}
    sheet = html.parse(export_case_sheet(case, store.root, **args)["report_path"])
    slides = Presentation(export_mdt_slides(case, store.root, **args)["slides_path"])
    offline, zipped_slides, xml = _read(export_mdt_package(case, store.root, **args))
    for document in (sheet, html.fromstring(offline)):
        rows = document.xpath('//tr[td[contains(.,"Reviewed morphology match")]]')
        assert len(rows) == 2
        details = rows[0].xpath(".//li")
        assert len(details) == 3 and not rows[1].xpath(".//li")
        for role, author, verdict, rec, sample, score in decisions:
            alias = "P031-01" if rec == "Morning" else "P031-02"
            expected = f"{verdict} · Pearson r = {score:.6f} · Template {alias} · LA1 · {sample / wave.FS:.5f}–{(sample + wave.WIDTH) / wave.FS:.5f} s · common · acquired"
            (result,) = [entry for entry in details if expected in entry.text_content()]
            assert f"{role} · {author}" in "".join(result.xpath("../preceding-sibling::text()[1]"))
            for deck in (slides, zipped_slides):
                assert f"{role} · {author} · {expected}" in slide_text(deck)
    for content in (offline, xml):
        assert not any(s in content for s in (case, "Morning", "Night", str(store.root)))
    urls = html.fromstring(offline).xpath('//li[contains(.,"Pearson r")]/a[.="Open template"]/@href')
    assert len(urls) == 3
    resolved = []
    for url in urls:
        p = parse_qs(urlsplit(url).query)
        resolved.append(parse_qs(urlsplit(resolve_package_source(store, p["token"][0], p["item"][0])).query))
    assert {
        (d["recording"][0], float(d["center_seconds"][0]), d["channel"][0], d["source_only"][0])
        for d in resolved
    } == {
        ("Morning", (wave.SOURCE + wave.WIDTH / 2) / wave.FS, "LA1", "1"),
        ("Night", (1500 + wave.WIDTH / 2) / wave.FS, "LA1", "1"),
    }


def test_replaced_template_invalidates_sheet_and_opaque_source(matches):
    store, case, _ = matches
    path = Path(export_case_sheet(case, store.root, max_cards=0)["report_path"])
    offline, _, _ = _read(export_mdt_package(case, store.root, max_cards=0))
    (link,) = html.fromstring(offline).xpath(
        '//li[contains(.,"artifact") and contains(.,"-02")]/a[.="Open template"]/@href'
    )
    p = parse_qs(urlsplit(link).query)
    server = WorkbenchHTTPServer(store.root)
    assert server._check_verified_sheet_state(case, path, check_judgments=False) == "fresh"
    # Night is a template-only recording without a baseline run.
    night = Path(store.load_recording(case, "Night").path)
    wave._write(night, labels=("LA2", "LA1"), starts=[1500], seed=72)
    inspect_case(str(night.parent), workspace_dir=store.root)
    with pytest.raises(ToolkitError) as exc:
        resolve_package_source(store, p["token"][0], p["item"][0])
    assert exc.value.code == "stale_package_source"
    assert server._check_verified_sheet_state(case, path, check_judgments=False) == "stale"
    regenerated = html.parse(export_case_sheet(case, store.root, max_cards=0)["report_path"])
    assert len(regenerated.xpath('//a[.="Open template"]')) == 1
    assert len(regenerated.xpath('//li[contains(.,"Original template unavailable")]')) == 2


def test_derived_template_opens_its_reviewed_montage(matches):
    store, case, _ = matches
    overrides = {"reference_mode": "bipolar", "detector_enabled": False, "highpass": 5, "lowpass": 190}
    for rec in ("Morning", "Night"):
        analyze_case(f"{case}/{rec}", workspace_dir=store.root, run_name="pairs", overrides=overrides)
    result = search_similar(
        store,
        case,
        "Morning",
        channel="LA1-LA2",
        run_name="pairs",
        start_seconds=2.0,
        end_seconds=2.125,
        target_recordings=["Night"],
        min_score=0.8,
    )
    candidate = next(row for row in result["candidates"] if row["start_seconds"] == 1500 / wave.FS)
    record = {
        **candidate,
        "candidate_id": candidate["id"],
        "operation_id": "derived-template",
        "author": "A",
        "role": "clinician",
        "verdict": "confirm",
        "source": "morphology_search",
        "job_id": "bipolar",
    }
    save_manual_events(
        store,
        case,
        [record],
        jobs={"bipolar": {"kind": "similar_waveforms", "status": "complete", "result": result}},
    )
    offline, _, _ = _read(export_mdt_package(case, store.root, max_cards=0))
    (link,) = html.fromstring(offline).xpath(
        '//li[contains(.,"LA1-LA2") and contains(.,"Pearson r")]/a[.="Open template"]/@href'
    )
    p = parse_qs(urlsplit(link).query)
    uri = resolve_package_source(store, p["token"][0], p["item"][0])
    binding = parse_qs(urlsplit(uri).query)
    assert (binding["run"], binding["source_only"], binding["center_seconds"]) == (["pairs"], ["0"], ["2.0625"])
    assert binding["analysis_signature"] == [result["template"]["analysis_signature"]]
    assert binding["analysis_generation_id"] == [
        store.load_run(case, "Morning", "pairs")["meta"]["analysis_generation_id"]
    ]
    analyze_case(
        f"{case}/Morning",
        workspace_dir=store.root,
        run_name="pairs",
        overrides={**overrides, "highpass": 8},
        overwrite=True,
    )
    with pytest.raises(ToolkitError) as exc:
        resolve_package_source(store, p["token"][0], p["item"][0])
    assert exc.value.code == "stale_package_source"
