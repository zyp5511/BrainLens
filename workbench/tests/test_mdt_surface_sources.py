"""Surface coordinates and recruitment-source links without volume images or waveform cards."""

import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import pytest
from lxml import html
from pptx import Presentation

from brainlens.case_sheet import export_case_sheet
from brainlens.evidence_map import get_epileptogenicity
from brainlens.imaging import imaging_info
from brainlens.mdt_clinical_evidence import _ei_evidence
from brainlens.mdt_package import export_mdt_package, resolve_package_source
from brainlens.mdt_slides import export_mdt_slides
from brainlens.models import RecordingPiece, ToolkitError
from test_clinical_workflow import _analyze
from test_ictal_playback import playback_case


def test_ei_source_points_require_a_sampled_instant(playback_case):
    store, case, name = playback_case
    rec = store.load_recording(case, name)
    rate = int(rec.sfreq)
    rec.pieces = [RecordingPiece(onset_seconds=2, start_sample=0, stop_sample=rate),
                  RecordingPiece(onset_seconds=4, start_sample=rate, stop_sample=2 * rate)]
    times = [1.999, 2, 2.999, 3, 3.999, 4, 5]
    result = {"onset_seconds": 2, "reference": rec.reference, "channels": [
        {"channel": "A1", "state": "measured", "detection_seconds": ts, "ei": .75} for ts in times]}
    _, points = _ei_evidence(result, rec)
    assert list(points.values()) == [("A1", 2), ("A1", 2.999), ("A1", 4)]


def test_identified_and_shared_surface_frames(playback_case):
    store, case, name = playback_case
    path = Path(store.load_recording(case, name).path)
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text())
    origin, destination = "Local implant study 07", "Local surface study 07"
    metadata["spatial"].update(
        coordinate_system=origin, surface_coordinate_system=destination, surface_units="mm",
        alignment={"from_frame": origin, "to_frame": destination, "method": "local alignment v2",
                   "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
    )
    sidecar.write_text(json.dumps(metadata))
    _analyze(path, store.root)
    info = imaging_info(store, case, name)["recorded_surface"]
    assert info["coordinate_system"] == destination and info["alignment"]["method"] == "local alignment v2"
    local = Path(export_case_sheet(case, store.root, max_cards=0)["report_path"]).read_text()
    opts = dict(max_cards=0, deidentify=True)
    shared = Path(export_case_sheet(case, store.root, **opts)["report_path"]).read_text()
    assert f"{origin} (mm) → {destination} (mm)" in local
    assert "recorded contact frame (mm) → recorded surface frame (mm)" in shared
    assert origin not in shared and destination not in shared
    with ZipFile(export_mdt_package(case, store.root, **opts)["package_path"]) as package:
        offline = package.read("index.html").decode()
        packaged_deck = io.BytesIO(package.read("slides.pptx"))
    assert origin not in offline and destination not in offline
    for deck in (export_mdt_slides(case, store.root, **opts)["slides_path"], packaged_deck):
        with ZipFile(deck) as pptx:
            xml = "\n".join(pptx.read(p).decode() for p in pptx.namelist() if p.endswith(".xml"))
        assert origin not in xml and destination not in xml


def test_surface_only_exports_and_point_links(playback_case):
    store, case, recording = playback_case
    path = Path(store.load_recording(case, recording).path)
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text())
    matrix = [[0.1, 0, 0, 3.75], [0, 0.1, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 1]]
    metadata["spatial"].update(
        coordinate_system="MNI152", surface_coordinate_system="fsaverage", surface_units="cm",
        alignment={"from_frame": "MNI152", "to_frame": "fsaverage", "from_units": "mm", "to_units": "cm",
                   "matrix": matrix, "method": "PRIVATE_SUBJECT_7", "bundle_id": "/private/name",
                   "template_surface_paths": {"lh": "/private/subject/lh.pial"}},
    )
    sidecar.write_text(json.dumps(metadata))
    _analyze(path, store.root)
    ei = get_epileptogenicity(store, case, recording, onset_seconds=30)
    measured = {row["channel"]: row["detection_seconds"] for row in ei["channels"] if row["state"] == "measured"}
    assert measured == {"A1": 30, "A2": 30, "B1": 38} and ei["reference"] == "common"
    info = imaging_info(store, case, recording)
    assert not info["available"] and info["recorded_surface"]["alignment"]["matrix"] == matrix
    options = dict(workspace_dir=store.root, max_cards=0, deidentify=True, pseudonym="P443")
    sheet = html.parse(export_case_sheet(case, **options)["report_path"]).getroot()
    deck_path = export_mdt_slides(case, **options)["slides_path"]
    with ZipFile(export_mdt_package(case, **options)["package_path"]) as package:
        offline = html.fromstring(package.read("index.html"))
        packaged_deck = io.BytesIO(package.read("slides.pptx"))

    for doc in [sheet, offline]:
        section, = doc.xpath('//section[h2[contains(text(), "Contact-to-surface coordinates")]]')
        assert "Template coordinates · MNI152 (mm) → fsaverage (cm)" in section.text_content()
        assert "0.1   0.0   0.0   3.75" in section.text_content()
        assert "/private/" not in doc.text_content() and "PRIVATE_SUBJECT_7" not in doc.text_content()
    for path_or_buffer in [deck_path, packaged_deck]:
        texts = ["\n".join(s.text for s in slide.shapes if s.has_text_frame) for slide in Presentation(path_or_buffer).slides]
        assert any("Contact-to-surface coordinates" in text and "3.75" in text and "fsaverage (cm)" in text for text in texts)
        assert all("PRIVATE_SUBJECT_7" not in text and "/private/" not in text for text in texts)
    assert not sheet.xpath('//a[contains(@href, "/api/mdt-package-source")]')
    anchors = offline.xpath('//section[h2[contains(text(),"Ictal recruitment timing")]]//a')
    assert len(anchors) == len(measured)
    for link in anchors:
        channel = link.text_content().split()[0]
        query = parse_qs(urlsplit(link.get("href")).query)
        source = resolve_package_source(store, query["token"][0], query["item"][0])
        target = parse_qs(urlsplit(source).query)
        assert target["recording"] == [recording] and target["channel"] == [channel]
        assert target["source_only"] == ["1"] and float(target["span_seconds"][0]) == 0
        assert float(target["center_seconds"][0]) == measured[channel]

    cache, = store.recording_dir(case, recording).rglob(ei["cache_key"] + ".json")
    cache.write_text(json.dumps({**ei, "recording_id": "other-recording"}))
    with pytest.raises(ToolkitError, match="another recording"):
        export_mdt_package(case, **options)
