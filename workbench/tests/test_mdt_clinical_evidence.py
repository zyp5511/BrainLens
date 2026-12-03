"""Normal Case Sheet and PowerPoint exports of registered imaging and saved EI."""

import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest
from brainlens import evidence_map
from brainlens.case_sheet import export_case_sheet
from brainlens.cli import main
from brainlens.imaging import register_imaging
from brainlens.mdt_slides import export_mdt_slides
from brainlens.models import ToolkitError
from brainlens.workbench_http import WorkbenchHTTPServer
from pptx import Presentation
from test_clinical_workflow import _analyze
from test_ictal_playback import playback_case


def _register_phantom(store, case, rec, tmp_path, channels=("A1", "A2")):
    from test_imaging import _phantom
    directory = tmp_path / "phantom"
    _, _, _, _, manifest = _phantom(directory, tmp_path / "phantom-ws")
    source = Path(store.load_recording(case, rec).path)
    for name in ("mri.nii.gz", "ct.nii.gz"):
        shutil.copyfile(directory / name, source.with_name(name))
    manifest["source"] = "PRIVATE_RADIOLOGY_ID /private/dont-share/"
    a, b = channels
    manifest["contacts"]["positions"] = {a: [.6, .3, 0], b: [-.6, .3, 0]}
    manifest["reference_contacts_mm"] = {a: [6.3, 3.4, 0], b: [-6, 3, 0]}
    source.with_suffix(".imaging.json").write_text(json.dumps(manifest))
    return register_imaging(store, case, rec)


def test_normal_cli_exports_registered_modalities_and_saved_ei(playback_case, tmp_path, monkeypatch, capsys):
    store, case, rec = playback_case
    _analyze(Path(store.load_recording(case, rec).path), store.root)
    svc = WorkbenchHTTPServer(store.root)
    local = Path(export_case_sheet(case, store.root, max_cards=0)["report_path"])
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "fresh"
    assert "Registered MRI / CT" not in local.read_text() and "Ictal recruitment timing" not in local.read_text()

    registration = _register_phantom(store, case, rec, tmp_path)
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "stale"
    local = Path(export_case_sheet(case, store.root, max_cards=0)["report_path"])
    assert "Registered MRI / CT" in local.read_text() and "Ictal recruitment timing" not in local.read_text()
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "fresh"

    ei = evidence_map.get_epileptogenicity(store, case, rec, onset_seconds=30)
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "stale"
    recruits = [row for row in ei["channels"] if row["state"] == "measured"]
    assert len(recruits) >= 2
    monkeypatch.setattr(evidence_map, "compute_ei", lambda *a, **kw: pytest.fail("export recomputed EI"))
    results = {}
    for command, key in (("export", "report_path"), ("export-slides", "slides_path")):
        capsys.readouterr()
        assert main(["--workspace", str(store.root), command, case, "--deidentify", "--pseudonym", "P031"]) == 0
        results[key] = Path(json.loads(capsys.readouterr().out)[key])
    sheet = results["report_path"].read_text()
    deck = Presentation(results["slides_path"])
    with ZipFile(results["slides_path"]) as archive:
        xml = "\n".join(archive.read(n).decode() for n in archive.namelist() if n.endswith(".xml"))

    for content in (sheet, xml):
        assert all(private not in content for private in (case, rec, "PRIVATE_RADIOLOGY_ID", "/private/dont-share/",
                                                           str(tmp_path), "mri.nii.gz", "ct.nii.gz"))
        assert "Registered MRI / CT" in content and "Ictal recruitment timing" in content
        assert "30.000 s" in content and "acquired reference common" in content
        for row in recruits:
            assert f"{row['detection_seconds']:.3f} s" in content
        for asset in registration["images"].values():
            assert asset["sha256"][:16] in content
    for modality in ("MRI", "CT"):
        assert f'<img alt="{modality} axial contact detail"' in sheet
    assert any(len(slide._element.xpath(".//p:pic")) == 2 for slide in deck.slides)
    assert svc._check_verified_sheet_state(case, results["report_path"], check_judgments=False) == "shared"


@pytest.mark.parametrize("kind", ["sheet", "slides"])
def test_publish_rechecks_selected_ei(kind, playback_case, monkeypatch):
    from brainlens import case_sheet
    from pptx.presentation import Presentation as PresentationDocument

    store, case, rec = playback_case
    _analyze(Path(store.load_recording(case, rec).path), store.root)
    evidence_map.get_epileptogenicity(store, case, rec, onset_seconds=30)
    export, key = (export_case_sheet, "report_path") if kind == "sheet" else (export_mdt_slides, "slides_path")
    path = Path(export(case, store.root, max_cards=0)[key])
    original = path.read_bytes()
    owner, function = (case_sheet, "render_evidence_sheet") if kind == "sheet" else (PresentationDocument, "save")
    build = getattr(owner, function)

    def switch_seizure(*args, **kwargs):
        rendered = build(*args, **kwargs)
        evidence_map.get_epileptogenicity(store, case, rec, onset_seconds=66)
        return rendered

    monkeypatch.setattr(owner, function, switch_seizure)
    with pytest.raises(ToolkitError) as err:
        export(case, store.root, max_cards=0)
    assert err.value.code == "case_evidence_changed" and path.read_bytes() == original
    assert not list(path.parent.glob("*.tmp"))


def test_shared_recordings_keep_their_own_registered_images(tmp_path, monkeypatch):
    from test_mdt_package import CASE, RECS, reviewed
    store, _ = reviewed.__wrapped__(tmp_path, monkeypatch)
    _register_phantom(store, CASE, RECS[1], tmp_path, channels=("LA1", "LA2"))
    options = {"workspace_dir": store.root, "max_cards": 0, "deidentify": True, "pseudonym": "P37"}
    sheet = Path(export_case_sheet(CASE, **options)["report_path"]).read_text()
    deck = Presentation(export_mdt_slides(CASE, **options)["slides_path"])
    assert "Registered MRI / CT · P37-02" in sheet and "Registered MRI / CT · P37-01" not in sheet
    contexts = [s.shapes[0].text for s in deck.slides if s.shapes[1].text == "Registered MRI / CT"]
    assert contexts == ["P37-02"]


def test_export_rejects_an_ei_cache_copied_from_another_recording(playback_case):
    store, case, rec = playback_case
    _analyze(Path(store.load_recording(case, rec).path), store.root)
    result = evidence_map.get_epileptogenicity(store, case, rec, onset_seconds=30)
    path, = store.recording_dir(case, rec).rglob(result["cache_key"] + ".json")
    path.write_text(json.dumps({**result, "recording_id": "another-recording"}))
    with pytest.raises(ToolkitError, match="another recording"):
        export_case_sheet(case, store.root)


@pytest.mark.parametrize("change", ["changed", "missing", "vanished_during_stat", "permission_denied"])
def test_unavailable_imaging_preserves_ei_and_invalidates_cached_sheet(playback_case, tmp_path, monkeypatch, change):
    from brainlens import imaging
    from brainlens.mdt_package import export_mdt_package

    store, case, rec = playback_case
    source = Path(store.load_recording(case, rec).path)
    _analyze(source, store.root)
    signature = _register_phantom(store, case, rec, tmp_path)["registration_id"]
    measured = evidence_map.get_epileptogenicity(store, case, rec, onset_seconds=30)
    first_recruit = next(row for row in measured["channels"] if row["state"] == "measured")
    local = Path(export_case_sheet(case, store.root, max_cards=0)["report_path"])
    svc = WorkbenchHTTPServer(store.root)
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "fresh"
    ct = source.with_name("ct.nii.gz")
    if change == "changed":
        with ct.open("ab") as stream:
            stream.write(b"changed")
    elif change == "missing":
        ct.unlink()
    else:
        stat = imaging._signature

        def unavailable(path):
            if path == ct:
                raise (FileNotFoundError if change == "vanished_during_stat" else PermissionError)(path)
            return stat(path)

        monkeypatch.setattr(imaging, "_signature", unavailable)
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "stale"
    assert imaging.imaging_info(store, case, rec)["registration_id"] == signature
    sheet = Path(export_case_sheet(case, store.root, max_cards=0)["report_path"]).read_text()
    deck = Presentation(export_mdt_slides(case, store.root, max_cards=0)["slides_path"])
    text = "\n".join(shape.text for slide in deck.slides for shape in slide.shapes if shape.has_text_frame)
    for content in (sheet, text):
        assert "Imaging unavailable" in content and "axial contact detail" not in content
        assert "Ictal recruitment timing" in content and f"{first_recruit['detection_seconds']:.3f} s" in content
    assert svc._check_verified_sheet_state(case, local, check_judgments=False) == "fresh"
    with pytest.raises(ToolkitError):
        export_mdt_package(case, store.root, max_cards=0)
