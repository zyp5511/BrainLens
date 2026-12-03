"""Regression, validation, concurrency, security, and UI tests for recording-scoped review annotations."""

from __future__ import annotations

import hashlib
import http.client
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import edfio
import numpy as np
import pytest

from brainlens.io_readers import inspect_case
from brainlens.models import RecordingPiece, ToolkitError
from brainlens.review_annotations import (
    create_review_annotation,
    delete_review_annotation,
    export_review_annotations_tsv,
    import_review_annotations_tsv,
    list_review_annotations,
    parse_events_tsv,
    update_review_annotation,
)
from brainlens.storage import WorkbenchStore
from brainlens.workbench_http import WorkbenchHTTPServer


def _write_edf(
    path: Path,
    *,
    labels: tuple[str, ...] = ("LA1", "LA2", "LB1"),
    sfreq: float = 200.0,
    duration_seconds: int = 20,
    annotations: list[edfio.EdfAnnotation] | None = None,
    seed: int = 11,
) -> Path:
    rng = np.random.default_rng(seed)
    n_samples = int(sfreq * duration_seconds)
    signals = [
        edfio.EdfSignal(
            rng.normal(0.0, 25.0, n_samples),
            sampling_frequency=sfreq,
            label=lbl,
            physical_dimension="uV",
        )
        for lbl in labels
    ]
    edf = edfio.Edf(signals, annotations=annotations or [])
    edf.write(path)
    path.with_suffix(".json").write_text(
        json.dumps({"synthetic": True, "reference": "common"}),
        encoding="utf-8",
    )
    return path


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_snapshot(folder: Path) -> dict[str, tuple[int, str]]:
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_size, _file_digest(p))
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def no_run_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    src = tmp_path / "RawCase"
    src.mkdir()
    edf_a = _write_edf(
        src / "rec_a.edf",
        labels=("LA1", "LA2", "LB1"),
        duration_seconds=20,
        annotations=[
            edfio.EdfAnnotation(2.5, 0.0, "acq_marker_start"),
            edfio.EdfAnnotation(12.0, 1.5, "acq_clinical_note"),
        ],
        seed=1,
    )
    edf_b = _write_edf(
        src / "rec_b.edf",
        labels=("RC1", "RC2"),
        duration_seconds=15,
        annotations=[edfio.EdfAnnotation(4.0, 0.0, "rec_b_marker")],
        seed=2,
    )
    store = WorkbenchStore(tmp_path / "workspace")
    inspected = inspect_case(str(src), workspace_dir=store.root)
    case = inspected["case"]
    return store, case, src, edf_a, edf_b


def test_import_crud_roundtrip_repeat_safe_and_invalid_batch(no_run_case):
    store, case, src, edf_a, _ = no_run_case
    src_before = _dir_snapshot(src)
    rec = store.load_recording(case, "rec_a")
    assert store.list_runs(case, "rec_a") == []

    initial = list_review_annotations(store, case, "rec_a")
    assert initial["annotations"] == []
    assert [m["trial_type"] for m in initial["source_markers"]] == [
        "acq_marker_start",
        "acq_clinical_note",
    ]
    assert all(m["readonly"] is True for m in initial["source_markers"])

    # 1) Import 2 rows including a point (duration=0) and a quoted/whitespace interval with channel
    tsv_2 = (
        "onset\tduration\ttrial_type\tchannel\n"
        "1.25\t0\t\"point, \"\"alpha\"\"\"\tn/a\n"
        "4.5\t1.75\t\"custom spike burst\"\tLA1\n"
    )
    imp1 = import_review_annotations_tsv(
        store, case, "rec_a", tsv_2, expected_fingerprint=rec.fingerprint
    )
    assert imp1["imported"] == 2
    assert imp1["skipped_duplicates"] == 0
    assert imp1["total"] == 2
    assert len(imp1["annotations"]) == 2

    point_row, interval_row = imp1["annotations"]
    assert point_row["onset"] == 1.25
    assert point_row["duration"] == 0.0
    assert point_row["end_seconds"] == 1.25
    assert point_row["trial_type"] == 'point, "alpha"'
    assert point_row["channel"] is None
    assert interval_row["onset"] == 4.5
    assert interval_row["duration"] == 1.75
    assert interval_row["end_seconds"] == 6.25
    assert interval_row["trial_type"] == "custom spike burst"
    assert interval_row["channel"] == "LA1"
    assert interval_row["channel_space"] == "acquired"

    # Repeat import must be safe and idempotent
    imp_repeat = import_review_annotations_tsv(
        store, case, "rec_a", tsv_2, expected_fingerprint=rec.fingerprint
    )
    assert imp_repeat["imported"] == 0
    assert imp_repeat["skipped_duplicates"] == 2
    assert imp_repeat["total"] == 2

    # 2) Create new custom free-label tag independent of clinical judgments
    created = create_review_annotation(
        store,
        case,
        "rec_a",
        onset=9.0,
        duration=0.5,
        trial_type="custom_epileptiform_tag",
        channel="LB1",
        expected_fingerprint=rec.fingerprint,
    )
    custom_id = created["annotation"]["id"]
    assert len(created["annotations"]) == 3
    assert store.load_judgments(case) == []

    # 3) Update and verify edit + delete cycle
    updated = update_review_annotation(
        store,
        case,
        "rec_a",
        custom_id,
        onset=9.25,
        duration=0.75,
        trial_type="custom_tag_edited",
        channel="LA2",
        expected_fingerprint=rec.fingerprint,
    )
    assert updated["annotation"]["trial_type"] == "custom_tag_edited"
    assert updated["annotation"]["channel"] == "LA2"
    assert updated["annotation"]["onset"] == 9.25
    assert updated["annotation"]["duration"] == 0.75

    # Cannot edit or delete a read-only source marker
    with pytest.raises(ToolkitError) as err_src:
        update_review_annotation(
            store, case, "rec_a", "src_0000", onset=1.0, duration=0.0, trial_type="nope"
        )
    assert err_src.value.code == "annotation_not_found"

    # 4) Export events.tsv roundtrip (2 imported rows incl point + 1 new custom tag)
    exported = export_review_annotations_tsv(store, case, "rec_a", expected_fingerprint=rec.fingerprint)
    assert exported["count"] == 3
    tsv_out = exported["tsv_text"]
    assert Path(exported["tsv_path"]).read_text(encoding="utf-8") == tsv_out
    assert '1.25\t0\t"point, ""alpha"""\tn/a\n' in tsv_out
    assert "4.5\t1.75\tcustom spike burst\tLA1\n" in tsv_out
    assert "9.25\t0.75\tcustom_tag_edited\tLA2\n" in tsv_out

    # Re-importing the exported TSV into the same recording produces 0 new rows (lossless roundtrip)
    reimp_same = import_review_annotations_tsv(
        store, case, "rec_a", tsv_out, expected_fingerprint=rec.fingerprint
    )
    assert reimp_same["imported"] == 0
    assert reimp_same["skipped_duplicates"] == 3
    assert reimp_same["total"] == 3

    # Delete all 3 and re-import the exported TSV -> exact roundtrip restoration
    for ann in list(reimp_same["annotations"]):
        delete_review_annotation(store, case, "rec_a", ann["id"], expected_fingerprint=rec.fingerprint)
    assert list_review_annotations(store, case, "rec_a")["annotations"] == []

    restored = import_review_annotations_tsv(
        store, case, "rec_a", tsv_out, expected_fingerprint=rec.fingerprint
    )
    assert restored["imported"] == 3
    assert [(a["onset"], a["duration"], a["trial_type"], a["channel"]) for a in restored["annotations"]] == [
        (1.25, 0.0, 'point, "alpha"', None),
        (4.5, 1.75, "custom spike burst", "LA1"),
        (9.25, 0.75, "custom_tag_edited", "LA2"),
    ]

    # 5) Invalid batch MUST NOT partially import anything
    before_ids = [a["id"] for a in restored["annotations"]]
    invalid_batches = [
        # Row 1 valid, row 2 exceeds recording duration
        "onset\tduration\ttrial_type\tchannel\n2.0\t0.5\tvalid_first\tLA1\n19.5\t1.0\tover_end\tLA1\n",
        # Row 1 valid, row 2 negative duration
        "onset\tduration\ttrial_type\n2.0\t0.5\tvalid_first\n3.0\t-0.2\tneg_dur\n",
        # Row 1 valid, row 2 whitespace-only trial_type
        "onset\tduration\ttrial_type\n2.0\t0.5\tvalid_first\n3.0\t0\t   \n",
        # Row 1 valid, row 2 n/a trial_type
        "onset\tduration\ttrial_type\n2.0\t0.5\tvalid_first\n3.0\t0\tn/a\n",
        # Row 1 valid, row 2 unknown channel
        "onset\tduration\ttrial_type\tchannel\n2.0\t0.5\tvalid_first\tLA1\n3.0\t0\tbad_ch\tNO_SUCH_CH\n",
        # Row 1 valid, row 2 malformed quote
        "onset\tduration\ttrial_type\n2.0\t0.5\tvalid_first\n3.0\t0\t\"unterminated\n",
        # Row 1 valid, row 2 wrong column count
        "onset\tduration\ttrial_type\n2.0\t0.5\tvalid_first\n3.0\t0\ttoo\tmany\n",
        # Missing required header
        "onset\tduration\n2.0\t0.5\n",
        # Header only (0 data rows)
        "onset\tduration\ttrial_type\n",
    ]
    for bad_tsv in invalid_batches:
        with pytest.raises(ToolkitError) as exc:
            import_review_annotations_tsv(
                store, case, "rec_a", bad_tsv, expected_fingerprint=rec.fingerprint
            )
        assert exc.value.code == "invalid_review_annotation"
        current = list_review_annotations(store, case, "rec_a")
        assert [a["id"] for a in current["annotations"]] == before_ids

    # No silent cross-recording change to rec_b, no clinical judgments, and acquisition directory immutable
    assert list_review_annotations(store, case, "rec_b")["annotations"] == []
    assert store.load_judgments(case) == []
    assert _dir_snapshot(src) == src_before
    assert _file_digest(edf_a) == src_before["rec_a.edf"][1]


def test_recording_clock_gaps_validation(no_run_case):
    store, case, _, _, _ = no_run_case
    rec = store.load_recording(case, "rec_a")
    # 20s recording = 4000 samples @ 200Hz split into two 10s pieces separated by a 10s gap:
    # Piece 1: [0.0, 10.0], Gap: (10.0, 20.0), Piece 2: [20.0, 30.0]
    gapped = rec.model_copy(
        update={
            "pieces": [
                RecordingPiece(start_sample=0, stop_sample=2000, onset_seconds=0.0),
                RecordingPiece(start_sample=2000, stop_sample=4000, onset_seconds=20.0),
            ]
        }
    )
    store.save_recording(case, "rec_a", gapped)

    # Valid points and intervals in piece 1, piece 2, and exact boundaries
    ok_tsv = (
        "onset\tduration\ttrial_type\n"
        "0\t0\tstart_edge\n"
        "10\t0\tpiece1_end\n"
        "20\t0\tpiece2_start\n"
        "30\t0\trec_end\n"
        "22.5\t2.5\tinside_piece2\n"
    )
    parsed = parse_events_tsv(gapped, ok_tsv)
    assert len(parsed) == 5

    # Point inside gap -> rejected
    with pytest.raises(ToolkitError, match="gap"):
        create_review_annotation(store, case, "rec_a", onset=15.0, duration=0.0, trial_type="in_gap_point")

    # Interval crossing gap -> rejected
    with pytest.raises(ToolkitError, match="gap"):
        create_review_annotation(store, case, "rec_a", onset=8.0, duration=15.0, trial_type="cross_gap")

    # Interval ending inside gap -> rejected
    with pytest.raises(ToolkitError, match="gap"):
        create_review_annotation(store, case, "rec_a", onset=9.0, duration=3.0, trial_type="end_in_gap")

    # Batch with valid piece2 row + gap point -> rejected atomically (0 saved)
    bad_gap_tsv = "onset\tduration\ttrial_type\n21.0\t1.0\tgood\n14.0\t0\tgap_pt\n"
    with pytest.raises(ToolkitError, match="gap"):
        import_review_annotations_tsv(store, case, "rec_a", bad_gap_tsv)
    assert list_review_annotations(store, case, "rec_a")["annotations"] == []


def test_concurrent_writes_and_fingerprint_isolation(no_run_case):
    store, case, _, _, _ = no_run_case
    rec_a = store.load_recording(case, "rec_a")

    def worker(i: int):
        return create_review_annotation(
            store,
            case,
            "rec_a",
            onset=float(i),
            duration=0.25,
            trial_type=f"concurrent_{i}",
            expected_fingerprint=rec_a.fingerprint,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(12)))
    assert len(results) == 12
    listed = list_review_annotations(store, case, "rec_a")
    assert len(listed["annotations"]) == 12
    assert {a["trial_type"] for a in listed["annotations"]} == {f"concurrent_{i}" for i in range(12)}
    assert listed["revision"] == 12

    # Optimistic revision conflict
    with pytest.raises(ToolkitError) as rev_err:
        create_review_annotation(
            store,
            case,
            "rec_a",
            onset=1.0,
            duration=0.0,
            trial_type="stale_rev",
            expected_fingerprint=rec_a.fingerprint,
            expected_revision=5,
        )
    assert rev_err.value.code == "annotation_conflict"

    # Stale fingerprint rejected without changing rec_a or rec_b
    with pytest.raises(ToolkitError) as fp_err:
        create_review_annotation(
            store,
            case,
            "rec_a",
            onset=1.0,
            duration=0.0,
            trial_type="stale_fp",
            expected_fingerprint="deadbeef" * 8,
        )
    assert fp_err.value.code == "run_recording_mismatch"
    assert len(list_review_annotations(store, case, "rec_a")["annotations"]) == 12
    assert list_review_annotations(store, case, "rec_b")["annotations"] == []

    # Replacing recording fingerprint isolates old snapshot annotations
    replaced = rec_a.model_copy(update={"fingerprint": "f" * 64})
    store.save_recording(case, "rec_a", replaced)
    assert list_review_annotations(store, case, "rec_a")["annotations"] == []


def test_http_routes_security_blind_review_and_roundtrip(no_run_case):
    store, case, src, _, _ = no_run_case
    src_before = _dir_snapshot(src)
    rec_a = store.load_recording(case, "rec_a")
    srv = WorkbenchHTTPServer(store.root, host="127.0.0.1", port=0)
    srv.start()

    def req(
        method: str,
        path: str,
        body: dict | None = None,
        *,
        host: str | None = None,
        origin: str | None = None,
        token: str | None = None,
        content_type: str | None = "application/json",
    ) -> tuple[int, dict[str, str], bytes]:
        con = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
        try:
            headers: dict[str, str] = {}
            if host is not None:
                headers["Host"] = host
            if origin is not None:
                headers["Origin"] = origin
            raw = b""
            if body is not None:
                raw = json.dumps(body).encode("utf-8")
                if content_type is not None:
                    headers["Content-Type"] = content_type
            if token is not None:
                headers["X-BrainLens-Token"] = token
            con.request(method, path, body=raw if body is not None else None, headers=headers)
            resp = con.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            con.close()

    try:
        base_qs = urlencode({"case": case, "recording": "rec_a"})
        # Host & Origin security on GET
        assert req("GET", f"/api/review-annotations?{base_qs}", host="evil.example:80")[0] == 403
        assert req("GET", f"/api/review-annotations?{base_qs}", origin="http://evil.example")[0] == 403

        # Write security: host, origin, token, content-type, workspace mismatch, stale fingerprint
        valid_create = {
            "case": case,
            "recording": "rec_a",
            "recording_fingerprint": rec_a.fingerprint,
            "onset": 3.0,
            "duration": 0.5,
            "trial_type": "http_tag",
            "channel": "LA1",
        }
        assert req("POST", "/api/review-annotations", valid_create, host="evil.example:80", token=srv.auth_token)[0] == 403
        assert req("POST", "/api/review-annotations", valid_create, origin="http://evil.example", token=srv.auth_token)[0] == 403
        assert req("POST", "/api/review-annotations", valid_create, token=None)[0] == 401
        assert req("POST", "/api/review-annotations", valid_create, token="wrong-token")[0] == 401
        assert req("POST", "/api/review-annotations", valid_create, token=srv.auth_token, content_type="text/plain")[0] == 415
        assert req("POST", "/api/review-annotations", {**valid_create, "workspace_id": "other"}, token=srv.auth_token)[0] == 409
        assert req("POST", "/api/review-annotations", {**valid_create, "recording_fingerprint": "stale"}, token=srv.auth_token)[0] == 409

        # Blind review isolation: GET + POST + DELETE + export all rejected with 403
        assert req("GET", f"/api/review-annotations?{base_qs}&blind_for=Alice")[0] == 403
        assert req("GET", f"/api/review-annotations/export?{base_qs}&blind_for=Alice")[0] == 403
        assert req("POST", "/api/review-annotations", {**valid_create, "blind_for": "Alice"}, token=srv.auth_token)[0] == 403
        assert req("POST", "/api/review-annotations?blind_for=Alice", valid_create, token=srv.auth_token)[0] == 403

        # Normal no-run HTTP workflow: GET -> import 2 rows (incl point) -> repeat -> create -> update -> export -> delete
        st, _, raw = req("GET", f"/api/review-annotations?{base_qs}")
        assert st == 200
        doc = json.loads(raw)
        assert doc["annotations"] == []
        assert len(doc["source_markers"]) == 2

        tsv_batch = "onset\tduration\ttrial_type\tchannel\n2.0\t0\tpoint_tag\tn/a\n6.0\t1.25\t\"burst, tag\"\tLA1\n"
        st, _, raw = req(
            "POST",
            "/api/review-annotations/import",
            {
                "case": case,
                "recording": "rec_a",
                "recording_fingerprint": rec_a.fingerprint,
                "tsv_text": tsv_batch,
            },
            token=srv.auth_token,
        )
        assert st == 200
        imp = json.loads(raw)
        assert imp["imported"] == 2 and imp["total"] == 2

        # Invalid batch over HTTP returns 400 and does not partially import
        st, _, raw = req(
            "POST",
            "/api/review-annotations/import",
            {
                "case": case,
                "recording": "rec_a",
                "recording_fingerprint": rec_a.fingerprint,
                "tsv_text": "onset\tduration\ttrial_type\n1.0\t0.5\tok_row\n99.0\t1.0\ttoo_late\n",
            },
            token=srv.auth_token,
        )
        assert st == 400
        assert json.loads(raw)["error"]["code"] == "invalid_review_annotation"

        # Create custom tag over HTTP
        st, _, raw = req("POST", "/api/review-annotations", valid_create, token=srv.auth_token)
        assert st == 200
        created = json.loads(raw)
        ann_id = created["annotation"]["id"]
        assert len(created["annotations"]) == 3

        # Blinded bootstrap and blinded multichannel MUST NOT leak local annotations
        st, _, raw = req("GET", f"/api/bootstrap?{base_qs}&blind_for=Alice&blind_role=clinician")
        assert st == 200
        assert b"http_tag" not in raw and b"point_tag" not in raw
        st, _, raw = req("GET", f"/api/multichannel?{base_qs}&start_seconds=0&duration_seconds=8&blind_for=Alice&blind_role=clinician")
        assert st == 200
        assert b"http_tag" not in raw and b"point_tag" not in raw

        # Update over HTTP
        st, _, raw = req(
            "POST",
            "/api/review-annotations/update",
            {
                **valid_create,
                "id": ann_id,
                "trial_type": "http_tag_v2",
                "duration": 0.0,
            },
            token=srv.auth_token,
        )
        assert st == 200
        assert json.loads(raw)["annotation"]["trial_type"] == "http_tag_v2"

        # Export via POST + download via /exports/ + read-only GET ?format=tsv
        st, _, raw = req(
            "POST",
            "/api/review-annotations/export",
            {"case": case, "recording": "rec_a", "recording_fingerprint": rec_a.fingerprint},
            token=srv.auth_token,
        )
        assert st == 200
        exp = json.loads(raw)
        assert exp["count"] == 3
        st_dl, _, raw_dl = req("GET", exp["tsv_url"])
        assert st_dl == 200
        assert raw_dl.decode("utf-8") == exp["tsv_text"]
        st_get, hdrs_get, raw_get = req("GET", f"/api/review-annotations/export?{base_qs}&format=tsv")
        assert st_get == 200
        assert "text/tab-separated-values" in hdrs_get.get("Content-Type", "")
        assert raw_get.decode("utf-8") == exp["tsv_text"]
        # Blinded export download blocked
        assert req("GET", f"{exp['tsv_url']}?blind_for=Alice")[0] == 403

        # Delete via HTTP DELETE
        st, _, raw = req(
            "DELETE",
            "/api/review-annotations",
            {"case": case, "recording": "rec_a", "recording_fingerprint": rec_a.fingerprint, "id": ann_id},
            token=srv.auth_token,
        )
        assert st == 200
        assert len(json.loads(raw)["annotations"]) == 2

        # UI assets wired and served cleanly
        st_html, _, html_raw = req("GET", "/")
        assert st_html == 200
        html = html_raw.decode("utf-8")
        assert 'id="reviewAnnotationsPanel"' in html
        assert 'src="/review_annotations.js"' in html
        assert 'id="annotateSelectionBtn"' in html
        st_js, _, _ = req("GET", "/review_annotations.js")
        assert st_js == 200

        assert _dir_snapshot(src) == src_before
    finally:
        srv.stop()


def test_js_overlays_blinding_montage_identity_and_stale_responses():
    """Run the real review_annotations.js module in Node against a lightweight DOM/Canvas stub."""
    js_path = Path(__file__).resolve().parents[1] / "src" / "brainlens" / "assets" / "review_annotations.js"
    script = r"""
const fs = require("fs");
const vm = require("vm");

function makeEl(id = "") {
  return {
    id, hidden: false, open: false, disabled: false, value: "", textContent: "", className: "",
    dataset: {}, files: [], children: [], listeners: {},
    replaceChildren(...nodes) { this.children = nodes; },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    querySelectorAll() { return []; },
    focus() {}, click() {}, remove() {},
  };
}
const ids = [
  "reviewAnnotationsPanel","reviewAnnCount","annStatus","annForm","annLabelInput",
  "annOnsetInput","annDurationInput","annChannelSelect","annSaveBtn","annCancelBtn",
  "annNewBtn","annImportBtn","annExportBtn","annImportFile","annImportBox",
  "annImportText","annChooseFileBtn","annImportSubmitBtn","annImportCancelBtn",
  "annExportLinkWrap","annList",
];
const els = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
const sandbox = {
  window: {},
  Option: function(text, value) { return { text, value }; },
  document: {
    getElementById: id => els[id] || null,
    createElement: tag => makeEl(tag),
    body: makeEl("body"),
  },
};
vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);

let activeCtx = { case: "c1", recording: "rec_a", fingerprint: "fp_a", channels: [{ id: "ch0", name: "LA1" }] };
const pending = [];
const api = sandbox.window.createReviewAnnotations({
  t: (k, p = {}) => k.replace(/\{(\w+)\}/g, (_, n) => String(p[n])),
  context: () => activeCtx,
  selection: () => null,
  jump: () => {},
  onChange: () => {},
  getJSON: (url, params) => new Promise(resolve => pending.push({ url, params, resolve })),
  postJSON: async () => ({}),
});

// 1) Stale response protection: start load for rec_a, switch to rec_b, resolve stale rec_a -> ignored!
api.sync();
activeCtx = { case: "c1", recording: "rec_b", fingerprint: "fp_b", channels: [{ id: "ch0", name: "RC1" }] };
api.sync();
pending[0].resolve({
  case: "c1", recording: "rec_a", recording_fingerprint: "fp_a", revision: 1,
  channels: [{ id: "ch0", name: "LA1" }], source_markers: [],
  annotations: [{ id: "ann_stale", onset: 1, duration: 0, end_seconds: 1, trial_type: "STALE_TAG", channel: "LA1", channel_id: "ch0" }],
});
pending[1].resolve({
  case: "c1", recording: "rec_b", recording_fingerprint: "fp_b", revision: 1,
  channels: [{ id: "ch0", name: "RC1" }], source_markers: [],
  annotations: [
    { id: "ann_in", onset: 2.0, duration: 0.0, end_seconds: 2.0, trial_type: "LOCAL_POINT", channel: "RC1", channel_id: "ch0" },
    { id: "ann_out", onset: 18.0, duration: 1.0, end_seconds: 19.0, trial_type: "OUT_OF_RANGE", channel: null, channel_id: null },
  ],
});

setImmediate(() => {
  const st = api.getState();
  if (!st || st.recording !== "rec_b") throw new Error("Expected rec_b state");

  function makeCanvasCtx() {
    const texts = [];
    const ctx = {
      texts,
      save() {}, restore() {}, beginPath() {}, rect() {}, clip() {}, moveTo() {}, lineTo() {},
      closePath() {}, stroke() {}, fill() {}, fillRect() {}, strokeRect() {}, roundRect() {},
      setLineDash() {},
      measureText: s => ({ width: s.length * 6 }),
      fillText(txt, x, y) { texts.push({ txt, x, y }); },
    };
    return ctx;
  }

  const spec = {
    channels: [{ id: "ch0", name: "RC1" }],
    markers: [
      { start: 3.0, end: 4.0, label: "SRC_MARKER", channels: [] },
      { start: 19.0, end: 19.0, label: "SRC_OUT", channels: [] },
    ],
  };

  // 2) Acquired display: both SRC_MARKER and LOCAL_POINT drawn in [0, 8], OUT_OF_RANGE & SRC_OUT excluded
  const c1 = makeCanvasCtx();
  api.drawWaveformOverlays(c1, {
    data: { case: "c1", recording: "rec_b", recording_fingerprint: "fp_b", montage: "acquired", events: [{ id: "ev1", channel_id: "ch0", start_seconds: 1, end_seconds: 1.1 }] },
    traces: [{ channel_id: "ch0", channel_name: "RC1", channel_space: "acquired" }],
    padL: 80, padT: 22, pw: 600, ph: 200, rowH: 40, t0: 0, t1: 8,
    xOf: t => 80 + (t / 8) * 600, yOfRow: i => 22 + i * 40, theme: "light", blinded: false, recordingSpec: spec,
  });
  const labels1 = c1.texts.map(x => x.txt);
  if (!labels1.includes("SRC_MARKER") || !labels1.includes("LOCAL_POINT")) throw new Error("Missing expected labels: " + JSON.stringify(labels1));
  if (labels1.includes("OUT_OF_RANGE") || labels1.includes("SRC_OUT") || labels1.includes("STALE_TAG")) throw new Error("Unexpected label: " + JSON.stringify(labels1));

  // 3) Derived/bipolar display: acquired-channel annotation labeled with [RC1] on top rail, not misbound to bipolar row
  const c2 = makeCanvasCtx();
  api.drawWaveformOverlays(c2, {
    data: { case: "c1", recording: "rec_b", recording_fingerprint: "fp_b", montage: "adjacent_bipolar" },
    traces: [{ channel_id: "ch0", channel_name: "RC1", channel_space: "acquired" }],
    padL: 80, padT: 22, pw: 600, ph: 200, rowH: 40, t0: 0, t1: 8,
    xOf: t => 80 + (t / 8) * 600, yOfRow: i => 22 + i * 40, theme: "light", blinded: false, recordingSpec: spec,
  });
  const labels2 = c2.texts.map(x => x.txt);
  if (!labels2.includes("[RC1] LOCAL_POINT")) throw new Error("Expected montage-tagged channel label, got: " + JSON.stringify(labels2));

  // 4) Blinded mode: local annotations suppressed on both waveform and minimap
  const c3 = makeCanvasCtx();
  api.drawWaveformOverlays(c3, {
    data: { case: "c1", recording: "rec_b", recording_fingerprint: "fp_b", montage: "acquired" },
    traces: [{ channel_id: "ch0", channel_name: "RC1", channel_space: "acquired" }],
    padL: 80, padT: 22, pw: 600, ph: 200, rowH: 40, t0: 0, t1: 8,
    xOf: t => 80 + (t / 8) * 600, yOfRow: i => 22 + i * 40, theme: "light", blinded: true, recordingSpec: spec,
  });
  if (c3.texts.some(x => x.txt.includes("LOCAL_POINT"))) throw new Error("Local annotation leaked in blinded waveform");

  const m1 = makeCanvasCtx();
  api.drawMinimapOverlays(m1, {
    padL: 8, pw: 500, h: 28, dur: 20, xOf: t => 8 + (t / 20) * 500,
    theme: "light", blinded: false, recordingSpec: spec,
    data: { case: "c1", recording: "rec_b", recording_fingerprint: "fp_b" },
  });
  if (!m1.texts.some(x => x.txt.includes("LOCAL_POINT")) || !m1.texts.some(x => x.txt.includes("SRC_MARKER"))) {
    throw new Error("Expected labels on minimap: " + JSON.stringify(m1.texts));
  }

  const m2 = makeCanvasCtx();
  api.drawMinimapOverlays(m2, {
    padL: 8, pw: 500, h: 28, dur: 20, xOf: t => 8 + (t / 20) * 500,
    theme: "light", blinded: true, recordingSpec: spec,
    data: { case: "c1", recording: "rec_b", recording_fingerprint: "fp_b" },
  });
  if (m2.texts.some(x => x.txt.includes("LOCAL_POINT"))) throw new Error("Local annotation leaked in blinded minimap");

  console.log("OK");
});
"""
    proc = subprocess.run(["node", "-e", script, str(js_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node UI check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK" in proc.stdout
