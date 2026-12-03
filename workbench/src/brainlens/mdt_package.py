"""Portable, read-only case discussion snapshots and independently verifiable local Reader links."""

from __future__ import annotations

import html
import math
import re
import secrets
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

from .case_sheet import CaseEvidence, gather_case_evidence, render_evidence_sheet
from .io_integrity import verify_source_recording_integrity
from .mdt_slides import build_mdt_deck
from .models import (
    ToolkitError,
    atomic_write_json,
    canonical_digest,
    read_json,
    trust_store_dir,
)
from .storage import WorkbenchStore, run_analysis_signature, sanitize_slug


def _anchors(e: CaseEvidence) -> list[dict]:
    rows = []
    for item in e.reviewed_intervals:
        rows.append(
            {
                "recording": item["recording"],
                "channel": item["channel"],
                "interval": item["interval_seconds"],
                "run": item["run_name"] or e.primary_run,
                "signature": item["analysis_signature"] if item["channel_space"] == "run_derived" else None,
                "generation": item.get("analysis_generation_id"),
                "source_only": item["channel_space"] == "acquired",
                "origin": item["source_label"],
            }
        )
        for opinion in item["opinions"]:
            for match in opinion["matches"]:
                if not match["available"]:
                    continue
                rec, run = match["recording"], match["run_name"]
                rows.append({
                    "recording": rec, "fingerprint": match["recording_fingerprint"],
                    "channel": match["channel"], "interval": match["interval_seconds"],
                    "run": run or e.primary_run, "signature": match["analysis_signature"],
                    "generation": match.get("analysis_generation_id"),
                    "source_only": match["channel_space"] == "acquired", "origin": "Morphology template",
                    "review_index": match["review_index"],
                })
    for card in e.cards:
        rec, run = card["recording"], card["run_name"]
        entry = (
            e.rendered_signature["primary"]
            if run == e.primary_run
            else e.rendered_signature["comparison"]
            if run == e.comparison_run
            else e.rendered_signature["referenced_runs"].get(run, {})
        ).get(rec, {})
        rows.append(
            {
                "recording": rec,
                "run": run,
                "signature": run_analysis_signature(entry) if entry and not card.get("source_only") else None,
                "generation": entry.get("analysis_generation_id"),
                "event_id": (card.get("focus_event") or {}).get("id"),
                "source_only": bool(card.get("source_only")),
                "channel": card["channel"],
                "interval": card.get("interval_seconds") or card["window_seconds"],
                "origin": card["source_label"],
            }
        )
    for name, snapshot in e.clinical_snapshots.items():
        for line, (channel, ts) in snapshot.timing_points.items():
            rows.append({"recording": name, "run": e.primary_run, "source_only": True, "channel": channel,
                         "interval": [ts, ts], "origin": "EI recruitment", "ei_line": line})
    result, seen = [], set()
    for row in rows:
        rec = e.rec_models[row["recording"]]
        if row.setdefault("fingerprint", rec.fingerprint) != rec.fingerprint:
            raise ToolkitError("case_evidence_changed", "The morphology template recording changed during export.")
        key = (
            row["recording"],
            row["run"],
            row["channel"],
            *row["interval"],
            row["source_only"],
            row.get("event_id"),
            row.get("ei_line"),
            row.get("signature"),
            row.get("review_index"),
        )
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def _local_map(store, token):
    return (
        trust_store_dir()
        / "mdt_sources"
        / canonical_digest(store.workspace_id)
        / (token + ".json")
    )


def resolve_package_source(store: WorkbenchStore, token: str, item: int | str) -> str:
    """Resolve a user-activated link on the exporting machine against the current recording and montage."""
    if (
        not isinstance(token, str)
        or not re.fullmatch(r"[0-9a-f]{64}", token)
        or not re.fullmatch(r"[0-9]{1,8}", str(item))
    ):
        raise ToolkitError(
            "package_source_unavailable",
            "This package source is unavailable on this workbench.",
        )
    file = _local_map(store, token)
    if not file.is_file():
        raise ToolkitError(
            "package_source_unavailable",
            "Open this link on the workbench that exported the package.",
        )
    doc = read_json(file)
    if (
        canonical_digest(doc) != token
        or doc.get("workspace") != store.workspace_id
        or int(item) >= len(doc["anchors"])
    ):
        raise ToolkitError(
            "package_source_unavailable", "The local package reference is unavailable."
        )
    anchor = doc["anchors"][int(item)]
    case, recording, run = doc["case"], anchor["recording"], anchor["run"]
    rec = store.load_recording(case, recording)
    if rec.fingerprint != anchor["fingerprint"]:
        raise ToolkitError(
            "stale_package_source",
            "The registered recording differs from this snapshot.",
        )
    if not anchor["source_only"] or anchor.get("signature"):
        bundle = store.load_run(case, recording, run, reconcile=False)
        generation = bundle["meta"].get("analysis_generation_id") or bundle["meta"].get(
            "generation_id"
        )
        if (
            not anchor["signature"]
            or run_analysis_signature(bundle) != anchor["signature"]
            or (anchor.get("generation") and anchor["generation"] != generation)
        ):
            raise ToolkitError(
                "stale_package_source",
                "The run or reference montage differs from this snapshot.",
            )
    verify_source_recording_integrity(rec)
    a, b = anchor["interval"]
    center, width = (a + b) / 2, min(30, max(8, math.ceil(b - a)))
    params = {
        "case": case,
        "recording": recording,
        "run": run,
        "view": "reader",
        "channel": anchor["channel"],
        "start": max(0, center - width / 2),
        "dur": width,
        "span_seconds": b - a,
        "center_seconds": center,
        "source_only": int(anchor["source_only"]),
        "recording_fingerprint": rec.fingerprint,
    }
    if anchor.get("signature"):
        params["analysis_signature"] = anchor["signature"]
        if anchor.get("generation"):
            params["analysis_generation_id"] = anchor["generation"]
    if anchor.get("event_id"):
        params["event_id"] = anchor["event_id"]
    return "/?" + urlencode(params)


def _source_url(port, token, index):
    return f"http://127.0.0.1:{port}/api/mdt-package-source?token={token}&item={index}"


def _package_controls(e, anchors, token, port):
    display = e.display_text or str
    links = []
    for i, row in enumerate(anchors):
        if "ei_line" in row or "review_index" in row:  # These sources open directly from their evidence.
            continue
        a, b = row["interval"]
        label = (
            f"{e.recording_labels[row['recording']]} · {display(row['channel'])} · "
            f"{a:.5f}–{b:.5f} s · {row['origin']}"
        )
        links.append(
            f'<li><a rel="noopener noreferrer" target="_blank" '
            f'href="{html.escape(_source_url(port, token, i), quote=True)}">'
            f"{html.escape(label)}</a></li>"
        )
    links_html = ""
    if links:
        links_html = (
            "<details><summary>Open original waveforms on the exporting workbench</summary>"
            "<p>Start the originating workbench to verify the recording and montage. "
            "The images and slides below can be reviewed offline.</p><ul>"
            + "".join(links)
            + "</ul></details>"
        )
    return (
        '<p><a href="slides.pptx" download>Open editable conference slides</a></p>'
        + links_html
    )


def export_mdt_package(
    case_slug: str,
    workspace_dir: str | Path | None = None,
    primary_run: str = "baseline",
    comparison_run: str | None = None,
    clinical_question: str | None = None,
    max_cards: int = 6,
    *,
    deidentify: bool = True,
    pseudonym: str | None = None,
    workbench_port: int = 8765,
) -> dict:
    """Export one frozen evidence snapshot to a local ZIP. De-identification is the default."""
    if isinstance(max_cards, bool) or not isinstance(max_cards, int) or max_cards < 0:
        raise ToolkitError(
            "invalid_max_cards", "max_cards must be a non-negative integer."
        )
    if (
        isinstance(workbench_port, bool)
        or not isinstance(workbench_port, int)
        or not 0 < workbench_port <= 65535
    ):
        raise ToolkitError("invalid_port", "Specify a valid local workbench port.")
    if not isinstance(deidentify, bool):
        raise ToolkitError("invalid_deidentify", "deidentify must be true or false.")
    e = gather_case_evidence(
        case_slug,
        workspace_dir,
        primary_run,
        comparison_run,
        clinical_question,
        max_cards,
        deidentify=deidentify,
        pseudonym=pseudonym,
        reserve_control=True,
        first_available_spatial=True,
    )
    for snapshot in e.clinical_snapshots.values():
        if snapshot.imaging_issue:
            raise ToolkitError(snapshot.imaging_issue, snapshot.imaging_lines[0])
    deck, warnings = build_mdt_deck(e, max_cards, include_missing=True)
    anchors = _anchors(e)
    local = {
        "case": e.case_slug,
        "workspace": e.store.workspace_id,
        "salt": secrets.token_hex(16),
        "anchors": anchors,
    }
    token = canonical_digest(local)
    controls = _package_controls(e, anchors, token, workbench_port)
    timing_links = {(a["recording"], a["ei_line"]): _source_url(workbench_port, token, i)
                    for i, a in enumerate(anchors) if "ei_line" in a}
    template_links = {a["review_index"]: _source_url(workbench_port, token, i)
                      for i, a in enumerate(anchors) if "review_index" in a}
    content = render_evidence_sheet(e, "", offline_package=controls, timing_links=timing_links, template_links=template_links)
    policy = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
    content = content.replace(
        '<meta charset="utf-8" />',
        f'<meta charset="utf-8" /><meta http-equiv="Content-Security-Policy" content="{policy}"/>',
        1,
    )
    exp_dir = e.store.case_dir(e.case_slug) / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)
    suffix = "shared" if deidentify else "local"
    filename = f"{e.case_label}_{sanitize_slug(deck.display(e.primary_run))}_mdt_package.{suffix}.zip"
    path = exp_dir / filename
    with tempfile.NamedTemporaryFile(
        dir=exp_dir, prefix=".mdt-package-", delete=False
    ) as handle:
        temp = Path(handle.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("index.html", content)
            with archive.open("slides.pptx", "w") as stream:
                deck.prs.save(stream)
        current = e.store.case_sheet_run_signature(
            e.case_slug,
            e.primary_run,
            e.comparison_run,
            referenced_runs=list(e.rendered_signature["referenced_runs"]),
        )
        if current != e.rendered_signature:
            raise ToolkitError(
                "case_evidence_changed",
                "Case evidence changed during package export. Retry the export.",
            )
        if anchors:
            atomic_write_json(_local_map(e.store, token), local, mode=0o600)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "case": e.case_label,
        "package_path": str(path),
        "deidentified": deidentify,
        "recording_count": len(e.rec_models),
        "card_count": len(e.cards),
        "slide_count": len(deck.prs.slides),
        "warnings": warnings,
    }
