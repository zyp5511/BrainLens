"""Recording-scoped free-label annotations with strict BIDS events.tsv exchange.

Independent of clinical HFO judgments (judgments.jsonl) and analysis runs.
Source acquisition files are never modified.
"""

from __future__ import annotations

import csv
import io
import math
import os
import secrets
import threading
from pathlib import Path
from typing import Any

from filelock import FileLock

from .io_integrity import verify_source_recording_integrity
from .models import ChannelSpec, RecordingSpec, ToolkitError, atomic_write_json, read_json, utc_now
from .storage import WorkbenchStore, sanitize_slug

MAX_TSV_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 5000
MAX_LABEL_LENGTH = 256
_BOUNDARY_EPS = 1e-9
_REQUIRED_COLUMNS = ("onset", "duration", "trial_type")


def _reject(message: str, **details: Any) -> None:
    raise ToolkitError("invalid_review_annotation", message, **details)


def _format_seconds(value: float) -> str:
    if value == 0.0:
        return "0"
    formatted = f"{float(value):.9f}".rstrip("0").rstrip(".")
    return "0" if formatted in {"", "-0"} else formatted


def _annotation_key(onset: float, duration: float, trial_type: str, channel: str | None) -> tuple[float, float, str, str]:
    return (round(float(onset), 9), round(float(duration), 9), trial_type, channel or "")


def _validate_target(store: WorkbenchStore, case: Any, recording: Any) -> tuple[str, str, RecordingSpec]:
    if not isinstance(case, str) or not case.strip() or sanitize_slug(case) != case or not store.has_case(case):
        raise ToolkitError("case_not_found", "Select a registered case.")
    if (
        not isinstance(recording, str)
        or not recording.strip()
        or sanitize_slug(recording) != recording
        or recording not in store.list_recordings(case)
    ):
        raise ToolkitError("recording_not_found", "Select a recording registered to this case.")
    rec = store.load_recording(case, recording)
    return case, recording, rec


def _check_fingerprint(rec: RecordingSpec, expected_fingerprint: str | None) -> None:
    if expected_fingerprint is not None and expected_fingerprint != rec.fingerprint:
        raise ToolkitError(
            "run_recording_mismatch",
            "Recording changed; reload annotations for the current recording.",
            recording=rec.slug,
            expected_fingerprint=expected_fingerprint,
            current_fingerprint=rec.fingerprint,
        )


def _recorded_pieces(rec: RecordingSpec) -> list[tuple[float, float]]:
    if rec.pieces:
        return [(float(p.onset_seconds), float(p.time_at(p.stop_sample, rec.sfreq))) for p in rec.pieces]
    return [(0.0, float(rec.duration))]


def _validate_time_range(rec: RecordingSpec, onset: float, duration: float, *, row: int | None = None) -> tuple[float, float, float]:
    extra = {"row": row} if row is not None else {}
    prefix = f"Row {row}: " if row is not None else ""
    if not math.isfinite(onset) or onset < 0.0:
        _reject(f"{prefix}Onset must be a finite nonnegative number of seconds.", **extra)
    if not math.isfinite(duration) or duration < 0.0:
        _reject(f"{prefix}Duration must be a finite nonnegative number of seconds (0 for a point).", **extra)

    rec_dur = float(rec.duration)
    if onset > rec_dur + _BOUNDARY_EPS:
        _reject(f"{prefix}Onset {onset:g} s exceeds recording duration ({rec_dur:g} s).", **extra)
    end = onset + duration
    if end > rec_dur + _BOUNDARY_EPS:
        _reject(f"{prefix}Annotation end {end:g} s exceeds recording duration ({rec_dur:g} s).", **extra)

    onset_clamped = min(rec_dur, onset) if onset > rec_dur else onset
    end_clamped = min(rec_dur, end) if end > rec_dur else end
    dur_clamped = max(0.0, end_clamped - onset_clamped) if duration > 0.0 else 0.0

    pieces = _recorded_pieces(rec)
    if dur_clamped == 0.0:
        if not any(p_start - _BOUNDARY_EPS <= onset_clamped <= p_end + _BOUNDARY_EPS for p_start, p_end in pieces):
            _reject(f"{prefix}Point annotation at {onset_clamped:g} s falls inside a recording gap.", **extra)
    else:
        if not any(
            p_start - _BOUNDARY_EPS <= onset_clamped and end_clamped <= p_end + _BOUNDARY_EPS
            for p_start, p_end in pieces
        ):
            _reject(
                f"{prefix}Annotation interval [{onset_clamped:g} s, {end_clamped:g} s] crosses or falls inside a recording gap.",
                **extra,
            )

    return float(onset_clamped), float(dur_clamped), float(onset_clamped + dur_clamped)


def _validate_label(raw: Any, *, row: int | None = None) -> str:
    extra = {"row": row} if row is not None else {}
    prefix = f"Row {row}: " if row is not None else ""
    if not isinstance(raw, str):
        _reject(f"{prefix}Label (trial_type) must be a string.", **extra)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        _reject(f"{prefix}Label (trial_type) cannot contain tabs, newlines, or control characters.", **extra)
    label = raw.strip()
    if not label:
        _reject(f"{prefix}Label (trial_type) cannot be empty or whitespace.", **extra)
    if label.casefold() == "n/a":
        _reject(f"{prefix}Label (trial_type) cannot be 'n/a'.", **extra)
    if len(label) > MAX_LABEL_LENGTH:
        _reject(f"{prefix}Label (trial_type) exceeds {MAX_LABEL_LENGTH} characters.", **extra)
    return label


def _resolve_optional_channel(rec: RecordingSpec, raw: Any, *, row: int | None = None) -> ChannelSpec | None:
    extra = {"row": row} if row is not None else {}
    prefix = f"Row {row}: " if row is not None else ""
    if raw is None:
        return None
    if not isinstance(raw, str):
        _reject(f"{prefix}Channel must be a string or omitted.", **extra)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        _reject(f"{prefix}Channel cannot contain tabs, newlines, or control characters.", **extra)
    token = raw.strip()
    if not token or token.casefold() == "n/a":
        return None

    exact = [c for c in rec.channels if token in {c.name, c.id, c.original_label}]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        by_name = [c for c in exact if c.name == token]
        if len(by_name) == 1:
            return by_name[0]
        _reject(f"{prefix}Channel {token!r} is ambiguous in recording {rec.slug!r}.", **extra)

    low = token.casefold()
    folded = [c for c in rec.channels if low in {c.name.casefold(), c.id.casefold(), c.original_label.casefold()}]
    if len(folded) == 1:
        return folded[0]
    _reject(f"{prefix}Channel {token!r} is not in recording {rec.slug!r}.", **extra)
    return None  # unreachable


def _parse_number(raw: Any, field_name: str, *, row: int | None = None) -> float:
    extra = {"row": row} if row is not None else {}
    prefix = f"Row {row}: " if row is not None else ""
    if isinstance(raw, bool):
        _reject(f"{prefix}{field_name} must be numeric.", **extra)
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
            _reject(f"{prefix}{field_name} contains invalid control characters.", **extra)
        cleaned = raw.strip()
        if not cleaned or cleaned.casefold() == "n/a":
            _reject(f"{prefix}{field_name} is required and must be a finite number.", **extra)
        try:
            val = float(cleaned)
        except ValueError as exc:
            raise ToolkitError("invalid_review_annotation", f"{prefix}{field_name} must be a finite number.", **extra) from exc
    else:
        _reject(f"{prefix}{field_name} must be a finite number.", **extra)
        return 0.0  # unreachable
    if not math.isfinite(val):
        _reject(f"{prefix}{field_name} must be a finite number.", **extra)
    return val


def _validate_annotation_fields(
    rec: RecordingSpec,
    *,
    onset: Any,
    duration: Any,
    trial_type: Any,
    channel: Any = None,
    row: int | None = None,
) -> dict[str, Any]:
    onset_val = _parse_number(onset, "onset", row=row)
    dur_val = _parse_number(duration, "duration", row=row)
    onset_c, dur_c, end_c = _validate_time_range(rec, onset_val, dur_val, row=row)
    label = _validate_label(trial_type, row=row)
    ch = _resolve_optional_channel(rec, channel, row=row)
    return {
        "onset": onset_c,
        "duration": dur_c,
        "end_seconds": end_c,
        "trial_type": label,
        "channel": ch.name if ch is not None else None,
        "channel_id": ch.id if ch is not None else None,
        "channel_space": "acquired" if ch is not None else None,
        "reference": rec.reference if ch is not None else None,
    }


def _annotations_path(store: WorkbenchStore, case: str, recording: str) -> Path:
    return store.recording_dir(case, recording) / "review_annotations.json"


def _annotations_lock(store: WorkbenchStore, case: str, recording: str) -> FileLock:
    rdir = store.recording_dir(case, recording)
    rdir.mkdir(parents=True, exist_ok=True)
    return FileLock(str(rdir / ".review_annotations.lock"))


def _read_store_doc(store: WorkbenchStore, case: str, recording: str) -> dict[str, Any]:
    path = _annotations_path(store, case, recording)
    if not path.is_file():
        return {"version": 1, "case": case, "recording": recording, "snapshots": {}}
    doc = read_json(path)
    if (not isinstance(doc, dict) or doc.get("version") != 1
            or (doc.get("case"), doc.get("recording")) != (case, recording)
            or not isinstance(doc.get("snapshots"), dict)):
        raise ToolkitError("invalid_annotation_store", "The saved annotation file has an invalid header.")
    return doc


def _snapshot_bucket(doc: dict[str, Any], fingerprint: str) -> dict[str, Any]:
    if fingerprint not in doc["snapshots"]:
        return {"revision": 0, "updated_at": None, "items": []}
    snap = doc["snapshots"][fingerprint]
    if (not isinstance(snap, dict) or not isinstance(snap.get("items"), list)
            or type(snap.get("revision")) is not int or snap["revision"] < 0
            or any(not isinstance(item, dict) for item in snap["items"])):
        raise ToolkitError("invalid_annotation_store", "The saved annotation snapshot is invalid.")
    return {"revision": snap["revision"], "updated_at": snap.get("updated_at"), "items": list(snap["items"])}


def _sort_annotations(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda a: (
            float(a["onset"]),
            float(a["duration"]),
            str(a["trial_type"]),
            str(a.get("channel") or ""),
            str(a["id"]),
        ),
    )


def _source_markers_payload(rec: RecordingSpec) -> list[dict[str, Any]]:
    by_id = {c.id: c.name for c in rec.channels}
    out: list[dict[str, Any]] = []
    for idx, marker in enumerate(rec.markers):
        channels = [by_id.get(tok, tok) for tok in marker.channels]
        onset = float(marker.start)
        end = float(marker.end)
        out.append({
            "id": f"src_{idx:04d}",
            "onset": onset,
            "duration": max(0.0, end - onset),
            "end_seconds": end,
            "trial_type": marker.label,
            "channel": channels[0] if len(channels) == 1 else None,
            "channels": channels,
            "source": marker.source,
            "readonly": True,
        })
    out.sort(key=lambda m: (m["onset"], m["duration"], m["trial_type"], m["id"]))
    return out


def _payload(
    case: str,
    recording: str,
    rec: RecordingSpec,
    bucket: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "case": case,
        "recording": recording,
        "recording_fingerprint": rec.fingerprint,
        "duration_seconds": float(rec.duration),
        "reference": rec.reference,
        "gaps": [{"start_seconds": float(a), "end_seconds": float(b)} for a, b in rec.gaps()],
        "channels": [{"id": c.id, "name": c.name, "is_auxiliary": bool(c.is_auxiliary)} for c in rec.channels],
        "revision": int(bucket["revision"]),
        "updated_at": bucket["updated_at"],
        "source_markers": _source_markers_payload(rec),
        "annotations": _sort_annotations(bucket["items"]),
        **extra,
    }


def _check_revision(bucket: dict[str, Any], expected_revision: int | None) -> None:
    if expected_revision is None:
        return
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int):
        _reject("expected_revision must be an integer.")
    if int(bucket["revision"]) != expected_revision:
        raise ToolkitError(
            "annotation_conflict",
            "Annotations changed concurrently; reload before editing.",
            expected_revision=expected_revision,
            current_revision=int(bucket["revision"]),
        )


def _write_bucket(
    store: WorkbenchStore,
    case: str,
    recording: str,
    rec: RecordingSpec,
    doc: dict[str, Any],
    items: list[dict[str, Any]],
    prev_revision: int,
) -> dict[str, Any]:
    now = utc_now()
    next_bucket = {
        "revision": prev_revision + 1,
        "updated_at": now,
        "items": _sort_annotations(items),
    }
    doc = {
        "version": 1,
        "case": case,
        "recording": recording,
        "snapshots": {**doc["snapshots"], rec.fingerprint: next_bucket},
    }
    atomic_write_json(_annotations_path(store, case, recording), doc)
    return next_bucket


def parse_events_tsv(rec: RecordingSpec, tsv_text: Any) -> list[dict[str, Any]]:
    """Strictly parse and validate a BIDS-style events.tsv batch (all-or-nothing)."""
    if not isinstance(tsv_text, str):
        _reject("TSV content must be text.")
    encoded = tsv_text.encode("utf-8")
    if len(encoded) > MAX_TSV_BYTES:
        _reject("TSV payload exceeds the 2 MiB size limit.")
    text = tsv_text.lstrip("\ufeff")
    if not text.strip():
        _reject("TSV content is empty.")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", quotechar='"', strict=True)
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise ToolkitError("invalid_review_annotation", f"Malformed TSV syntax or quoting: {exc}") from exc

    if not rows:
        _reject("TSV content is empty.")

    raw_header = rows[0]
    if not raw_header:
        _reject("TSV header row is empty.")
    headers: list[str] = []
    for col in raw_header:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in col):
            _reject("TSV header contains invalid control characters.")
        name = col.strip()
        if not name:
            _reject("TSV header contains an empty column name.")
        headers.append(name)
    if len(set(headers)) != len(headers):
        _reject("TSV header contains duplicate column names.")
    missing = [col for col in _REQUIRED_COLUMNS if col not in headers]
    if missing:
        _reject(f"TSV header is missing required columns: {', '.join(missing)}.")

    data_rows = rows[1:]
    if not data_rows:
        _reject("TSV contains no annotation rows.")
    if len(data_rows) > MAX_BATCH_ROWS:
        _reject(f"TSV exceeds the maximum of {MAX_BATCH_ROWS} rows per import.")

    idx_onset = headers.index("onset")
    idx_duration = headers.index("duration")
    idx_trial = headers.index("trial_type")
    idx_channel = headers.index("channel") if "channel" in headers else None
    n_cols = len(headers)

    validated: list[dict[str, Any]] = []
    for row_num, raw_row in enumerate(data_rows, start=2):
        if len(raw_row) != n_cols:
            _reject(
                f"Row {row_num}: expected {n_cols} tab-separated columns, found {len(raw_row)}.",
                row=row_num,
            )
        for cell in raw_row:
            if "\n" in cell or "\r" in cell:
                _reject(f"Row {row_num}: embedded newlines are not allowed in events.tsv fields.", row=row_num)
        validated.append(
            _validate_annotation_fields(
                rec,
                onset=raw_row[idx_onset],
                duration=raw_row[idx_duration],
                trial_type=raw_row[idx_trial],
                channel=raw_row[idx_channel] if idx_channel is not None else None,
                row=row_num,
            )
        )
    return validated


def format_events_tsv(annotations: list[dict[str, Any]]) -> str:
    """Serialize annotations to BIDS-style events.tsv with lossless CSV/TSV quoting."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", quotechar='"', quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(["onset", "duration", "trial_type", "channel"])
    for item in _sort_annotations(annotations):
        ch = item.get("channel")
        writer.writerow([
            _format_seconds(float(item["onset"])),
            _format_seconds(float(item["duration"])),
            str(item["trial_type"]),
            str(ch) if ch else "n/a",
        ])
    return buf.getvalue()


def list_review_annotations(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    case, recording, rec = _validate_target(store, case, recording)
    _check_fingerprint(rec, expected_fingerprint)
    with _annotations_lock(store, case, recording):
        doc = _read_store_doc(store, case, recording)
        bucket = _snapshot_bucket(doc, rec.fingerprint)
    return _payload(case, recording, rec, bucket)


def create_review_annotation(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    onset: Any,
    duration: Any = 0.0,
    trial_type: Any,
    channel: Any = None,
    expected_fingerprint: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    case, recording, rec = _validate_target(store, case, recording)
    _check_fingerprint(rec, expected_fingerprint)
    fields = _validate_annotation_fields(
        rec,
        onset=onset,
        duration=duration,
        trial_type=trial_type,
        channel=channel,
    )
    verify_source_recording_integrity(rec)
    with _annotations_lock(store, case, recording):
        rec = store.load_recording(case, recording)
        _check_fingerprint(rec, expected_fingerprint)
        doc = _read_store_doc(store, case, recording)
        bucket = _snapshot_bucket(doc, rec.fingerprint)
        _check_revision(bucket, expected_revision)
        now = utc_now()
        item = {
            "id": f"ann_{secrets.token_hex(6)}",
            "recording": recording,
            "recording_fingerprint": rec.fingerprint,
            **fields,
            "source": "local_annotation",
            "created_at": now,
            "updated_at": now,
        }
        items = [*bucket["items"], item]
        next_bucket = _write_bucket(store, case, recording, rec, doc, items, bucket["revision"])
    return _payload(case, recording, rec, next_bucket, annotation=item)


def update_review_annotation(
    store: WorkbenchStore,
    case: str,
    recording: str,
    annotation_id: Any,
    *,
    onset: Any,
    duration: Any = 0.0,
    trial_type: Any,
    channel: Any = None,
    expected_fingerprint: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    case, recording, rec = _validate_target(store, case, recording)
    _check_fingerprint(rec, expected_fingerprint)
    if not isinstance(annotation_id, str) or not annotation_id.strip():
        _reject("Provide an annotation ID to update.")
    fields = _validate_annotation_fields(
        rec,
        onset=onset,
        duration=duration,
        trial_type=trial_type,
        channel=channel,
    )
    verify_source_recording_integrity(rec)
    with _annotations_lock(store, case, recording):
        rec = store.load_recording(case, recording)
        _check_fingerprint(rec, expected_fingerprint)
        doc = _read_store_doc(store, case, recording)
        bucket = _snapshot_bucket(doc, rec.fingerprint)
        _check_revision(bucket, expected_revision)
        updated: dict[str, Any] | None = None
        new_items: list[dict[str, Any]] = []
        now = utc_now()
        for existing in bucket["items"]:
            if existing.get("id") == annotation_id:
                updated = {
                    **existing,
                    **fields,
                    "updated_at": now,
                }
                new_items.append(updated)
            else:
                new_items.append(existing)
        if updated is None:
            raise ToolkitError("annotation_not_found", f"Annotation {annotation_id!r} not found in {recording!r}.")
        next_bucket = _write_bucket(store, case, recording, rec, doc, new_items, bucket["revision"])
    return _payload(case, recording, rec, next_bucket, annotation=updated)


def delete_review_annotation(
    store: WorkbenchStore,
    case: str,
    recording: str,
    annotation_id: Any,
    *,
    expected_fingerprint: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    case, recording, rec = _validate_target(store, case, recording)
    _check_fingerprint(rec, expected_fingerprint)
    if not isinstance(annotation_id, str) or not annotation_id.strip():
        _reject("Provide an annotation ID to delete.")
    verify_source_recording_integrity(rec)
    with _annotations_lock(store, case, recording):
        rec = store.load_recording(case, recording)
        _check_fingerprint(rec, expected_fingerprint)
        doc = _read_store_doc(store, case, recording)
        bucket = _snapshot_bucket(doc, rec.fingerprint)
        _check_revision(bucket, expected_revision)
        kept = [item for item in bucket["items"] if item.get("id") != annotation_id]
        if len(kept) == len(bucket["items"]):
            raise ToolkitError("annotation_not_found", f"Annotation {annotation_id!r} not found in {recording!r}.")
        next_bucket = _write_bucket(store, case, recording, rec, doc, kept, bucket["revision"])
    return _payload(case, recording, rec, next_bucket, deleted_id=annotation_id)


def import_review_annotations_tsv(
    store: WorkbenchStore,
    case: str,
    recording: str,
    tsv_text: Any,
    *,
    expected_fingerprint: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Import a BIDS-style events.tsv atomically (no partial import; repeat import idempotent)."""
    case, recording, rec = _validate_target(store, case, recording)
    _check_fingerprint(rec, expected_fingerprint)
    parsed = parse_events_tsv(rec, tsv_text)
    verify_source_recording_integrity(rec)
    with _annotations_lock(store, case, recording):
        rec = store.load_recording(case, recording)
        _check_fingerprint(rec, expected_fingerprint)
        # Re-validate against locked recording spec in case it changed before lock acquisition.
        parsed = parse_events_tsv(rec, tsv_text)
        doc = _read_store_doc(store, case, recording)
        bucket = _snapshot_bucket(doc, rec.fingerprint)
        _check_revision(bucket, expected_revision)

        seen = {
            _annotation_key(a["onset"], a["duration"], a["trial_type"], a.get("channel"))
            for a in bucket["items"]
        }
        now = utc_now()
        added: list[dict[str, Any]] = []
        skipped_duplicates = 0
        for row in parsed:
            key = _annotation_key(row["onset"], row["duration"], row["trial_type"], row.get("channel"))
            if key in seen:
                skipped_duplicates += 1
                continue
            seen.add(key)
            added.append({
                "id": f"ann_{secrets.token_hex(6)}",
                "recording": recording,
                "recording_fingerprint": rec.fingerprint,
                **row,
                "source": "imported_tsv",
                "created_at": now,
                "updated_at": now,
            })
        if added:
            next_bucket = _write_bucket(
                store, case, recording, rec, doc, [*bucket["items"], *added], bucket["revision"]
            )
        else:
            next_bucket = bucket
    return _payload(
        case,
        recording,
        rec,
        next_bucket,
        imported=len(added),
        skipped_duplicates=skipped_duplicates,
        total=len(next_bucket["items"]),
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def export_review_annotations_tsv(
    store: WorkbenchStore,
    case: str,
    recording: str,
    *,
    include_source_markers: bool = False,
    expected_fingerprint: str | None = None,
    write_export_file: bool = True,
) -> dict[str, Any]:
    """Export recording-scoped local annotations as a BIDS-style events.tsv."""
    case, recording, rec = _validate_target(store, case, recording)
    _check_fingerprint(rec, expected_fingerprint)
    with _annotations_lock(store, case, recording):
        doc = _read_store_doc(store, case, recording)
        bucket = _snapshot_bucket(doc, rec.fingerprint)
    rows = list(bucket["items"])
    if include_source_markers:
        rows.extend(_source_markers_payload(rec))
    tsv_text = format_events_tsv(rows)
    filename = f"{sanitize_slug(recording)}_review_annotations_events.tsv"
    tsv_path: str | None = None
    if write_export_file:
        out_path = store.case_dir(case) / "exports" / filename
        _atomic_write_text(out_path, tsv_text)
        tsv_path = str(out_path)
    return {
        "case": case,
        "recording": recording,
        "recording_fingerprint": rec.fingerprint,
        "filename": filename,
        "count": len(rows),
        "tsv_text": tsv_text,
        "tsv_path": tsv_path,
    }
