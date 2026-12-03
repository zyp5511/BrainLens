"""Persist independently reviewed waveform intervals in the existing case judgment history."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

from .io_integrity import verify_source_recording_integrity
from .models import ToolkitError, canonical_digest, utc_now
from .morphology import _lead
from .storage import sanitize_slug


def _reject(message):
    raise ToolkitError("invalid_manual_event", message)


def _text(value, limit=256):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit


def _append_batch(path, rows):
    """Publish the complete selection atomically while holding the case and WAL locks."""
    with NamedTemporaryFile(dir=path.parent, prefix=".manual-events-", delete=False) as out:
        tmp = Path(out.name)
        try:
            if path.exists():
                with path.open("rb") as old:
                    shutil.copyfileobj(old, out)
                    if old.tell():
                        old.seek(-1, os.SEEK_END)
                        if old.read(1) != b"\n":
                            out.write(b"\n")
            for row in rows:
                out.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _matched_candidate(case, item, jobs):
    job_id = item.get("job_id")
    job = jobs.get(job_id) if _text(job_id) else None
    result = (job or {}).get("result") or {}
    if (not job or job["kind"] != "similar_waveforms" or job["status"] != "complete"
            or result.get("case") != case):
        _reject("Search again to review a candidate from this case.")
    match = next((r for r in result["candidates"] if r["id"] == item.get("candidate_id")), None)
    fields = ("recording", "recording_fingerprint", "channel", "channel_id", "reference",
              "channel_space", "run_name", "analysis_signature", "start_seconds", "end_seconds", "score")
    if not match or any(item.get(k) != match.get(k) for k in fields):
        _reject("The submitted candidate differs from the completed waveform search.")
    return {"morphology_candidate_id": match["id"], "morphology_score": match["score"],
            "morphology_job_id": job_id,
            "morphology_template": {k: v for k, v in result["template"].items() if k != "preview_uv"}}


def save_manual_events(store, case, items, *, jobs):
    if not _text(case) or sanitize_slug(case) != case or not store.has_case(case):
        raise ToolkitError("case_not_found", "Select a registered case.")
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        _reject("Select between one and 100 intervals to review.")
    cdir = store.case_dir(case)
    with FileLock(str(cdir / ".case.lock")), FileLock(str(cdir / ".judgments.lock")):
        existing = store.load_judgments(case)
        by_operation = {row["operation_id"]: row for row in existing if row.get("operation_id")}
        next_seq = max([len(existing), *(int(row["id"][4:]) for row in existing
                         if str(row.get("id", "")).startswith("jdg_") and str(row["id"])[4:].isdigit())])
        added, response = [], []
        leads, verified = {}, set()
        recordings = set(store.list_recordings(case))

        def checked_source(fields):
            recording, run_name, channel_name = (fields.get(k) for k in ("recording", "run_name", "channel"))
            if not _text(recording) or recording not in recordings or not _text(channel_name):
                _reject("Select a channel in a recording registered to this case.")
            if run_name is not None and (not _text(run_name) or sanitize_slug(run_name) != run_name
                                         or not store.has_run(case, recording, run_name)):
                _reject("Select a saved analysis montage.")
            key = (recording, run_name, channel_name)
            if key not in leads:
                leads[key] = _lead(store, case, recording, channel_name, run_name)
            lead = leads[key]
            if fields.get("recording_fingerprint") != lead.rec.fingerprint or fields.get("analysis_signature") != lead.signature:
                raise ToolkitError("run_recording_mismatch", "Reload the recording and its current analysis montage.")
            if (fields.get("channel_id") != lead.ch.id or channel_name != lead.ch.name
                    or fields.get("channel_space") != lead.space or fields.get("reference") != lead.reference):
                _reject("The channel or reference differs from the saved waveform source.")
            if recording not in verified:
                verify_source_recording_integrity(lead.rec)
                verified.add(recording)
            return lead

        for item in items:
            if not isinstance(item, dict) or "blind_for" in item:
                _reject("Select a review interval outside of blinded review.")
            op = item.get("operation_id")
            if not _text(op):
                _reject("Each reviewed interval requires its own operation ID.")
            try:
                digest = canonical_digest(item)
            except (TypeError, ValueError):
                _reject("Review fields must be finite JSON values.")
            if op in by_operation:
                prev = by_operation[op]
                if prev.get("manual_request_digest") != digest:
                    raise ToolkitError("operation_conflict", "This operation ID identifies a different review.")
                response.append(prev)
                continue
            rec, run, channel = (item.get(k) for k in ("recording", "run_name", "channel"))
            verdict, actor, role = (item.get(k) for k in ("verdict", "author", "role"))
            if (verdict not in ("confirm", "artifact", "uncertain") or not _text(actor)
                    or role not in ("clinician", "researcher", "engineering_rehearsal", "agent")):
                _reject("Specify the reviewer, role and interval judgment.")
            source = item.get("source")
            if source == "morphology_search":
                provenance = _matched_candidate(case, item, jobs)
                checked_source(provenance["morphology_template"])
            elif source == "manual_selection" and all(item.get(k) is None for k in ("job_id", "candidate_id", "score")):
                provenance = {}
            else:
                _reject("Specify a manual selection or a completed search candidate.")
            lead = checked_source(item)
            start, end = item.get("start_seconds"), item.get("end_seconds")
            if (not all(type(v) in (float, int) and math.isfinite(v) for v in (start, end))
                    or not 0 <= start < end <= lead.rec.duration):
                _reject("Choose a finite interval within the recording.")
            spans = lead.rec.time_slices(start, end)
            if (len(spans) != 1 or start < spans[0][0].onset_seconds or
                    end > spans[0][0].time_at(spans[0][0].stop_sample, lead.rec.sfreq)):
                _reject("The interval crosses a recording gap.")
            _, a, b = spans[0]
            if not any(w.start <= a and b <= w.stop for w in lead.windows):
                _reject("The interval lies outside the available montage.")
            next_seq += 1
            row = {"id": f"jdg_{next_seq:04d}", "case": case, "kind": "manual_event", "created_at": utc_now(),
                   "operation_id": op, "manual_request_digest": digest, "recording": rec,
                   "recording_fingerprint": lead.rec.fingerprint, "channel": channel, "channel_id": lead.ch.id,
                   "channel_space": lead.space, "reference": lead.reference,
                   "binding": "run" if lead.space == "run_derived" else "recording",
                   "run_name": run, "analysis_signature": lead.signature, "interval_seconds": [start, end],
                   "role": role, "author": actor.strip(), "verdict": verdict, "source": source, **provenance}
            by_operation[op] = row
            added.append(row)
            response.append(row)
        if added:
            _append_batch(store.judgments_path(case), added)
    return {"case": case, "created": len(added), "items": response}
