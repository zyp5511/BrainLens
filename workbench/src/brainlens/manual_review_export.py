"""Source-bound Reader interval opinions shared by the run's BIDS and EDF exports."""

from .case_sheet import _reviewed_intervals
from .models import ToolkitError
from .storage import run_analysis_signature


def manual_review_rows(store, case, rec, run, bundle, *, only_confirmed, deidentify):
    judgments = store.load_judgments(case)
    if not any(j.get("kind") == "manual_event" and j.get("recording") == rec.slug for j in judgments):
        return []
    ctx = store.case_judgment_binding_context(case)
    signature = bundle["meta"].get("analysis_signature") or run_analysis_signature(bundle)
    if (ctx["rec_fps"].get(rec.slug) != rec.fingerprint
            or ctx["run_asigs"].get((rec.slug, run)) != signature):
        raise ToolkitError("run_recording_mismatch", "The recording or analysis changed during export. Retry the export.")

    # Keep the original WAL indices for the superseded-generation checks in the report reader.
    source_rows = []
    for index, row in enumerate(judgments):
        row_run = row.get("run_name")
        if (row.get("kind") != "manual_event" or row.get("recording") != rec.slug or not row.get("role")
                or (row_run and (row_run != run or row.get("analysis_signature") != signature
                                  or not store.judgment_matches_active_state(row, index, ctx, default_run=run)))):
            row = {}
        source_rows.append(row)

    intervals = _reviewed_intervals(store, source_rows, ctx, run, case)
    reviews = []
    readers = {}
    for number, interval in enumerate(intervals, 1):
        start, end = interval["interval_seconds"]
        for opinion in interval["opinions"]:
            role, author, verdict = opinion["role"], opinion["author"], opinion["verdict"]
            if only_confirmed and (role != "clinician" or verdict != "confirm"):
                continue
            reader_id = readers.setdefault((role, author), f"R{len(readers) + 1}")
            reviews.append({
                "event_id": f"manual_{number}", "onset": start, "duration": end - start,
                "channel": interval["channel"], "channel_space": interval["channel_space"],
                "reference": interval["reference"], "reader_id": reader_id,
                "reader": reader_id if deidentify else author, "reader_role": role, "review_verdict": verdict,
                "trial_type": "reviewed_morphology" if opinion["matches"] else "manual_interval",
            })
    return sorted(reviews, key=lambda row: row["onset"])
