"""Preserve the template and score of an individual, manually reviewed match."""

import math

from .models import canonical_digest


def reviewed_match(case, row, wal_index, bindings):
    if (
        row.get("case") != case
        or row.get("kind") != "manual_event"
        or row.get("source") != "morphology_search"
        or not row.get("morphology_candidate_id")
        or row.get("verdict") not in {"confirm", "artifact", "uncertain"}
    ):
        return None
    template = row.get("morphology_template")
    score = row.get("morphology_score")
    if not isinstance(template, dict) or type(score) not in (int, float) or not -1 <= score <= 1:
        return None
    if template.get("case", case) != case:
        return None
    recording, channel, reference, space = (
        template.get(key) for key in ("recording", "channel", "reference", "channel_space")
    )
    fingerprint = template.get("recording_fingerprint")
    if not all(isinstance(s, str) and s for s in (recording, channel, reference, fingerprint)):
        return None
    if space not in {"acquired", "run_derived"}:
        return None
    a, b = template.get("start_seconds"), template.get("end_seconds")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (a, b)) or not 0 <= a < b:
        return None
    run = template.get("run_name")
    signature = template.get("analysis_signature")
    if (
        run is not None
        and (not isinstance(run, str) or not run)
        or signature is not None
        and (not isinstance(signature, str) or not signature)
        or bool(run) != bool(signature)
        or (space == "run_derived" and not run)
    ):
        return None
    registered = recording in bindings["rec_fps"]
    available = (
        registered
        and fingerprint == bindings["rec_fps"][recording]
        and wal_index >= bindings["rec_wal_floors"].get(recording, 0)
    )
    if run:
        key = (recording, run)
        available = (
            available
            and signature == bindings["run_asigs"].get(key)
            and wal_index >= bindings["run_wal_floors"].get(key, 0)
        )
    return {
        "review_index": wal_index,
        "score": score,
        "verdict": row["verdict"],
        "recording": recording if registered else None,
        "recording_fingerprint": fingerprint,
        "channel": channel,
        "reference": reference,
        "channel_space": space,
        "run_name": run,
        "analysis_signature": signature,
        "interval_seconds": [a, b],
        "available": available,
    }


def reviewed_match_digest(case, judgments, bindings):
    # Templates may belong to registered recordings without a primary analysis run.
    matches = [
        match
        for i, row in enumerate(judgments)
        if (match := reviewed_match(case, row, i, bindings)) is not None
    ]
    return canonical_digest(matches) if matches else None


def match_description(match, recording_labels):
    score = f"Pearson r = {match['score']:.6f}"
    recording = recording_labels.get(match["recording"])
    if not recording:
        return f"{match['verdict']} · {score} · Original template unavailable"
    a, b = match["interval_seconds"]
    reference = f"{match['reference']} · {match['channel_space']}"
    if match["run_name"]:
        reference += f" · run {match['run_name']}"
    detail = (
        f"{match['verdict']} · {score} · Template {recording} · {match['channel']} · "
        f"{a:.5f}–{b:.5f} s · {reference}"
    )
    return detail if match["available"] else detail + " · Original template unavailable"
