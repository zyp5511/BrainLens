import json

import pytest

from brainlens.models import ToolkitError
from brainlens.review_annotations import _read_store_doc, _snapshot_bucket
from brainlens.storage import WorkbenchStore


@pytest.mark.parametrize("contents", [
    {"version": 9, "case": "A", "recording": "R", "snapshots": {}},
    {"version": 1, "case": "A", "recording": "wrong", "snapshots": {}},
    {"version": 1, "case": "A", "recording": "R", "snapshots": {"old": {"items": {}, "revision": 3}}},
])
def test_unreadable_annotation_snapshot_is_preserved(tmp_path, contents):
    store = WorkbenchStore(tmp_path)
    path = store.recording_dir("A", "R") / "review_annotations.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contents), encoding="utf-8")
    saved = path.read_bytes()
    with pytest.raises(ToolkitError, match="saved annotation"):
        _snapshot_bucket(_read_store_doc(store, "A", "R"), "old")
    assert path.read_bytes() == saved
