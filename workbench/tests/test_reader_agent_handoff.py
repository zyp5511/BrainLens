import json
import re
from concurrent.futures import ThreadPoolExecutor

from test_browser_cdp import _reader_wait, reader_cdp  # noqa: F401 (fixture)
from test_release_gate import _write_fif_with_subject

from brainlens import mcp_server
from brainlens.io_readers import inspect_case
from brainlens.storage import WorkbenchStore


def test_exact_question_beyond_status_page_retains_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLENS_TRUST_DIR", str(tmp_path / "trust"))
    store = WorkbenchStore(tmp_path / "ws")
    monkeypatch.setattr(mcp_server, "_WORKSPACE_ROOT", store.root)
    native = "PVT143759"
    date = "2021-03-04"
    path = tmp_path / "session_raw.fif"
    _write_fif_with_subject(path, ["LA1", "LA2"], 256, 4, his_id=native)
    case = inspect_case(str(path), case_name=native, workspace_dir=store.root)["case"]
    for i in range(30):
        store.append_report_action({"case": case, "comment": f"Earlier question {i}"})
    recording, = store.list_recordings(case)
    target = store.append_report_action({
        "case": case, "recording": recording, "action": "ask_agent", "source": "waveform_reader",
        "channel": "LA1", "start_seconds": 1, "end_seconds": 2,
        "comment": f"Check {native} at {date}?", "role": "researcher",
    })

    default = mcp_server.open_workbench(action="status")["pending_report_actions"]
    assert len(default) == 30 and target["id"] not in {row["id"] for row in default}
    exact = mcp_server.open_workbench(action="status", action_ids=[target["id"]])
    assert exact["workspace_id"] == store.workspace_id
    row, = exact["pending_report_actions"]
    assert row["id"] == target["id"] and row["case_ref"] == target["case_ref"]
    assert (row["channel"], row["start_seconds"], row["end_seconds"]) == ("LA1", 1, 2)
    assert native not in json.dumps(row) and date not in json.dumps(row)


def test_workspace_binding_rejects_colliding_action_ids(tmp_path, monkeypatch):
    origin = WorkbenchStore(tmp_path / "origin")
    other = WorkbenchStore(tmp_path / "other")
    question = {"case": "Shared", "action": "ask_agent", "source": "admission_timeline"}
    first = origin.append_report_action({**question, "comment": "Origin question"})
    second = other.append_report_action({**question, "comment": "Different question"})
    assert first["id"] == second["id"]
    target = {"workspace_id": origin.workspace_id, "action_ids": [first["id"]]}

    monkeypatch.setattr(mcp_server, "_WORKSPACE_ROOT", other.root)
    # The opaque case reference is valid only in the originating workspace.
    lookup = mcp_server.open_workbench(action="status", case=first["case_ref"], **target)
    wrong_reply = mcp_server.open_workbench(action="resolve_actions", case="Shared",
                                            agent_reply="Wrong workspace", **target)
    for refused in (lookup, wrong_reply):
        assert refused["error"] and refused["code"] == "workspace_mismatch"
        assert "pending_report_actions" not in refused
    for store in (origin, other):
        row, = store.load_report_actions()["actions"]
        assert row["status"] == "pending" and not row["agent_reply"]

    monkeypatch.setattr(mcp_server, "_WORKSPACE_ROOT", origin.root)
    row, = mcp_server.open_workbench(action="status", **target)["pending_report_actions"]
    assert row["comment"] == "Origin question"
    reply = mcp_server.open_workbench(action="resolve_actions", case=first["case_ref"],
                                      agent_reply="Origin answer", **target)
    assert reply["resolved_ids"] == [first["id"]]
    saved, = origin.load_report_actions()["actions"]
    assert saved["status"] == "resolved" and saved["agent_reply"] == "Origin answer"
    untouched, = other.load_report_actions()["actions"]
    assert untouched["status"] == "pending" and not untouched["agent_reply"]


def test_reader_agent_presence_copy_and_reply(reader_cdp, tmp_path, monkeypatch):
    cdp = reader_cdp
    store = WorkbenchStore(tmp_path / "ws")
    monkeypatch.setattr(mcp_server, "_WORKSPACE_ROOT", store.root)
    badge = "document.querySelector('#agentSyncBadge').textContent.trim()"
    _reader_wait(cdp, f"{badge} === 'Agent idle'")
    with ThreadPoolExecutor(max_workers=1) as pool:
        listener = pool.submit(mcp_server.open_workbench, action="wait_action",
                               case="CaseA", wait_timeout=3, claim=True)
        _reader_wait(cdp, f"{badge} === 'Agent listening'")
        assert listener.result(timeout=8)["timed_out"]
    _reader_wait(cdp, f"{badge} === 'Agent idle'")

    question = "Which trace changed during this interval?"
    box = "document.querySelector('#readerAskAgent')"
    thread = f"{box}.querySelector('.ask-thread')"
    _reader_wait(cdp, f"{box}.querySelector('button[type=submit]:enabled')?.offsetWidth")
    cdp.eval(f"""(() => {{
        const form = {box}.querySelector('form');
        const input = form.querySelector('input[name=question]');
        input.value = {json.dumps(question)};
        input.dispatchEvent(new Event('input', {{bubbles: true}}));
        form.requestSubmit();
    }})()""")
    _reader_wait(cdp, f"{badge} === 'Queued · 1' && {thread}.innerText.includes({json.dumps(question)})")
    action, = store.load_report_actions(case_slug="CaseA")["actions"]
    # Capture the actual Copy button output without overwriting the host's system clipboard.
    cdp.eval("""Object.defineProperty(navigator, 'clipboard', {value: {
        writeText: async text => { window.copiedHandoff = text; }
    }}) && true""")
    for language in ("zh-CN", "en"):
        cdp.eval(f"window.brainlensI18n.setLanguage({json.dumps(language)})")
        cdp.eval(f"window.copiedHandoff = null; {thread}.querySelector('button').click()")
        copied = _reader_wait(cdp, "window.copiedHandoff")
        lookup, response = [json.loads(obj) for obj in re.findall(r"\{[^{}]+\}", copied)]
        assert (lookup["action"], response["action"]) == ("status", "resolve_actions")
        for params in (lookup, response):
            assert params["workspace_id"] == store.workspace_id and params["action_ids"] == [action["id"]]
        assert "workspace_mismatch" in copied and "CaseA" not in copied and question not in copied

    claimed = store.claim_report_actions("CaseA", [action["id"]], consumer="short-lived", lease_seconds=5)
    assert claimed["claimed_ids"] == [action["id"]]
    _reader_wait(cdp, f"{badge} === 'Claimed · 1' && !{thread}.querySelector('button')")
    _reader_wait(cdp, f"{badge} === 'Queued · 1' && !!{thread}.querySelector('button')")
    reply = "The saved interval is available for review."
    resolved = mcp_server.open_workbench(action="resolve_actions", case="CaseA",
                                         action_ids=[action["id"]], agent_reply=reply)
    assert resolved["resolved_ids"] == [action["id"]]
    _reader_wait(cdp, f"{thread}.innerText.includes({json.dumps(reply)})")
    cdp.eval("document.querySelector('#blindedToggle').click()")
    _reader_wait(cdp, f"{badge} === 'Blinded' && {box}.hidden")
    assert not cdp.eval(f"{thread}.textContent.includes({json.dumps(question)})")
