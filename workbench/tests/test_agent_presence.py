"""Live HTTP tests for Reader agent presence (/api/agent-presence) and wait tracking."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from brainlens.workbench_http import WorkbenchHTTPServer


@pytest.fixture()
def live_server(tmp_path: Path):
    srv = WorkbenchHTTPServer(workspace_dir=tmp_path / "ws", port=0)
    srv.store.save_case("CaseA", {"recordings": []})
    srv.store.save_case("CaseB", {"recordings": []})
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


def _http_json(
    srv: WorkbenchHTTPServer,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(srv.url.rstrip("/") + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        return err.code, json.loads(raw) if raw else {}


def _wait_until(predicate, *, timeout: float = 4.0, step: float = 0.03) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(step)
    assert predicate(), "Condition was not met before timeout"


def _open_sse_collector(srv: WorkbenchHTTPServer) -> tuple[list[tuple[str, dict[str, Any]]], threading.Event, Any]:
    events: list[tuple[str, dict[str, Any]]] = []
    ready = threading.Event()
    stop = threading.Event()
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=15.0)

    def _run() -> None:
        try:
            conn.request("GET", "/api/events")
            resp = conn.getresponse()
            ev_name = ""
            while not stop.is_set():
                raw = resp.fp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload_s = line.split(":", 1)[1].strip()
                    try:
                        payload = json.loads(payload_s)
                    except Exception:
                        payload = {}
                    if ev_name == "ready":
                        ready.set()
                    elif ev_name:
                        events.append((ev_name, payload))
        except Exception:
            pass

    thr = threading.Thread(target=_run, daemon=True)
    thr.start()
    assert ready.wait(timeout=4.0), "SSE stream did not become ready"

    def _close() -> None:
        stop.set()
        try:
            if conn.sock is not None:
                conn.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
        thr.join(timeout=2.0)

    return events, stop, _close


def _open_raw_wait(srv: WorkbenchHTTPServer, path: str, *, token: str | None) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", srv.port), timeout=5.0)
    lines = [
        f"GET {path} HTTP/1.1",
        f"Host: 127.0.0.1:{srv.port}",
    ]
    if token is not None:
        lines.append(f"X-BrainLens-Token: {token}")
    lines.append("Connection: close")
    lines.append("")
    lines.append("")
    sock.sendall("\r\n".join(lines).encode("ascii"))
    return sock


def test_idle_validation_and_non_listening_reads(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    # Missing / blank / unknown / traversal case must be rejected
    assert _http_json(srv, "/api/agent-presence")[0] == 400
    assert _http_json(srv, "/api/agent-presence?case=")[0] == 400
    assert _http_json(srv, "/api/agent-presence?case=%20")[0] == 400
    assert _http_json(srv, "/api/agent-presence?case=UnknownCase")[0] == 404
    assert _http_json(srv, "/api/agent-presence?case=../CaseA")[0] == 404

    # Open browser SSE and perform passive reads: none of these may count as listening
    events, _, close_sse = _open_sse_collector(srv)
    try:
        assert _http_json(srv, "/api/health")[0] == 200
        assert _http_json(srv, "/api/ui-state")[0] == 200
        assert _http_json(srv, "/api/report-actions?case=CaseA")[0] == 200

        code, body = _http_json(srv, "/api/agent-presence?case=CaseA")
        assert code == 200
        assert body == {
            "case": "CaseA",
            "workspace_id": srv.store.workspace_id,
            "listening": False,
            "pending_count": 0,
            "claimed_count": 0,
        }
        assert list(body.keys()) == ["case", "workspace_id", "listening", "pending_count", "claimed_count"]
        assert not any(ev == "agent_presence" for ev, _ in events)
    finally:
        close_sse()


def test_case_scoped_wait_open_and_sse_invalidation(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    events, _, close_sse = _open_sse_collector(srv)
    try:
        sock = _open_raw_wait(
            srv,
            "/api/report-actions/wait?case=CaseA&claim=1&timeout=30&consumer=agent_a",
            token=srv.auth_token,
        )
        try:
            _wait_until(lambda: _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is True)
            _, pres_a = _http_json(srv, "/api/agent-presence?case=CaseA")
            _, pres_b = _http_json(srv, "/api/agent-presence?case=CaseB")
            assert pres_a == {
                "case": "CaseA",
                "workspace_id": srv.store.workspace_id,
                "listening": True,
                "pending_count": 0,
                "claimed_count": 0,
            }
            assert pres_b["listening"] is False

            _wait_until(lambda: any(ev == "agent_presence" for ev, _ in events))
            presence_evts = [(ev, pl) for ev, pl in events if ev == "agent_presence"]
            assert len(presence_evts) >= 1
            assert presence_evts[0][1] == {}
            assert not any(ev == "ui_state" for ev, _ in events)
        finally:
            sock.close()

        # Abrupt close stops counting promptly without waiting 30s
        t0 = time.monotonic()
        _wait_until(lambda: _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False, timeout=2.5)
        assert time.monotonic() - t0 < 2.5
        _wait_until(lambda: sum(1 for ev, _ in events if ev == "agent_presence") >= 2)
    finally:
        close_sse()


def test_abrupt_disconnect_emits_close_sse_without_presence_poll(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    events, _, close_sse = _open_sse_collector(srv)
    try:
        sock = _open_raw_wait(
            srv,
            "/api/report-actions/wait?case=CaseA&claim=1&timeout=120&consumer=abrupt_agent",
            token=srv.auth_token,
        )
        _wait_until(lambda: sum(1 for ev, _ in events if ev == "agent_presence") >= 1)
        t0 = time.monotonic()
        sock.close()
        # Even without calling /api/agent-presence, the waiter's <=1s cycle detects EOF and publishes close SSE
        _wait_until(lambda: sum(1 for ev, _ in events if ev == "agent_presence") >= 2, timeout=3.0)
        assert time.monotonic() - t0 < 3.0
        assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False
    finally:
        close_sse()


def test_same_case_concurrency_and_one_leaves(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    wait_res: dict[str, tuple[int, dict[str, Any]]] = {}

    def _run_wait(key: str, timeout_s: float, consumer: str) -> None:
        wait_res[key] = _http_json(
            srv,
            f"/api/report-actions/wait?case=CaseA&claim=1&timeout={timeout_s}&consumer={consumer}",
            headers={"X-BrainLens-Token": srv.auth_token},
            timeout=timeout_s + 5.0,
        )

    t_short = threading.Thread(target=_run_wait, args=("short", 0.6, "agent_1"), daemon=True)
    t_long = threading.Thread(target=_run_wait, args=("long", 1.8, "agent_2"), daemon=True)
    t_short.start()
    t_long.start()

    _wait_until(lambda: _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is True)
    assert _http_json(srv, "/api/agent-presence?case=CaseB")[1]["listening"] is False

    # Short waiter finishes first; CaseA must remain listening because long waiter is still open
    t_short.join(timeout=3.0)
    assert not t_short.is_alive()
    assert wait_res["short"][0] == 200 and wait_res["short"][1]["timed_out"] is True
    assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is True

    # Once second waiter also expires, CaseA must return to idle
    t_long.join(timeout=4.0)
    assert not t_long.is_alive()
    assert wait_res["long"][0] == 200 and wait_res["long"][1]["timed_out"] is True
    assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False


def test_global_wait_covers_all_cases_until_expiry(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    box: dict[str, Any] = {}

    def _global_wait() -> None:
        box["res"] = _http_json(
            srv,
            "/api/report-actions/wait?claim=1&timeout=0.9&consumer=workspace_agent",
            headers={"X-BrainLens-Token": srv.auth_token},
            timeout=5.0,
        )

    thr = threading.Thread(target=_global_wait, daemon=True)
    thr.start()

    _wait_until(lambda: _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is True)
    assert _http_json(srv, "/api/agent-presence?case=CaseB")[1]["listening"] is True

    thr.join(timeout=3.0)
    assert not thr.is_alive()
    assert box["res"][0] == 200 and box["res"][1]["timed_out"] is True
    assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False
    assert _http_json(srv, "/api/agent-presence?case=CaseB")[1]["listening"] is False


def test_completion_claimed_count_not_listening_and_no_payload_leakage(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    auth = {"X-BrainLens-Token": srv.auth_token}

    # Queue one pending note on CaseA (non-trigger) and one ask_agent on CaseB
    c1, a1 = _http_json(
        srv,
        "/api/report-action",
        method="POST",
        headers=auth,
        body={
            "case": "CaseA",
            "action": "annotate",
            "comment": "SECRET_CASE_A_NOTE",
            "author": "DrSecret",
            "trigger_agent": False,
        },
    )
    assert c1 == 200 and a1["ok"] is True

    c2, a2 = _http_json(
        srv,
        "/api/report-action",
        method="POST",
        headers=auth,
        body={
            "case": "CaseB",
            "action": "ask_agent",
            "comment": "SECRET_CASE_B_ASK",
            "trigger_agent": True,
        },
    )
    assert c2 == 200 and a2["ok"] is True

    code, pres_a = _http_json(srv, "/api/agent-presence?case=CaseA")
    assert code == 200
    assert pres_a["listening"] is False
    assert pres_a["pending_count"] == 1
    assert pres_a["claimed_count"] == 0
    raw = json.dumps(pres_a)
    for sensitive in ("SECRET_CASE_A_NOTE", "SECRET_CASE_B_ASK", "DrSecret", a1["action"]["id"], a2["action"]["id"]):
        assert sensitive not in raw

    # Start trigger_only wait on CaseA -> stays open listening until trigger arrives
    box: dict[str, Any] = {}

    def _wait_trigger() -> None:
        box["res"] = _http_json(
            srv,
            "/api/report-actions/wait?case=CaseA&claim=1&trigger_only=1&timeout=8&consumer=agent_worker",
            headers=auth,
            timeout=12.0,
        )

    wt = threading.Thread(target=_wait_trigger, daemon=True)
    wt.start()
    _wait_until(lambda: _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is True)
    assert _http_json(srv, "/api/agent-presence?case=CaseB")[1]["listening"] is False

    # Post trigger on CaseA -> waiter wakes, claims both CaseA actions, and closes wait
    c3, a3 = _http_json(
        srv,
        "/api/report-action",
        method="POST",
        headers=auth,
        body={
            "case": "CaseA",
            "action": "ask_agent",
            "comment": "Please inspect HFO cluster",
            "trigger_agent": True,
        },
    )
    assert c3 == 200 and a3["ok"] is True
    wt.join(timeout=4.0)
    assert not wt.is_alive()
    w_code, w_body = box["res"]
    assert w_code == 200 and w_body["woke"] is True
    assert len(w_body["claimed_ids"]) == 2

    # Claimed work is tracked strictly via claimed_count, NOT labeled as listening
    _, after_claim_a = _http_json(srv, "/api/agent-presence?case=CaseA")
    assert after_claim_a == {
        "case": "CaseA",
        "workspace_id": srv.store.workspace_id,
        "listening": False,
        "pending_count": 0,
        "claimed_count": 2,
    }
    assert "agent_worker" not in json.dumps(after_claim_a)

    # CaseB counts remain isolated
    _, after_claim_b = _http_json(srv, "/api/agent-presence?case=CaseB")
    assert after_claim_b["pending_count"] == 1
    assert after_claim_b["claimed_count"] == 0
    assert after_claim_b["listening"] is False

    # Resolving CaseA actions clears claimed_count
    rc, _ = _http_json(
        srv,
        "/api/report-actions/resolve",
        method="POST",
        headers=auth,
        body={"case": "CaseA", "action_ids": w_body["claimed_ids"], "agent_reply": "Done"},
    )
    assert rc == 200
    _, after_resolve_a = _http_json(srv, "/api/agent-presence?case=CaseA")
    assert after_resolve_a["listening"] is False
    assert after_resolve_a["pending_count"] == 0
    assert after_resolve_a["claimed_count"] == 0


def test_blind_for_exclusion(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    sock = _open_raw_wait(
        srv,
        "/api/report-actions/wait?case=CaseA&claim=1&timeout=20",
        token=srv.auth_token,
    )
    try:
        _wait_until(lambda: _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is True)
        c_blind, b_blind = _http_json(srv, "/api/agent-presence?case=CaseA&blind_for=Alice")
        assert c_blind == 403
        assert b_blind["error"]["code"] == "blinded_review"

        c_empty, b_empty = _http_json(srv, "/api/agent-presence?case=CaseA&blind_for=")
        assert c_empty == 400
        assert b_empty["error"]["code"] == "missing_reader"
    finally:
        sock.close()


def test_token_and_claim_distinction(live_server: WorkbenchHTTPServer) -> None:
    srv = live_server
    events, _, close_sse = _open_sse_collector(srv)
    try:
        # 1) claim=1 without token -> 401, not listening
        c_no_tok, _ = _http_json(srv, "/api/report-actions/wait?case=CaseA&claim=1&timeout=1")
        assert c_no_tok == 401
        assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False

        # 2) claim=1 with wrong token -> 401, not listening
        c_bad_tok, _ = _http_json(
            srv,
            "/api/report-actions/wait?case=CaseA&claim=1&timeout=1",
            headers={"X-BrainLens-Token": "wrong-token"},
        )
        assert c_bad_tok == 401
        assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False

        # 3) Passive wait with valid token but claim=0 -> must NOT count as listening
        passive_tok_res: dict[str, Any] = {}

        def _passive_with_token() -> None:
            passive_tok_res["res"] = _http_json(
                srv,
                "/api/report-actions/wait?case=CaseA&claim=0&timeout=1.2",
                headers={"X-BrainLens-Token": srv.auth_token},
                timeout=5.0,
            )

        # 4) Passive wait without token and without claim -> must NOT count as listening
        passive_plain_res: dict[str, Any] = {}

        def _passive_plain() -> None:
            passive_plain_res["res"] = _http_json(
                srv,
                "/api/report-actions/wait?case=CaseA&timeout=1.2",
                timeout=5.0,
            )

        t1 = threading.Thread(target=_passive_with_token, daemon=True)
        t2 = threading.Thread(target=_passive_plain, daemon=True)
        t1.start()
        t2.start()

        # Sample presence repeatedly while both passive waits are open
        for _ in range(5):
            time.sleep(0.15)
            assert _http_json(srv, "/api/agent-presence?case=CaseA")[1]["listening"] is False

        t1.join(timeout=4.0)
        t2.join(timeout=4.0)
        assert passive_tok_res["res"][0] == 200 and passive_tok_res["res"][1]["timed_out"] is True
        assert passive_plain_res["res"][0] == 200 and passive_plain_res["res"][1]["timed_out"] is True
        assert not any(ev == "agent_presence" for ev, _ in events)
    finally:
        close_sse()
