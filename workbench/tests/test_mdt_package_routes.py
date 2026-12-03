"""Offline MDT export from CLI, MCP, HTTP and the rendered Case Sheet."""

import asyncio
import io
import json
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

from brainlens import mcp_server
from brainlens.cli import main
from brainlens.workbench_http import WorkbenchHTTPServer
from mcp.shared.memory import create_connected_server_and_client_session
from test_browser_cdp import _reader_wait, reader_cdp
from test_mdt_package import CASE, RECS, _links, reviewed

__all__ = ["reader_cdp", "reviewed"]


def test_cli_and_mcp_default_and_local_modes(reviewed, monkeypatch, capsys):
    store, _ = reviewed
    monkeypatch.setattr(mcp_server, "_WORKSPACE_ROOT", store.root)
    cmd = ["--workspace", str(store.root), "export-package", CASE, "--max-cards", "0"]
    assert main(cmd + ["--pseudonym", "P003", "--workbench-port", "6060"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (
        out["deidentified"]
        and Path(out["package_path"]).name == "P003_baseline_mdt_package.shared.zip"
    )
    with ZipFile(out["package_path"]) as z:
        assert b"127.0.0.1:6060" in z.read("index.html")
    assert main(cmd + ["--identified-local"]) == 0
    local = json.loads(capsys.readouterr().out)
    assert not local["deidentified"] and local["package_path"].endswith(".local.zip")

    async def call():
        async with create_connected_server_and_client_session(mcp_server.mcp) as client:
            tool = next(
                t
                for t in (await client.list_tools()).tools
                if t.name == "export_or_protocol"
            )
            assert (
                "export_mdt_package" in tool.inputSchema["properties"]["action"]["enum"]
            )
            result = await client.call_tool(
                "export_or_protocol",
                {"action": "export_mdt_package", "case": CASE, "max_cards": 0},
            )
            assert not result.isError
            return json.loads(result.content[0].text)

    via_mcp = asyncio.run(call())
    assert via_mcp["case"] == "shared" and via_mcp["deidentified"]
    with ZipFile(via_mcp["package_path"]) as z:
        assert z.testzip() is None


def test_authenticated_http_zip_download_and_user_activated_redirect(reviewed):
    store, _ = reviewed
    server = WorkbenchHTTPServer(store.root)
    server.start()

    def request(method, url, body=None, *, authorized=True):
        con = HTTPConnection("127.0.0.1", server.port, timeout=10)
        try:
            headers = {"Content-Type": "application/json"}
            if authorized:
                headers["X-BrainLens-Token"] = server.auth_token
            con.request(
                method, url, None if body is None else json.dumps(body), headers
            )
            res = con.getresponse()
            return res.status, res.headers, res.read()
        finally:
            con.close()

    try:
        args = {"case": CASE, "pseudonym": "P099", "max_cards": 1}
        assert request("POST", "/api/export-package", args, authorized=False)[0] in (
            401,
            403,
        )
        assert request("POST", "/api/export-package", {**args, "blind_for": "Reader"})[
            0
        ] in (400, 403)
        status, _, raw = request("POST", "/api/export-package", args)
        assert status == 202, raw
        job = json.loads(raw)
        deadline = time.monotonic() + 20
        while job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.05)
            _, _, data = request("GET", f"/api/jobs/{job['job_id']}")
            job = json.loads(data)
        assert job["status"] == "complete", job
        result = job["result"]
        status, headers, payload = request("GET", result["download_url"])
        assert status == 200 and result["deidentified"]
        assert (
            headers.get_content_type() == "application/zip"
            and headers.get_content_disposition() == "attachment"
        )
        assert headers.get_filename() == Path(result["package_path"]).name
        with ZipFile(io.BytesIO(payload)) as z:
            sheet = z.read("index.html").decode()
            assert _links(sheet) and f"127.0.0.1:{server.port}" in sheet
        token = _links(sheet)[0]["token"][0]
        status, headers, _ = request(
            "GET", f"/api/mdt-package-source?token={token}&item=1", authorized=False
        )
        assert status == 303 and headers["Referrer-Policy"] == "no-referrer"
        dest = urlsplit(headers["Location"])
        assert not dest.netloc and dest.path == "/"
        query = parse_qs(dest.query)
        assert (
            query["case"] == [CASE]
            and query["recording"] == [RECS[1]]
            and query["source_only"] == ["1"]
        )
        assert (
            request("GET", f"/api/mdt-package-source?token={token}&item=300")[0] == 404
        )
    finally:
        server.stop()


def test_browser_package_button_offline_snapshot_and_reader_jump(
    reviewed, reader_cdp, tmp_path
):
    store, _ = reviewed
    cdp = reader_cdp
    server = WorkbenchHTTPServer(store.root)
    origin = server.start().rstrip("/")
    try:
        cdp.send(
            "Page.navigate",
            {"url": f"{origin}/?case={CASE}&recording={RECS[0]}&view=sheet"},
        )
        _reader_wait(
            cdp,
            "document.querySelector('#exportPackageBtn') && document.querySelector('#sheetFrame')?.src",
        )
        cdp.eval("document.getElementById('exportPackageBtn').click()")
        url = _reader_wait(
            cdp, "document.querySelector('#exportDownloads a[href$=\".zip\"]')?.href"
        )
        assert url.endswith("shared_baseline_mdt_package.shared.zip")
        package = store.case_dir(CASE) / "exports" / url.split("/")[-1]
        folder = tmp_path / "unpacked"
        with ZipFile(package) as archive:
            archive.extractall(folder)
        cdp.send("Page.navigate", {"url": (folder / "index.html").as_uri()})
        _reader_wait(
            cdp,
            "document.location.protocol === 'file:' && document.querySelector('img')?.naturalWidth > 0",
        )
        assert cdp.eval("document.querySelectorAll('script').length") == 0
        assert cdp.eval(
            "performance.getEntriesByType('resource').every(x => !/^https?:/.test(x.name))"
        )
        source = cdp.eval(
            "document.querySelectorAll('a[href*=\"/api/mdt-package-source\"]')[1].href"
        )
        cdp.send("Page.navigate", {"url": source})
        query = _reader_wait(
            cdp,
            """(() => {
          const urls = performance.getEntriesByType('resource').map(e => new URL(e.name));
          const u = urls.find(x => x.pathname === '/api/triad' && x.searchParams.get('source_only') === '1'
                  && x.searchParams.has('center_seconds'));
          return u?.search;
        })()""",
        )
        params = parse_qs(query.lstrip("?"))
        assert params["recording"] == [RECS[1]] and params["channel"] == ["LA1"]
        assert float(params["center_seconds"][0]) == 1.375 and cdp.eval(
            "!document.getElementById('sourceNavigation').hidden"
        )
    finally:
        server.stop()
