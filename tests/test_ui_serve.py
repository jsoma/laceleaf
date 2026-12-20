"""Tests for Slice 3: CSV export, stdlib multipart upload, `ui.serve()`, `ActionRunner`, and `laceleaf-client.js`."""
from __future__ import annotations

import asyncio
import csv
import dataclasses
import io
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf import ui
from laceleaf.ui import ActionRunner, asgi_app, dispatch, handle_http, serve, wsgi_app

NODE = os.environ.get("NODE_BIN", "/usr/bin/node")
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path(
    os.environ.get(
        "PW_CHROMIUM_BIN",
        str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"),
    )
)
ASSETS_DIR = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"

needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="node not installed")
needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core, or chromium not available",
)


def _hdrs(resp: ui.Response) -> dict[str, str]:
    return {k.lower(): v for k, v in resp.headers}


def _build_multipart(
    fields: list[tuple[str, str | bytes, str | None, str | None]],
    boundary: str = "----LaceleafBoundary7MA4YWxkTrZu0gW",
) -> tuple[str, bytes]:
    """Build a valid RFC-7578 multipart/form-data payload."""
    chunks: list[bytes] = []
    b_bytes = boundary.encode("ascii")
    for name, value, filename, content_type in fields:
        chunks.append(b"--" + b_bytes + b"\r\n")
        disp = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        chunks.append((disp + "\r\n").encode("utf-8"))
        if content_type:
            chunks.append(f"Content-Type: {content_type}\r\n".encode("ascii"))
        chunks.append(b"\r\n")
        chunks.append(value.encode("utf-8") if isinstance(value, str) else value)
        chunks.append(b"\r\n")
    chunks.append(b"--" + b_bytes + b"--\r\n")
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as res:
            return res.status, {k.lower(): v for k, v in res.headers.items()}, res.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _parse_csv(raw: bytes) -> list[list[str]]:
    text = raw.decode("utf-8")
    return list(csv.reader(io.StringIO(text, newline="")))


# ---------------------------------------------------------------------------
# 1. CSV export tests
# ---------------------------------------------------------------------------


def test_csv_export_post_sql_escaping_types_and_csrf(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    b.add_table(
        "items",
        [
            {"id": 1, "name": 'Alpha, "quoted"', "note": "line1\nline2", "flag": True, "missing": None},
            {"id": 2, "name": "Beta", "note": "plain", "flag": False, "missing": "present"},
        ],
        key="id",
    )

    # POST /export with SQL + params + custom filename
    resp = dispatch(
        b,
        "POST",
        "/laceleaf/export",
        headers={"Content-Type": "application/json"},
        body=json.dumps(
            {
                "sql": 'SELECT id, name, note, flag, missing FROM "items" WHERE id >= ? ORDER BY id',
                "params": [1],
                "filename": "my_report",
            }
        ).encode("utf-8"),
    )
    assert resp is not None and resp.status == 200
    h = _hdrs(resp)
    assert h["content-type"] == "text/csv; charset=utf-8"
    assert h["content-disposition"] == 'attachment; filename="my_report.csv"'
    assert h["cache-control"] == "no-store"
    raw = resp.to_bytes()
    assert b"\r\n" in raw
    rows = _parse_csv(raw)
    assert rows == [
        ["id", "name", "note", "flag", "missing"],
        ["1", 'Alpha, "quoted"', "line1\nline2", "true", ""],
        ["2", "Beta", "plain", "false", "present"],
    ]

    # Dates, decimals, structs, lists
    r_types = dispatch(
        b,
        "POST",
        "/laceleaf/export",
        headers={"Content-Type": "application/json"},
        body=json.dumps(
            {
                "sql": (
                    "SELECT DATE '2025-03-14' AS d, 12.30::DECIMAL(10,2) AS amt, "
                    "struct_pack(k := 'v') AS obj, [1, 2] AS arr, NULL AS empty"
                )
            }
        ).encode("utf-8"),
    )
    assert r_types is not None and r_types.status == 200
    t_rows = _parse_csv(r_types.to_bytes())
    assert t_rows[0] == ["d", "amt", "obj", "arr", "empty"]
    assert t_rows[1] == ["2025-03-14", "12.30", '{"k":"v"}', "[1,2]", ""]

    # Read-only query enforcement rejects mutations
    for bad_sql in ("DROP TABLE items", "INSERT INTO items VALUES (3, 'x', 'y', true, NULL)", "DELETE FROM items"):
        r_bad = dispatch(
            b,
            "POST",
            "/laceleaf/export",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"sql": bad_sql}).encode("utf-8"),
        )
        assert r_bad is not None and r_bad.status == 400

    # CSRF checks on POST /export
    r415 = dispatch(b, "POST", "/laceleaf/export", headers={"Content-Type": "text/plain"}, body=b'{"table":"items"}')
    assert r415 is not None and r415.status == 415
    r_sfs = dispatch(
        b,
        "POST",
        "/laceleaf/export",
        headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
        body=b'{"table":"items"}',
    )
    assert r_sfs is not None and r_sfs.status == 403
    r_orig = dispatch(
        b,
        "POST",
        "/laceleaf/export",
        headers={"Content-Type": "application/json", "Origin": "http://evil.example", "Host": "127.0.0.1:8000"},
        body=b'{"table":"items"}',
    )
    assert r_orig is not None and r_orig.status == 403


def test_csv_export_table_post_and_get(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    b.add_table("items", [{"id": 1, "label": "one"}, {"id": 2, "label": "two"}, {"id": 3, "label": "three"}], key="id")
    sub = b.project("sub")

    @laceleaf.tool(columns={"body": str})
    def copy_label(unit: laceleaf.Unit) -> dict[str, str]:
        return {"body": f"project {unit['label']}"}

    sub.define("notes", copy_label, over="items")
    sub.refresh("notes")

    # POST /export with {"table": ...}
    r_post = dispatch(
        b,
        "POST",
        "/laceleaf/export",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"table": "sub.notes", "filename": "../../bad\"\r\nname.csv"}).encode("utf-8"),
    )
    assert r_post is not None and r_post.status == 200
    cd = _hdrs(r_post)["content-disposition"]
    assert "\r" not in cd and "\n" not in cd and ".." not in cd
    assert cd.startswith('attachment; filename="') and cd.endswith('.csv"')
    rows = _parse_csv(r_post.to_bytes())
    assert "body" in rows[0]
    body_idx = rows[0].index("body")
    assert sorted(r[body_idx] for r in rows[1:]) == ["project one", "project three", "project two"]

    # GET /export?table=items&limit=2&filename=subset.csv
    r_get = dispatch(b, "GET", "/laceleaf/export", "table=items&limit=2&filename=subset.csv")
    assert r_get is not None and r_get.status == 200
    assert _hdrs(r_get)["content-disposition"] == 'attachment; filename="subset.csv"'
    g_rows = _parse_csv(r_get.to_bytes())
    assert len(g_rows) == 3  # header + 2 rows

    # HEAD /export?table=items
    r_head = dispatch(b, "HEAD", "/laceleaf/export", "table=items")
    assert r_head is not None and r_head.status == 200 and r_head.to_bytes() == b""

    # Error cases
    assert dispatch(b, "GET", "/laceleaf/export", "").status == 400  # type: ignore[union-attr]
    r_both = dispatch(
        b,
        "POST",
        "/laceleaf/export",
        headers={"Content-Type": "application/json"},
        body=b'{"sql":"SELECT 1","table":"items"}',
    )
    assert r_both is not None and r_both.status == 400
    assert dispatch(b, "DELETE", "/laceleaf/export").status == 405  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 2. Multipart upload tests
# ---------------------------------------------------------------------------


def test_upload_disabled_by_default_across_adapters(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    ct, body = _build_multipart([("files", b"hello", "hello.txt", "text/plain")])

    # dispatch default allow_upload=False -> 403
    r = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct}, body=body)
    assert r is not None and r.status == 403
    err = json.loads(r.to_bytes())
    assert err == {"error": {"code": "forbidden", "message": "uploads are not enabled on this host"}}

    # WSGI default allow_upload=False -> 403
    app_w = wsgi_app(b)
    status_box: list[str] = []
    chunks = list(
        app_w(
            {
                "REQUEST_METHOD": "POST",
                "PATH_INFO": "/laceleaf/upload",
                "QUERY_STRING": "",
                "CONTENT_TYPE": ct,
                "CONTENT_LENGTH": str(len(body)),
                "wsgi.input": io.BytesIO(body),
            },
            lambda st, hdrs: status_box.append(st),
        )
    )
    assert status_box[0].startswith("403 ")
    assert json.loads(b"".join(chunks))["error"]["code"] == "forbidden"

    # ASGI default allow_upload=False -> 403
    app_a = asgi_app(b)

    async def call_asgi() -> tuple[int, bytes]:
        sent = False
        events: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(ev: dict[str, Any]) -> None:
            events.append(dict(ev))

        await app_a(
            {
                "type": "http",
                "method": "POST",
                "path": "/laceleaf/upload",
                "query_string": b"",
                "headers": [(b"content-type", ct.encode("ascii"))],
            },
            receive,
            send,
        )
        return int(events[0]["status"]), b"".join(ev["body"] for ev in events[1:])

    st_a, out_a = asyncio.run(call_asgi())
    assert st_a == 403 and json.loads(out_a)["error"]["code"] == "forbidden"


def test_upload_binary_pdf_txt_dedupe_replace_traversal_csrf_and_readonly(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    pdf_path = make_pdf(tmp_path / "sample.pdf", ["Page one budget report\nLine two."])
    pdf_bytes = pdf_path.read_bytes()
    # Binary payload with embedded \r\n, \n\n, NUL bytes, and high bytes
    raw_bin = b"\x89PNG\r\n\x1a\n\x00\x01\r\n--not-the-boundary\r\n\xff\xfeEND\r\n"

    ct, body = _build_multipart(
        [
            ("relation", "docs", None, None),
            ("files", pdf_bytes, "nested/folder/report.pdf", "application/pdf"),
            ("files", raw_bin, "blob.bin", "application/octet-stream"),
            ("files", b"first", "dup.txt", "text/plain"),
            ("files", b"second", "dup.txt", "text/plain"),
        ]
    )
    r = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct}, body=body, allow_upload=True)
    assert r is not None and r.status == 200
    payload = json.loads(r.to_bytes())
    assert payload["relation"] == "docs"
    assert payload["count"] == 4
    assert payload["added"] == ["report.pdf", "blob.bin", "dup.txt", "dup_2.txt"]
    assert payload["revision"] == b.revision

    # Byte-for-byte fidelity check on stored blobs
    assert b.file_path("docs", "report.pdf").read_bytes() == pdf_bytes
    assert b.file_path("docs", "blob.bin").read_bytes() == raw_bin
    assert b.file_path("docs", "dup.txt").read_bytes() == b"first"
    assert b.file_path("docs", "dup_2.txt").read_bytes() == b"second"

    # Re-uploading same filename with replace=False fails cleanly
    ct_dup, body_dup = _build_multipart([("relation", "docs", None, None), ("file", b"updated", "dup.txt", "text/plain")])
    r_dup = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct_dup}, body=body_dup, allow_upload=True)
    assert r_dup is not None and r_dup.status == 400

    # Re-uploading same filename with replace=true replaces it cleanly
    ct_rep, body_rep = _build_multipart(
        [("relation", "docs", None, None), ("replace", "true", None, None), ("file", b"updated", "dup.txt", "text/plain")]
    )
    r_rep = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct_rep}, body=body_rep, allow_upload=True)
    assert r_rep is not None and r_rep.status == 200
    assert b.file_path("docs", "dup.txt").read_bytes() == b"updated"

    # Path traversal filenames rejected with 400
    for evil_name in ("../escape.txt", "a/../../escape.txt", "..\\escape.txt"):
        ct_ev, body_ev = _build_multipart([("files", b"x", evil_name, "text/plain")])
        r_ev = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct_ev}, body=body_ev, allow_upload=True)
        assert r_ev is not None and r_ev.status == 400

    # Protected relation rejected with 403
    ct_prot, body_prot = _build_multipart([("relation", "reviews", None, None), ("files", b"x", "a.txt", "text/plain")])
    r_prot = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct_prot}, body=body_prot, allow_upload=True)
    assert r_prot is not None and r_prot.status == 403

    # CSRF enforced on upload
    r415 = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": "application/json"}, body=b"{}", allow_upload=True)
    assert r415 is not None and r415.status == 415
    r_csrf = dispatch(
        b,
        "POST",
        "/laceleaf/upload",
        headers={"Content-Type": ct_rep, "Sec-Fetch-Site": "cross-site"},
        body=body_rep,
        allow_upload=True,
    )
    assert r_csrf is not None and r_csrf.status == 403

    # Read-only snapshot bucket returns 403
    b.snapshot("ro")
    with laceleaf.open(b.path, snapshot="ro") as ro:
        ct_ok, body_ok = _build_multipart([("files", b"hello", "new.txt", "text/plain")])
        r_ro = dispatch(ro, "POST", "/laceleaf/upload", headers={"Content-Type": ct_ok}, body=body_ok, allow_upload=True)
        assert r_ro is not None and r_ro.status == 403 and json.loads(r_ro.to_bytes())["error"]["code"] == "read_only"
    b.close()


def test_handle_http_upload_opt_in(tmp_path: Path) -> None:
    import http.server

    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    ct, body = _build_multipart([("files", b"via-http", "note.txt", "text/plain")])

    def make_handler(allow_flag: bool) -> type[http.server.BaseHTTPRequestHandler]:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if not handle_http(self, b, allow_upload=allow_flag):
                    self.send_error(404)

            def log_message(self, *args: Any) -> None:
                pass

        return Handler

    for allow in (False, True):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(allow))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/laceleaf/upload"
            st, _, raw = _http_req(url, method="POST", body=body, headers={"Content-Type": ct})
            if not allow:
                assert st == 403
            else:
                assert st == 200
                assert json.loads(raw)["added"] == ["note.txt"]
        finally:
            srv.shutdown()
            srv.server_close()
    b.close()


# ---------------------------------------------------------------------------
# 3. ui.serve() + ActionRunner tests
# ---------------------------------------------------------------------------


def test_serve_inline_file_and_static_dir_with_traversal_protection(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)

    # Inline HTML
    with serve(b, "<!doctype html><html><body>inline-ok</body></html>") as srv:
        assert srv.url == f"http://{srv.host}:{srv.port}/"
        st, hdrs, raw = _http_req(srv.url)
        assert st == 200 and b"inline-ok" in raw and "text/html" in hdrs["content-type"]
        st_idx, _, raw_idx = _http_req(f"{srv.url}index.html")
        assert st_idx == 200 and b"inline-ok" in raw_idx
        st_404, _, _ = _http_req(f"{srv.url}missing.js")
        assert st_404 == 404

    # Single HTML file
    html_file = tmp_path / "page.html"
    html_file.write_text("<html><body>file-ok</body></html>", encoding="utf-8")
    with serve(b, html_file) as srv:
        st, _, raw = _http_req(srv.url)
        assert st == 200 and b"file-ok" in raw
        st_other, _, _ = _http_req(f"{srv.url}page.html")
        assert st_other == 404

    # Static directory + traversal protection
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "index.html").write_text("<html><body>dir-ok</body></html>", encoding="utf-8")
    (app_dir / "app.js").write_text("export const x = 1;\n", encoding="utf-8")
    (app_dir / "styles.css").write_text("body { margin: 0; }\n", encoding="utf-8")
    (app_dir / "escape_link.txt").symlink_to(secret)

    with serve(b, app_dir) as srv:
        st, _, raw = _http_req(srv.url)
        assert st == 200 and b"dir-ok" in raw
        st_js, hdrs_js, raw_js = _http_req(f"{srv.url}app.js")
        assert st_js == 200 and "javascript" in hdrs_js["content-type"] and b"export const x = 1" in raw_js
        st_css, hdrs_css, _ = _http_req(f"{srv.url}styles.css")
        assert st_css == 200 and "text/css" in hdrs_css["content-type"]

        # Encoded traversal rejected
        st_enc, _, raw_enc = _http_req(f"{srv.url}%2e%2e/secret.txt")
        assert st_enc == 403 and b"TOP_SECRET" not in raw_enc

        # Symlink escaping app_dir rejected
        st_sym, _, raw_sym = _http_req(f"{srv.url}escape_link.txt")
        assert st_sym == 403 and b"TOP_SECRET" not in raw_sym

        # Raw socket `GET /../secret.txt` rejected
        with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
            sock.sendall(f"GET /../secret.txt HTTP/1.1\r\nHost: {srv.host}:{srv.port}\r\nConnection: close\r\n\r\n".encode())
            raw_resp = b""
            while chunk := sock.recv(4096):
                raw_resp += chunk
        assert raw_resp.startswith(b"HTTP/1.0 403") or raw_resp.startswith(b"HTTP/1.1 403")
        assert b"TOP_SECRET" not in raw_resp

    b.close()


def test_action_runner_signatures_and_progress(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    b.add_table("nums", [{"id": i, "val": i * 10} for i in range(1, 7)], key="id")

    @laceleaf.tool(columns={"doubled": "int"})
    def double_val(unit: laceleaf.Unit) -> dict[str, int]:
        time.sleep(0.03)
        return {"doubled": int(unit["val"]) * 2}

    def simple_action(bucket: laceleaf.Bucket, params: dict[str, Any]) -> dict[str, Any]:
        """Multiply a number."""
        return {"answer": int(params.get("x", 1)) * 3, "count": bucket["nums"].count()}

    def run_tool_action(
        bucket: laceleaf.Bucket,
        params: dict[str, Any],
        *,
        on_progress: Any,
        stop: Any,
    ) -> dict[str, Any]:
        """Run a real Laceleaf tool with RunProgress reporting."""
        on_progress("starting tool")
        rel = bucket.run(double_val, over="nums", into="doubled", on_progress=on_progress)
        return {"rows": rel.count(), "tag": params.get("tag", "")}

    runner = ActionRunner(b, {"simple": simple_action, "run_tool": run_tool_action})

    # GET /actions
    r_list = runner.dispatch("GET", "/laceleaf/actions")
    assert r_list is not None and r_list.status == 200
    specs = {a["name"]: a["doc"] for a in json.loads(r_list.to_bytes())["actions"]}
    assert set(specs) == {"simple", "run_tool"}
    assert "Multiply" in specs["simple"]

    # Simple 2-arg action
    r_start = runner.dispatch(
        "POST",
        "/laceleaf/actions/simple",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"x": 7}).encode("utf-8"),
    )
    assert r_start is not None and r_start.status == 202
    done = runner.wait(json.loads(r_start.to_bytes())["job_id"], timeout=10)
    assert done is not None and done["status"] == "done" and done["result"] == {"answer": 21, "count": 6}

    # Action running bucket.run(...) with RunProgress and revision bump
    rev_before = b.revision
    r_tool = runner.dispatch(
        "POST",
        "/laceleaf/actions/run_tool",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"tag": "v1"}).encode("utf-8"),
    )
    assert r_tool is not None and r_tool.status == 202
    st = runner.wait(json.loads(r_tool.to_bytes())["job_id"], timeout=15)
    assert st is not None and st["status"] == "done"
    assert st["result"] == {"rows": 6, "tag": "v1"}
    assert st["revision"] is not None and st["revision"] > rev_before
    assert st["progress"] is not None and st["progress"]["done"] == 6 and st["progress"]["total"] == 6
    assert "elapsed" in st["progress"] and "skipped" in st["progress"]

    # Subsequent POST /query sees the written layer immediately
    q_resp = dispatch(
        b,
        "POST",
        "/laceleaf/query",
        headers={"Content-Type": "application/json"},
        body=b'{"sql":"SELECT count(*) FROM \\"doubled\\""}',
    )
    assert q_resp is not None and q_resp.status == 200
    assert json.loads(q_resp.to_bytes())["rows"] == [[6]]
    b.close()


def test_action_runner_cancel_errors_and_csrf(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    b.add_table("nums", [{"id": i, "val": i * 10} for i in range(1, 7)], key="id")
    cancel_started = threading.Event()

    def cancellable_run(bucket: laceleaf.Bucket, params: dict[str, Any], on_progress: Any, stop: Any) -> dict[str, Any]:
        """Slow tool run stopped via laceleaf.Stop."""
        @laceleaf.tool(columns={"out": "int"})
        def slow_tool(unit: laceleaf.Unit) -> dict[str, int]:
            cancel_started.set()
            time.sleep(0.08)
            return {"out": int(unit["val"])}

        rel = bucket.run(slow_tool, over="nums", into="slow_out", parallel=1, on_progress=on_progress)
        return {"rows": rel.count()}

    def failing_action(bucket: laceleaf.Bucket, params: dict[str, Any]) -> None:
        raise ValueError("kaboom")

    runner = ActionRunner(b, {"slow": cancellable_run, "fail": failing_action})

    # Cancellation of running bucket.run via POST /jobs/<id>/cancel -> Stop
    r_slow = runner.dispatch("POST", "/laceleaf/actions/slow", headers={"Content-Type": "application/json"}, body=b"{}")
    assert r_slow is not None and r_slow.status == 202
    slow_jid = json.loads(r_slow.to_bytes())["job_id"]
    assert cancel_started.wait(timeout=5)
    r_cancel = runner.dispatch(
        "POST", f"/laceleaf/jobs/{slow_jid}/cancel", headers={"Content-Type": "application/json"}, body=b"{}"
    )
    assert r_cancel is not None and r_cancel.status == 200
    cancelled = runner.wait(slow_jid, timeout=10)
    assert cancelled is not None and cancelled["status"] == "cancelled"

    # Error handling
    r_fail = runner.dispatch("POST", "/laceleaf/actions/fail", headers={"Content-Type": "application/json"}, body=b"{}")
    assert r_fail is not None and r_fail.status == 202
    failed = runner.wait(json.loads(r_fail.to_bytes())["job_id"], timeout=10)
    assert failed is not None and failed["status"] == "error" and failed["error"] is not None
    assert "kaboom" in failed["error"]

    # CSRF & 404 checks
    r_csrf = runner.dispatch(
        "POST",
        "/laceleaf/actions/fail",
        headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
        body=b"{}",
    )
    assert r_csrf is not None and r_csrf.status == 403
    r_404 = runner.dispatch("GET", "/laceleaf/jobs/does-not-exist")
    assert r_404 is not None and r_404.status == 404
    b.close()


# ---------------------------------------------------------------------------
# 4. laceleaf-client.js Node unit test + Headless Chromium E2E test
# ---------------------------------------------------------------------------


@needs_node
def test_client_rows_to_csv_in_node() -> None:
    client_url = (ASSETS_DIR / "laceleaf-client.js").as_uri()
    expected_csv1 = (
        'id,note,meta,empty\r\n'
        '1,"hello, ""world""","{""a"":1}",\r\n'
        '2,"line1\nline2","[3,4]",\r\n'
    )
    expected_csv2 = "a,b\r\n10,ok\r\n"
    script = f"""
import assert from "node:assert/strict";
import {{ rowsToCsv }} from {json.dumps(client_url)};

const csv1 = rowsToCsv(["id", "note", "meta", "empty"], [
  [1, 'hello, "world"', {{ a: 1 }}, null],
  [2, "line1\\nline2", [3, 4], undefined],
]);
assert.equal(csv1, {json.dumps(expected_csv1)});

const csv2 = rowsToCsv(["a", "b"], [{{ a: 10, b: "ok" }}]);
assert.equal(csv2, {json.dumps(expected_csv2)});
console.log("ok");
"""
    proc = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


@needs_node
def test_published_client_mode_readonly_and_download_csv_in_node(tmp_path: Path) -> None:
    client_url = (ASSETS_DIR / "laceleaf-client.js").as_uri()
    mock_duckdb = tmp_path / "mock-duckdb.mjs"
    mock_duckdb.write_text(
        """
export const LogLevel = { WARNING: 2 };
export const DuckDBDataProtocol = { HTTP: 4 };
export class ConsoleLogger {}
export function getJsDelivrBundles() { return {}; }
export async function selectBundle() { return { mainModule: "m", mainWorker: "w" }; }
export class AsyncDuckDB {
  async instantiate() {}
  async open() {}
  async registerFileURL() {}
  async connect() {
    return {
      async query() {},
      async send(sql) {
        const fields = [
          { name: "id", type: "Int32" },
          { name: "label", type: "Utf8" },
        ];
        const data = [
          [1, 'alpha, "1"'],
          [2, "beta"],
        ];
        return {
          schema: { fields },
          async *[Symbol.asyncIterator]() {
            yield {
              schema: { fields },
              numRows: data.length,
              getChildAt(col) { return { get(row) { return data[row][col]; } }; },
            };
          },
          async cancel() {},
        };
      },
      async prepare(sql) {
        return {
          send: (...params) => this.send(sql, params),
          async close() {},
        };
      },
    };
  }
}
""",
        encoding="utf-8",
    )
    expected_pub_csv = 'id,label\r\n1,"alpha, ""1"""\r\n2,beta\r\n'
    script = f"""
import assert from "node:assert/strict";
import {{ connect }} from {json.dumps(client_url)};

globalThis.Worker = class {{}};
globalThis.URL.createObjectURL = () => "blob:mock";
globalThis.URL.revokeObjectURL = () => {{}};
globalThis.fetch = async (url) => {{
  const href = String(url);
  if (href.endsWith("/latest")) {{
    return {{ ok: true, status: 200, async json() {{ return {{ manifest: "v1" }}; }} }};
  }}
  if (href.endsWith("/manifests/v1.json")) {{
    return {{
      ok: true,
      status: 200,
      async json() {{
        return {{
          web: {{ relations: {{ items: "data/items.parquet" }} }},
          read: {{ relations: {{ items: {{ stored: "main.items" }} }} }},
        }};
      }},
    }};
  }}
  return {{ ok: false, status: 404, async json() {{ return {{}}; }} }};
}};

const client = await connect("https://example.test/edition/", {{
  duckdb: {json.dumps(mock_duckdb.as_uri())},
}});
assert.equal(client.kind, "published");
assert.equal(client.mode, "published");
assert.equal(client.readonly, true);

const out = await client.downloadCsv("items", {{ filename: "pub_items" }});
assert.equal(out.filename, "pub_items.csv");
assert.equal(out.csv, {json.dumps(expected_pub_csv)});
console.log("ok");
"""
    proc = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


E2E_RUNNER = r"""
const { chromium } = require(process.env.PLAYWRIGHT);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox"],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__result !== undefined, null, { timeout: 20000 }).catch((e) => {
      throw new Error(`${e.message}; page errors=${JSON.stringify(errors)}`);
    });
    const result = await page.evaluate(() => window.__result);
    console.log(JSON.stringify({ result, errors }));
  } finally {
    await browser.close();
  }
})().catch((err) => { console.error(err); process.exit(1); });
"""


@needs_browser
def test_e2e_mini_app_upload_action_query_review_export_in_chromium(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "e2e.bucket", create=True)
    pdf_path = make_pdf(tmp_path / "invoice.pdf", ["Acme Corp Invoice $420"])
    pdf_b64 = __import__("base64").b64encode(pdf_path.read_bytes()).decode("ascii")

    @laceleaf.tool(columns={"summary": str, "tag": str})
    def summarize_file(unit: laceleaf.File) -> dict[str, str]:
        return {"summary": f"processed {unit.file}", "tag": "batch-1"}

    def index_files(bucket: laceleaf.Bucket, params: dict[str, Any], *, on_progress: Any, stop: Any) -> dict[str, Any]:
        """Extract metadata rows from uploaded files."""
        on_progress({"stage": "starting", "done": 0, "total": 1})
        rel = bucket.run(summarize_file, over="files", into="extracted", on_progress=on_progress)
        return {"indexed": rel.count(), "note": params.get("note", "")}

    def slow_cancel(bucket: laceleaf.Bucket, params: dict[str, Any], *, on_progress: Any, stop: Any) -> dict[str, Any]:
        """Long-running action for abort test."""
        for i in range(50):
            on_progress({"done": i, "total": 50})
            if stop.wait(0.05):
                raise laceleaf.Stop("cancelled")
        return {"completed": True}

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"></head>
<body>
<script type="module">
import {{ connect, rowsToCsv }} from "/laceleaf/ui/laceleaf-client.js";
const PDF_B64 = {json.dumps(pdf_b64)};
const rawStr = atob(PDF_B64);
const pdfBytes = new Uint8Array(rawStr.length);
for (let i = 0; i < rawStr.length; i++) pdfBytes[i] = rawStr.charCodeAt(i);

const client = await connect("/laceleaf");
const out = {{
  kind: client.kind,
  mode: client.mode,
  readonly: client.readonly,
  hasRowsToCsv: typeof rowsToCsv === "function",
}};

// 1. Upload real PDF via client.upload()
const pdfFile = new File([pdfBytes], "invoice.pdf", {{ type: "application/pdf" }});
out.upload = await client.upload("files", [pdfFile]);

// 2. List actions
out.actions = await client.actions();

// 3. Run action with onProgress
const progressEvents = [];
out.actionResult = await client.runAction(
  "index_files",
  {{ note: "from-browser" }},
  {{ pollMs: 25, onProgress: (p) => progressEvents.push(p) }},
);
out.progressCount = progressEvents.length;

// 4. Query extracted results
out.query = await client.query('SELECT file, summary, tag, unit_ref FROM "extracted"');

// 5. Submit a review on the extracted unit_ref
const unitRef = out.query.rows[0][3];
out.review = await client.review("extracted", unitRef, "correct", {{ note: "looks accurate", reviewer: "qa" }});

// 6. Export CSV by table name AND by parameterized SQL
out.csvTable = await client.downloadCsv("extracted", {{ filename: "extracted_table.csv" }});
out.csvSql = await client.downloadCsv(
  'SELECT file, summary, tag FROM "extracted" WHERE tag = ?',
  {{ params: ["batch-1"], filename: "filtered.csv" }},
);

// 7. Cancel a slow action via AbortController
const ctrl = new AbortController();
setTimeout(() => ctrl.abort(), 120);
try {{
  await client.runAction("slow_cancel", {{}}, {{ pollMs: 25, signal: ctrl.signal }});
  out.cancelled = {{ threw: false }};
}} catch (err) {{
  out.cancelled = {{ threw: true, code: err.code || null, status: err.job?.status || null }};
}}

window.__result = out;
</script>
</body></html>
"""

    runner_path = tmp_path / "run.cjs"
    runner_path.write_text(E2E_RUNNER, encoding="utf-8")

    with serve(b, html, actions={"index_files": index_files, "slow_cancel": slow_cancel}) as srv:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(Path.home()),
            "PLAYWRIGHT": str(PLAYWRIGHT),
            "CHROME": str(CHROME),
            "URL": srv.url,
        }
        proc = subprocess.run([NODE, str(runner_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        parsed = json.loads(proc.stdout)
        assert parsed["errors"] == []
        res = parsed["result"]

        assert res["kind"] == "live"
        assert res["mode"] == "live"
        assert res["readonly"] is False
        assert res["hasRowsToCsv"] is True
        assert res["upload"]["relation"] == "files"
        assert res["upload"]["added"] == ["invoice.pdf"]
        assert res["upload"]["count"] == 1
        assert {a["name"] for a in res["actions"]["actions"]} == {"index_files", "slow_cancel"}
        assert res["actionResult"] == {"indexed": 1, "note": "from-browser"}
        assert res["progressCount"] >= 1
        assert res["query"]["rows"][0][:3] == ["invoice.pdf", "processed invoice.pdf", "batch-1"]
        assert res["review"]["review_id"]
        assert res["csvTable"]["filename"] == "extracted_table.csv"
        assert "processed invoice.pdf" in res["csvTable"]["csv"]
        assert res["csvSql"]["filename"] == "filtered.csv"
        assert _parse_csv(res["csvSql"]["csv"].encode("utf-8")) == [
            ["file", "summary", "tag"],
            ["invoice.pdf", "processed invoice.pdf", "batch-1"],
        ]
        assert res["cancelled"]["threw"] is True
        assert res["cancelled"]["code"] == "cancelled"

    b.close()


# ---------------------------------------------------------------------------
# 5. Targeted regression tests for adversarial findings
# ---------------------------------------------------------------------------


def test_csv_export_rejects_internal_relations(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    src = tmp_path / "sample.txt"
    src.write_text("hello world", encoding="utf-8")
    b.add_files("docs", [src])

    for internal in ("_files__docs", "_probe__docs", "_file_meta__docs", "sub._hidden"):
        r_get = dispatch(b, "GET", "/laceleaf/export", f"table={internal}")
        assert r_get is not None and r_get.status == 400
        assert json.loads(r_get.to_bytes())["error"]["code"] == "invalid_argument"

        r_post = dispatch(
            b,
            "POST",
            "/laceleaf/export",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"table": internal}).encode("utf-8"),
        )
        assert r_post is not None and r_post.status == 400
        assert json.loads(r_post.to_bytes())["error"]["code"] == "invalid_argument"

    r_missing = dispatch(b, "GET", "/laceleaf/export", "table=does_not_exist")
    assert r_missing is not None and r_missing.status == 404
    assert json.loads(r_missing.to_bytes())["error"]["code"] == "not_found"

    r_pub = dispatch(b, "GET", "/laceleaf/export", "table=docs")
    assert r_pub is not None and r_pub.status == 200
    rows = _parse_csv(r_pub.to_bytes())
    assert "source_path" not in rows[0]
    b.close()


def test_action_runner_dataclass_with_event_unserializable_and_retention_cap(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)

    @dataclasses.dataclass
    class _WithLock:
        label: str
        ev: threading.Event
        cyclic: list[Any]

    class _BrokenToDict:
        def to_dict(self) -> dict[str, Any]:
            raise RuntimeError("bad serialize")

    def returns_dataclass(bucket: laceleaf.Bucket, params: dict[str, Any]) -> _WithLock:
        cyc: list[Any] = [1]
        cyc.append(cyc)
        return _WithLock(label="ok", ev=threading.Event(), cyclic=cyc)

    def returns_broken(bucket: laceleaf.Bucket, params: dict[str, Any]) -> _BrokenToDict:
        return _BrokenToDict()

    def quick_ok(bucket: laceleaf.Bucket, params: dict[str, Any]) -> dict[str, int]:
        return {"n": int(params.get("n", 0))}

    runner = ActionRunner(
        b,
        {"dc": returns_dataclass, "broken": returns_broken, "ok": quick_ok},
        max_jobs=3,
    )

    dc_job = runner.wait(runner.start("dc")["job_id"], timeout=5)
    assert dc_job is not None and dc_job["status"] == "done"
    assert dc_job["result"]["label"] == "ok"
    assert dc_job["result"]["cyclic"] == [1, "<cycle>"]

    broken_job = runner.wait(runner.start("broken")["job_id"], timeout=5)
    assert broken_job is not None and broken_job["status"] == "error"
    assert broken_job["error"] is not None and "bad serialize" in broken_job["error"]

    # Run additional jobs to verify completed-job retention cap
    last_ids: list[str] = []
    for idx in range(5):
        jid = runner.start("ok", {"n": idx})["job_id"]
        fin = runner.wait(jid, timeout=5)
        assert fin is not None and fin["status"] == "done"
        last_ids.append(jid)

    retained = runner.list_jobs()
    assert len(retained) == 3
    assert [j["job_id"] for j in retained] == last_ids[-3:]
    b.close()


@needs_node
def test_client_run_action_abort_throttles_polling_in_node() -> None:
    client_url = (ASSETS_DIR / "laceleaf-client.js").as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{ connect }} from {json.dumps(client_url)};

let polls = 0;
let cancelAt = null;
let cancelCalls = 0;

globalThis.fetch = async (url, init = {{}}) => {{
  const href = String(url);
  if (href.endsWith("/actions/slow")) {{
    return {{ ok: true, status: 202, async json() {{ return {{ job_id: "j1", action: "slow", status: "running", progress: null }}; }} }};
  }}
  if (href.endsWith("/jobs/j1/cancel")) {{
    cancelCalls += 1;
    cancelAt = Date.now();
    return {{ ok: true, status: 200, async json() {{ return {{ job_id: "j1", action: "slow", status: "running", progress: null }}; }} }};
  }}
  if (href.endsWith("/jobs/j1")) {{
    polls += 1;
    const done = cancelAt !== null && (Date.now() - cancelAt) >= 240;
    const status = done ? "cancelled" : "running";
    return {{ ok: true, status: 200, async json() {{ return {{ job_id: "j1", action: "slow", status, progress: null }}; }} }};
  }}
  return {{ ok: false, status: 404, async json() {{ return {{}}; }} }};
}};

const client = await connect("https://example.test/laceleaf", {{ kind: "live" }});
const ctrl = new AbortController();
setTimeout(() => ctrl.abort(), 30);

let caught = null;
try {{
  await client.runAction("slow", {{}}, {{ pollMs: 60, signal: ctrl.signal }});
}} catch (err) {{
  caught = err;
}}
assert.ok(caught && caught.code === "cancelled", `expected cancelled error, got ${{caught}}`);
assert.equal(cancelCalls, 1);
assert.ok(polls >= 2 && polls <= 12, `expected throttled polls between 2 and 12, got ${{polls}}`);
console.log("ok");
"""
    proc = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_upload_boundary_prefix_mixed_eol_and_long_emoji_filename(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    boundary = "----LLBound99"
    b_bytes = boundary.encode("ascii")
    # Body contains a fake boundary prefix (`\r\n--<boundary>extra\r\n`) that must NOT split the part.
    tricky_bytes = b"HEAD\r\n--" + b_bytes + b"extra\r\nMIDDLE\n--" + b_bytes + b"more\nTAIL"
    emoji_name = ("\U0001f525" * 100) + ".txt"
    assert len(emoji_name.encode("utf-8")) > 255

    # Deliberately mix LF and CRLF boundaries across parts.
    raw_body = (
        b"--" + b_bytes + b"\n"
        + b'Content-Disposition: form-data; name="files"; filename="tricky.bin"\n'
        + b"Content-Type: application/octet-stream\n\n"
        + tricky_bytes
        + b"\n--" + b_bytes + b"\r\n"
        + f'Content-Disposition: form-data; name="files"; filename="{emoji_name}"\r\n'.encode()
        + b"Content-Type: text/plain\r\n\r\n"
        + b"emoji-payload"
        + b"\r\n--" + b_bytes + b"--\r\n"
    )
    ct = f"multipart/form-data; boundary={boundary}"
    resp = dispatch(b, "POST", "/laceleaf/upload", headers={"Content-Type": ct}, body=raw_body, allow_upload=True)
    assert resp is not None and resp.status == 200
    payload = json.loads(resp.to_bytes())
    assert payload["count"] == 2
    assert payload["added"][0] == "tricky.bin"
    stored_emoji_name = payload["added"][1]
    assert stored_emoji_name.endswith(".txt")
    assert len(stored_emoji_name.encode("utf-8")) <= 200
    assert b.file_path("files", "tricky.bin").read_bytes() == tricky_bytes
    assert b.file_path("files", stored_emoji_name).read_bytes() == b"emoji-payload"
    b.close()


def _raw_status(srv: Any, request: bytes) -> tuple[int, bytes]:
    with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
        sock.sendall(request)
        data = b""
        while chunk := sock.recv(65536):
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), body


def test_serve_refuses_foreign_host_names_dns_rebinding(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    b.add_table("secrets", [{"id": 1, "note": "source name"}], key="id")
    query = json.dumps({"sql": "SELECT note FROM secrets"}).encode()

    def post(host: str) -> bytes:
        return (
            f"POST /laceleaf/query HTTP/1.1\r\nHost: {host}\r\nOrigin: http://{host}\r\n"
            f"Sec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(query)}\r\nConnection: close\r\n\r\n"
        ).encode() + query

    def get(path: str, host: str | None) -> bytes:
        line = f"Host: {host}\r\n" if host is not None else ""
        return f"GET {path} HTTP/1.1\r\n{line}Connection: close\r\n\r\n".encode()

    with serve(b, "<html><body>app</body></html>", allowed_hosts=["Desk.Example.ts.net"]) as srv:
        port = srv.port
        for host in (f"evil.example:{port}", f"localhost.evil.example:{port}"):
            status, body = _raw_status(srv, post(host))
            assert status == 403 and b"source name" not in body, host
            assert _raw_status(srv, get("/laceleaf/export?table=secrets", host))[0] == 403
            assert _raw_status(srv, get("/", host))[0] == 403
        assert _raw_status(srv, get("/", None))[0] == 403
        assert _raw_status(srv, get("/", f"127.0.0.1:{port}, evil.example"))[0] == 403
        assert _raw_status(srv, get("/", "127.0.0.1:notaport"))[0] == 403

        for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "100.95.44.115", f"desk.example.ts.net:{port}"):
            status, body = _raw_status(srv, post(host))
            assert status == 200 and b"source name" in body, host
            assert _raw_status(srv, get("/", host))[0] == 200, host

    with pytest.raises(laceleaf.LaceleafError):
        serve(b, "<html></html>", allowed_hosts=[""])
