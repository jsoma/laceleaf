"""End-to-end HTTP smoke check for the packaged laceleaf.example_app module."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from conftest import make_pdf

import laceleaf
import laceleaf_tools
from laceleaf import example_app


def _req(url: str, *, method: str = "GET", body: dict[str, object] | None = None) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read()


def test_example_app_search_viewer_fixes_and_text_cell_citation(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    repeated = "Water main repair approved for $48,500 by public works. "
    make_pdf(docs / "report.pdf", [repeated + repeated])
    with laceleaf.open(tmp_path / "app.bucket", create=True) as b:
        b.sync_folder("files", docs, suffixes="pdf")
        laceleaf_tools.read_pages(b, "files")
        server = ThreadingHTTPServer(("127.0.0.1", 0), example_app.make_handler(b))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            st, html = _req(f"{base}/")
            assert st == 200 and b"<laceleaf-page-viewer" in html

            st, js = _req(f"{base}/laceleaf/ui/laceleaf-player.js")
            assert st == 200 and b"LaceleafPlayer" in js

            st, raw = _req(f"{base}/api/find?term=water+main")
            hits = json.loads(raw)
            assert st == 200 and len(hits) == 1 and hits[0]["file"] == "report.pdf"
            assert hits[0]["highlights"]

            # Original source value shows before edits, and cites the source page_text cell.
            initial = json.loads(_req(f"{base}/api/files")[1])
            assert "Water main repair" in initial[0]["summary"] and initial[0]["edited"] is False and initial[0]["cite_ref"]

            cite = json.loads(_req(f"{base}/api/cell-cite?ref={urllib.request.quote(initial[0]['cite_ref'], safe='')}")[1])
            assert cite["found_in"].startswith("page_text") and cite["field"] == "text"
            assert "Water main repair" in cite["quote"] and "Water main repair" in cite["text"]

            # Save a correction of "0" via COALESCE overlay, then revert and confirm the source value returns.
            st, _ = _req(f"{base}/api/fix", method="POST", body={"file": "report.pdf", "field": "summary", "value": "0"})
            assert st == 200
            edited = json.loads(_req(f"{base}/api/files")[1])
            assert edited[0]["summary"] == "0" and edited[0]["edited"] is True

            st, _ = _req(f"{base}/api/fix", method="DELETE", body={"file": "report.pdf", "field": "summary"})
            assert st == 200
            reverted = json.loads(_req(f"{base}/api/files")[1])
            assert "Water main repair" in reverted[0]["summary"] and reverted[0]["edited"] is False
        finally:
            server.shutdown()
            server.server_close()
