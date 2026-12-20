"""Minimal runnable Laceleaf web app: search PDFs, view highlighted pages, save corrections, and inspect text citations.

    python -m laceleaf.example_app --data docs --port 8000

Demonstrates:
  - Folder sync + incremental PDF/OCR ingest (`sync_folder`, `laceleaf_tools.read_pages`)
  - Mounting `laceleaf.ui` routes in one line (`if ui.handle_http(self, bucket): return`)
  - Showing cited pages in `<laceleaf-page-viewer>` (`viewer.show(hit)`)
  - Saving and reverting user edits in a keyed bucket table (`add_table(..., mode="append")`,
    `COALESCE` SQL join on read, `delete_rows` with tuple keys)
  - Inspecting a text-cell citation (`b.cite(unit_ref, field=..., quote=...)` -> quote + cell text)
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import laceleaf
import laceleaf_tools
from laceleaf import ui

FIXES_TYPES = {"file": "VARCHAR", "field": "VARCHAR", "value": "VARCHAR"}

INDEX = """<!doctype html><meta charset="utf-8"><title>Laceleaf example</title>
<link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css">
<script type="module" src="/laceleaf/ui/index.js"></script>
<style>
  body { font: 14px/1.4 system-ui, sans-serif; margin: 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  form, .box { margin-bottom: 12px; }
  .hit { padding: 6px; border-bottom: 1px solid #e2e8f0; cursor: pointer; }
  .hit:hover { background: #f8fafc; }
  mark { background: #fde68a; }
</style>
<section>
  <form id="search"><input id="q" placeholder="Search documents…"><button>Find</button></form>
  <div id="results"></div>
  <div class="box">
    <h3>Saved notes / corrections (keyed bucket table)</h3>
    <form id="fix">
      <input id="fix-file" placeholder="file.pdf" required>
      <input id="fix-value" placeholder="corrected value (e.g. 0)" required>
      <button>Save fix</button>
    </form>
    <div id="fixes"></div>
    <div id="cite-text"></div>
  </div>
</section>
<section><laceleaf-page-viewer id="viewer"></laceleaf-page-viewer></section>
<script>
const viewer = document.getElementById("viewer");
const results = document.getElementById("results");
const fixesEl = document.getElementById("fixes");
const citeText = document.getElementById("cite-text");

document.getElementById("search").onsubmit = async (e) => {
  e.preventDefault();
  const term = document.getElementById("q").value.trim();
  const hits = await (await fetch("/api/find?term=" + encodeURIComponent(term))).json();
  results.replaceChildren(...hits.map((h) => {
    const div = document.createElement("div");
    div.className = "hit";
    div.textContent = `${h.file} p.${h.page}: ${h.snippet || ""}`;
    div.onclick = () => {
      viewer.show(h);
      document.getElementById("fix-file").value = h.file;
    };
    return div;
  }));
  if (!hits.length) results.textContent = `No documents mention "${term}".`;
};

async function loadFixes() {
  const rows = await (await fetch("/api/files")).json();
  fixesEl.replaceChildren(...rows.map((r) => {
    const div = document.createElement("div");
    div.textContent = `${r.file}: ${r.summary}${r.edited ? " [edited]" : ""} `;
    if (r.edited) {
      const btn = document.createElement("button");
      btn.textContent = "Revert";
      btn.onclick = async () => {
        await fetch("/api/fix", {
          method: "DELETE", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({file: r.file, field: "summary"}),
        });
        loadFixes();
      };
      div.append(btn);
    }
    if (r.cite_ref) {
      const citeBtn = document.createElement("button");
      citeBtn.textContent = "Cite cell";
      citeBtn.onclick = async () => {
        const c = await (await fetch("/api/cell-cite?ref=" + encodeURIComponent(r.cite_ref))).json();
        citeText.textContent = `Quoted "${c.quote}" from ${c.found_in}.${c.field}: ${c.text}`;
      };
      div.append(" ", citeBtn);
    }
    return div;
  }));
}

document.getElementById("fix").onsubmit = async (e) => {
  e.preventDefault();
  await fetch("/api/fix", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      file: document.getElementById("fix-file").value.trim(),
      field: "summary",
      value: document.getElementById("fix-value").value,
    }),
  });
  loadFixes();
};
loadFixes();
</script>
"""


def _find_rows(bucket: laceleaf.Bucket, term: str) -> list[dict[str, object]]:
    if not term:
        return []
    rows = bucket["page_text"].search(term, snippets=True, highlights=True, limit=50).to_records()
    keys = ("file", "page", "snippet", "match_spans", "highlights", "cite", "surface", "unit_ref")
    return [{k: r[k] for k in keys if k in r} for r in rows]


def _file_rows(bucket: laceleaf.Bucket) -> list[dict[str, object]]:
    rows = bucket.sql("""
        SELECT f.file,
               COALESCE(x.value, p.text, '') AS summary,
               COALESCE(p.text, '') AS source_text,
               (x.value IS NOT NULL) AS edited,
               p.unit_ref AS page_unit_ref
        FROM files f
        LEFT JOIN page_text p ON p.file = f.file AND p.page = 1
        LEFT JOIN fixes x ON x.file = f.file AND x.field = 'summary'
        ORDER BY f.file
    """).rows()
    for r in rows:
        raw = str(r.get("source_text") or "")
        snippet = raw.strip()[:40].strip()
        pos = raw.find(snippet) if snippet else -1
        r["cite_ref"] = (
            bucket.cite(r["page_unit_ref"], field="text", quote=snippet, at=pos).ref
            if r["page_unit_ref"] and snippet and pos >= 0
            else None
        )
    return rows


class ExampleHandler(BaseHTTPRequestHandler):
    bucket: laceleaf.Bucket

    def do_GET(self) -> None:
        if ui.handle_http(self, self.bucket):
            return
        url = urlsplit(self.path)
        qs = parse_qs(url.query)
        if url.path == "/":
            self._send(200, "text/html; charset=utf-8", INDEX.encode("utf-8"))
        elif url.path == "/api/find":
            self._json(200, _find_rows(self.bucket, (qs.get("term") or [""])[0].strip()))
        elif url.path == "/api/files":
            self._json(200, _file_rows(self.bucket))
        elif url.path == "/api/cell-cite":
            c = self.bucket.read((qs.get("ref") or [""])[0])
            self._json(200, {"ref": c.ref, "found_in": c.found_in, "field": c.field, "quote": c.quote, "text": c.text})
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/fix":
            return self._send(404, "text/plain; charset=utf-8", b"not found")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.bucket.add_table(
            "fixes",
            [{"file": body["file"], "field": body.get("field", "summary"), "value": str(body["value"])}],
            key=["file", "field"],
            mode="append",
        )
        self._json(200, {"ok": True})

    def do_DELETE(self) -> None:
        if urlsplit(self.path).path != "/api/fix":
            return self._send(404, "text/plain; charset=utf-8", b"not found")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.bucket.delete_rows("fixes", [(body["file"], body.get("field", "summary"))])
        self._json(200, {"ok": True})

    def _json(self, status: int, obj: object) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(obj, default=str).encode("utf-8"))

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def make_handler(bucket: laceleaf.Bucket) -> type[BaseHTTPRequestHandler]:
    """Return a stdlib request handler bound to `bucket`."""
    if "fixes" not in bucket.names():
        bucket.add_table("fixes", [], key=["file", "field"], types=FIXES_TYPES)
    return type("Handler", (ExampleHandler,), {"bucket": bucket})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("docs"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with laceleaf.open(args.data / ".laceleaf.bucket", create=True) as bucket:
        bucket.sync_folder("files", args.data, suffixes="pdf")
        laceleaf_tools.read_pages(bucket, "files")
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bucket))
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
