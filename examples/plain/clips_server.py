"""Tag transcript passages and add notes at the playhead, served by a plain http.server.

    python examples/plain/clips_server.py BUCKET [--port N] [--host H]

Prints the page URL on stdout once listening. The bucket needs `files` (audio or video) and `transcripts`
(`transcript_id`, `file`, `t0`, `t1`, `text`); the page stores `clip_tags` and `clip_notes`.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import signal
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import laceleaf
from laceleaf import ui

HERE = Path(__file__).resolve().parent
FILES = {
    "/": HERE / "clips.html",
    "/clips.css": HERE / "clips.css",
    "/clips.js": HERE / "clips.js",
}
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}

# clip_notes is shared with the speakers page: both servers create it with these columns.
TABLES = {
    "clip_tags": ("clip_id", {"clip_id": "VARCHAR", "tags": "VARCHAR[]"}),
    "clip_notes": ("note_id", {"note_id": "VARCHAR", "file": "VARCHAR", "t": "DOUBLE", "text": "VARCHAR"}),
}

# GET /api/<name>?file=... runs one of these. A query that mentions $file needs the parameter.
QUERIES = {
    "recordings": """
        SELECT f.file, f.unit_ref, (SELECT count(*) FROM transcripts t WHERE t.file = f.file) AS passages,
               (SELECT count(*) FROM transcripts t JOIN clip_tags c ON c.clip_id = t.transcript_id
                WHERE t.file = f.file AND len(c.tags) > 0) AS tagged,
               (SELECT count(*) FROM clip_notes n WHERE n.file = f.file) AS notes
        FROM files f WHERE f.kind IN ('audio', 'video') ORDER BY f.file""",
    "clips": """
        SELECT t.transcript_id AS clip_id, t.t0, t.t1, t.text, coalesce(c.tags, []) AS tags
        FROM transcripts t LEFT JOIN clip_tags c ON c.clip_id = t.transcript_id
        WHERE t.file = $file ORDER BY t.t0""",
    "notes": "SELECT note_id, t, text FROM clip_notes WHERE file = $file ORDER BY t",
    # Every tag in use on any recording, for the tag box's suggestions and the tag filter.
    "tag_names": """
        SELECT DISTINCT tag FROM (SELECT unnest(tags) AS tag FROM clip_tags) WHERE tag <> '' ORDER BY lower(tag), tag""",
}

# GET /clips.csv. Tags are one per line inside their cell: a tag comes from a one-line box, so it never holds a
# newline, and commas or quotes in a tag stay as typed.
EXPORT = """
    WITH rows AS (
        SELECT 'passage' AS kind, t.file, t.t0 AS start, t.t1 AS "end", t.text, array_to_string(c.tags, chr(10)) AS tags
        FROM transcripts t JOIN clip_tags c ON c.clip_id = t.transcript_id WHERE len(c.tags) > 0
        UNION ALL SELECT 'note', file, t, NULL, text, NULL FROM clip_notes)
    SELECT kind, file, printf('%d:%04.1f', (round(start, 1) // 60)::INT, round(start, 1) % 60) AS at,
           start, "end", text, tags
    FROM rows ORDER BY file, start, kind"""


def export_csv(b: laceleaf.Bucket) -> bytes:
    out = io.StringIO()
    rows = b.sql(EXPORT).rows()
    writer = csv.writer(out)
    writer.writerow(["kind", "file", "at", "start", "end", "text", "tags"])
    writer.writerows([r[k] for k in ("kind", "file", "at", "start", "end", "text", "tags")] for r in rows)
    return out.getvalue().encode()


def tag(b: laceleaf.Bucket, body: dict) -> dict:
    """{clip_id, add: tag} or {clip_id, remove: tag}. Answers {tags} as stored, and {changed: false} when the tag
    was already there (add) or not there (remove)."""
    clip_id = body["clip_id"]
    found = b.sql("SELECT tags FROM clip_tags WHERE clip_id = $id", {"id": clip_id}).fetchall()
    tags = list(found[0][0] or []) if found else []
    if "add" in body:
        new = " ".join(str(body["add"]).split())
        if not new:
            raise ValueError("an empty tag")
        changed = new not in tags
        tags = [*tags, new] if changed else tags
    else:
        changed = body["remove"] in tags
        tags = [t for t in tags if t != body["remove"]]
    if changed:
        b.add_table("clip_tags", [{"clip_id": clip_id, "tags": tags}], key="clip_id")
    return {"tags": tags, "changed": changed}


def add_note(b: laceleaf.Bucket, body: dict) -> dict:
    """{file, t, text}"""
    b.add_table("clip_notes", [{"note_id": uuid.uuid4().hex, "file": body["file"], "t": body["t"], "text": body["text"]}],
                key="note_id")
    return {}


ACTIONS = {"/api/tag": tag, "/api/note": add_note}


class Handler(BaseHTTPRequestHandler):
    bucket: laceleaf.Bucket
    # A tag write reads the row before it stores it, so one request touches the bucket at a time.
    lock = threading.Lock()

    def do_GET(self) -> None:
        if ui.handle_http(self, self.bucket):  # /laceleaf/file/<ref> (HTTP Range) and /laceleaf/peaks/<ref>
            return
        url = urlsplit(self.path)
        if url.path == "/clips.csv":
            try:
                with self.lock:
                    body = export_csv(self.bucket)
            except laceleaf.LaceleafError as exc:
                return self.reply(400, {"error": f"{type(exc).__name__}: {exc}"})
            return self.send(200, body, "text/csv; charset=utf-8")
        if url.path.startswith("/api/"):
            sql = QUERIES.get(url.path.removeprefix("/api/"))
            if sql is None:
                return self.reply(404, {"error": f"no query {url.path}"})
            file = parse_qs(url.query).get("file", [None])[0]
            return self.run(lambda b: b.sql(sql, {"file": file} if "$file" in sql else None).rows())
        path = FILES.get(url.path)
        if path is None:
            return self.reply(404, {"error": f"no page {url.path}"})
        self.send(200, path.read_bytes(), TYPES[path.suffix])

    def do_POST(self) -> None:
        action = ACTIONS.get(urlsplit(self.path).path)
        if action is None:
            return self.reply(404, {"error": f"no action {self.path}"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.run(lambda b: action(b, body))

    def run(self, fn) -> None:
        try:
            with self.lock:
                result = fn(self.bucket)
        except Exception as exc:  # noqa: BLE001 - the page shows the message as "Not saved: ..."
            return self.reply(400 if isinstance(exc, (laceleaf.LaceleafError, KeyError, ValueError)) else 500,
                              {"error": f"{type(exc).__name__}: {exc}"})
        self.reply(200, result)

    def reply(self, status: int, obj) -> None:
        self.send(status, json.dumps(obj, default=str).encode(), "application/json")

    def send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bucket", type=Path)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with laceleaf.open(args.bucket) as b:
        names = b.names()
        for name, (key, types) in TABLES.items():
            if name not in names:
                b.add_table(name, [], key=key, types=types)
        Handler.bucket = b
        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
        print(f"http://{args.host}:{httpd.server_address[1]}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()


if __name__ == "__main__":
    main()
