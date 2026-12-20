"""Name speakers, served by a plain http.server.

    python examples/plain/speakers_server.py BUCKET [--port N] [--host H]

Prints the page URL on stdout once listening. The bucket needs `files` (audio or video), `sections`,
`transcripts` and `voice_guesses`; the page stores `section_names`, `voice_names` and `clip_notes`.
"""
from __future__ import annotations

import argparse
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
    "/": HERE / "speakers.html",
    "/speakers.css": HERE / "speakers.css",
}
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}

# A stored empty name means unknown; no row means no decision. A voice row lists the section ids it named, so a
# name follows its sections when diarization reruns and reuses voice ids. clip_notes is shared with the clips page.
TABLES = {
    "section_names": ("section_id", {"section_id": "VARCHAR", "file": "VARCHAR", "name": "VARCHAR", "flag": "VARCHAR"}),
    "voice_names": (("file", "voice"), {"file": "VARCHAR", "voice": "VARCHAR", "name": "VARCHAR", "sections": "VARCHAR[]"}),
    "clip_notes": ("note_id", {"note_id": "VARCHAR", "file": "VARCHAR", "t": "DOUBLE", "text": "VARCHAR"}),
}

# Decisions whose section or voice no longer exists in its recording.
LOST = """SELECT 'section' AS kind, file, section_id AS target, name, flag FROM section_names d
    WHERE NOT EXISTS (SELECT 1 FROM sections s WHERE s.section_id = d.section_id)
  UNION ALL SELECT 'voice', file, voice, name, NULL FROM voice_names v
    WHERE NOT EXISTS (SELECT 1 FROM sections s WHERE s.file = v.file AND list_contains(v.sections, s.section_id))"""

# GET /api/<name>?file=... runs one of these. A query that mentions $file needs the parameter.
QUERIES = {
    # A section's name: its own, else the name stored with it in a voice row's section list (the row for its
    # current voice wins when it sits in two), else its current voice's name while that voice still holds a
    # section the row lists.
    "timeline": """
        WITH s AS (SELECT section_id, file, t0, t1, voice FROM sections WHERE file = $file),
        listed AS (SELECT voice AS lv, name, unnest(sections) AS section_id FROM voice_names WHERE file = $file),
        pick AS (SELECT s.section_id, first(l.name ORDER BY (l.lv IS NOT DISTINCT FROM s.voice) DESC, l.lv) AS listed_name
                 FROM s JOIN listed l USING (section_id) GROUP BY s.section_id),
        held AS (SELECT v.voice, v.name FROM voice_names v WHERE v.file = $file
                 AND v.voice IN (SELECT l.lv FROM listed l JOIN s ON s.section_id = l.section_id AND s.voice = l.lv))
        SELECT s.section_id, s.t0, s.t1, s.voice, coalesce(d.name, p.listed_name, v.name) AS name, d.flag,
               coalesce(p.listed_name, v.name) AS voice_name, g.name AS guess, g.confidence, g.two_people_score
        FROM s LEFT JOIN section_names d USING (section_id) LEFT JOIN pick p USING (section_id)
        LEFT JOIN held v ON v.voice = s.voice
        LEFT JOIN voice_guesses g ON g.file = s.file AND g.voice = s.voice
        ORDER BY s.t0""",
    # Each recording with its section count, sections still without a name (a section marked unknown counts as
    # decided), and orphaned decisions. Same name resolution as `timeline`.
    "recordings": f"""
        WITH listed AS (SELECT file, voice AS lv, name, unnest(sections) AS section_id FROM voice_names),
        pick AS (SELECT s.section_id, first(l.name ORDER BY (l.lv IS NOT DISTINCT FROM s.voice) DESC, l.lv) AS listed_name
                 FROM sections s JOIN listed l ON l.file = s.file AND l.section_id = s.section_id GROUP BY s.section_id),
        held AS (SELECT v.file, v.voice, v.name FROM voice_names v JOIN (SELECT DISTINCT l.file, l.lv AS voice FROM listed l
                 JOIN sections s ON s.file = l.file AND s.section_id = l.section_id AND s.voice = l.lv) h USING (file, voice)),
        unnamed AS (SELECT s.file, count(*) AS n FROM sections s LEFT JOIN section_names d USING (section_id)
                    LEFT JOIN pick p USING (section_id) LEFT JOIN held v ON v.file = s.file AND v.voice = s.voice
                    WHERE coalesce(d.name, p.listed_name, v.name) IS NULL GROUP BY s.file)
        SELECT f.file, f.unit_ref, (SELECT count(*) FROM sections s WHERE s.file = f.file) AS sections,
               coalesce((SELECT n FROM unnamed u WHERE u.file = f.file), 0) AS to_name,
               (SELECT count(*) FROM ({LOST}) o WHERE o.file = f.file) AS orphans
        FROM files f WHERE f.kind IN ('audio', 'video') ORDER BY f.file""",
    "voice_names": "SELECT voice, name, sections FROM voice_names WHERE file = $file",
    "section_names": "SELECT section_id, name FROM section_names WHERE file = $file",
    "notes": "SELECT note_id, t, text FROM clip_notes WHERE file = $file ORDER BY t",
    # Names known in any recording, for Tab completion: decided names first, then guesses.
    "names": """
        SELECT name, min(rank) AS rank FROM (
            SELECT name, 0 AS rank FROM section_names UNION ALL SELECT name, 0 FROM voice_names
            UNION ALL SELECT name, 1 FROM voice_guesses)
        WHERE name IS NOT NULL AND trim(name) <> '' GROUP BY name ORDER BY rank, name""",
    "guesses": "SELECT voice, quote FROM voice_guesses WHERE file = $file",
    "transcript": """
        SELECT s.section_id, string_agg(t.text, ' ' ORDER BY t.t0) AS text
        FROM sections s JOIN transcripts t ON t.file = s.file AND t.t0 < s.t1 AND t.t1 > s.t0
        WHERE s.file = $file GROUP BY s.section_id""",
}


def patch_sections(b: laceleaf.Bucket, file: str, patches: list[dict]) -> None:
    """Store {section_id, name} or {section_id, flag} patches; the column a patch leaves out keeps its value."""
    ids = [p["section_id"] for p in patches]
    stored = {r["section_id"]: r for r in b.sql(
        "SELECT section_id, file, name, flag FROM section_names WHERE list_contains($ids, section_id)", {"ids": ids}).rows()}
    rows = [{"section_id": p["section_id"], "file": file, "name": None, "flag": None} | stored.get(p["section_id"], {}) | p
            for p in patches]
    b.add_table("section_names", rows, key="section_id")


def name_voices(b: laceleaf.Bucket, body: dict) -> dict:
    """{file, set: [{voice, name, sections}], delete: [voice], sections: [{section_id, name}]}"""
    file = body["file"]
    b.add_table("voice_names", [{"file": file, **r} for r in body["set"]], key=("file", "voice"))
    if body["delete"]:
        b.delete_rows("voice_names", [(file, v) for v in body["delete"]])
    if body["sections"]:
        patch_sections(b, file, body["sections"])
    return {}


def set_section(b: laceleaf.Bucket, body: dict) -> dict:
    """{file, section_id, name} or {file, section_id, flag}"""
    patch_sections(b, body["file"], [{k: v for k, v in body.items() if k in ("section_id", "name", "flag")}])
    return {}


def clear_recording(b: laceleaf.Bucket, body: dict) -> dict:
    """{file}: removes every name and mark in the recording."""
    params = {"file": body["file"]}
    sections = [r[0] for r in b.sql("SELECT section_id FROM section_names WHERE file = $file", params).fetchall()]
    voices = [tuple(r) for r in b.sql("SELECT file, voice FROM voice_names WHERE file = $file", params).fetchall()]
    if sections:
        b.delete_rows("section_names", sections)
    if voices:
        b.delete_rows("voice_names", voices)
    return {"removed": len(sections) + len(voices)}


def add_note(b: laceleaf.Bucket, body: dict) -> dict:
    """{file, t, text}"""
    b.add_table("clip_notes", [{"note_id": uuid.uuid4().hex, "file": body["file"], "t": body["t"], "text": body["text"]}],
                key="note_id")
    return {}


ACTIONS = {"/api/name-voices": name_voices, "/api/section": set_section, "/api/clear": clear_recording,
           "/api/note": add_note}


class Handler(BaseHTTPRequestHandler):
    bucket: laceleaf.Bucket
    # Writes read rows before they store them, so one request touches the bucket at a time.
    lock = threading.Lock()

    def do_GET(self) -> None:
        if ui.handle_http(self, self.bucket):  # /laceleaf/file/<ref> (HTTP Range) and /laceleaf/peaks/<ref>
            return
        url = urlsplit(self.path)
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
