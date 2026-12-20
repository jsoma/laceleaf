"""Scenario 1: a mixed FOIA and council drop in one folder, never sorted by hand.

Kind and MIME come from file bytes: an extensionless PDF, HTML and XML error pages saved as `.pdf`,
text mentioning `%PDF-`, images with and without extensions, audio with cover art, silent and AV video,
a ZIP named `.pdf`, random bytes named `.bin`, and an encrypted PDF. A council video is captioned per
half second (trimming drops its tail from search), and a ZIP of CSVs stays opaque at ingest until the
`unzip_csv` recipe reads it (replacement adds, edits, and removes rows).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import laceleaf
from laceleaf_tools import unzip_csv

sys.path.insert(0, str(Path(__file__).parent))
import fakes  # noqa: E402
import fixtures  # noqa: E402


@laceleaf.tool(columns={"w": int})
def snapshot_box(file: laceleaf.File) -> dict[str, object]:
    return {"w": 3, "cite": file.cite(bbox=(0, 0, 1, 1))}


def make_drop(drop: Path) -> None:
    drop.mkdir(parents=True)
    fixtures.pdf(drop / "record", 3)
    (drop / "missing.pdf").write_bytes(b"\xef\xbb\xbf<!-- cdn --><!DOCTYPE html><html><title>404</title></html>")
    (drop / "denied.pdf").write_bytes(b'<?xml version="1.0"?><Error><Code>AccessDenied</Code></Error>')
    (drop / "notes.txt").write_text("Clerk notes: the scanner writes files that start with %PDF-1.7.\n")
    (drop / "long.txt").write_bytes(b"a" * 4095 + "é and more".encode())
    Image.new("RGB", (1, 1)).save(drop / "pixel.png")
    Image.new("RGB", (3, 2)).save(drop / "snapshot", format="PNG")
    Image.new("RGB", (2, 2)).save(drop / "scan.webp")
    Image.new("L", (2, 2)).save(drop / "sheets.tiff", save_all=True, append_images=[Image.new("L", (2, 2))])
    fixtures.wav(drop / "meeting.wav")
    fixtures.covered_audio(drop / "album.mp3", "mp3")
    fixtures.covered_audio(drop / "album.m4a", "mp4")
    fixtures.video(drop / "council.mp4", 6)
    fixtures.video(drop / "broadcast.mp4", 3, audio=True)
    fixtures.archive(drop / "tables.zip", {"stay.csv": "id,amount\n001,10\n", "gone.csv": "id\n9\n"})
    fixtures.archive(drop / "export.pdf", {"inner.csv": "a\n1\n"})
    (drop / "rand.bin").write_bytes(bytes(range(256)) * 10)
    (drop / "sealed.pdf").write_bytes(fixtures.pdf_bytes(["secret"], encrypted=True))


def run(root: Path) -> dict[str, object]:
    drop = root / "drop"
    make_drop(drop)
    fakes.CALLS.clear()
    out: dict[str, object] = {}
    with laceleaf.open(root / "bucket", create=True) as b:
        b.sync_folder("files", drop, prefix="board")
        out["ingest_calls"] = sum(fakes.CALLS.values())
        out["kinds"] = b.sql("SELECT file, kind, mime, error IS NOT NULL AS error FROM files ORDER BY file").fetchall()
        views = b.format_views()
        out["view_counts"] = {name: len(rel.fetchall()) for name, rel in views.items()}

        boxes = b["images"].filter("file = 'board/snapshot'").run(snapshot_box, into="snapshot_boxes")
        out["extensionless_png_image"] = boxes.citations()[0].page_image().suffix

        b.define("segments", fakes.describe, over=b.clips("video", seconds=0.5), where="file = 'board/council.mp4'")
        b.define("records", unzip_csv, over="files", where="mime = 'application/zip'")
        b.refresh()
        out["caption_calls"] = fakes.CALLS["caption"]
        out["tail_hits_before_trim"] = len(b["segments"].search("closing").fetchall())
        out["records"] = sorted(b.sql("SELECT file, member, row, values FROM records").fetchall())

        fixtures.video(drop / "council.mp4", 2)
        fixtures.archive(drop / "tables.zip", {"stay.csv": "id,amount\n001,12\n", "new.csv": "id\n2\n"})
        b.sync_folder("files", drop, prefix="board")
        b.refresh()
        out["tail_hits_after_trim"] = len(b["segments"].search("closing").fetchall())
        out["records_after_replace"] = sorted(
            b.sql("SELECT member, row, values FROM records WHERE file = 'board/tables.zip'").fetchall()
        )

        fixtures.archive(drop / "tables.zip", {})
        b.sync_folder("files", drop, prefix="board")
        b.refresh("records")
        out["empty_zip"] = (
            b.sql("SELECT count(*) FROM records WHERE file = 'board/tables.zip'").fetchone(),
            b.errors().filter("layer = 'records'").fetchall(),
        )
        (drop / "tables.zip").write_bytes(b"PK\x03\x04truncated")
        b.sync_folder("files", drop, prefix="board")
        b.refresh("records")
        out["broken_zip_errors"] = b.errors().filter("layer = 'records'").project("state, code").fetchall()
    return out


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)), indent=2, default=str))
