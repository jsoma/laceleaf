"""Scenario 4: sampled video frames, text chunks, offline embeddings, and semantic/hybrid search.

A variable-frame-rate council video starting at 10 s is sampled every 0.5 s; each sample's frame cites the
`[t0, t1)` it is on screen. Minutes (UTF-8 with CRLF and accents), a Japanese memo, and a PDF's page text are
chunked with exact character offsets,
embedded with the offline `hash` engine, and queried semantically and in hybrid RRF mode with Tantivy BM25.
Editing the minutes and refreshing replaces the search hits and drops stale text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import laceleaf
import laceleaf_tools
from laceleaf_tools import embed, ocr_pages

sys.path.insert(0, str(Path(__file__).parent))
import fixtures  # noqa: E402


def run(root: Path) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    out: dict[str, object] = {}
    (root / "minutes.txt").write_bytes("Café budget vote.\r\nRoad repair on Main Street is delayed.".encode())
    (root / "memo.txt").write_text("東京の橋梁補修契約について", encoding="utf-8")
    fixtures.pdf(root / "council.pdf", ["Bridge inspection report", "Library hours extended"])
    fixtures.video(root / "vote.mp4", 4, pts=[40, 41, 45, 46])
    with laceleaf.open(root / "bucket", create=True) as b:
        b.add_files("files", [root / "minutes.txt", root / "memo.txt", root / "council.pdf", root / "vote.mp4"])
        b.format_views()
        frames = b.frames("video", every=0.5).run(laceleaf_tools.video_frames, into="frames")
        out["frames"] = [(c.location.t0, c.location.t1) for c in frames.order("clip_t0").citations()]
        every_frame = b["video"].run(laceleaf_tools.video_frames, into="every_frame").order("t0").project("t0, t1")
        out["all_frames"] = [(round(t0, 3), round(t1, 3)) for t0, t1 in every_frame.fetchall()]

        b.define("passages", laceleaf.text_chunks, over=b.chunks("files", chars=40, overlap=10))
        b.define("page_text", ocr_pages(), over=b.pages("pdfs"))
        b.define("page_chunks", laceleaf.text_chunks, over=b.chunks("page_text", chars=16))
        b.define("vectors", embed(dim=64), over="passages")
        b.define("page_vectors", embed(dim=64), over="page_chunks")
        b.refresh()

        out["passages"] = b.sql("SELECT count(*) FROM passages").fetchone()
        hit = b["vectors"].similar("road repair", limit=1).project("text, cite, score").fetchone()
        cite = b.read(hit[1][0])
        out["semantic_top"] = [hit[0], round(hit[2], 3), cite.found_in, cite.start, cite.quote == hit[0]]
        out["hybrid"] = b["vectors"].similar("road repair", keywords=True, limit=2).project("text").fetchall()
        out["japanese_top"] = b["vectors"].similar("橋梁", limit=1).project("text").fetchone()
        page_hit = b["page_vectors"].similar("library hours", limit=1).citations()[0]
        out["page_hit_chain"] = [c.found_in for c in page_hit.chain()]

        (root / "minutes.txt").write_text("Pothole complaints rose sharply.")
        b.add_files("files", root / "minutes.txt")
        b.refresh()
        out["after_edit"] = b["vectors"].similar("pothole", limit=1).project("text").fetchone()
        out["old_text_gone"] = not b["vectors"].filter("text LIKE '%Road%'").fetchall()
    return out


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)), indent=2, ensure_ascii=False, default=str))
