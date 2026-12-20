"""Scenario 3: overnight incremental refresh over a synced folder tree.

`county/` holds top-level county records and a `county/courts/` subdirectory, synced into `"files"`
under `prefix="county"`. Three recipes chain: page OCR, extraction reading the OCR, and chunks over
extracted names. Ingest never runs tools, `plan()` is free, `refresh(target)` computes only what
the target needs, corrupt and empty PDFs surface in `errors()`, and removing top-level `county/*.pdf`
files preserves `county/courts/`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import laceleaf

sys.path.insert(0, str(Path(__file__).parent))
import fakes  # noqa: E402
import fixtures  # noqa: E402


def declare(b: laceleaf.Bucket) -> None:
    b.format_views()
    b.define("page_text", fakes.ocr(engine="rapidocr"), over=b.pages("pdfs"))
    b.define("summaries", fakes.extract(model="gpt-4", label="summary"), over=b.pages("pdfs"), using="page_text")
    b.define("name_chunks", laceleaf.text_chunks, over=b.chunks("summaries", chars=8, field="name"))


def run(root: Path) -> dict[str, object]:
    county, courts = root / "county", root / "county" / "courts"
    fixtures.pdf(county / "report.pdf", 2)
    fixtures.pdf(courts / "docket.pdf", 1)
    fixtures.pdf(courts / "ruling.pdf", 1)
    fakes.CALLS.clear()
    out: dict[str, object] = {}
    with laceleaf.open(root / "bucket", create=True) as b:
        b.sync_folder("files", county, prefix="county")
        out["files"] = b.sql("SELECT file, scope FROM files ORDER BY file").fetchall()
        declare(b)
        out["night1_plan"] = str(b.plan()).splitlines()
        out["calls_after_ingest_and_plan"] = sum(fakes.CALLS.values())

        b.refresh("summaries")
        out["target_refresh_calls"] = dict(fakes.CALLS)
        out["untouched_target"] = b["name_chunks"].limit(1).fetchone()

        b.refresh()
        cite = b["page_text"].filter("file = ?", params=["county/courts/docket.pdf"]).limit(1).citations()[0]

        fakes.CALLS.clear()
        fixtures.pdf(county / "budget.pdf", 1)
        fixtures.pdf(county / "report.pdf", ["revised report page 1", "report page 2"])
        b.sync_folder("files", county, prefix="county")
        out["out_of_date_before_refresh"] = sorted(
            b.status().filter("state = 'out_of_date'").project("layer, unit_ref").fetchall()
        )
        out["night2_plan"] = str(b.plan()).splitlines()
        out["night2_plan_calls"] = sum(fakes.CALLS.values())
        b.refresh()
        out["night2_calls"] = dict(fakes.CALLS)

        (courts / "docket.pdf").write_bytes(b"%PDF-1.4 broken")
        (courts / "ruling.pdf").write_bytes(b"")
        b.sync_folder("files", county, prefix="county")
        out["errors"] = sorted(b.errors().project("layer, unit_ref, code").fetchall())
        try:
            b.read(cite)
            out["old_court_cite"] = "readable"
        except laceleaf.LaceleafError as exc:
            out["old_court_cite"] = exc.code

        for path in county.glob("*.pdf"):
            path.unlink()
        b.sync_folder("files", county, prefix="county")
        out["after_emptying_county"] = b.sql("SELECT file, error IS NOT NULL FROM files ORDER BY file").fetchall()
        fakes.CALLS.clear()
        b.refresh()
        out["final_calls"] = sum(fakes.CALLS.values())
        out["final_status"] = sorted(b.status().project("layer, state").distinct().fetchall())
    return out


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)), indent=2, default=str))
