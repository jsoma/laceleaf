"""Scenario 2: overlapping beats on shared PDFs using projects (`b.project`, `files=`, `tables=`).

The newsroom OCRs every PDF with RapidOCR. Alice prefers Surya for her projects. Project A extracts company
names from pages 1-2 with gpt-4; Project B extracts owners from pages 2-3 with gpt-5. Both define `names`,
joined cleanly via `b.sql(..., tables=...)` without typing internal schema prefixes. When Alice later switches
her OCR default to RapidOCR, existing projects A and B remain pinned to Surya across reopen, while new
project C inherits RapidOCR. B.pdf has identical bytes to A.pdf and is never cited in place of A.pdf.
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


def declare_sources(b: laceleaf.Bucket, *, alice_engine: str = "surya") -> None:
    newsroom = b.project("newsroom")
    alice = b.project("alice", files="SELECT file FROM assignment")
    alice.project("project_a")
    alice.project("project_b")
    newsroom.define("ocr", fakes.ocr(engine="rapidocr"), over=b.pages("pdfs"))
    alice.define("ocr", fakes.ocr(engine=alice_engine), over=b.pages("pdfs"))


def declare_projects(b: laceleaf.Bucket) -> list[str]:
    alice = b.project("alice")
    targets: list[str] = []
    for name, pages, model, label in (
        ("project_a", "page <= 2", "gpt-4", "company"),
        ("project_b", "page BETWEEN 2 AND 3", "gpt-5", "owner"),
    ):
        proj = alice.project(name)
        targets.append(
            proj.define(
                "names",
                fakes.extract(model=model, label=label),
                over=b.pages("pdfs"),
                where=f"{pages} -- the {label} pages",
                using="ocr",
            )
        )
    return targets


def run(root: Path) -> dict[str, object]:
    fixtures.pdf(root / "A.pdf", 3)
    (root / "B.pdf").write_bytes((root / "A.pdf").read_bytes())
    fakes.CALLS.clear()
    out: dict[str, object] = {}
    with laceleaf.open(root / "bucket", create=True) as b:
        b.add_files("files", {"A.pdf": root / "A.pdf", "B.pdf": root / "B.pdf"})
        b.format_views()
        b.add_table("assignment", [{"id": 1, "file": "A.pdf"}], key="id")
        declare_sources(b)
        targets = declare_projects(b)

        plan = b.plan(*targets)
        out["plan"] = str(plan).splitlines()
        out["plan_calls"] = sum(fakes.CALLS.values())
        b.refresh(*targets)
        out["night1_calls"] = dict(fakes.CALLS)

        alice = b.project("alice")
        pa, pb = alice.project("project_a"), alice.project("project_b")
        out["sql_join"] = b.sql(
            "SELECT a.name, b.name FROM a JOIN b USING (input_unit_ref) ORDER BY 1",
            tables={"a": pa["names"], "b": pb["names"]},
        ).fetchall()
        out["only_a"] = pa.sql(
            "SELECT name FROM names WHERE input_unit_ref NOT IN (SELECT input_unit_ref FROM b) ORDER BY 1",
            tables={"b": pb["names"]},
        ).fetchall()

        # Switch Alice's OCR default to RapidOCR for future projects; A and B remain pinned to Surya.
        surya_layer = alice.default("ocr")
        alice.define("ocr", fakes.ocr(engine="rapidocr"), over=b.pages("pdfs"))
        out["project_c_switched"] = alice.project("project_c").default("ocr") != surya_layer
        out["existing_pinned"] = [pa.default("ocr") == surya_layer, pb.default("ocr") == surya_layer]

        b.refresh("newsroom.ocr")
        out["newsroom_ocr_calls"] = fakes.CALLS["rapidocr"]
        out["newsroom_ocr_sources"] = sorted({c.found_in for c in b.project("newsroom")["ocr"].citations()})
        out["project_cite_sources"] = sorted({c.found_in for p in (pa, pb) for c in p["names"].citations()})

    fakes.CALLS.clear()
    with laceleaf.open(root / "bucket") as b:
        out["reopen_plan"] = str(b.plan(*targets)).splitlines()
        declare_sources(b, alice_engine="rapidocr")
        declare_projects(b)
        b.refresh(*targets)
        out["night2_calls"] = sum(fakes.CALLS.values())
    return out


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)), indent=2, default=str))
