"""Offline stand-ins for billed tools, with exact call counters, and the overlapping-beats declarations.

The tools are module-level `@laceleaf.tool` functions with JSON settings, so a recipe that uses them is refreshed
by a later process without being defined again.
"""
import json
import os
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any

import laceleaf

CALLS: Counter[str] = Counter()
TESTS = Path(__file__).resolve().parent
SRC = TESTS.parent / "src"


def in_new_process(code: str, *paths: Path) -> Any:
    """Run `code` in a fresh interpreter (this venv's python) and return the JSON its last line prints."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in (SRC, TESTS, *paths))}
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True,
                          check=False, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def manifest_state(path: Path | str) -> tuple[int, int]:
    """The manifest file's inode and version: both stay put when nothing is written."""
    manifest = Path(path) / "manifest.json"
    return manifest.stat().st_ino, int(json.loads(manifest.read_text())["version"])


@laceleaf.tool(columns={"text": str})
def ocr(page: laceleaf.Page, *, engine: str) -> dict[str, Any]:
    """Pretend OCR: one call per page, counted per engine."""
    CALLS[engine] += 1
    text = page.text() or f"{page.file} page {page.number}"
    return {"text": text, "cite": page.cite(bbox=(0.1, 0.1, 0.9, 0.2))}


@laceleaf.tool(columns={"name": str})
def extract(page: laceleaf.Page, *, model: str, label: str) -> dict[str, Any]:
    """Pretend LLM extraction from the page's OCR row (its one `using=` layer), counted per model."""
    CALLS[model] += 1
    (rows,) = page.using.values()
    return {"name": f"{label} on page {page.number}", "cite": rows[0]["cite"]}


@laceleaf.tool(columns={"pages": int})
def count_pages(file: laceleaf.File) -> dict[str, Any]:
    CALLS["count_pages"] += 1
    return {"pages": file.page_count, "cite": file.cite(page=1) if file.page_count else file.cite()}


@laceleaf.tool(columns={"text": str})
def read_text(file: laceleaf.File) -> dict[str, Any]:
    """The whole text of a file, one row per file."""
    CALLS["read_text"] += 1
    return {"text": file.text()}


@laceleaf.tool(columns={"summary": str})
def summarize(row: Any, *, model: str, field: str = "text") -> dict[str, Any]:
    """Pretend summary of a result row's `field`, counted per model."""
    CALLS[model] += 1
    return {"summary": str(row[field])[:12]}


TARGETS = ["alice.project_a.names", "alice.project_b.names"]


def declare_beats(b: laceleaf.Bucket, *, alice_engine: str = "surya") -> list[str]:
    """The newsroom's, Alice's and her two projects' declarations. Rerunning them changes nothing.

    The projects are made before Alice's first define. Each reads `ocr` from Alice, and keeps the one it first
    used when Alice later switches engines.
    """
    newsroom = b.project("newsroom")
    alice = b.project("alice", files="SELECT file FROM assignment")
    project_a = alice.project("project_a")
    project_b = alice.project("project_b")
    newsroom.define("ocr", ocr(engine="rapidocr"), over=b.pages("pdfs"))
    alice.define("ocr", ocr(engine=alice_engine), over=b.pages("pdfs"))
    project_a.define("names", extract(model="gpt-4", label="company"), over=b.pages("pdfs"),
                     where="page <= 2 -- the company pages", using="ocr")
    project_b.define("names", extract(model="gpt-5", label="owner"), over=b.pages("pdfs"),
                     where="page BETWEEN 2 AND 3 -- the owner pages", using="ocr")
    return TARGETS


def counts(printed: object) -> str:
    """What a plan or summary prints, without its `notice: ...` lines."""
    return "\n".join(line for line in str(printed).splitlines() if not line.startswith("notice: "))
