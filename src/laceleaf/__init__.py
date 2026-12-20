"""laceleaf: search, cite and show a folder of documents, and remember what was already done.

    import laceleaf, laceleaf_tools
    from laceleaf import ui

    b = laceleaf.open("project.bucket", create=True)   # a directory; reopening it keeps everything
    b.sync_folder("files", "docs")                  # match the folder: adds, replaces, drops (or b.add_files("files", "docs/*.pdf"))
    laceleaf_tools.read_pages(b, "files")              # PDF page text, OCR for scans -> b["page_text"]; reruns skip unchanged files
    hits = b["page_text"].search('"water main"', snippets=True, highlights=True).rows()
    # hits[0]: {"file", "page", "text", "snippet", "match_spans", "unit_ref", "highlights": [{"x0", "y0", "x1", "y1", "page"}]}
    png = b.render_page(hits[0]["unit_ref"], page=hits[0]["page"])   # Path to that page's PNG; boxes are 0-1, origin top-left

A file type laceleaf does not read (.eml, .csv, logs)? Make your parser a tool; reruns, search and citations still work: help(laceleaf.tool).
More steps, each one call (help(laceleaf_tools.<name>) shows its rows):

    b.run(laceleaf_tools.html_text, over="files", into="web_text")    # .html visible text; laceleaf_tools.plain_text for .txt
    b.search(["page_text", "web_text"], q, snippets=True, highlights=True)   # one search over several text layers
    laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")   # scans + garbled stored text: re-read in each file's script
    b.cite(hits[0]["unit_ref"], quote="water main").to_dict()["highlights"]  # boxes for a saved quote
    b.run(laceleaf_tools.extract(schema=Record, model="anthropic/claude-haiku-5-5", input="selection"),
          over=b["page_text"], group_by="file", into="records")    # one cited record per file (drop input=, group_by= for per page)
    b.add_table("fixes", [{"file": "a.pdf", "field": "amount", "value": "0"}], key=["file", "field"], mode="append")
    # Apply saved fixes on read with SQL COALESCE(TRY_CAST(f.value AS DOUBLE), r.amount); revert with b.delete_rows("fixes", [("a.pdf", "amount")])
    b.run(laceleaf_tools.transcribe_audio, over="files", into="transcripts")    # audio/video -> rows with t0, t1, text
    b.cite(hits[0]["unit_ref"], quote="water main").show()   # notebook: page image with box; t0=/t1= (or a Clip) plays audio

Web pages (in `do_GET`: `if ui.handle_http(self, b): return`, or `ui.wsgi_app(b)` / `ui.asgi_app(b)`):

    <link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css">
    <script type="module" src="/laceleaf/ui/index.js"></script>
    <laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>
    <laceleaf-player id="player" audio></laceleaf-player>
    <script>
      viewer.show(hit);   // a search(..., highlights=True).to_records() row (keep cite, highlights if trimming), or a citation
      // standalone (no Laceleaf server needed): viewer.src = url; viewer.citation = citeDict; (or viewer.highlights = boxes)
      // audio/video: player.src = ui.file_url(ref); player.setAttribute("peaks-src", ui.peaks_url(ref)); player.rows = segs;
    </script>
    # Transcript, table, citation, inspector, gallery and more: help(laceleaf.ui) and ui/ELEMENTS.md next to this file.

Rules:
- Use laceleaf for PDF text, OCR, search, page images, highlight boxes, extraction and transcription; do not reimplement them.
- Save user edits/corrections in a keyed bucket table (`b.add_table(..., mode="append")`) instead of sidecar JSON files.
- Only `laceleaf`, `laceleaf_tools` (alias `laceleaf.tools`), `laceleaf.ui` and `laceleaf.offline` are public. Other modules change without notice.
- Bare words must all match; join them with OR to match any. Quote a phrase to match it as a phrase.
- Complete runnable app: `example_app.py`, AGENTS.md next to this file. Methods: help(laceleaf.Bucket), help(laceleaf.Relation).
"""
import importlib
import sys
from importlib import metadata as _metadata
from typing import TYPE_CHECKING, Any

# Names a tool or caller annotates with (laceleaf.Page, laceleaf.Bucket, ...) are re-exported `as` themselves: importable and
# typed, but off `__all__`, so help(laceleaf) and dir(laceleaf) list what you call, not every type you get back.
from .bucket import Bucket as Bucket
from .bucket import Groups as Groups
from .bucket import Relation as Relation
from .bucket import open
from .core.spec import ConfiguredTool as ConfiguredTool
from .core.spec import InputHandle as InputHandle
from .core.spec import tool
from .errors import LaceleafError, Stop
from .offline import is_offline
from .offline import model_dir as model_dir
from .offline import register_model as register_model
from .offline import unregister_model as unregister_model
from .pdfs.ops import PDFIUM_LOCK as PDFIUM_LOCK
from .pdfs.ops import OcrGateDecision as OcrGateDecision
from .pdfs.ops import pdfium_text as pdfium_text
from .pipeline.project import Project as Project
from .pipeline.run import AcceptSummary as AcceptSummary
from .pipeline.run import Preview as Preview
from .pipeline.run import RunProgress as RunProgress
from .pipeline.usage import report_usage
from .search.vectors import VectorMatch as VectorMatch
from .search.vectors import VectorSearchResult as VectorSearchResult
from .search.vectors import nearest
from .sources.splitters import text_chunks
from .units import Batch as Batch
from .units import Box as Box
from .units import Chunk as Chunk
from .units import Citation as Citation
from .units import Clip as Clip
from .units import Document as Document
from .units import File as File
from .units import Page as Page
from .units import PageChar as PageChar
from .units import PluginUnit as PluginUnit
from .units import Point as Point
from .units import Region as Region
from .units import Result as Result
from .units import Row as Row
from .units import Selection as Selection
from .units import TextSpan as TextSpan
from .units import TimeRange as TimeRange
from .units import WholeFile as WholeFile
from .units.display import CitationList as CitationList
from .units.display import DisplayView as DisplayView
from .units.display import register_display as register_display
from .units.display import render, show
from .units.display import unregister_display as unregister_display
from .units.plugins import OpaqueLocation as OpaqueLocation
from .units.plugins import register_location as register_location
from .units.plugins import register_unit_adapter as register_unit_adapter
from .units.plugins import unregister_location as unregister_location
from .units.plugins import unregister_unit_adapter as unregister_unit_adapter

if TYPE_CHECKING:
    import laceleaf_tools as tools

    from . import offline as offline
    from . import ui as ui

try:
    __version__: str = _metadata.version("laceleaf")
except _metadata.PackageNotFoundError:
    __version__ = "0.0.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset({"offline", "ui"})


def __getattr__(name: str) -> Any:
    if name == "tools":
        mod = importlib.import_module("laceleaf_tools")
        sys.modules["laceleaf.tools"] = mod
        globals()[name] = mod
        return mod
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__))

__all__ = [
    "__version__",
    "open",
    "tool",
    "text_chunks",
    "nearest",
    "show",
    "render",
    "report_usage",
    "is_offline",
    "LaceleafError",
    "Stop",
    "ui",
    "tools",
    "offline",
]
