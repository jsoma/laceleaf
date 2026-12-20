"""Conformance matrix for model tools that turn "the model said this" into a citation.

Each case runs one input branch x `input_mode` x model response through a fake engine and checks the
citation's file, page, grounding, `attempted_quote`, its `b.read(ref)` round trip, and the number of model
calls. `extract` runs every saved case. `find_mentions` shares its evidence code, so it runs one located and
one unlocated case per input. Previews and `parallel=4` run once per input.
A `ToolAdapter` says how to configure a tool and how its response JSON is shaped.

Settled policy: grounding order is model bbox, text match, OCR line, page. If neither quote nor value is located, cite the named
page with `grounding="page"` and `attempted_quote`, never a rejection. An invalid location (page outside the
input, bbox outside 0-1) gets one repair. Unlocated rows cite their parent rather than giving `cite=None`.
A Region maps crop-relative model boxes onto the page, grounds only on OCR lines fully inside the crop, and
falls back to the region box. Unsupported binaries fail with `invalid_argument` before any model call.
"""
from __future__ import annotations

import itertools
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, make_wav, scan_page_number, scan_pdf
from PIL import Image
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.schema import LINES_COLUMN_TYPE

QUOTE = "Acme Water Works LLC"
MISSING = "Acme Pumping Corp"
BOX = [0.1, 0.2, 0.3, 0.4]
PAGES = ["Cover memo", f"Vendor: {QUOTE}"]  # the quote is on page 2 of every PDF
FILES = ("a.pdf", "b.pdf")                    # grouped inputs run one group per file
STRADDLE = "Straddling footer"                # an OCR line that crosses the bottom edge of REGION
REGION = (0.0, 0.0, 1.0, 0.5)                 # the crop every Region input uses
# OCR lines for page 2 of the scanned PDF and for the image file: the quote inside REGION, one line across its edge
OCR_LINES = [{"text": f"Vendor: {QUOTE}", "x0": 0.1, "y0": 0.1, "x1": 0.7, "y1": 0.2},
             {"text": STRADDLE, "x0": 0.1, "y0": 0.45, "x1": 0.7, "y1": 0.55}]


def _on_region(box: list[float]) -> tuple[float, float, float, float]:
    """A crop-relative box mapped onto the page or image the crop is from."""
    x0, y0, x1, y1 = REGION
    w, h = x1 - x0, y1 - y0
    return (x0 + box[0] * w, y0 + box[1] * h, x0 + box[2] * w, y0 + box[3] * h)


class Finding(BaseModel):
    vendor: str | None = None
    payee: str | None = None   # null except in the `shared_quote` case, where it quotes the same words as vendor


# ---------------------------------------------------------------- tool adapters

@dataclass(frozen=True)
class ToolAdapter:
    """How the matrix drives one model tool: configure it, and shape a fake reply from canonical evidence.

    `respond` gets `{label: evidence or None}` for the labels `vendor` and `payee`, where evidence is
    `{"value", "quote", "page"?, "bbox"?}`; each output row must hold the value under the label's name and
    cite it with `Citation.label == label`.
    """

    name: str
    configure: Callable[..., Any]                          # (engine, *, source, input_mode, selection) -> tool
    respond: Callable[[dict[str, dict[str, Any] | None]], Any]
    per_mention: bool = False


def _extract_tool(engine: str, *, source: Any, input_mode: str, selection: bool) -> Any:
    return laceleaf_tools.extract(schema=Finding, engine=engine, source=source, input_mode=input_mode,
                               input="selection" if selection else "unit")


def _extract_reply(fields: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    return {"found": [{"field": label, **evidence} for label, evidence in fields.items() if evidence is not None]}


def _mentions_tool(engine: str, *, source: Any, input_mode: str, selection: bool) -> Any:
    return laceleaf_tools.find_mentions(QUOTE, engine=engine, source=source, input_mode=input_mode,
                                     input="selection" if selection else "unit")


def _mentions_reply(fields: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    found: list[dict[str, Any]] = []
    for evidence in fields.values():
        if evidence is None:
            continue
        entry: dict[str, Any] = {"quote": evidence["quote"], "before_context": "", "after_context": ""}
        if "page" in evidence:
            entry["page"] = evidence["page"]
        if "bbox" in evidence:
            entry["bbox"] = evidence["bbox"]
        found.append(entry)
    return {"found": found}


EXTRACT = ToolAdapter("extract", _extract_tool, _extract_reply)
FIND_MENTIONS = ToolAdapter("find_mentions", _mentions_tool, _mentions_reply, per_mention=True)

ADAPTERS = [EXTRACT, FIND_MENTIONS]


# ---------------------------------------------------------------- inputs

@dataclass(frozen=True)
class Input:
    """One input branch: the bucket it needs (`setup`), what it is run over (`over`), and where a good citation lands."""

    name: str
    modes: tuple[str, ...]
    page: int | None               # file page a located citation lands on
    model_page: int | None = 2     # page the model names when the prompt asks for one (attachment page for PDFs)
    file: str | None = "a.pdf"     # `Citation.file` of a located citation
    found: str | None = "text_match"
    unlocated: str = "page"
    grouped: bool = False
    selection: bool = False
    asks_page: bool = True         # the prompt asks for a page, so a bad-page reply is possible
    bbox_modes: tuple[str, ...] = ("pdf", "images")
    region: bool = False           # a crop: model boxes map onto the page, the unlocated fallback is the region box
    ocr_lines: bool = False        # OCR lines include STRADDLE, so the `straddle` case applies
    setup: Callable[[laceleaf.Bucket, Path], None] = field(default=lambda b, p: None, repr=False)
    over: Callable[[laceleaf.Bucket], Any] = field(default=lambda b: None, repr=False)


def _docs(b: laceleaf.Bucket, tmp: Path, files: tuple[str, ...] = FILES[:1]) -> None:
    if "docs" not in b.names("collection"):
        b.add_files("docs", [make_pdf(tmp / name, PAGES) for name in files])


def _scans(b: laceleaf.Bucket, tmp: Path) -> None:
    if "scans" in b.names("collection"):
        return
    b.add_files("scans", [scan_pdf(tmp / "a.pdf", 2)])
    b.pages("scans").run(laceleaf_tools.ocr_pages(engine=OCR_ENGINE), into="ocr", strict=True)


def _fake_ocr(image: Any) -> list[dict[str, Any]]:
    if scan_page_number(image) == 2:
        return OCR_LINES
    return [{"text": PAGES[0], "x0": 0.1, "y0": 0.1, "x1": 0.7, "y1": 0.2}]


def _image(b: laceleaf.Bucket, tmp: Path) -> None:
    Image.new("RGB", (200, 200), "white").save(tmp / "photo.png")
    b.add_files("imgs", [tmp / "photo.png"])
    b.add_table("img_ocr", [{"id": 1, "file": "photo.png", "text": "\n".join(x["text"] for x in OCR_LINES),
                             "lines": OCR_LINES}], key="id", types={"lines": LINES_COLUMN_TYPE})


def _notes(b: laceleaf.Bucket, _tmp: Path) -> None:
    b.add_table("notes", [{"id": 1, "body": f"Vendor: {QUOTE}"}], key="id")


def _page_text(b: laceleaf.Bucket, tmp: Path, files: tuple[str, ...] = FILES[:1]) -> None:
    _docs(b, tmp, files)
    b.pages("docs").run(laceleaf_tools.page_text(), into="pt", strict=True)


def _docs_both(b: laceleaf.Bucket, tmp: Path) -> None:
    _docs(b, tmp, FILES)


def _page_text_both(b: laceleaf.Bucket, tmp: Path) -> None:
    _page_text(b, tmp, FILES)


def _text_file(b: laceleaf.Bucket, tmp: Path) -> None:
    (tmp / "notes.txt").write_text(f"Vendor: {QUOTE}")
    b.add_files("txt", [tmp / "notes.txt"])


OCR_ENGINE = "conformance_ocr"
OCR_GROUNDING = "ocr_match"   # grounding label for a quote matched to an OCR line
# Unlocated grounding is "page" (citing the page itself) when the model named a valid page, "unit" when no page
# was asked for or named, and "region" on a Region. A located row quote is "text_match", like a file.
INPUTS = [
    Input("file_pdf", ("text", "pdf", "images"), page=2, setup=_docs, over=lambda b: b["docs"]),
    Input("file_pdf_ocr", ("text", "pdf", "images"), page=2, found=OCR_GROUNDING,
          setup=_scans, over=lambda b: b["scans"]),
    Input("file_text", ("text",), page=None, file="notes.txt", unlocated="unit", asks_page=False, bbox_modes=(),
          setup=_text_file, over=lambda b: b["txt"]),
    Input("page", ("text", "images"), page=2, unlocated="unit", asks_page=False,
          setup=_docs, over=lambda b: b.pages("docs").filter("page = 2")),
    Input("page_pdf", ("pdf",), page=2, model_page=1,
          setup=_docs, over=lambda b: b.pages("docs").filter("page = 2")),
    Input("row_page_text", ("text",), page=2, bbox_modes=(),
          setup=_page_text, over=lambda b: b["pt"].filter("page = 2")),
    Input("row_page_text_ocr", ("text",), page=2, bbox_modes=(),
          setup=_scans, over=lambda b: b["ocr"].filter("page = 2")),
    Input("row_column", ("text",), page=None, file=None, unlocated="unit", asks_page=False,
          bbox_modes=(), setup=_notes, over=lambda b: b["notes"]),
    Input("row_template", ("text",), page=None, file=None, unlocated="unit", asks_page=False,
          bbox_modes=(), setup=_notes, over=lambda b: b["notes"]),
    Input("selection_pages", ("pdf", "text", "images"), page=2, grouped=True, selection=True,
          setup=_docs_both, over=lambda b: b.pages("docs")),
    Input("grouped_rows", ("text",), page=2, grouped=True, selection=True, bbox_modes=(),
          setup=_page_text_both, over=lambda b: b["pt"]),
    Input("file_image_ocr", ("text", "images"), page=None, file="photo.png", found=OCR_GROUNDING, unlocated="unit",
          asks_page=False, bbox_modes=("images",), setup=_image, over=lambda b: b["imgs"]),
    # Regions: input_mode="pdf" is refused by design (a PDF attachment exposes text outside the crop).
    Input("region_pdf", ("text", "images"), page=2, unlocated="region", asks_page=False, bbox_modes=("images",),
          region=True, setup=_docs, over=lambda b: b.pages("docs").filter("page = 2").regions(box=REGION)),
    Input("region_pdf_ocr", ("text", "images"), page=2, found=OCR_GROUNDING, unlocated="region", asks_page=False,
          bbox_modes=("images",), region=True, ocr_lines=True,
          setup=_scans, over=lambda b: b.pages("scans").filter("page = 2").regions(box=REGION)),
    Input("region_image_ocr", ("text", "images"), page=None, file="photo.png", found=OCR_GROUNDING,
          unlocated="region", asks_page=False, bbox_modes=("images",), region=True, ocr_lines=True,
          setup=_image, over=lambda b: b.regions("imgs", box=REGION)),
]
SOURCES: dict[str, Callable[[laceleaf.Bucket], Any]] = {
    "file_pdf_ocr": lambda b: b["ocr"],
    "row_page_text": lambda b: "text",
    "row_page_text_ocr": lambda b: "text",
    "row_column": lambda b: "body",
    "row_template": lambda b: laceleaf_tools.Template("Note: {{ body }}"),
    "grouped_rows": lambda b: "text",
    "file_image_ocr": lambda b: b["img_ocr"],
    "region_pdf_ocr": lambda b: b["ocr"],
    "region_image_ocr": lambda b: b["img_ocr"],
}
# text_bbox: the model sends a valid bbox in text mode, where it has no coordinates; it must be ignored
CASES = ("found", "bbox", "text_bbox", "unlocated", "bad_page", "null", "shared_quote", "straddle")
LABELS = ("vendor", "payee")

# A row tool may cite only its own rows, so its page fallback is the row that came from the named page.
SOURCES_OF_ROWS = {"row_page_text": "pt", "row_page_text_ocr": "ocr", "grouped_rows": "pt"}


def _applies(inp: Input, mode: str, case: str) -> bool:
    if case == "bbox":
        return mode in inp.bbox_modes
    if case == "text_bbox":
        return mode == "text"
    if case == "bad_page":
        return inp.asks_page
    if case == "straddle":   # the quote is on an OCR line that is not fully inside the crop
        return inp.region and inp.ocr_lines
    return True


def _params() -> list[Any]:
    cells = [(adapter, inp, mode, case, 1, "saved")
             for adapter, inp, case in itertools.product(ADAPTERS, INPUTS, CASES) for mode in inp.modes
             if _applies(inp, mode, case) and (adapter is EXTRACT or case in ("found", "unlocated"))]
    cells += [(EXTRACT, inp, inp.modes[0], "found", 1, "preview") for inp in INPUTS]
    # Both files hold the same words, so a citation that lands on the wrong file shows up here.
    cells += [(adapter, inp, inp.modes[0], "found", 4, run)
              for adapter, inp, run in itertools.product(ADAPTERS, INPUTS, ("saved", "preview")) if inp.grouped]
    return [pytest.param(*cell, id="-".join([cell[0].name, cell[1].name, cell[2], cell[3], f"p{cell[4]}", cell[5]]))
            for cell in cells]


# ---------------------------------------------------------------- fake engine

def _text_of(user: Any) -> str:
    if isinstance(user, str):
        return user
    return "\n".join(part.get("text", "") for part in user if isinstance(part, dict))


def _engine(adapter: ToolAdapter, inp: Input, case: str, calls: list[str]) -> Callable[..., Any]:
    lock = threading.Lock()

    def respond(system: str, user: Any) -> Any:
        text = _text_of(user)
        with lock:
            calls.append(text)
        if case == "null":
            return adapter.respond(dict.fromkeys(LABELS))
        repairing = "Correction required" in text
        # A missing quote alone can still ground on a unique scalar in the source.
        value = MISSING if case == "unlocated" else QUOTE
        evidence: dict[str, Any] = {"value": value, "quote": STRADDLE if case == "straddle" else value}
        if '"page":' in system:
            evidence["page"] = 9 if case == "bad_page" and not repairing else inp.model_page
        if '"bbox":' in system or case == "text_bbox":
            evidence["bbox"] = BOX if case in ("bbox", "text_bbox") else []
        return adapter.respond({"vendor": evidence, "payee": dict(evidence) if case == "shared_quote" else None})

    return respond


# ---------------------------------------------------------------- the matrix

def _run(b: laceleaf.Bucket, over: Any, tool: Any, inp: Input, parallel: int, into: str | None) -> tuple[Any, list[dict[str, Any]]]:
    """The result is returned too: a preview's citations resolve their chain only while the preview lives."""
    kwargs: dict[str, Any] = {"strict": True}
    if inp.grouped:
        kwargs.update(group_by="file", parallel=parallel)
    result = b.run(tool, over=over, into=into, **kwargs)
    return result, (list(result.rows()) if into else list(result))


def _check(b: laceleaf.Bucket, rows: list[dict[str, Any]], adapter: ToolAdapter, inp: Input, case: str) -> None:
    if adapter.per_mention:
        if case == "null":
            assert rows == []
            return
        assert len(rows) == (len(FILES) if inp.grouped else 1)
        for row in rows:
            cites = list(row["cite"] or [])
            assert len(cites) == 1 and cites[0].label is None
            _check_cite(b, row, cites[0], inp, case)
        return
    assert len(rows) == (len(FILES) if inp.grouped else 1)
    for row in rows:
        cites = list(row["cite"] or [])
        labels = LABELS if case == "shared_quote" else LABELS[:1]
        expected = {"unlocated": MISSING, "null": None}.get(case, QUOTE)
        assert [row[label] for label in LABELS] == [expected if label in labels else None for label in LABELS]
        if case == "null":
            assert cites == []
            continue
        assert sorted(c.label for c in cites) == sorted(labels), cites
        assert len({c.ref for c in cites}) == len(labels)
        for cite in cites:
            _check_cite(b, row, cite, inp, case)


def _check_cite(b: laceleaf.Bucket, row: dict[str, Any], cite: laceleaf.Citation, inp: Input, case: str) -> None:
    unlocated = case in ("unlocated", "straddle")
    grounding = "model_bbox" if case == "bbox" else inp.unlocated if unlocated else inp.found
    assert (cite.meta or {}).get("grounding") == grounding, cite.meta
    assert cite.file == (row["file"] if inp.grouped else inp.file)
    if grounding == "page":   # the named page itself; a row tool cites the row from that page, which chains to it
        assert cite.found_in == (SOURCES_OF_ROWS.get(inp.name) or cite.file)
    assert cite.page == inp.page
    if unlocated:
        assert cite.meta["attempted_quote"] == (STRADDLE if case == "straddle" else MISSING)
        assert cite.quote is None
        assert [h.rect for h in cite.highlights()] == ([REGION] if inp.region else [])
    else:
        assert "attempted_quote" not in (cite.meta or {})
        assert cite.quote == QUOTE
    if case == "bbox":
        expected = _on_region(BOX) if inp.region else tuple(BOX)
        (highlight,) = cite.highlights()
        assert highlight.rect == pytest.approx(expected)
    again = b.read(cite.ref)
    assert (again.label, again.file, again.page, again.highlights()) == (
        cite.label, cite.file, cite.page, cite.highlights())


@pytest.fixture(scope="module")
def templates(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Input], Path]:
    """The closed template bucket holding an input's setup, built once per module and setup."""
    built_for: dict[Callable[..., None], Path] = {}

    def template_for(inp: Input) -> Path:
        template = built_for.get(inp.setup)
        if template is None:
            work = tmp_path_factory.mktemp(f"template_{inp.name}")
            laceleaf_tools.register_ocr_engine(OCR_ENGINE, _fake_ocr, version="1")
            try:
                built = laceleaf.open(work / "bucket", create=True)
                try:
                    inp.setup(built, work)
                finally:
                    built.close()
            finally:
                laceleaf_tools.unregister_ocr_engine(OCR_ENGINE)
            template = built_for[inp.setup] = work / "bucket"
        return template

    return template_for


@pytest.fixture
def b(request: pytest.FixtureRequest, tmp_path: Path, templates: Callable[[Input], Path]) -> Any:
    """A matrix case's own copy of its input's template bucket, so a case's runs never reach another case.
    Tests without an `inp` parameter get an empty bucket, like conftest's `b`."""
    callspec = getattr(request.node, "callspec", None)
    inp = callspec.params.get("inp") if callspec else None
    if inp is None:
        bucket = laceleaf.open(tmp_path / "bucket", create=True)
    else:
        shutil.copytree(templates(inp), tmp_path / "bucket")
        bucket = laceleaf.open(tmp_path / "bucket")
    yield bucket
    bucket.close()


@pytest.mark.parametrize(("adapter", "inp", "mode", "case", "parallel", "run"), _params())
def test_model_tool_citation(b: laceleaf.Bucket, tmp_path: Path, adapter: ToolAdapter, inp: Input, mode: str,
                             case: str, parallel: int, run: str) -> None:
    engine = f"conformance_{inp.name}_{mode}_{case}_{parallel}_{run}"
    calls: list[str] = []
    laceleaf_tools.register_extractor(engine, _engine(adapter, inp, case, calls), version="1")
    laceleaf_tools.register_ocr_engine(OCR_ENGINE, _fake_ocr, version="1")
    try:
        over = inp.over(b)
        source = SOURCES.get(inp.name, lambda _b: None)(b)
        tool = adapter.configure(engine, source=source, input_mode=mode, selection=inp.selection)
        units = len(FILES) if inp.grouped else 1
        _result, rows = _run(b, over, tool, inp, parallel, "out" if run == "saved" else None)
        assert len(calls) == units * (2 if case == "bad_page" else 1), calls
        assert sum("Correction required" in c for c in calls) == (units if case == "bad_page" else 0)
        if inp.region:   # only OCR lines fully inside the crop reach the model
            assert not any(STRADDLE in c for c in calls)
        _check(b, rows, adapter, inp, case)
    finally:
        laceleaf_tools.unregister_extractor(engine)
        laceleaf_tools.unregister_ocr_engine(OCR_ENGINE)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda a: a.name)
@pytest.mark.parametrize(("kind", "mode"), [("wav", "text"), ("wav", "pdf"), ("wav", "images"),
                                            ("png", "text"), ("png", "pdf")])
def test_unsupported_binary_fails_before_any_model_call(b: laceleaf.Bucket, tmp_path: Path, adapter: ToolAdapter,
                                                        kind: str, mode: str) -> None:
    """Audio is never sent; an image has no text without an OCR source and is never sent as a PDF."""
    if kind == "wav":
        path = make_wav(tmp_path / "clip.wav", seconds=1.0)
    else:
        path = tmp_path / "scan.png"
        laceleaf.media.blobs.render_pdf_page_image(str(make_pdf(tmp_path / "x.pdf", ["x"])), 1, 36).save(path)
    b.add_files("bin", [path])
    calls: list[str] = []
    engine = f"conformance_binary_{kind}_{mode}"
    laceleaf_tools.register_extractor(engine, _engine(adapter, INPUTS[0], "found", calls), version="1")
    try:
        with pytest.raises(laceleaf.LaceleafError) as error:
            b["bin"].run(adapter.configure(engine, source=None, input_mode=mode, selection=False),
                         into="out", strict=True)
        assert calls == []
        assert error.value.code == "invalid_argument"
    finally:
        laceleaf_tools.unregister_extractor(engine)
