"""Page text gets a space where the OCR engine split two words but ran them together in its line string."""
from __future__ import annotations

import functools
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import pdf_bytes

import laceleaf
import laceleaf_tools

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

DPI = 72


def _line(text: str, words: list[tuple[str, float, float]], y0: float = 0.10, y1: float = 0.12) -> dict[str, Any]:
    """A line whose word boxes are `(text, x0, x1)` at one height; the line box spans its words."""
    return {
        "text": text,
        "x0": words[0][1], "y0": y0, "x1": words[-1][2], "y1": y1,
        "words": [{"text": t, "x0": x0, "y0": y0, "x1": x1, "y1": y1} for t, x0, x1 in words],
    }


# Character width is 0.01 in every line below, so the space threshold is a gap of 0.006.
TOTALS = _line(
    "Balance due: $125.00Invoice total: $450.00",
    [("Balance", 0.05, 0.12), ("due:", 0.13, 0.17), ("$125.00", 0.18, 0.25),
     ("Invoice", 0.264, 0.334), ("total:", 0.344, 0.404), ("$450.00", 0.414, 0.484)],
)
CONTROL = _line(
    "Subtotal $4,748.99 (net 30 days)",
    [("Subtotal", 0.05, 0.13), ("$4,748.99", 0.14, 0.23), ("(net", 0.24, 0.28), ("30", 0.29, 0.31),
     ("days)", 0.32, 0.37)],
    0.20, 0.22,
)
# Letter-spaced heading that the engine split inside a word: the gap (0.004) stays under the threshold.
HEADING = _line("MEMORANDUM", [("MEM", 0.05, 0.08), ("ORANDUM", 0.084, 0.154)], 0.30, 0.32)
# Word texts that do not line up with the line string: the line is kept verbatim.
MISALIGNED = _line("Total12", [("Totals", 0.05, 0.11), ("12", 0.13, 0.15)], 0.40, 0.42)
# An engine may return a word box with no text; the line is kept verbatim.
BLANK_WORD = _line("Total", [("", 0.05, 0.07), ("Total", 0.12, 0.17)], 0.60, 0.62)
BLANK_LINE = _line("", [("", 0.05, 0.07), ("", 0.12, 0.17)], 0.70, 0.72)
# A word broken around a one-letter box on a noisy scan (RapidOCR on a real invoice): kept whole.
BROKEN = _line("SHIPING", [("SH", 0.05, 0.07), ("I", 0.09, 0.095), ("PING", 0.12, 0.16)], 0.80, 0.82)


def _run(tmp_path: Path, lines: list[dict[str, Any]], *, rotate: int = 0, auto_rotate: bool = False) -> str:
    def engine(image: Any, **_opts: Any) -> list[dict[str, Any]]:
        return [dict(ln, words=[dict(w) for w in ln["words"]]) if "words" in ln else dict(ln) for ln in lines]

    laceleaf_tools.register_ocr_engine("test_word_gaps", engine, version="1")
    try:
        tmp_path.mkdir(parents=True, exist_ok=True)
        pdf = tmp_path / "scan.pdf"
        pdf.write_bytes(pdf_bytes([b"0 g 100 600 160 40 re f"], rotate=rotate))
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_word_gaps", dpi=DPI, auto_rotate=auto_rotate),
                into="ocr",
                strict=True,
            )
            text, lines_col = b.sql("SELECT text, lines FROM ocr").fetchone()
            assert text == "\n".join(ln["text"] for ln in lines_col)
            return str(text)
    finally:
        laceleaf_tools.unregister_ocr_engine("test_word_gaps")


def test_space_inserted_only_where_word_boxes_show_a_gap(tmp_path: Path) -> None:
    text = _run(tmp_path, [TOTALS, CONTROL, HEADING, MISALIGNED, BLANK_WORD, BLANK_LINE, BROKEN])
    assert text.split("\n") == [
        "Balance due: $125.00 Invoice total: $450.00",
        "Subtotal $4,748.99 (net 30 days)",
        "MEMORANDUM",
        "Total12",
        "Total",
        "",
        "SHIPING",
    ]


def test_lines_without_words_and_right_to_left_lines_are_kept(tmp_path: Path) -> None:
    plain = {k: v for k, v in TOTALS.items() if k != "words"}
    rtl = _line("שלוםעולם", [("שלום", 0.05, 0.09), ("עולם", 0.12, 0.16)], 0.50, 0.52)
    assert _run(tmp_path, [plain, rtl]).splitlines() == [TOTALS["text"], "שלוםעולם"]


def test_sideways_scan_read_upright_gets_the_same_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The engine reads the page turned upright, so its word boxes are horizontal in that image. Gaps are measured
    # there, before the boxes are mapped back onto the sideways page.
    monkeypatch.setattr(
        ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__)
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "rapid_orientation", SimpleNamespace(RapidOrientation=lambda: lambda _image: ("90", 0.9)),
    )
    upright = _run(tmp_path / "up", [TOTALS, CONTROL])
    sideways = _run(tmp_path / "side", [TOTALS, CONTROL], rotate=90, auto_rotate=True)
    assert sideways == upright == "Balance due: $125.00 Invoice total: $450.00\nSubtotal $4,748.99 (net 30 days)"


def test_saved_quote_across_an_inserted_space_resolves(tmp_path: Path) -> None:
    def engine(image: Any, **_opts: Any) -> list[dict[str, Any]]:
        return [dict(TOTALS, words=[dict(w) for w in TOTALS["words"]])]

    laceleaf_tools.register_ocr_engine("test_word_gaps_cite", engine, version="1")
    try:
        pdf = tmp_path / "scan.pdf"
        pdf.write_bytes(pdf_bytes([b"0 g 100 600 160 40 re f"]))
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_word_gaps_cite", dpi=DPI), into="ocr", strict=True,
            )

            @laceleaf.tool(columns={"label": str})
            def find_label(row: laceleaf.Row) -> dict[str, Any]:
                return {"label": "Invoice total", "cite": row.cite("$125.00 Invoice total", field="text")}

            b["ocr"].run(find_label, into="labels", strict=True)

        with laceleaf.open(tmp_path / "b") as b:
            ev = b.read(b.sql("SELECT cite FROM labels").fetchone()[0])
            assert ev.quote == "$125.00 Invoice total"
            (box,) = ev.highlights()
            # OCR citations highlight the matched words: "$125.00" through the "total" share of the word "total:".
            assert (box.x0, box.x1) == pytest.approx((0.18, 0.394), abs=1e-4)
    finally:
        laceleaf_tools.unregister_ocr_engine("test_word_gaps_cite")
