"""End-to-end real-PDF, OCR-source, image, rotation, recipe, and citation tests for laceleaf_tools.extract_form."""
from __future__ import annotations

import functools
import importlib
import importlib.util
import json
import math
import os
import sys
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from conftest import pdf_bytes, scan_pdf
from PIL import Image, ImageDraw, ImageFont

import laceleaf
import laceleaf.core.spec
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.schema import LINES_COLUMN_TYPE
from laceleaf_tools import (
    FormField,
    FormSection,
    FormTemplate,
    build_form_template,
    extract_form,
    inspect_form,
)
from laceleaf_tools.pdfs._form_matcher import Box as MatcherBox
from laceleaf_tools.pdfs._form_matcher import PositionedDocument, PositionedPage, PositionedToken

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

_W = 612.0
_H = 792.0


def _esc_pdf(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _positioned_stream(
    items: Sequence[tuple[float, float, str, float]],
    *,
    rotate: int = 0,
) -> bytes:
    """Build a PDF content stream placing `(nx, ny, text, font_pt)` in top-left normalized coordinates on 612x792.

    When `rotate` is 90, 180, or 270, applies the compensating CTM so the rendered upright page
    has identical visible 612x792 coordinates after `/Rotate`.
    """
    ctm = {
        0: "",
        90: "0 1 -1 0 792 0 cm",
        180: "-1 0 0 -1 612 792 cm",
        270: "0 -1 1 0 0 612 cm",
    }[rotate]
    lines: list[str] = ["q"]
    if ctm:
        lines.append(ctm)
    for nx, ny, text, size in items:
        px = nx * _W
        # Place baseline so glyph height (~0.72 * size) sits cleanly inside [ny, ny + 0.024].
        py = _H * (1.0 - ny) - size
        lines.append(f"BT /F1 {size:.1f} Tf 1 0 0 1 {px:.2f} {py:.2f} Tm ({_esc_pdf(text)}) Tj ET")
    lines.append("Q")
    return "\n".join(lines).encode("latin-1")


def _write_positioned_pdf(
    path: Path,
    pages: Sequence[Sequence[tuple[float, float, str, float]]],
    *,
    rotate: int = 0,
) -> Path:
    width, height = (792, 612) if rotate in (90, 270) else (612, 792)
    streams = [_positioned_stream(page_items, rotate=rotate) for page_items in pages]
    path.write_bytes(pdf_bytes(streams, width=width, height=height, rotate=rotate))
    return path


def _row_box(nx0: float, ny0: float, nx1: float, ny1: float) -> tuple[float, float, float, float]:
    return (nx0, ny0, nx1, ny1)


def test_feasibility_adjacent_totals_shifted_blank_and_two_page_repeat(tmp_path: Path) -> None:  # noqa: PLR0915
    """Mandatory 4-case feasibility test:
    1. Adjacent horizontal fields (`Balance due` beside `Invoice total`) + repeated line items on exemplar.
    2. Shifted scan copy (shifted both horizontally and vertically) extracts distinct values and shifted boxes.
    3. Blank `Balance due` copy emits `""` (never steals adjacent `$500.00`) and cites the empty box.
    4. Two-page repeated section with ignore bands copies header fields onto every row across both pages.
    Verifies unsaved preview, saved run, close+reopen, `b2.read`, `highlights()`, and `.evidence`.
    """
    exemplar_path = _write_positioned_pdf(
        tmp_path / "exemplar.pdf",
        [
            [
                (0.08, 0.015, "ACME CORP INVOICE HEADER", 10.0),
                (0.08, 0.12, "Balance due", 12.0),
                (0.26, 0.12, "$125.00", 12.0),
                (0.52, 0.12, "Invoice total", 12.0),
                (0.70, 0.12, "$450.00", 12.0),
                # Repeated instance 1
                (0.08, 0.28, "Item", 12.0),
                (0.24, 0.28, "Widget A", 12.0),
                (0.52, 0.28, "Amount", 12.0),
                (0.70, 0.28, "$200.00", 12.0),
                # Repeated instance 2
                (0.08, 0.42, "Item", 12.0),
                (0.24, 0.42, "Widget B", 12.0),
                (0.52, 0.42, "Amount", 12.0),
                (0.70, 0.42, "$250.00", 12.0),
                (0.08, 0.945, "CONFIDENTIAL PAGE 1", 10.0),
            ]
        ],
    )

    # Target 1: shifted scan copy (+0.03 in x, +0.05 in y).
    dx_shift, dy_shift = 0.03, 0.05
    shifted_path = _write_positioned_pdf(
        tmp_path / "shifted.pdf",
        [
            [
                (0.08, 0.015, "ACME CORP INVOICE HEADER", 10.0),
                (0.08 + dx_shift, 0.12 + dy_shift, "Balance due", 12.0),
                (0.26 + dx_shift, 0.12 + dy_shift, "$210.00", 12.0),
                (0.52 + dx_shift, 0.12 + dy_shift, "Invoice total", 12.0),
                (0.70 + dx_shift, 0.12 + dy_shift, "$890.00", 12.0),
                (0.08 + dx_shift, 0.30 + dy_shift, "Item", 12.0),
                (0.24 + dx_shift, 0.30 + dy_shift, "Pump X", 12.0),
                (0.52 + dx_shift, 0.30 + dy_shift, "Amount", 12.0),
                (0.70 + dx_shift, 0.30 + dy_shift, "$500.00", 12.0),
                (0.08 + dx_shift, 0.44 + dy_shift, "Item", 12.0),
                (0.24 + dx_shift, 0.44 + dy_shift, "Valve Y", 12.0),
                (0.52 + dx_shift, 0.44 + dy_shift, "Amount", 12.0),
                (0.70 + dx_shift, 0.44 + dy_shift, "$390.00", 12.0),
                (0.08, 0.945, "CONFIDENTIAL PAGE 1", 10.0),
            ]
        ],
    )

    # Target 2: blank `Balance due`, with `$500.00` sitting directly beside it under `Invoice total`.
    blank_path = _write_positioned_pdf(
        tmp_path / "blank_balance.pdf",
        [
            [
                (0.08, 0.015, "ACME CORP INVOICE HEADER", 10.0),
                (0.08, 0.12, "Balance due", 12.0),
                # Intentionally blank value beside "Balance due"
                (0.52, 0.12, "Invoice total", 12.0),
                (0.70, 0.12, "$500.00", 12.0),
                (0.08, 0.28, "Item", 12.0),
                (0.24, 0.28, "Seal Z", 12.0),
                (0.52, 0.28, "Amount", 12.0),
                (0.70, 0.28, "$500.00", 12.0),
                (0.08, 0.945, "CONFIDENTIAL PAGE 1", 10.0),
            ]
        ],
    )

    # Target 3: repeated section spanning 2 pages with repeating headers/footers inside ignore bands.
    two_page_path = _write_positioned_pdf(
        tmp_path / "two_page.pdf",
        [
            [
                (0.08, 0.015, "ACME CORP INVOICE HEADER", 10.0),
                (0.08, 0.12, "Balance due", 12.0),
                (0.26, 0.12, "$75.00", 12.0),
                (0.52, 0.12, "Invoice total", 12.0),
                (0.70, 0.12, "$600.00", 12.0),
                (0.08, 0.30, "Item", 12.0),
                (0.24, 0.30, "Bolt 1", 12.0),
                (0.52, 0.30, "Amount", 12.0),
                (0.70, 0.30, "$150.00", 12.0),
                (0.08, 0.46, "Item", 12.0),
                (0.24, 0.46, "Bolt 2", 12.0),
                (0.52, 0.46, "Amount", 12.0),
                (0.70, 0.46, "$200.00", 12.0),
                (0.08, 0.945, "CONFIDENTIAL PAGE 1", 10.0),
            ],
            [
                (0.08, 0.015, "ACME CORP INVOICE HEADER", 10.0),
                (0.08, 0.18, "Item", 12.0),
                (0.24, 0.18, "Bolt 3", 12.0),
                (0.52, 0.18, "Amount", 12.0),
                (0.70, 0.18, "$250.00", 12.0),
                (0.08, 0.945, "CONFIDENTIAL PAGE 2", 10.0),
            ],
        ],
    )

    balance_val_box = _row_box(0.24, 0.11, 0.46, 0.16)
    total_val_box = _row_box(0.68, 0.11, 0.90, 0.16)
    item_val_box = _row_box(0.22, 0.27, 0.48, 0.32)
    amount_val_box = _row_box(0.68, 0.27, 0.90, 0.32)

    bucket_path = tmp_path / "story.bucket"
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_files("exemplars", [exemplar_path], root=tmp_path)
        b.add_files("files", [shifted_path, blank_path, two_page_path], root=tmp_path)

        exemplar_unit = b["exemplars"].row(b["exemplars"].rows()[0]["unit_ref"])
        tpl = FormTemplate.from_example(
            exemplar_unit,
            [
                FormField("balance_due", balance_val_box, key=(0.06, 0.11, 0.23, 0.16)),
                FormField("invoice_total", total_val_box, key=(0.50, 0.11, 0.67, 0.16)),
                FormField("item", item_val_box, key=(0.06, 0.27, 0.18, 0.32), section="items"),
                FormField("amount", amount_val_box, key=(0.50, 0.27, 0.64, 0.32), section="items"),
            ],
            sections=[
                FormSection("items", ((1, 0.25), (1, 0.36)), ((1, 0.38), (1, 0.90)), name="Line items"),
            ],
            ignore_bands=[(0.0, 0.0, 1.0, 0.06), (0.0, 0.92, 1.0, 1.0)],
            continue_across_pages=True,
        )

        # 1. Unsaved preview
        preview = b["files"].run(extract_form(tpl))
        preview_rows = sorted(
            preview.rows,
            key=lambda r: (r["file"], int(r["key"])),
        )
        assert len(preview_rows) == 6
        assert [(r["file"], r["balance_due"], r["invoice_total"], r["item"], r["amount"]) for r in preview_rows] == [
            ("blank_balance.pdf", "", "$500.00", "Seal Z", "$500.00"),
            ("shifted.pdf", "$210.00", "$890.00", "Pump X", "$500.00"),
            ("shifted.pdf", "$210.00", "$890.00", "Valve Y", "$390.00"),
            ("two_page.pdf", "$75.00", "$600.00", "Bolt 1", "$150.00"),
            ("two_page.pdf", "$75.00", "$600.00", "Bolt 2", "$200.00"),
            ("two_page.pdf", "$75.00", "$600.00", "Bolt 3", "$250.00"),
        ]

        # 2. Saved run
        b["files"].run(extract_form(tpl), into="invoices", strict=True)

    # 3. Close and reopen the saved bucket, then verify every row and every citation box.
    with laceleaf.open(bucket_path) as b2:
        saved_rows = sorted(
            b2["invoices"].rows(),
            key=lambda r: (r["file"], int(r["key"])),
        )
        assert len(saved_rows) == 6

        evidence_by_result: dict[str, dict[str, list[laceleaf.Citation]]] = {}
        for ev in b2["invoices"].evidence.rows():
            evidence_by_result.setdefault(ev["result_ref"], {}).setdefault(ev["label"], []).append(ev["cite"])

        for row in saved_rows:
            by_label = evidence_by_result[row["unit_ref"]]
            assert set(by_label.keys()) == {"balance_due", "invoice_total", "item", "amount"}
            # Cross-check row["cite"] matches evidence rows and resolves cleanly via b2.read.
            for label, cites in by_label.items():
                assert len(cites) == 1
                cite = b2.read(cites[0].ref)
                assert cite.file == row["file"]
                assert cite.label == label
                assert cite.meta is not None
                assert cite.meta["grounding"] == "form_box"
                hl = cite.highlights()
                assert len(hl) == 1
                assert hl[0].rect == cite.bbox

        # Verify shifted scan copy coordinates match exemplar + (dx_shift, dy_shift).
        shifted_row0 = [r for r in saved_rows if r["file"] == "shifted.pdf" and r["key"] == "0"][0]
        shifted_ev0 = evidence_by_result[shifted_row0["unit_ref"]]
        bal_cite = b2.read(shifted_ev0["balance_due"][0].ref)
        tot_cite = b2.read(shifted_ev0["invoice_total"][0].ref)
        assert bal_cite.page == 1 and bal_cite.quote == "$210.00"
        assert tot_cite.page == 1 and tot_cite.quote == "$890.00"
        assert bal_cite.bbox is not None and tot_cite.bbox is not None
        assert bal_cite.bbox[0] == pytest.approx(balance_val_box[0] + dx_shift, abs=0.002)
        assert bal_cite.bbox[1] == pytest.approx(balance_val_box[1] + dy_shift, abs=0.002)
        assert bal_cite.bbox[2] == pytest.approx(balance_val_box[2] + dx_shift, abs=0.002)
        assert bal_cite.bbox[3] == pytest.approx(balance_val_box[3] + dy_shift, abs=0.002)
        assert tot_cite.bbox[0] == pytest.approx(total_val_box[0] + dx_shift, abs=0.002)
        assert tot_cite.bbox[1] == pytest.approx(total_val_box[1] + dy_shift, abs=0.002)

        # Verify blank balance copy emits "" and cites the empty box beside Balance due (never steals $500.00).
        blank_row = [r for r in saved_rows if r["file"] == "blank_balance.pdf"][0]
        assert blank_row["balance_due"] == ""
        assert blank_row["invoice_total"] == "$500.00"
        blank_ev = evidence_by_result[blank_row["unit_ref"]]
        empty_cite = b2.read(blank_ev["balance_due"][0].ref)
        assert empty_cite.page == 1
        assert empty_cite.quote == ""
        assert empty_cite.meta == {"grounding": "form_box", "status": "empty"}
        assert empty_cite.bbox is not None
        assert empty_cite.bbox == pytest.approx(balance_val_box, abs=0.002)
        assert empty_cite.highlights()[0].rect == empty_cite.bbox

        # Verify 2-page repeated section citations land on page 1 for header and items 0..1, and page 2 for item 2.
        tp_rows = [r for r in saved_rows if r["file"] == "two_page.pdf"]
        assert [r["item"] for r in tp_rows] == ["Bolt 1", "Bolt 2", "Bolt 3"]
        assert all(r["balance_due"] == "$75.00" and r["invoice_total"] == "$600.00" for r in tp_rows)
        tp_row2_ev = evidence_by_result[tp_rows[2]["unit_ref"]]
        assert b2.read(tp_row2_ev["balance_due"][0].ref).page == 1
        assert b2.read(tp_row2_ev["invoice_total"][0].ref).page == 1
        bolt3_cite = b2.read(tp_row2_ev["item"][0].ref)
        bolt3_amt_cite = b2.read(tp_row2_ev["amount"][0].ref)
        assert bolt3_cite.page == 2 and bolt3_cite.quote == "Bolt 3"
        assert bolt3_amt_cite.page == 2 and bolt3_amt_cite.quote == "$250.00"
        # Item 3 is at y=0.18 vs exemplar Item at y=0.28 -> dy = -0.10.
        assert bolt3_cite.bbox is not None
        assert bolt3_cite.bbox[1] == pytest.approx(item_val_box[1] - 0.10, abs=0.002)
        assert bolt3_cite.bbox[3] == pytest.approx(item_val_box[3] - 0.10, abs=0.002)


def test_missing_label_skip_vs_error_and_inspect_form(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex_pdf = _write_positioned_pdf(
        tmp_path / "ex.pdf",
        [[(0.10, 0.15, "Vendor", 12.0), (0.30, 0.15, "Harbor Pumps", 12.0)]],
    )
    unrelated_pdf = _write_positioned_pdf(
        tmp_path / "unrelated.pdf",
        [[(0.10, 0.15, "General Notice", 12.0), (0.10, 0.25, "No matching fields here", 12.0)]],
    )
    b.add_files("ex", [ex_pdf], root=tmp_path)
    b.add_files("docs", [unrelated_pdf], root=tmp_path)

    tpl = build_form_template(
        b["ex"].row(b["ex"].rows()[0]["unit_ref"]),
        [FormField("vendor", (0.28, 0.14, 0.65, 0.19), key=(0.08, 0.14, 0.24, 0.19))],
    )

    doc_unit = b["docs"].row(b["docs"].rows()[0]["unit_ref"])
    inspected = inspect_form(tpl, doc_unit)
    assert inspected.outcome == "zero_records"
    assert inspected.records == []

    # Default on_zero_records="skip" produces 0 rows and 0 errors.
    skipped = b["docs"].run(extract_form(tpl), into="skipped", strict=True)
    assert skipped.rows() == []
    assert b.errors().rows() == []

    # on_zero_records="error" fails the unit with code="form_not_matched".
    b["docs"].run(extract_form(tpl, on_zero_records="error"), into="errored")
    errs = b.errors().rows()
    assert len(errs) == 1
    assert errs[0]["layer"] == "errored"
    assert errs[0]["code"] == "form_not_matched"


def test_ambiguous_repeated_section_returns_zero_records(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex_pdf = _write_positioned_pdf(
        tmp_path / "ex_rep.pdf",
        [
            [
                (0.08, 0.12, "Item", 12.0),
                (0.24, 0.12, "Alpha", 12.0),
                (0.08, 0.18, "Amount", 12.0),
                (0.24, 0.18, "$10", 12.0),
                (0.08, 0.30, "Item", 12.0),
                (0.24, 0.30, "Beta", 12.0),
                (0.08, 0.36, "Amount", 12.0),
                (0.24, 0.36, "$20", 12.0),
            ]
        ],
    )
    # Two "Amount" keys between the two "Item" starts -> ambiguous, must withhold rather than guess.
    ambig_pdf = _write_positioned_pdf(
        tmp_path / "ambig.pdf",
        [
            [
                (0.08, 0.12, "Item", 12.0),
                (0.24, 0.12, "Alpha", 12.0),
                (0.08, 0.18, "Amount", 12.0),
                (0.24, 0.18, "$10", 12.0),
                (0.08, 0.24, "Amount", 12.0),
                (0.24, 0.24, "$15", 12.0),
                (0.08, 0.36, "Item", 12.0),
                (0.24, 0.36, "Beta", 12.0),
                (0.08, 0.42, "Amount", 12.0),
                (0.24, 0.42, "$20", 12.0),
            ]
        ],
    )
    b.add_files("ex", [ex_pdf], root=tmp_path)
    b.add_files("docs", [ambig_pdf], root=tmp_path)

    tpl = build_form_template(
        b["ex"].row(b["ex"].rows()[0]["unit_ref"]),
        [
            FormField("item", (0.22, 0.11, 0.45, 0.15), key=(0.06, 0.11, 0.18, 0.15), section="rows"),
            FormField("amount", (0.22, 0.17, 0.45, 0.21), key=(0.06, 0.17, 0.20, 0.21), section="rows"),
        ],
        sections=[FormSection("rows", ((1, 0.09), (1, 0.24)), ((1, 0.26), (1, 0.80)))],
    )
    inspected = inspect_form(tpl, b["docs"].row(b["docs"].rows()[0]["unit_ref"]))
    assert inspected.outcome == "zero_records"
    assert inspected.records == []
    assert any("ambiguous" in msg.lower() for msg in inspected.diagnostics)

    assert b["docs"].run(extract_form(tpl), into="rows_skip", strict=True).rows() == []
    b["docs"].run(extract_form(tpl, on_zero_records="error"), into="rows_err")
    errs = b.errors().rows()
    assert len(errs) == 1
    assert errs[0]["code"] == "form_not_matched"
    assert "ambiguous" in errs[0]["message"].lower()


def test_value_only_typed_coercion_and_diagnostics(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex_pdf = _write_positioned_pdf(
        tmp_path / "ex_types.pdf",
        [
            [
                (0.70, 0.08, "FORM-99", 12.0),
                (0.08, 0.20, "Units", 12.0),
                (0.28, 0.20, "1,250", 12.0),
                (0.08, 0.28, "Rate", 12.0),
                (0.28, 0.28, "3,450.75", 12.0),
                (0.08, 0.36, "Approved", 12.0),
                (0.28, 0.36, "Yes", 12.0),
            ]
        ],
    )
    bad_num_pdf = _write_positioned_pdf(
        tmp_path / "bad_num.pdf",
        [
            [
                (0.70, 0.08, "FORM-100", 12.0),
                (0.08, 0.20, "Units", 12.0),
                (0.28, 0.20, "N/A", 12.0),
                (0.08, 0.28, "Rate", 12.0),
                # Empty numeric cell -> None without parse error
                (0.08, 0.36, "Approved", 12.0),
                (0.28, 0.36, "No", 12.0),
            ]
        ],
    )
    b.add_files("files", [ex_pdf, bad_num_pdf], root=tmp_path)
    ex_row = [r for r in b["files"].rows() if r["file"] == "ex_types.pdf"][0]

    tpl = build_form_template(
        b["files"].row(ex_row["unit_ref"]),
        [
            FormField("form_code", (0.68, 0.07, 0.92, 0.12)),  # value_only fixed region
            FormField("units", (0.26, 0.19, 0.48, 0.24), key=(0.06, 0.19, 0.20, 0.24), type=int),
            FormField("rate", (0.26, 0.27, 0.48, 0.32), key=(0.06, 0.27, 0.20, 0.32), type=float),
            FormField("approved", (0.26, 0.35, 0.48, 0.40), key=(0.06, 0.35, 0.24, 0.40), type=bool),
        ],
    )
    layer = b["files"].run(extract_form(tpl, include_diagnostics=True), into="typed", strict=True)
    by_file = {r["file"]: r for r in layer.rows()}

    ok = by_file["ex_types.pdf"]
    assert ok["form_code"] == "FORM-99"
    assert ok["units"] == 1250 and type(ok["units"]) is int
    assert ok["rate"] == pytest.approx(3450.75) and type(ok["rate"]) is float
    assert ok["approved"] is True
    assert ok["diagnostics"] == []

    bad = by_file["bad_num.pdf"]
    assert bad["form_code"] == "FORM-100"
    assert bad["units"] is None
    assert bad["rate"] is None
    assert bad["approved"] is False
    assert any("units:" in d and "int" in d for d in bad["diagnostics"])
    units_cite = [c for c in bad["cite"] if c.label == "units"][0]
    assert units_cite.meta is not None and "int" in units_cite.meta["diagnostic"]


def test_source_word_vs_coarse_line_page_using_and_standalone_image(b: laceleaf.Bucket, tmp_path: Path) -> None:  # noqa: PLR0915
    # 1. Scanned (text-free) PDFs with word-level vs coarse line-level OCR layers.
    scan_ex = scan_pdf(tmp_path / "scan_ex.pdf", 1)
    scan_target = scan_pdf(tmp_path / "scan_target.pdf", 2)
    b.add_files("scans", [scan_ex, scan_target], root=tmp_path)

    word_struct = pa.struct(
        [("text", pa.string()), ("x0", pa.float64()), ("y0", pa.float64()), ("x1", pa.float64()), ("y1", pa.float64())]
    )
    words_col = pa.list_(word_struct)

    @laceleaf.tool(columns={"words": words_col})
    def fake_word_ocr(page: laceleaf.Page) -> dict[str, Any]:
        if page.file == "scan_ex.pdf":
            return {
                "words": [
                    {"text": "Balance", "x0": 0.08, "y0": 0.12, "x1": 0.16, "y1": 0.14},
                    {"text": "due", "x0": 0.17, "y0": 0.12, "x1": 0.22, "y1": 0.14},
                    {"text": "$125.00", "x0": 0.28, "y0": 0.12, "x1": 0.38, "y1": 0.14},
                ]
            }
        amount = "$310.00" if page.number == 1 else "$420.00"
        return {
            "words": [
                {"text": "Balance", "x0": 0.08, "y0": 0.16, "x1": 0.16, "y1": 0.18},
                {"text": "due", "x0": 0.17, "y0": 0.16, "x1": 0.22, "y1": 0.18},
                {"text": amount, "x0": 0.28, "y0": 0.16, "x1": 0.38, "y1": 0.18},
            ]
        }

    @laceleaf.tool(columns={"lines": words_col})
    def fake_coarse_line_ocr(page: laceleaf.Page) -> dict[str, Any]:
        # Coarse line box merges key and value into one box spanning x=0.08..0.38.
        return {
            "lines": [
                {"text": "Balance", "x0": 0.08, "y0": 0.12, "x1": 0.16, "y1": 0.14},
                {"text": "due", "x0": 0.17, "y0": 0.12, "x1": 0.22, "y1": 0.14},
                {"text": "Balance due $125.00", "x0": 0.08, "y0": 0.12, "x1": 0.42, "y1": 0.14},
            ]
        }

    b.pages("scans").run(fake_word_ocr, into="ocr_words", strict=True)
    b.pages("scans").run(fake_coarse_line_ocr, into="ocr_coarse", strict=True)

    ex_ref = [r["unit_ref"] for r in b["scans"].rows() if r["file"] == "scan_ex.pdf"][0]
    tpl = build_form_template(
        b["scans"].row(ex_ref),
        [FormField("balance_due", (0.26, 0.11, 0.44, 0.15), key=(0.06, 0.11, 0.24, 0.15))],
        source=b["ocr_words"],
    )

    # Clean word-level source extracts on whole file (page 1 & 2 -> check look_every_page/single file; test single-page scan_ex).
    res_ex = b["scans"].filter("file = 'scan_ex.pdf'").run(
        extract_form(tpl, source=b["ocr_words"]),
        into="from_words",
        strict=True,
    )
    assert res_ex.rows()[0]["balance_due"] == "$125.00"

    # Page-level run using `using=["ocr_words"]` with `source=None` extracts both pages of scan_target.pdf.
    page_res = b.pages("scans").run(extract_form(tpl), using=["ocr_words"], into="page_forms", strict=True)
    by_fp = {(r["file"], r["page"]): r for r in page_res.rows()}
    assert by_fp[("scan_ex.pdf", 1)]["balance_due"] == "$125.00"
    assert by_fp[("scan_target.pdf", 1)]["balance_due"] == "$310.00"
    assert by_fp[("scan_target.pdf", 2)]["balance_due"] == "$420.00"
    assert by_fp[("scan_target.pdf", 2)]["cite"][0].page == 2

    # Coarse line-level OCR merging key+value fails cell to None with diagnostic rather than guessing.
    coarse_res = b["scans"].filter("file = 'scan_ex.pdf'").run(
        extract_form(tpl, source=b["ocr_coarse"], include_diagnostics=True),
        into="from_coarse",
        strict=True,
    )
    # All cells not_found -> zero_records (skipped) and inspect_form exposes the exact coarse-text diagnostic.
    assert coarse_res.rows() == []
    coarse_insp = inspect_form(tpl, b["scans"].row(ex_ref), source=b["ocr_coarse"])
    assert coarse_insp.outcome == "zero_records"
    assert any("too coarse" in d.lower() for d in coarse_insp.diagnostics)

    # 2. Fallback to native PDF words when source row has method="embedded" and lines=None.
    native_pdf = _write_positioned_pdf(
        tmp_path / "native.pdf",
        [[(0.08, 0.12, "Balance due", 12.0), (0.28, 0.12, "$999.00", 12.0)]],
    )
    b.add_files("native_col", [native_pdf], root=tmp_path)

    @laceleaf.tool(columns={"method": str, "lines": words_col})
    def embedded_marker(page: laceleaf.Page) -> dict[str, Any]:
        return {"method": "embedded", "lines": None}

    b.pages("native_col").run(embedded_marker, into="embedded_src", strict=True)
    fb_res = b["native_col"].run(
        extract_form(tpl, source=b["embedded_src"]),
        into="native_fb",
        strict=True,
    )
    assert fb_res.rows()[0]["balance_due"] == "$999.00"

    # 3. Standalone image file with word-level source layer (no page column).
    img_path = tmp_path / "receipt.png"
    Image.new("RGB", (400, 600), (255, 255, 255)).save(img_path)
    b.add_files("imgs", [img_path], root=tmp_path)

    @laceleaf.tool(columns={"words": words_col})
    def fake_img_ocr(file: laceleaf.File) -> dict[str, Any]:
        return {
            "words": [
                {"text": "Balance", "x0": 0.08, "y0": 0.12, "x1": 0.16, "y1": 0.14},
                {"text": "due", "x0": 0.17, "y0": 0.12, "x1": 0.22, "y1": 0.14},
                {"text": "$77.50", "x0": 0.28, "y0": 0.12, "x1": 0.38, "y1": 0.14},
            ]
        }

    b["imgs"].run(fake_img_ocr, into="img_ocr", strict=True)
    img_res = b["imgs"].run(extract_form(tpl, source=b["img_ocr"]), into="img_forms", strict=True)
    img_row = img_res.rows()[0]
    assert img_row["balance_due"] == "$77.50"
    img_cite = b.read(img_row["cite"][0].ref)
    assert img_cite.file == "receipt.png"
    assert img_cite.page is None
    assert img_cite.bbox == pytest.approx((0.26, 0.11, 0.44, 0.15), abs=0.002)


def test_pdf_rotate_90_180_270_parity(b: laceleaf.Bucket, tmp_path: Path) -> None:
    items = [
        (0.08, 0.14, "Balance due", 12.0),
        (0.28, 0.14, "$125.00", 12.0),
        (0.52, 0.14, "Invoice total", 12.0),
        (0.72, 0.14, "$450.00", 12.0),
    ]
    paths = [
        _write_positioned_pdf(tmp_path / f"rot_{rot}.pdf", [items], rotate=rot)
        for rot in (0, 90, 180, 270)
    ]
    b.add_files("rotated", paths, root=tmp_path)
    rot0_ref = [r["unit_ref"] for r in b["rotated"].rows() if r["file"] == "rot_0.pdf"][0]

    tpl = build_form_template(
        b["rotated"].row(rot0_ref),
        [
            FormField("balance_due", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18)),
            FormField("invoice_total", (0.70, 0.13, 0.90, 0.18), key=(0.50, 0.13, 0.67, 0.18)),
        ],
    )
    rows = {r["file"]: r for r in b["rotated"].run(extract_form(tpl), into="rot_out", strict=True).rows()}
    ref_boxes = {c.label: c.bbox for c in rows["rot_0.pdf"]["cite"]}
    for rot in (90, 180, 270):
        row = rows[f"rot_{rot}.pdf"]
        assert row["balance_due"] == "$125.00"
        assert row["invoice_total"] == "$450.00"
        for cite in row["cite"]:
            assert cite.bbox == pytest.approx(ref_boxes[cite.label], abs=0.001)


def test_parallel_recipe_fingerprint_rerun_and_zero_redacted_settings(b: laceleaf.Bucket, tmp_path: Path) -> None:
    files = []
    for idx in range(6):
        files.append(
            _write_positioned_pdf(
                tmp_path / f"inv_{idx}.pdf",
                [
                    [
                        (0.08, 0.14, "Total", 12.0),
                        (0.24, 0.14, f"${100 + idx}.00", 12.0),
                        (0.50, 0.14, "Code", 12.0),
                        (0.62, 0.14, f"C{idx}", 12.0),
                    ]
                ],
            )
        )
    b.add_files("files", files, root=tmp_path)
    ex_ref = [r["unit_ref"] for r in b["files"].rows() if r["file"] == "inv_0.pdf"][0]

    tpl1 = build_form_template(
        b["files"].row(ex_ref),
        [FormField("total", (0.22, 0.13, 0.42, 0.18), key=(0.06, 0.13, 0.18, 0.18))],
    )
    # 1. Verify readable_value has ZERO <redacted> entries.
    readable = json.dumps(laceleaf.core.spec.readable_value(tpl1))
    assert "<redacted>" not in readable

    # 2. Parallel=4 execution.
    par_layer = b["files"].run(extract_form(tpl1), into="par_forms", parallel=4, strict=True)
    assert len(par_layer.rows()) == 6
    assert {r["file"]: r["total"] for r in par_layer.rows()} == {
        f"inv_{i}.pdf": f"${100 + i}.00" for i in range(6)
    }

    # 3. Saved status settings_json has ZERO <redacted> entries.
    status_rows = b["par_forms_status"].rows()
    assert status_rows
    for srow in status_rows:
        assert "<redacted>" not in srow["settings"]
        parsed = json.loads(srow["settings"])
        assert parsed["tool"] == "extract_form"

    # 4. b.define(...) recipe + settings fingerprint rerun when template changes.
    b.define("inv_recipe", extract_form(tpl1), over="files")
    out1 = b.refresh("inv_recipe", strict=True)["inv_recipe"]
    assert len(out1.rows()) == 6
    assert out1.summary.processed == 6

    # Re-refresh with identical template reuses everything.
    out_same = b.refresh("inv_recipe", strict=True)["inv_recipe"]
    assert out_same.summary.reused == 6
    assert out_same.summary.processed == 0

    # Changing template triggers settings-changed rerun on all 6 files.
    tpl2 = build_form_template(
        b["files"].row(ex_ref),
        [
            FormField("total", (0.22, 0.13, 0.42, 0.18), key=(0.06, 0.13, 0.18, 0.18)),
            FormField("code", (0.60, 0.13, 0.78, 0.18), key=(0.48, 0.13, 0.59, 0.18)),
        ],
    )
    b.define("inv_recipe", extract_form(tpl2), over="files")
    plan = b.plan("inv_recipe")
    assert plan["inv_recipe"].rerun.get("settings changed") == 6
    out2 = b.refresh("inv_recipe", strict=True)["inv_recipe"]
    assert out2.summary.processed == 6
    assert {r["file"]: r["code"] for r in out2.rows()} == {f"inv_{i}.pdf": f"C{i}" for i in range(6)}


def test_validation_errors(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # Bad field names
    for bad_name in ("", "1bad", "bad-name", "_laceleaf_x", "unit_ref", "input_unit_ref", "cite", "made_by", "key", "file"):
        with pytest.raises(LaceleafError) as exc:
            FormField(bad_name, (0.1, 0.1, 0.2, 0.2))
        assert exc.value.code == "invalid_argument"

    # Bad boxes
    for bad_box in (
        (0.5, 0.1, 0.2, 0.2),
        (0.1, 0.5, 0.2, 0.2),
        (-0.1, 0.1, 0.2, 0.2),
        (0.1, 0.1, 1.1, 0.2),
        (math.nan, 0.1, 0.2, 0.2),
        (True, 0.1, 0.2, 0.2),
        (0.1, 0.1, 0.2),
    ):
        with pytest.raises(LaceleafError) as exc:
            FormField("ok", bad_box)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

    # Bad page, type, section combinations
    for kwargs in (
        {"page": 0},
        {"page": True},
        {"type": dict},
        {"type": list[str]},
        {"section": ""},
        {"section": "items"},  # value_only cannot belong to a repeated section
    ):
        with pytest.raises(LaceleafError) as exc:
            FormField("ok", (0.1, 0.1, 0.2, 0.2), **kwargs)
        assert exc.value.code == "invalid_argument"

    # Bad FormSection spans
    with pytest.raises(LaceleafError) as exc:
        FormSection("s", ((1, 0.5), (1, 0.2)), ((1, 0.6), (1, 0.8)))
    assert exc.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc:
        FormSection("s", ((1, 0.2), (1, 0.5)), ((1, 0.4), (1, 0.8)))
    assert exc.value.code == "invalid_argument"

    # Empty key region wraps _form_matcher ValueError -> LaceleafError("invalid_argument")
    pdf = _write_positioned_pdf(tmp_path / "val.pdf", [[(0.10, 0.12, "Label", 12.0), (0.30, 0.12, "Val", 12.0)]])
    b.add_files("files", [pdf], root=tmp_path)
    unit = b["files"].row(b["files"].rows()[0]["unit_ref"])

    with pytest.raises(LaceleafError) as exc:
        build_form_template(unit, [FormField("a", (0.3, 0.1, 0.5, 0.2), key=(0.7, 0.7, 0.9, 0.8))])
    assert exc.value.code == "invalid_argument"

    # Duplicate field names (case-insensitive)
    with pytest.raises(LaceleafError) as exc:
        build_form_template(
            unit,
            [
                FormField("label", (0.28, 0.11, 0.45, 0.16), key=(0.08, 0.11, 0.22, 0.16)),
                FormField("Label", (0.28, 0.11, 0.45, 0.16), key=(0.08, 0.11, 0.22, 0.16)),
            ],
        )
    assert exc.value.code == "invalid_argument"

    # include_diagnostics collision with field named "diagnostics"
    diag_tpl = build_form_template(
        unit,
        [FormField("diagnostics", (0.28, 0.11, 0.45, 0.16), key=(0.08, 0.11, 0.22, 0.16))],
    )
    with pytest.raises(LaceleafError) as exc:
        extract_form(diag_tpl, include_diagnostics=True)
    assert exc.value.code == "invalid_argument"

    # Invalid extract_form / inspect_form arguments
    with pytest.raises(LaceleafError) as exc:
        extract_form("not-a-template")  # type: ignore[arg-type]
    assert exc.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc:
        extract_form(diag_tpl, on_zero_records="boom")  # type: ignore[arg-type]
    assert exc.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc:
        inspect_form("not-a-template", unit)  # type: ignore[arg-type]
    assert exc.value.code == "invalid_argument"

    # Image file without source= raises invalid_argument
    img = tmp_path / "blank.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(img)
    b.add_files("imgs", [img], root=tmp_path)
    img_unit = b["imgs"].row(b["imgs"].rows()[0]["unit_ref"])
    with pytest.raises(LaceleafError) as exc:
        inspect_form(diag_tpl, img_unit)
    assert exc.value.code == "invalid_argument"


def test_page_exemplar_blank_pages_snapshot_show_and_page_column_guard(tmp_path: Path) -> None:
    """Covers laceleaf.Page exemplar, PositionedDocument input, blank middle pages, citation .show(), snapshots, and page-key collision."""
    # Multi-page PDF with page 1 empty, page 2 populated, page 3 empty -> exemplar from Page(2).
    doc_pdf = _write_positioned_pdf(
        tmp_path / "sparse.pdf",
        [
            [],
            [(0.08, 0.14, "Balance due", 12.0), (0.28, 0.14, "$42.00", 12.0), (0.08, 0.24, "Ref", 12.0), (0.28, 0.24, "R-1", 12.0)],
            [],
        ],
    )
    blank_val_pdf = _write_positioned_pdf(
        tmp_path / "sparse_blank.pdf",
        [
            [],
            [],
            [(0.08, 0.14, "Balance due", 12.0), (0.08, 0.24, "Ref", 12.0), (0.28, 0.24, "R-2", 12.0)],
        ],
    )
    bucket_path = tmp_path / "snap.bucket"
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_files("files", [doc_pdf, blank_val_pdf], root=tmp_path)

        page2_ref = [
            r["unit_ref"] for r in b.pages("files").rows() if r["file"] == "sparse.pdf" and r["page"] == 2
        ][0]
        page2_unit = b.pages("files").row(page2_ref)
        tpl = build_form_template(
            page2_unit,
            [
                FormField("balance_due", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18)),
                FormField("ref", (0.26, 0.23, 0.44, 0.28), key=(0.06, 0.23, 0.23, 0.28)),
            ],
        )

        # Running on files preserves blank pages and finds page 2 on sparse.pdf and page 3 on sparse_blank.pdf.
        b["files"].run(extract_form(tpl), into="forms", strict=True)
        b.snapshot("v1")

        # Also verify carried-key guard when a field is named "page" and run over b.pages("files").
        page_named_tpl = build_form_template(
            page2_unit,
            [FormField("page", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18))],
        )
        with pytest.raises(LaceleafError):
            b.pages("files").run(extract_form(page_named_tpl), into="bad_page_col", strict=True)

    # Reopen snapshot read-only: verify rows, citations, and .show() for both extracted and empty boxes.
    with laceleaf.open(bucket_path, snapshot="v1") as snap:
        rows = {r["file"]: r for r in snap["forms"].rows()}
        assert rows["sparse.pdf"]["balance_due"] == "$42.00"
        assert rows["sparse_blank.pdf"]["balance_due"] == ""
        c_full = snap.read(rows["sparse.pdf"]["cite"][0].ref)
        c_empty = snap.read(rows["sparse_blank.pdf"]["cite"][0].ref)
        assert c_full.page == 2 and c_full.quote == "$42.00"
        assert c_empty.page == 3 and c_empty.quote == ""
        assert c_full.show().markup
        assert c_empty.show().markup

    # Direct PositionedDocument exemplar and target work without any bucket.
    pdoc = PositionedDocument(
        source_fingerprint="synthetic-doc-1",
        pages=[
            PositionedPage(
                page=1,
                width=612.0,
                height=792.0,
                tokens=[
                    PositionedToken(text="Code", box=MatcherBox(x0=0.10, y0=0.10, x1=0.18, y1=0.13)),
                    PositionedToken(text="XYZ", box=MatcherBox(x0=0.25, y0=0.10, x1=0.35, y1=0.13)),
                ],
            )
        ],
    )
    doc_tpl = build_form_template(
        pdoc,
        [FormField("code", (0.23, 0.09, 0.40, 0.14), key=(0.08, 0.09, 0.20, 0.14))],
    )
    res = inspect_form(doc_tpl, pdoc)
    assert res.outcome == "extracted"
    assert res.records[0].cells["code"].text == "XYZ"


def _load_scan_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    if font_path.is_file():
        return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default(size=size)


def _render_invoice_scan(balance: str | None, total: str, *, rotate_cw_90: bool = False) -> Image.Image:
    """Render a crisp text-free invoice image with adjacent Balance due / Invoice total columns."""
    img = Image.new("RGB", (1600, 500), "white")
    draw = ImageDraw.Draw(img)
    font = _load_scan_font(40)
    draw.text((80, 140), "Balance due:", fill="black", font=font)
    if balance:
        draw.text((400, 140), balance, fill="black", font=font)
    draw.text((780, 140), "Invoice total:", fill="black", font=font)
    draw.text((1120, 140), total, fill="black", font=font)
    return img.transpose(Image.Transpose.ROTATE_270) if rotate_cw_90 else img


def _box_min_luma(image: Image.Image | Path, box: laceleaf.Box) -> int:
    if isinstance(image, Path):
        with Image.open(image) as im:
            return _box_min_luma(im, box)
    w, h = image.size
    x0 = max(0, min(w - 1, int(box.x0 * w)))
    y0 = max(0, min(h - 1, int(box.y0 * h)))
    x1 = max(x0 + 1, min(w, int(box.x1 * w)))
    y1 = max(y0 + 1, min(h, int(box.y1 * h)))
    return int(np.asarray(image.convert("L"))[y0:y1, x0:x1].min())


def _install_aspect_orientation_if_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide rapid-orientation shim on Python >= 3.13 where the optional wheel is unavailable."""
    if importlib.util.find_spec("rapid_orientation") is not None:
        return

    class _AspectOrientation:
        def __call__(self, image: Image.Image) -> tuple[str, float]:
            return ("90" if image.width < image.height else "0"), 0.99

    monkeypatch.setattr(
        ocr_mod,
        "_rapid_orientation_classifier",
        functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__),
    )
    monkeypatch.setitem(sys.modules, "rapid_orientation", SimpleNamespace(RapidOrientation=_AspectOrientation))


def test_real_rapidocr_rotated_scan_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0915
    """End-to-end real RapidOCR test over upright exemplar + 90 deg CW rotated scans (full + blank balance)."""
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    _install_aspect_orientation_if_missing(monkeypatch)

    exemplar_img = _render_invoice_scan("$125.00", "$450.00", rotate_cw_90=False)
    rotated_img = _render_invoice_scan("$210.00", "$890.00", rotate_cw_90=True)
    blank_rot_img = _render_invoice_scan(None, "$500.00", rotate_cw_90=True)

    exemplar_pdf = tmp_path / "exemplar_scan.pdf"
    rotated_pdf = tmp_path / "target_rot90.pdf"
    blank_rot_pdf = tmp_path / "blank_rot90.pdf"
    exemplar_img.save(exemplar_pdf, "PDF", resolution=150.0)
    rotated_img.save(rotated_pdf, "PDF", resolution=150.0)
    blank_rot_img.save(blank_rot_pdf, "PDF", resolution=150.0)

    bucket_path = tmp_path / "rotated_scans.bucket"
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_files("scans", [exemplar_pdf, rotated_pdf, blank_rot_pdf], root=tmp_path)
        b.pages("scans").run(
            laceleaf_tools.ocr_pages(auto_rotate=True, cpu_threads=2),
            into="ocr",
            strict=True,
        )

        # Verify real RapidOCR produced word-level boxes on every scan.
        ocr_by_file = {r["file"]: r for r in b["ocr"].rows()}
        assert set(ocr_by_file) == {"exemplar_scan.pdf", "target_rot90.pdf", "blank_rot90.pdf"}
        for fname, row in ocr_by_file.items():
            assert row["method"] == "ocr:rapidocr", fname
            assert isinstance(row["words"], list) and len(row["words"]) >= 5, fname

        ex_ref = [r["unit_ref"] for r in b["scans"].rows() if r["file"] == "exemplar_scan.pdf"][0]
        # Normalized upright coordinates on 1600x500 exemplar scan:
        # "Balance due:" at x=80..370 (0.05..0.231), "$125.00" at x=400..650 (0.25..0.406),
        # "Invoice total:" at x=780..1090 (0.487..0.681), "$450.00" at x=1120..1400 (0.70..0.875), y=140..200.
        bal_val_box = (0.245, 0.24, 0.44, 0.44)
        tot_val_box = (0.695, 0.24, 0.92, 0.44)
        tpl = build_form_template(
            b["scans"].row(ex_ref),
            [
                FormField("balance_due", bal_val_box, key=(0.03, 0.24, 0.24, 0.44)),
                FormField("invoice_total", tot_val_box, key=(0.47, 0.24, 0.69, 0.44)),
            ],
            source=b["ocr"],
        )
        b["scans"].run(extract_form(tpl, source=b["ocr"]), into="extracted", strict=True)

    # Reopen bucket from disk and verify every value and every rotated citation box.
    with laceleaf.open(bucket_path) as b2:
        rows = {r["file"]: r for r in b2["extracted"].rows()}
        assert set(rows) == {"exemplar_scan.pdf", "target_rot90.pdf", "blank_rot90.pdf"}

        assert rows["exemplar_scan.pdf"]["balance_due"] == "$125.00"
        assert rows["exemplar_scan.pdf"]["invoice_total"] == "$450.00"
        assert rows["target_rot90.pdf"]["balance_due"] == "$210.00"
        assert rows["target_rot90.pdf"]["invoice_total"] == "$890.00"
        assert rows["blank_rot90.pdf"]["balance_due"] == ""
        assert rows["blank_rot90.pdf"]["invoice_total"] == "$500.00"

        # Expected 90 deg CW rotated coordinates of upright box (ux0, uy0, ux1, uy1): (1 - uy1, ux0, 1 - uy0, ux1).
        exp_rot_bal = (1.0 - bal_val_box[3], bal_val_box[0], 1.0 - bal_val_box[1], bal_val_box[2])
        exp_rot_tot = (1.0 - tot_val_box[3], tot_val_box[0], 1.0 - tot_val_box[1], tot_val_box[2])

        for fname, row in rows.items():
            by_label = {c.label: b2.read(c.ref) for c in row["cite"]}
            assert set(by_label) == {"balance_due", "invoice_total"}
            for label, cite in by_label.items():
                assert cite.label == label
                assert cite.file == fname
                assert cite.page == 1
                hl = cite.highlights()
                assert len(hl) == 1
                assert hl[0].rect == cite.bbox
                assert cite.meta is not None and cite.meta["grounding"] == "form_box"

            if fname == "target_rot90.pdf":
                bal_hl = by_label["balance_due"].highlights()[0]
                tot_hl = by_label["invoice_total"].highlights()[0]
                page_img = by_label["balance_due"].page_image(dpi=150)
                assert bal_hl.rect == pytest.approx(exp_rot_bal, abs=0.04)
                assert tot_hl.rect == pytest.approx(exp_rot_tot, abs=0.04)
                assert _box_min_luma(page_img, bal_hl) < 80
                assert _box_min_luma(page_img, tot_hl) < 80
                # On a 90 deg CW page, Balance due sits above Invoice total along +y.
                assert bal_hl.y1 < tot_hl.y0

            if fname == "blank_rot90.pdf":
                bal_cite = by_label["balance_due"]
                tot_cite = by_label["invoice_total"]
                assert bal_cite.quote == ""
                assert bal_cite.meta == {"grounding": "form_box", "status": "empty"}
                bal_hl = bal_cite.highlights()[0]
                tot_hl = tot_cite.highlights()[0]
                page_img = tot_cite.page_image(dpi=150)
                assert bal_hl.rect == pytest.approx(exp_rot_bal, abs=0.04)
                assert tot_hl.rect == pytest.approx(exp_rot_tot, abs=0.04)
                assert _box_min_luma(page_img, bal_hl) > 200
                assert _box_min_luma(page_img, tot_hl) < 80
                assert bal_hl.y1 < tot_hl.y0


def test_page_gt1_exemplar_box_page_inference_and_page_runs(b: laceleaf.Bucket, tmp_path: Path) -> None:  # noqa: PLR0915
    """Covers laceleaf.Page(page>1) exemplars, Box.page inference/conflicts, look_every_page=False, value_only, and Page runs."""
    # Page 1 and Page 2 both have "Balance due" + fixed code, with distinct values on each page.
    multi_pdf = _write_positioned_pdf(
        tmp_path / "multi.pdf",
        [
            [(0.08, 0.14, "Balance due", 12.0), (0.28, 0.14, "$11.00", 12.0), (0.68, 0.08, "P1-CODE", 12.0)],
            [(0.08, 0.14, "Balance due", 12.0), (0.28, 0.14, "$22.00", 12.0), (0.68, 0.08, "P2-CODE", 12.0)],
        ],
    )
    b.add_files("files", [multi_pdf], root=tmp_path)
    pages_by_num = {r["page"]: b.pages("files").row(r["unit_ref"]) for r in b.pages("files").rows()}
    page1, page2 = pages_by_num[1], pages_by_num[2]
    file_unit = b["files"].row(b["files"].rows()[0]["unit_ref"])

    # 1. Box.page inference and conflict detection on FormField.
    f_from_val = FormField("bal", laceleaf.Box(0.26, 0.13, 0.44, 0.18, page=2), key=(0.06, 0.13, 0.23, 0.18))
    assert f_from_val.page == 2
    f_from_key = FormField("bal", (0.26, 0.13, 0.44, 0.18), key=laceleaf.Box(0.06, 0.13, 0.23, 0.18, page=2))
    assert f_from_key.page == 2
    assert FormField("bal", (0.26, 0.13, 0.44, 0.18)).page is None

    for bad_args in (
        {"value": laceleaf.Box(0.26, 0.13, 0.44, 0.18, page=2), "key": laceleaf.Box(0.06, 0.13, 0.23, 0.18, page=3)},
        {"value": laceleaf.Box(0.26, 0.13, 0.44, 0.18, page=2), "page": 1},
        {"value": (0.26, 0.13, 0.44, 0.18), "key": laceleaf.Box(0.06, 0.13, 0.23, 0.18, page=2), "page": 1},
    ):
        with pytest.raises(LaceleafError) as exc:
            FormField("bal", **bad_args)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

    # 2. Build templates from Page(2) with explicit page=2, inferred page=None, and laceleaf.Box(..., page=2).
    tpl_p2_explicit = build_form_template(
        page2,
        [
            FormField("bal", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18), page=2),
            FormField("code", (0.66, 0.07, 0.90, 0.12), page=2),
        ],
        look_every_page=False,
    )
    tpl_p2_inferred = build_form_template(
        page2,
        [
            FormField("bal", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18)),
            FormField("code", laceleaf.Box(0.66, 0.07, 0.90, 0.12, page=2)),
        ],
        look_every_page=False,
    )
    for tpl_p2 in (tpl_p2_explicit, tpl_p2_inferred):
        # A single Page example is rebased to page 1, so the template reads whichever page it runs over.
        assert all(f.page == 1 for f in tpl_p2.fields)
        for page_unit, bal, code in ((page2, "$22.00", "P2-CODE"), (page1, "$11.00", "P1-CODE")):
            insp = inspect_form(tpl_p2, page_unit)
            assert insp.outcome == "extracted"
            assert insp.records[0].cells["bal"].text == bal
            assert insp.records[0].cells["code"].text == code
            assert insp.records[0].cells["bal"].regions[0].page == page_unit.number
            assert insp.records[0].cells["code"].regions[0].page == page_unit.number

    # A field placed on another page than the Page example is refused.
    with pytest.raises(LaceleafError) as exc:
        build_form_template(page2, [FormField("code", (0.66, 0.07, 0.90, 0.12), page=1)])
    assert exc.value.code == "invalid_argument"
    assert "example is page 2" in str(exc.value)

    # A multi-page File example keeps its real page numbers: page=2 reads page 2 of a File only.
    tpl_file_p2 = build_form_template(
        file_unit,
        [
            FormField("bal", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18), page=2),
            FormField("code", (0.66, 0.07, 0.90, 0.12), page=2),
        ],
        look_every_page=False,
    )
    insp_file = inspect_form(tpl_file_p2, file_unit)
    assert insp_file.outcome == "extracted"
    assert insp_file.records[0].cells["bal"].text == "$22.00"
    assert insp_file.records[0].cells["code"].text == "P2-CODE"
    p2_rows = b.pages("files").run(extract_form(tpl_file_p2), into="p2_only", strict=True).rows()
    assert len(p2_rows) == 1
    assert (p2_rows[0]["page"], p2_rows[0]["bal"], p2_rows[0]["code"]) == (2, "$22.00", "P2-CODE")
    assert all(b.read(c.ref).page == 2 for c in p2_rows[0]["cite"])

    # 3. Single-page packet template (page=1, look_every_page=False + value_only) applied across b.pages("files").
    tpl_p1_packet = build_form_template(
        page1,
        [
            FormField("bal", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18)),
            FormField("code", (0.66, 0.07, 0.90, 0.12)),
        ],
        look_every_page=False,
    )
    # inspect_form on page2 remaps PageRegion.page back to 2!
    insp_packet_p2 = inspect_form(tpl_p1_packet, page2)
    assert insp_packet_p2.outcome == "extracted"
    assert insp_packet_p2.records[0].cells["bal"].text == "$22.00"
    assert insp_packet_p2.records[0].cells["code"].text == "P2-CODE"
    assert insp_packet_p2.records[0].cells["bal"].regions[0].page == 2
    assert insp_packet_p2.records[0].cells["code"].regions[0].page == 2

    packet_rows = sorted(
        b.pages("files").run(extract_form(tpl_p1_packet), into="packet_pages", strict=True).rows(),
        key=lambda r: r["page"],
    )
    assert [(r["page"], r["bal"], r["code"]) for r in packet_rows] == [
        (1, "$11.00", "P1-CODE"),
        (2, "$22.00", "P2-CODE"),
    ]
    assert all(b.read(c.ref).page == 1 for c in packet_rows[0]["cite"])
    assert all(b.read(c.ref).page == 2 for c in packet_rows[1]["cite"])


def test_int64_overflow_returns_none_with_diagnostic(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex_pdf = _write_positioned_pdf(
        tmp_path / "int_ex.pdf",
        [[(0.08, 0.14, "Account", 12.0), (0.28, 0.14, "9223372036854775807", 12.0)]],
    )
    over_pdf = _write_positioned_pdf(
        tmp_path / "int_over.pdf",
        [[(0.08, 0.14, "Account", 12.0), (0.28, 0.14, "99999999999999999999999", 12.0)]],
    )
    under_pdf = _write_positioned_pdf(
        tmp_path / "int_under.pdf",
        [[(0.08, 0.14, "Account", 12.0), (0.28, 0.14, "-99999999999999999999999", 12.0)]],
    )
    b.add_files("files", [ex_pdf, over_pdf, under_pdf], root=tmp_path)
    ex_ref = [r["unit_ref"] for r in b["files"].rows() if r["file"] == "int_ex.pdf"][0]
    tpl = build_form_template(
        b["files"].row(ex_ref),
        [FormField("account", (0.26, 0.13, 0.80, 0.18), key=(0.06, 0.13, 0.22, 0.18), type=int)],
    )
    layer = b["files"].run(extract_form(tpl, include_diagnostics=True), into="ints", strict=True)
    assert b.errors().rows() == []
    by_file = {r["file"]: r for r in layer.rows()}
    assert by_file["int_ex.pdf"]["account"] == 9223372036854775807
    assert by_file["int_ex.pdf"]["diagnostics"] == []
    for bad_file in ("int_over.pdf", "int_under.pdf"):
        row = by_file[bad_file]
        assert row["account"] is None
        assert any("64-bit" in d and "account" in d for d in row["diagnostics"])
        assert row["cite"][0].meta is not None and "64-bit" in row["cite"][0].meta["diagnostic"]


def _write_pdf_with_text_and_raster(
    path: Path,
    items: Sequence[tuple[float, float, str, float]],
    raster: Image.Image,
    raster_rect: tuple[float, float, float, float],
) -> Path:
    """Write a native PDF with positioned text items AND an embedded raster at PDF `(x, y, w, h)`."""
    rgb = raster.convert("RGB")
    iw, ih = rgb.size
    compressed = zlib.compress(rgb.tobytes())
    rx, ry, rw, rh = raster_rect
    text_stream = _positioned_stream(items).decode("latin-1")
    page_stream = f"q {rw:g} 0 0 {rh:g} {rx:g} {ry:g} cm /Im1 Do Q\n{text_stream}".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(compressed)} >>\nstream\n"
        ).encode()
        + compressed
        + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets: list[int] = []
    for num, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (num, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


@pytest.mark.parametrize("emit_words", [True, False])
def test_embedded_plus_ocr_preserves_native_words_and_appends_image_ocr(
    b: laceleaf.Bucket, tmp_path: Path, emit_words: bool,
) -> None:
    """ocr_pages(images=True) (method='embedded+ocr:...') keeps native multi-column PDF words AND image OCR tokens."""
    stamp = Image.new("RGB", (240, 120), "white")
    ImageDraw.Draw(stamp).rectangle([20, 20, 220, 100], outline="black", width=4)
    # Place raster at bottom half (PDF y=150..270 -> normalized y=0.66..0.81, x=0.10..0.50).
    pdf = _write_pdf_with_text_and_raster(
        tmp_path / f"mixed_{emit_words}.pdf",
        [
            (0.08, 0.12, "Balance due", 12.0),
            (0.26, 0.12, "$125.00", 12.0),
            (0.52, 0.12, "Invoice total", 12.0),
            (0.70, 0.12, "$450.00", 12.0),
        ],
        stamp,
        (61.2, 150.0, 244.8, 120.0),
    )

    eng_name = f"test_emb_ocr_{emit_words}"

    def _stamp_engine(_img: Image.Image) -> list[dict[str, Any]]:
        if emit_words:
            return [
                {
                    "text": "Stamp IMG42",
                    "x0": 0.10,
                    "y0": 0.30,
                    "x1": 0.90,
                    "y1": 0.70,
                    "words": [
                        {"text": "Stamp", "x0": 0.10, "y0": 0.30, "x1": 0.45, "y1": 0.70},
                        {"text": "IMG42", "x0": 0.55, "y0": 0.30, "x1": 0.90, "y1": 0.70},
                    ],
                }
            ]
        # Line-only OCR engine (words == []): two separate line boxes for Stamp and IMG42.
        return [
            {"text": "Stamp", "x0": 0.10, "y0": 0.30, "x1": 0.45, "y1": 0.70},
            {"text": "IMG42", "x0": 0.55, "y0": 0.30, "x1": 0.90, "y1": 0.70},
        ]

    laceleaf_tools.register_ocr_engine(eng_name, _stamp_engine, version="1")
    try:
        b.add_files("files", [pdf], root=tmp_path)
        b.pages("files").run(
            laceleaf_tools.ocr_pages(engine=eng_name, dpi=72, images=True),
            into="ocr",
            strict=True,
        )
        ocr_row = b["ocr"].rows()[0]
        assert ocr_row["method"] == f"embedded+ocr:{eng_name}"

        unit = b["files"].row(b["files"].rows()[0]["unit_ref"])
        tpl = build_form_template(
            unit,
            [
                FormField("balance_due", (0.24, 0.11, 0.46, 0.16), key=(0.06, 0.11, 0.23, 0.16)),
                FormField("invoice_total", (0.68, 0.11, 0.90, 0.16), key=(0.50, 0.11, 0.67, 0.16)),
                # Embedded image sits at x=0.10..0.50, y=0.66..0.81; Stamp at x~0.14..0.28, IMG42 at x~0.32..0.46.
                FormField("stamp_code", (0.30, 0.69, 0.49, 0.79), key=(0.12, 0.69, 0.30, 0.79)),
            ],
            source=b["ocr"],
        )
        res = b["files"].run(extract_form(tpl, source=b["ocr"]), into="out", strict=True).rows()
        assert len(res) == 1
        assert (res[0]["balance_due"], res[0]["invoice_total"], res[0]["stamp_code"]) == ("$125.00", "$450.00", "IMG42")
    finally:
        laceleaf_tools.unregister_ocr_engine(eng_name)


def test_two_section_template_requires_section_and_extracts_independently(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = _write_positioned_pdf(
        tmp_path / "two_sec.pdf",
        [
            [
                (0.08, 0.08, "Header", 12.0),
                (0.24, 0.08, "INV-7", 12.0),
                # Section A (y=0.18..0.44)
                (0.08, 0.20, "Part", 12.0),
                (0.24, 0.20, "Bolt", 12.0),
                (0.08, 0.32, "Part", 12.0),
                (0.24, 0.32, "Nut", 12.0),
                # Section B (y=0.52..0.82)
                (0.08, 0.56, "Fee", 12.0),
                (0.24, 0.56, "Shipping", 12.0),
                (0.08, 0.68, "Fee", 12.0),
                (0.24, 0.68, "Tax", 12.0),
            ]
        ],
    )
    b.add_files("files", [pdf], root=tmp_path)
    unit = b["files"].row(b["files"].rows()[0]["unit_ref"])

    tpl = build_form_template(
        unit,
        [
            FormField("header", (0.22, 0.07, 0.45, 0.12), key=(0.06, 0.07, 0.20, 0.12)),
            FormField("part", (0.22, 0.19, 0.45, 0.24), key=(0.06, 0.19, 0.18, 0.24), section="a"),
            FormField("fee", (0.22, 0.55, 0.45, 0.60), key=(0.06, 0.55, 0.18, 0.60), section="b"),
        ],
        sections=[
            FormSection("a", ((1, 0.17), (1, 0.27)), ((1, 0.28), (1, 0.46)), name="Parts"),
            FormSection("b", ((1, 0.52), (1, 0.62)), ((1, 0.64), (1, 0.85)), name="Fees"),
        ],
    )
    assert [s.id for s in tpl.sections] == ["a", "b"]

    # section=None and unknown section both raise invalid_argument.
    for bad_sec in (None, "nope"):
        with pytest.raises(LaceleafError) as exc:
            extract_form(tpl, section=bad_sec)
        assert exc.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc:
            inspect_form(tpl, unit, section=bad_sec)
        assert exc.value.code == "invalid_argument"

    rows_a = sorted(b["files"].run(extract_form(tpl, section="a"), into="sec_a", strict=True).rows(), key=lambda r: int(r["key"]))
    rows_b = sorted(b["files"].run(extract_form(tpl, section="b"), into="sec_b", strict=True).rows(), key=lambda r: int(r["key"]))
    assert [(r["header"], r["part"]) for r in rows_a] == [("INV-7", "Bolt"), ("INV-7", "Nut")]
    assert [(r["header"], r["fee"]) for r in rows_b] == [("INV-7", "Shipping"), ("INV-7", "Tax")]
    assert "fee" not in rows_a[0] and "part" not in rows_b[0]


def test_copy_false_replaced_pdf_raises_gone(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex_pdf = _write_positioned_pdf(tmp_path / "ex.pdf", [[(0.08, 0.12, "Total", 12.0), (0.26, 0.12, "$10", 12.0)]])
    linked_pdf = _write_positioned_pdf(tmp_path / "linked.pdf", [[(0.08, 0.12, "Total", 12.0), (0.26, 0.12, "$20", 12.0)]])
    b.add_files("ex", [ex_pdf], root=tmp_path)
    b.add_files("linked", [linked_pdf], root=tmp_path, copy=False)

    tpl = build_form_template(
        b["ex"].row(b["ex"].rows()[0]["unit_ref"]),
        [FormField("total", (0.24, 0.11, 0.45, 0.16), key=(0.06, 0.11, 0.20, 0.16))],
    )

    # Replace the linked file on disk with different size/mtime.
    _write_positioned_pdf(linked_pdf, [[(0.08, 0.12, "Total", 12.0), (0.26, 0.12, "$999999999", 12.0)]])
    st = linked_pdf.stat()
    os.utime(linked_pdf, (st.st_atime, st.st_mtime + 10))

    with pytest.raises(LaceleafError) as exc:
        b["linked"].run(extract_form(tpl), into="gone_out", strict=True)
    assert exc.value.code == "gone"


def test_source_precedence_read_pages_expanded_citations_and_unrelated_image_using(  # noqa: PLR0915
    b: laceleaf.Bucket, tmp_path: Path,
) -> None:
    """Covers words+lines precedence, words=[]+lines=[...], read_pages view, multi-page expanded citations, evidence filter, and image unrelated using=."""
    box_struct = pa.struct(
        [("text", pa.string()), ("x0", pa.float64()), ("y0", pa.float64()), ("x1", pa.float64()), ("y1", pa.float64())]
    )
    box_list = pa.list_(box_struct)

    scan1 = scan_pdf(tmp_path / "s1.pdf", 1)
    scan2 = scan_pdf(tmp_path / "s2.pdf", 1)
    b.add_files("scans", [scan1, scan2], root=tmp_path)

    @laceleaf.tool(columns={"words": box_list, "lines": box_list})
    def both_and_empty_words(page: laceleaf.Page) -> dict[str, Any]:
        if page.file == "s1.pdf":
            # Both words AND coarse line: must prefer words!
            return {
                "words": [
                    {"text": "Vendor", "x0": 0.08, "y0": 0.12, "x1": 0.18, "y1": 0.15},
                    {"text": "Acme", "x0": 0.28, "y0": 0.12, "x1": 0.40, "y1": 0.15},
                ],
                "lines": [
                    {"text": "Vendor Acme", "x0": 0.08, "y0": 0.12, "x1": 0.42, "y1": 0.15},
                ],
            }
        # Empty words + non-empty clean lines: must fall back to lines!
        return {
            "words": [],
            "lines": [
                {"text": "Vendor", "x0": 0.08, "y0": 0.12, "x1": 0.18, "y1": 0.15},
                {"text": "Bravo", "x0": 0.28, "y0": 0.12, "x1": 0.40, "y1": 0.15},
            ],
        }

    b.pages("scans").run(both_and_empty_words, into="mixed_src", strict=True)
    s1_ref = [r["unit_ref"] for r in b["scans"].rows() if r["file"] == "s1.pdf"][0]
    tpl = build_form_template(
        b["scans"].row(s1_ref),
        [FormField("vendor", (0.26, 0.11, 0.46, 0.16), key=(0.06, 0.11, 0.22, 0.16))],
        source=b["mixed_src"],
    )
    out = b["scans"].run(extract_form(tpl, source=b["mixed_src"]), into="src_out", strict=True)
    assert {r["file"]: r["vendor"] for r in out.rows()} == {"s1.pdf": "Acme", "s2.pdf": "Bravo"}

    # Real laceleaf_tools.read_pages view (`source=b["page_text"]`) across embedded + scanned PDFs.
    native_pdf = _write_positioned_pdf(
        tmp_path / "native_rp.pdf",
        [[(0.08, 0.12, "Vendor", 12.0), (0.28, 0.12, "NativeCo", 12.0)]],
    )
    scanned_rp = scan_pdf(tmp_path / "scanned_rp.pdf", 1)
    eng = "test_rp_words_eng"

    def _rp_engine(_img: Image.Image) -> list[dict[str, Any]]:
        return [
            {
                "text": "Vendor ScanCo",
                "x0": 0.08,
                "y0": 0.12,
                "x1": 0.42,
                "y1": 0.15,
                "words": [
                    {"text": "Vendor", "x0": 0.08, "y0": 0.12, "x1": 0.18, "y1": 0.15},
                    {"text": "ScanCo", "x0": 0.28, "y0": 0.12, "x1": 0.40, "y1": 0.15},
                ],
            }
        ]

    laceleaf_tools.register_ocr_engine(eng, _rp_engine, version="1")
    try:
        b.add_files("rp_docs", [native_pdf, scanned_rp], root=tmp_path)
        laceleaf_tools.read_pages(b, "rp_docs", into="page_text", ocr=eng)
        b.pages(b["page_text_pending"]).run(
            laceleaf_tools.ocr_pages(engine=eng, dpi=72),
            into="page_text_ocr",
            strict=True,
        )
        rp_out = b["rp_docs"].run(extract_form(tpl, source=b["page_text"]), into="rp_forms", strict=True)
        assert {r["file"]: r["vendor"] for r in rp_out.rows()} == {
            "native_rp.pdf": "NativeCo",
            "scanned_rp.pdf": "ScanCo",
        }
    finally:
        laceleaf_tools.unregister_ocr_engine(eng)

    # Multi-page expanded cell citations (continue_across_pages=True, expand_values=True) + evidence.filter("label = ...").
    ex_exp = _write_positioned_pdf(
        tmp_path / "exp_ex.pdf",
        [
            [
                (0.08, 0.12, "Notes", 12.0),
                (0.24, 0.12, "Short note", 12.0),
                (0.08, 0.28, "End", 12.0),
                (0.24, 0.28, "Done", 12.0),
            ]
        ],
    )
    target_exp = _write_positioned_pdf(
        tmp_path / "exp_multi.pdf",
        [
            [
                (0.08, 0.12, "Notes", 12.0),
                (0.24, 0.12, "First page part", 12.0),
                (0.24, 0.85, "Bottom page one", 12.0),
            ],
            [
                (0.24, 0.10, "Second page continuation", 12.0),
                (0.08, 0.30, "End", 12.0),
                (0.24, 0.30, "Finished", 12.0),
            ],
        ],
    )
    b.add_files("exp_col", [ex_exp, target_exp], root=tmp_path)
    ex_exp_ref = [r["unit_ref"] for r in b["exp_col"].rows() if r["file"] == "exp_ex.pdf"][0]
    exp_tpl = build_form_template(
        b["exp_col"].row(ex_exp_ref),
        [
            FormField("notes", (0.22, 0.11, 0.70, 0.20), key=(0.06, 0.11, 0.18, 0.16)),
            FormField("end_val", (0.22, 0.27, 0.50, 0.32), key=(0.06, 0.27, 0.16, 0.32)),
        ],
        expand_values=True,
        continue_across_pages=True,
    )
    exp_layer = b["exp_col"].run(extract_form(exp_tpl), into="expanded", strict=True)
    multi_row = [r for r in exp_layer.rows() if r["file"] == "exp_multi.pdf"][0]
    assert "First page part" in multi_row["notes"]
    assert "Second page continuation" in multi_row["notes"]
    assert multi_row["end_val"] == "Finished"

    notes_ev = b["expanded"].evidence.filter(
        "result_ref = ? AND label = ?",
        params=[multi_row["unit_ref"], "notes"],
    ).rows()
    assert len(notes_ev) == 2
    assert sorted(b.read(ev["cite"].ref).page for ev in notes_ev) == [1, 2]

    # Standalone image with unrelated using= layer (or unrelated source=) must raise invalid_argument.
    img_path = tmp_path / "img_unrelated.png"
    Image.new("RGB", (200, 200), "white").save(img_path)
    b.add_files("imgs_bad", [img_path], root=tmp_path)

    @laceleaf.tool(columns={"tag": str})
    def tag_image(_f: laceleaf.File) -> dict[str, Any]:
        return {"tag": "receipt"}

    b["imgs_bad"].run(tag_image, into="img_tags", strict=True)
    with pytest.raises(LaceleafError) as exc:
        b["imgs_bad"].run(extract_form(tpl), using=["img_tags"], into="img_bad_using", strict=True)
    assert exc.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc:
        b["imgs_bad"].run(extract_form(tpl, source=b["img_tags"]), into="img_bad_src", strict=True)
    assert exc.value.code == "invalid_argument"


def test_source_honors_versioned_input_unit_ref_and_rejects_ambiguous_rows(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Codex #11283 blocker 1: same-name files across collections, replacement revisions, and duplicate source rows."""
    dir_a, dir_b = tmp_path / "col_a", tmp_path / "col_b"
    dir_a.mkdir()
    dir_b.mkdir()
    pdf_a = _write_positioned_pdf(dir_a / "invoice.pdf", [[(0.08, 0.12, "Total", 12.0), (0.28, 0.12, "999", 12.0)]])
    pdf_b = _write_positioned_pdf(dir_b / "invoice.pdf", [[(0.08, 0.12, "Total", 12.0), (0.28, 0.12, "42.50", 12.0)]])

    b.add_files("col_a", [pdf_a], root=dir_a)
    b.add_files("col_b", [pdf_b], root=dir_b)

    eng_name = "test_form_ver_identity_ocr"

    def fake_ocr(_image: Any) -> list[dict[str, Any]]:
        return [
            {
                "text": "Total 999",
                "x0": 0.08,
                "y0": 0.11,
                "x1": 0.42,
                "y1": 0.16,
                "words": [
                    {"text": "Total", "x0": 0.08, "y0": 0.11, "x1": 0.20, "y1": 0.16},
                    {"text": "999", "x0": 0.28, "y0": 0.11, "x1": 0.40, "y1": 0.16},
                ],
            }
        ]

    laceleaf_tools.register_ocr_engine(eng_name, fake_ocr, version="1")
    try:
        b.pages("col_a").run(laceleaf_tools.ocr_pages(engine=eng_name, force=True), into="ocr_a", strict=True)
        unit_a = b["col_a"].row(b["col_a"].rows()[0]["unit_ref"])
        tpl = build_form_template(
            unit_a,
            [FormField("total", (0.24, 0.10, 0.46, 0.17), key=(0.06, 0.10, 0.22, 0.17), type=float)],
            source=b["ocr_a"],
        )

        # Extracting col_b's same-name invoice.pdf with col_a's ocr_a MUST NOT return 999 from col_a.
        rows_b = b["col_b"].run(extract_form(tpl, source=b["ocr_a"]), into="out_b", strict=True).rows()
        assert len(rows_b) == 1
        assert rows_b[0]["total"] == 42.5
        assert rows_b[0]["cite"][0].quote == "42.50"

        # Snapshot ocr_a rows BEFORE replacing col_a's invoice.pdf so frozen_ocr_a still points to the old revision.
        stale_rows = b.sql("SELECT file, page, method, words, lines, input_unit_ref FROM ocr_a").fetchall()
        assert len(stale_rows) == 1
        _write_positioned_pdf(dir_a / "invoice.pdf", [[(0.08, 0.12, "Total", 12.0), (0.28, 0.12, "77.25", 12.0)]])
        b.add_files("col_a", [dir_a / "invoice.pdf"], root=dir_a)
        b.add_table(
            "frozen_ocr_a",
            [
                {
                    "id": 1,
                    "file": r[0],
                    "page": r[1],
                    "method": r[2],
                    "words": r[3],
                    "lines": r[4],
                    "input_unit_ref": r[5],
                }
                for r in stale_rows
            ],
            key="id",
            types={"words": LINES_COLUMN_TYPE, "lines": LINES_COLUMN_TYPE},
        )
        rows_a_new = b["col_a"].run(extract_form(tpl, source=b["frozen_ocr_a"]), into="out_a_new", strict=True).rows()
        assert len(rows_a_new) == 1
        assert rows_a_new[0]["total"] == 77.25
        assert rows_a_new[0]["cite"][0].quote == "77.25"

        # Custom table without input_unit_ref having duplicate (file, page) rows must raise invalid_argument.
        b.add_table(
            "dup_src",
            [
                {"id": 1, "file": "invoice.pdf", "page": 1, "words": [{"text": "Total", "x0": 0.08, "y0": 0.11, "x1": 0.20, "y1": 0.16}]},
                {"id": 2, "file": "invoice.pdf", "page": 1, "words": [{"text": "Total", "x0": 0.08, "y0": 0.11, "x1": 0.20, "y1": 0.16}]},
            ],
            key="id",
            types={"words": LINES_COLUMN_TYPE},
        )
        with pytest.raises(LaceleafError) as exc:
            b["col_b"].run(extract_form(tpl, source=b["dup_src"]), into="out_dup", strict=True)
        assert exc.value.code == "invalid_argument"
        assert "ambiguous" in str(exc.value).lower()
    finally:
        laceleaf_tools.unregister_ocr_engine(eng_name)


def test_numeric_grouping_validation_and_decimal_source_coordinates(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Codex #11283 blockers 2 & 3: reject malformed comma grouping like '1,25', keep '3,450.75', accept DuckDB DECIMAL coords."""
    pdf_bad = _write_positioned_pdf(
        tmp_path / "num_bad.pdf",
        [[(0.08, 0.12, "Amount", 12.0), (0.28, 0.12, "1,25", 12.0), (0.08, 0.22, "Count", 12.0), (0.28, 0.22, "12,34,56", 12.0)]],
    )
    pdf_good = _write_positioned_pdf(
        tmp_path / "num_good.pdf",
        [[(0.08, 0.12, "Amount", 12.0), (0.28, 0.12, "3,450.75", 12.0), (0.08, 0.22, "Count", 12.0), (0.28, 0.22, "1,200", 12.0)]],
    )
    b.add_files("nums", [pdf_good, pdf_bad], root=tmp_path)
    ex = [b["nums"].row(r["unit_ref"]) for r in b["nums"].rows() if r["file"] == "num_good.pdf"][0]
    tpl = build_form_template(
        ex,
        [
            FormField("amount", (0.24, 0.10, 0.50, 0.17), key=(0.06, 0.10, 0.22, 0.17), type=float),
            FormField("count", (0.24, 0.20, 0.50, 0.27), key=(0.06, 0.20, 0.22, 0.27), type=int),
        ],
    )

    out = {
        r["file"]: r
        for r in b["nums"].run(extract_form(tpl, include_diagnostics=True), into="num_out", strict=True).rows()
    }
    assert out["num_good.pdf"]["amount"] == 3450.75
    assert out["num_good.pdf"]["count"] == 1200
    assert out["num_good.pdf"]["diagnostics"] == []

    # European '1,25' and malformed '12,34,56' MUST NOT silently become 125.0 or 123456.
    assert out["num_bad.pdf"]["amount"] is None
    assert out["num_bad.pdf"]["count"] is None
    assert any("1,25" in d for d in out["num_bad.pdf"]["diagnostics"])
    assert any("12,34,56" in d for d in out["num_bad.pdf"]["diagnostics"])

    # DuckDB SQL view emitting DECIMAL literals for coordinates must work cleanly (not silently yield zero_records).
    b.save_view(
        "dec_words",
        """
        SELECT
            'num_bad.pdf' AS file,
            1 AS page,
            'ocr:custom' AS method,
            [
                {'text': 'Amount', 'x0': 0.08, 'y0': 0.11, 'x1': 0.20, 'y1': 0.16},
                {'text': '3,450.75', 'x0': 0.28, 'y0': 0.11, 'x1': 0.44, 'y1': 0.16},
                {'text': 'Count', 'x0': 0.08, 'y0': 0.21, 'x1': 0.20, 'y1': 0.26},
                {'text': '42', 'x0': 0.28, 'y0': 0.21, 'x1': 0.36, 'y1': 0.26}
            ] AS words
        """,
    )
    dec_rows = b["nums"].filter("file = 'num_bad.pdf'").run(
        extract_form(tpl, source=b["dec_words"]), into="dec_out", strict=True
    ).rows()
    assert len(dec_rows) == 1
    assert dec_rows[0]["amount"] == 3450.75
    assert dec_rows[0]["count"] == 42

    # Explicitly malformed coordinates in a custom source raise invalid_argument instead of silently dropping boxes.
    b.save_view(
        "bad_coords",
        """
        SELECT
            'num_bad.pdf' AS file,
            1 AS page,
            'ocr:custom' AS method,
            [{'text': 'Amount', 'x0': 0.50, 'y0': 0.11, 'x1': 0.20, 'y1': 0.16}] AS words
        """,
    )
    with pytest.raises(LaceleafError) as exc:
        b["nums"].filter("file = 'num_bad.pdf'").run(
            extract_form(tpl, source=b["bad_coords"]), into="bad_coords_out", strict=True
        )
    assert exc.value.code == "invalid_argument"


def test_source_derives_page_from_input_unit_ref_and_rejects_contradictory_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Codex #11292/#11293: derive page from page-specific input_unit_ref without page col; reject contradictory page."""
    pdf = _write_positioned_pdf(
        tmp_path / "multi_id.pdf",
        [
            [(0.08, 0.14, "Amount", 12.0), (0.28, 0.14, "100", 12.0)],
            [(0.08, 0.14, "Amount", 12.0), (0.28, 0.14, "999", 12.0)],
        ],
    )
    b.add_files("docs", [pdf], root=tmp_path)
    f = b["docs"].row(b["docs"].rows()[0]["unit_ref"])
    tpl_p1 = build_form_template(
        f.page(1),
        [FormField("amount", (0.26, 0.13, 0.55, 0.18), key=(0.06, 0.13, 0.22, 0.18))],
        look_every_page=False,
    )
    tpl_p2 = build_form_template(
        f,
        [FormField("amount", (0.26, 0.13, 0.55, 0.18), key=(0.06, 0.13, 0.22, 0.18), page=2)],
        look_every_page=False,
    )
    ref_p2 = f.page(2).ref
    b.save_view(
        "onlyp2",
        f"""
        SELECT
            '{ref_p2}' AS input_unit_ref,
            [
                {{'text': 'Amount', 'x0': 0.08, 'y0': 0.14, 'x1': 0.17, 'y1': 0.16}},
                {{'text': '888', 'x0': 0.28, 'y0': 0.14, 'x1': 0.34, 'y1': 0.16}}
            ] AS words
        """,
    )

    # Page-1 template MUST read page 1 (100, cite.page == 1), NOT page 2's source row (888).
    row_p1 = b["docs"].run(extract_form(tpl_p1, source=b["onlyp2"]), into="forms_p1", strict=True).rows()[0]
    assert row_p1["amount"] == "100"
    assert row_p1["cite"][0].page == 1

    # Page-2 template reads onlyp2 as page 2 (888, cite.page == 2) on both File and Page runs.
    row_p2_file = b["docs"].run(extract_form(tpl_p2, source=b["onlyp2"]), into="forms_p2_file", strict=True).rows()[0]
    assert row_p2_file["amount"] == "888"
    assert row_p2_file["cite"][0].page == 2

    rows_p2_page = b.pages("docs").run(extract_form(tpl_p2, source=b["onlyp2"]), into="forms_p2_page", strict=True).rows()
    assert len(rows_p2_page) == 1
    assert rows_p2_page[0]["amount"] == "888"
    assert rows_p2_page[0]["cite"][0].page == 2

    # Contradictory explicit page column (page=1 on a page-2 input_unit_ref) raises invalid_argument on File and Page runs.
    b.save_view(
        "bad_page_ref",
        f"""
        SELECT
            '{ref_p2}' AS input_unit_ref,
            1 AS page,
            [
                {{'text': 'Amount', 'x0': 0.08, 'y0': 0.14, 'x1': 0.17, 'y1': 0.16}},
                {{'text': '888', 'x0': 0.28, 'y0': 0.14, 'x1': 0.34, 'y1': 0.16}}
            ] AS words
        """,
    )
    with pytest.raises(LaceleafError) as exc_file:
        b["docs"].run(extract_form(tpl_p1, source=b["bad_page_ref"]), into="forms_bad_file", strict=True)
    assert exc_file.value.code == "invalid_argument"
    assert "contradictory" in str(exc_file.value).lower()

    with pytest.raises(LaceleafError) as exc_page:
        b.pages("docs").run(extract_form(tpl_p2, source=b["bad_page_ref"]), into="forms_bad_page", strict=True)
    assert exc_page.value.code == "invalid_argument"
    assert "contradictory" in str(exc_page.value).lower()


def test_template_from_a_later_page_reads_fixed_fields_on_any_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    form_page = [(0.68, 0.08, "INV-2", 12.0), (0.08, 0.14, "Balance due", 12.0), (0.28, 0.14, "$22.00", 12.0)]
    packet = _write_positioned_pdf(tmp_path / "packet.pdf", [[(0.08, 0.30, "Cover letter", 12.0)], form_page])
    single = _write_positioned_pdf(
        tmp_path / "single.pdf", [[(0.68, 0.08, "INV-7", 12.0), (0.08, 0.14, "Balance due", 12.0), (0.28, 0.14, "$7.00", 12.0)]]
    )
    second = _write_positioned_pdf(
        tmp_path / "second.pdf",
        [[(0.08, 0.30, "Cover letter", 12.0)], [(0.68, 0.08, "INV-9", 12.0), (0.08, 0.14, "Balance due", 12.0), (0.28, 0.14, "$9.00", 12.0)]],
    )
    b.add_files("example", [packet], root=tmp_path)
    b.add_files("targets", [single, second], root=tmp_path)

    # The README route: find the file by name, then take its page.
    ref = b["example"].filter("file = 'packet.pdf'").project("unit_ref").fetchone()[0]
    example = b["example"].row(ref).page(2)
    tpl = build_form_template(
        example,
        [
            FormField("invoice", (0.66, 0.07, 0.90, 0.12)),
            FormField("balance", (0.26, 0.13, 0.44, 0.18), key=(0.06, 0.13, 0.23, 0.18)),
        ],
    )
    rows = b.pages("targets").run(extract_form(tpl, include_diagnostics=True), into="invoices", strict=True).rows()
    got = sorted((r["file"], r["page"], r["invoice"], r["balance"]) for r in rows)
    assert got == [("second.pdf", 2, "INV-9", "$9.00"), ("single.pdf", 1, "INV-7", "$7.00")]
    assert all(r["diagnostics"] == [] for r in rows)


def test_key_diagnostics_name_the_key_and_say_missing_or_repeated(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex = _write_positioned_pdf(
        tmp_path / "ex.pdf",
        [[(0.08, 0.14, "Vendor", 12.0), (0.28, 0.14, "Harbor", 12.0), (0.08, 0.24, "Total", 12.0), (0.28, 0.24, "$5", 12.0)]],
    )
    missing = _write_positioned_pdf(tmp_path / "missing.pdf", [[(0.08, 0.24, "Total", 12.0), (0.28, 0.24, "$6", 12.0)]])
    repeated = _write_positioned_pdf(
        tmp_path / "repeated.pdf",
        [
            [(0.08, 0.14, "Vendor", 12.0), (0.28, 0.14, "Acme", 12.0)],
            [(0.08, 0.14, "Vendor", 12.0), (0.28, 0.14, "Other", 12.0), (0.08, 0.24, "Total", 12.0), (0.28, 0.24, "$7", 12.0)],
        ],
    )
    b.add_files("ex", [ex], root=tmp_path)
    b.add_files("docs", [missing, repeated], root=tmp_path)
    tpl = build_form_template(
        b["ex"].row(b["ex"].rows()[0]["unit_ref"]),
        [
            FormField("vendor", (0.26, 0.13, 0.50, 0.18), key=(0.06, 0.13, 0.22, 0.18)),
            FormField("total", (0.26, 0.23, 0.50, 0.28), key=(0.06, 0.23, 0.22, 0.28)),
        ],
    )
    rows = {r["file"]: r for r in b["docs"].run(extract_form(tpl, include_diagnostics=True), into="keyed", strict=True).rows()}
    assert rows["missing.pdf"]["vendor"] is None
    assert rows["missing.pdf"]["diagnostics"] == ["vendor: Key 'Vendor' was not found"]
    assert rows["repeated.pdf"]["vendor"] is None
    [diag] = rows["repeated.pdf"]["diagnostics"]
    assert diag.startswith("vendor: Key 'Vendor' was found 2 times (page 1 y 0.14")
    assert ", page 2 y 0.14" in diag


def test_keys_match_without_spaces_case_or_punctuation(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex = _write_positioned_pdf(
        tmp_path / "ex.pdf",
        [[(0.08, 0.14, "Reporting", 12.0), (0.20, 0.14, "Officer:", 12.0), (0.34, 0.14, "Diaz", 12.0),
          (0.08, 0.24, "Case No.", 12.0), (0.34, 0.24, "77", 12.0)]],
    )
    # OCR ran the key's words together and dropped or changed its punctuation.
    scan = _write_positioned_pdf(
        tmp_path / "scan.pdf",
        [[(0.08, 0.14, "REPORTINGOFFICER", 12.0), (0.34, 0.14, "Lee", 12.0),
          (0.08, 0.24, "Case No:", 12.0), (0.34, 0.24, "81", 12.0)]],
    )
    b.add_files("docs", [ex, scan], root=tmp_path)
    ex_unit = [b["docs"].row(r["unit_ref"]) for r in b["docs"].rows() if r["file"] == "ex.pdf"][0]
    tpl = build_form_template(
        ex_unit,
        [
            FormField("officer", (0.33, 0.13, 0.50, 0.18), key=(0.06, 0.13, 0.31, 0.18)),
            FormField("case", (0.33, 0.23, 0.50, 0.28), key=(0.06, 0.23, 0.31, 0.28), type=int),
        ],
    )
    rows = {r["file"]: r for r in b["docs"].run(extract_form(tpl), into="reports", strict=True).rows()}
    assert (rows["scan.pdf"]["officer"], rows["scan.pdf"]["case"]) == ("Lee", 81)


@pytest.mark.parametrize(
    ("example_key", "target_key", "matches"),
    [
        ("Total ($)", "Total (€)", False),
        ("दिन", "दीन", False),
        ("Caf\u00e9:", "Cafe\u0301", True),
        ("Case No.", "CASE NO:", True),
    ],
)
def test_key_normalization_keeps_symbols_marks_and_canonical_forms(
    b: laceleaf.Bucket, tmp_path: Path, example_key: str, target_key: str, matches: bool
) -> None:
    blank = [_write_positioned_pdf(tmp_path / f"{name}.pdf", [[]]) for name in ("ex", "target")]
    b.add_files("docs", blank, root=tmp_path)
    refs = {r["file"]: r["unit_ref"] for r in b["docs"].rows()}

    def words(key: str, value: str) -> str:
        escaped = key.replace("'", "''")
        return (
            f"[{{'text': '{escaped}', 'x0': 0.08, 'y0': 0.14, 'x1': 0.22, 'y1': 0.16}}, "
            f"{{'text': '{value}', 'x0': 0.34, 'y0': 0.14, 'x1': 0.40, 'y1': 0.16}}]"
        )

    b.save_view(
        "keyed_words",
        f"SELECT '{refs['ex.pdf']}' AS input_unit_ref, 1 AS page, {words(example_key, '12')} AS words "
        f"UNION ALL SELECT '{refs['target.pdf']}', 1, {words(target_key, '34')}",
    )
    tpl = build_form_template(
        b["docs"].row(refs["ex.pdf"]),
        [FormField("amount", (0.33, 0.13, 0.50, 0.18), key=(0.06, 0.13, 0.24, 0.18))],
        source=b["keyed_words"],
    )
    result = inspect_form(tpl, b["docs"].row(refs["target.pdf"]), source=b["keyed_words"])
    found = [r.cells["amount"].text for r in result.records]
    assert found == (["34"] if matches else [None] * len(found))


def test_no_row_when_no_field_reads_a_value(b: laceleaf.Bucket, tmp_path: Path) -> None:
    order = _write_positioned_pdf(
        tmp_path / "order.pdf",
        [[
            (0.08, 0.14, "Order No.", 12.0), (0.28, 0.14, "PO-1", 12.0),
            (0.08, 0.24, "Date:", 12.0), (0.28, 0.24, "01/02/2024", 12.0),
            (0.08, 0.34, "Total Order:", 12.0), (0.28, 0.34, "125.50", 12.0),
        ]],
    )
    # A different form that shares only the generic "Date:" label, with nothing in the value box.
    stub = _write_positioned_pdf(
        tmp_path / "stub.pdf",
        [[(0.08, 0.24, "Date:", 12.0), (0.60, 0.24, "Remittance advice", 12.0), (0.08, 0.60, "Thank you", 12.0)]],
    )
    # A real order whose total fails to parse keeps its row, diagnostic and box.
    bad_total = _write_positioned_pdf(tmp_path / "bad_total.pdf", [[(0.08, 0.34, "Total Order:", 12.0), (0.28, 0.34, "1,25", 12.0)]])
    b.add_files("docs", [order, stub, bad_total], root=tmp_path)
    ex = [b["docs"].row(r["unit_ref"]) for r in b["docs"].rows() if r["file"] == "order.pdf"][0]
    tpl = build_form_template(
        ex,
        [
            FormField("order_no", (0.26, 0.13, 0.50, 0.18), key=(0.06, 0.13, 0.22, 0.18)),
            FormField("order_date", (0.26, 0.23, 0.50, 0.28), key=(0.06, 0.23, 0.16, 0.28)),
            FormField("total", (0.26, 0.33, 0.50, 0.38), key=(0.06, 0.33, 0.24, 0.38), type=float),
        ],
    )
    stub_unit = [b["docs"].row(r["unit_ref"]) for r in b["docs"].rows() if r["file"] == "stub.pdf"][0]
    inspected = inspect_form(tpl, stub_unit)
    assert inspected.records[0].cells["order_date"].status == "empty"
    assert inspected.records[0].cells["order_no"].diagnostic == "Key 'Order No.' was not found"

    rows = {r["file"]: r for r in b["docs"].run(extract_form(tpl, include_diagnostics=True), into="orders", strict=True).rows()}
    assert sorted(rows) == ["bad_total.pdf", "order.pdf"]
    assert rows["order.pdf"]["total"] == 125.5
    bad = rows["bad_total.pdf"]
    assert bad["total"] is None
    assert any("total:" in d and "1,25" in d for d in bad["diagnostics"])
    assert [c.label for c in bad["cite"]] == ["total"]

    b["docs"].run(extract_form(tpl, on_zero_records="error"), into="orders_strict")
    errs = b.errors().rows()
    assert [e["code"] for e in errs] == ["form_not_matched"]
    assert "order_no: Key 'Order No.' was not found" in errs[0]["message"]


def test_blank_value_on_a_matched_form_keeps_its_row_and_citation(tmp_path: Path) -> None:
    ex = _write_positioned_pdf(tmp_path / "ex.pdf", [[(0.08, 0.14, "Amount due", 12.0), (0.30, 0.14, "45.00", 12.0)]])
    blank = _write_positioned_pdf(tmp_path / "blank.pdf", [[(0.08, 0.14, "Amount due", 12.0)]])
    b = laceleaf.open(tmp_path / "blank.bucket", create=True)
    b.add_files("docs", [ex, blank], root=tmp_path)
    ex_unit = [b["docs"].row(r["unit_ref"]) for r in b["docs"].rows() if r["file"] == "ex.pdf"][0]
    tpl = build_form_template(
        ex_unit, [FormField("amount", (0.29, 0.13, 0.51, 0.18), key=(0.06, 0.13, 0.24, 0.18), type=float)]
    )
    b["docs"].run(extract_form(tpl), into="invoices", strict=True)
    b.close()
    b = laceleaf.open(tmp_path / "blank.bucket")
    rows = {r["file"]: r for r in b["invoices"].rows()}
    assert sorted(rows) == ["blank.pdf", "ex.pdf"]
    assert rows["blank.pdf"]["amount"] is None
    [cite] = rows["blank.pdf"]["cite"]
    assert cite.label == "amount"
    ev = b.read(cite)
    assert ev.highlights() and ev.highlights()[0].page == 1
    b.close()


def test_value_region_warning_only_for_a_word_it_leaves_out(b: laceleaf.Bucket, tmp_path: Path) -> None:
    ex = _write_positioned_pdf(tmp_path / "ex.pdf", [[(0.08, 0.14, "Badge", 12.0), (0.28, 0.14, "2085", 12.0)]])
    target = _write_positioned_pdf(tmp_path / "scan.pdf", [[]])
    b.add_files("ex", [ex], root=tmp_path)
    b.add_files("scans", [target], root=tmp_path)
    tpl = build_form_template(
        b["ex"].row(b["ex"].rows()[0]["unit_ref"]),
        [FormField("badge", (0.26, 0.13, 0.50, 0.18), key=(0.06, 0.13, 0.22, 0.18))],
    )
    ref = b["scans"].rows()[0]["unit_ref"]
    # OCR boxes are padded: the value word sticks out above and below the drawn region but is read whole.
    b.save_view(
        "padded_words",
        f"""
        SELECT '{ref}' AS input_unit_ref, 1 AS page, [
            {{'text': 'Badge', 'x0': 0.08, 'y0': 0.137, 'x1': 0.16, 'y1': 0.163}},
            {{'text': '2085', 'x0': 0.28, 'y0': 0.125, 'x1': 0.34, 'y1': 0.185}}
        ] AS words
        """,
    )
    # A word straddling the right edge, centre outside, is left out of the value: that still warns.
    b.save_view(
        "cut_words",
        f"""
        SELECT '{ref}' AS input_unit_ref, 1 AS page, [
            {{'text': 'Badge', 'x0': 0.08, 'y0': 0.137, 'x1': 0.16, 'y1': 0.163}},
            {{'text': '2085', 'x0': 0.28, 'y0': 0.14, 'x1': 0.34, 'y1': 0.16}},
            {{'text': 'B7', 'x0': 0.48, 'y0': 0.14, 'x1': 0.56, 'y1': 0.16}}
        ] AS words
        """,
    )
    padded = b["scans"].run(extract_form(tpl, source=b["padded_words"], include_diagnostics=True), into="padded", strict=True)
    assert [(r["badge"], r["diagnostics"]) for r in padded.rows()] == [("2085", [])]
    cut = b["scans"].run(extract_form(tpl, source=b["cut_words"], include_diagnostics=True), into="cut", strict=True).rows()
    assert cut[0]["badge"] == "2085"
    assert cut[0]["diagnostics"] == [
        "badge: Value region intersects a word it leaves out ('B7'); resize the region or pass expand_values=True"
    ]


def test_box_accepts_integer_edges_but_not_bools() -> None:
    assert laceleaf.Box(0, 0.1, 1, 0.2).rect == (0.0, 0.1, 1.0, 0.2)
    assert type(laceleaf.Box(0, 0.1, 1, 0.2).x0) is float
    with pytest.raises(LaceleafError):
        laceleaf.Box(False, 0.1, True, 0.2)


@pytest.mark.parametrize("rotate", [90, 270])
def test_read_pages_embedded_rotated_pdf_preserves_coords_and_matches_native_tokens(
    b: laceleaf.Bucket, tmp_path: Path, rotate: int,
) -> None:
    """Codex #11437 blocker 2 + Claude #11439 blocker 3: embedded `read_pages` rows must stay non-OCR
    (never sent through `_normalize_ocr_orientations`) and match native `_pdf_page_tokens` identically."""
    from laceleaf_tools.pdfs import forms as forms_mod

    # Uncompensated `/Rotate 90` and `/Rotate 270` render vertical tokens whose `_detect_page_rotation` equals `rotate`.
    # If `_page_doc_for_pdf` wrongly marked `method="embedded"` as `is_ocr=True`, `inspect_form` / `extract_form`
    # would rotate the target page away from the exemplar coordinates and fail extraction.
    stream = (
        b"BT /F1 12 Tf "
        b"60 700 Td (Balance) Tj 65 0 Td (due) Tj 75 0 Td ($125.00) Tj "
        b"-140 -36 Td (Invoice) Tj 65 0 Td (total) Tj 75 0 Td ($450.00) Tj "
        b"ET"
    )
    pdf_path = tmp_path / f"rot_embedded_{rotate}.pdf"
    pdf_path.write_bytes(pdf_bytes([stream], rotate=rotate))
    b.add_files("docs", [pdf_path], root=tmp_path)

    laceleaf_tools.read_pages(b, "docs", into="page_text", ocr=None)
    rp_row = b["page_text"].rows()[0]
    assert rp_row["method"] == "embedded"
    rp_words = rp_row["words"]
    assert [w["text"] for w in rp_words] == ["Balance", "due", "$125.00", "Invoice", "total", "$450.00"]

    page_unit = b.pages("docs").row(b.pages("docs").rows()[0]["unit_ref"])
    # Blocker 2 provenance: `_extract_positioned_document` must NOT flag embedded `read_pages` rows as OCR.
    _, ocr_pages = forms_mod._extract_positioned_document(page_unit, source=b["page_text"])
    assert ocr_pages == set()
    # Blocker 3 parity: forms native fallback and page_text words must produce IDENTICAL tokens and boxes.
    native_page = forms_mod._pdf_page_tokens(page_unit)
    assert [
        {"text": t.text, "x0": t.box.x0, "y0": t.box.y0, "x1": t.box.x1, "y1": t.box.y1}
        for t in native_page.tokens
    ] == rp_words
    # Confirm this rotated page actually triggers `_detect_page_rotation == rotate` if misclassified as OCR!
    assert forms_mod._detect_page_rotation(native_page) == rotate

    by_text = {w["text"]: w for w in rp_words}

    def _pad(toks: Sequence[dict[str, Any]], pad: float = 0.006) -> tuple[float, float, float, float]:
        return (
            max(0.0, min(t["x0"] for t in toks) - pad),
            max(0.0, min(t["y0"] for t in toks) - pad),
            min(1.0, max(t["x1"] for t in toks) + pad),
            min(1.0, max(t["y1"] for t in toks) + pad),
        )

    bal_key = _pad([by_text["Balance"], by_text["due"]])
    bal_val = _pad([by_text["$125.00"]])
    tot_key = _pad([by_text["Invoice"], by_text["total"]])
    tot_val = _pad([by_text["$450.00"]])

    tpl = build_form_template(
        page_unit,
        [
            FormField("balance_due", bal_val, key=bal_key),
            FormField("invoice_total", tot_val, key=tot_key),
        ],
        source=b["page_text"],
    )

    insp = inspect_form(tpl, page_unit, source=b["page_text"])
    assert insp.outcome == "extracted"
    assert insp.records[0].cells["balance_due"].text == "$125.00"
    assert insp.records[0].cells["invoice_total"].text == "$450.00"
    insp_bal_box = insp.records[0].cells["balance_due"].regions[0].box
    insp_tot_box = insp.records[0].cells["invoice_total"].regions[0].box
    assert (insp_bal_box.x0, insp_bal_box.y0, insp_bal_box.x1, insp_bal_box.y1) == pytest.approx(bal_val, abs=1e-4)
    assert (insp_tot_box.x0, insp_tot_box.y0, insp_tot_box.x1, insp_tot_box.y1) == pytest.approx(tot_val, abs=1e-4)

    extracted = b["docs"].run(extract_form(tpl, source=b["page_text"]), into=f"out_{rotate}", strict=True).rows()
    assert len(extracted) == 1
    assert extracted[0]["balance_due"] == "$125.00"
    assert extracted[0]["invoice_total"] == "$450.00"
    cites = {c.label: c.bbox for c in extracted[0]["cite"]}
    assert cites["balance_due"] == pytest.approx(bal_val, abs=1e-4)
    assert cites["invoice_total"] == pytest.approx(tot_val, abs=1e-4)
