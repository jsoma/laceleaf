"""Regression cases from the Laceleaf correctness review."""
from __future__ import annotations

import signal
import subprocess
import sys
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import BaseModel, field_validator, model_validator
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from laceleaf import Citation, TextSpan
from laceleaf.pdfs.ops import pdf_page_ocr_gate
from laceleaf.pdfs.words import extract_page_embedded_words
from laceleaf_tools import FormField, build_form_template, inspect_form
from laceleaf_tools.extraction._evidence import Evidence
from laceleaf_tools.extraction.extract import Issues, _decode_fields
from laceleaf_tools.extraction.mentions import _dedupe_and_sort, _MentionColumns
from laceleaf_tools.files.html import html_text, parse_html
from laceleaf_tools.pdfs._form_matcher import Box, PositionedDocument, PositionedPage, PositionedToken
from laceleaf_tools.vectors.similarity import _jpeg_uri


def test_partial_extraction_honors_model_field_validators():
    class Invoice(BaseModel):
        amount: int
        issuer: str

        @field_validator("amount")
        @classmethod
        def positive_cents(cls, value):
            if value < 0:
                raise ValueError("negative amount")
            return value * 100

    for issuer in ([], [{"field": "issuer", "value": "City"}]):
        issues = Issues()
        invalid = _decode_fields(Invoice, [{"field": "amount", "value": "-1"}, *issuer], "found", issues)
        assert invalid[0].data is None and "negative amount" in invalid[0].error
        assert issues.soft
        valid = _decode_fields(Invoice, [{"field": "amount", "value": "2"}, *issuer], "found", Issues())
        assert valid[0].data == 200


def test_partial_extraction_skips_whole_model_checks_until_required_fields_are_present():
    class Invoice(BaseModel):
        issuer: str
        amount: int

        @model_validator(mode="before")
        @classmethod
        def check_issuer(cls, data):
            if data["issuer"] == "unknown":
                raise ValueError("unknown issuer")
            return data

        @field_validator("amount")
        @classmethod
        def cents(cls, value):
            if value < 0:
                raise ValueError("negative amount")
            return value * 100

    def decode(amount, issuer=None):
        entries = [{"field": "amount", "value": amount}]
        if issuer is not None:
            entries.append({"field": "issuer", "value": issuer})
        return _decode_fields(Invoice, entries, "found", Issues())

    assert decode("2")[0].data == 200
    assert "negative amount" in decode("-1")[0].error
    assert "unknown issuer" in decode("2", "unknown")[0].error
    assert decode("2", "City")[0].data == 200
    assert _decode_fields(Invoice, [], "found", Issues()) == []


def test_image_coverage_respects_graphics_clip(tmp_path):
    buf = BytesIO()
    Image.new("RGB", (100, 100)).save(buf, "PDF", resolution=72)
    writer = PdfWriter(clone_from=BytesIO(buf.getvalue()))
    page = writer.pages[0]
    font = DictionaryObject({NameObject(k): NameObject(v) for k, v in {
        "/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"
    }.items()})
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F"): font})
    stream = DecodedStreamObject()
    stream.set_data(b"q 0 0 5 5 re W n\n" + page.get_contents().get_data() +
                    b"\nQ BT /F 10 Tf 10 50 Td (Approved) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    path = tmp_path / "clipped.pdf"
    writer.write(path)
    gate = pdf_page_ocr_gate(str(path), 1)
    assert gate.text == "Approved" and not gate.needs_ocr
    assert gate.image_coverage == pytest.approx(0.0025)


def test_hidden_html_does_not_shift_visible_offsets():
    pytest.importorskip("selectolax")
    doc = parse_html('<p>Hello <span hidden="false">draft</span> <u>world</u></p>')
    assert doc.text == "Hello world"
    assert doc.marks[0].v_start == 6


@pytest.mark.parametrize("encoding, bom", [("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff")])
def test_utf16_html_tool_accepts_bom(b, tmp_path, encoding, bom):
    pytest.importorskip("selectolax")
    path = tmp_path / "invoice.html"
    path.write_bytes(bom + "<p>Invoice 12</p>".encode(encoding))
    b.add_files("files", [path])
    b.run(html_text, over="files", into="pages", strict=True)
    assert b.sql("SELECT text FROM pages").fetchone() == ("Invoice 12",)


def test_long_form_anchor_matches_its_reference():
    def token(text, x):
        return PositionedToken(text=text, box=Box(x0=x, x1=x + 0.009, y0=0.1, y1=0.12))

    tokens = [token(str(i), i * 0.012) for i in range(31)] + [token("YES", 0.8)]
    doc = PositionedDocument(source_fingerprint="x", pages=[PositionedPage(page=1, width=600, height=800, tokens=tokens)])
    field = FormField("answer", (0.79, 0.09, 0.85, 0.13), key=(0, 0.09, 0.5, 0.13))
    result = inspect_form(build_form_template(doc, [field]), doc)
    assert result.records[0].cells["answer"].text == "YES"


def test_missing_pdf_page_has_same_cold_and_warm_result(tmp_path):
    path = tmp_path / "one.pdf"
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(path)
    for _ in range(2):
        assert extract_page_embedded_words(str(path), 2) == ([], 0.0, 0.0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal exit status")
def test_deferred_os_default_sigint_terminates_after_step():
    code = """import signal
from laceleaf.pipeline.engine import _sigint_held
signal.signal(signal.SIGINT, signal.SIG_DFL)
with _sigint_held():
    signal.raise_signal(signal.SIGINT)
    print('step complete', flush=True)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "step complete"
    assert result.returncode == -signal.SIGINT


def test_cluster_thumbnail_supports_extreme_aspect_ratio():
    page = SimpleNamespace(image=lambda dpi: Image.new("RGB", (2, 5000)))
    assert _jpeg_uri(page, 72).startswith("data:image/jpeg;base64,")


def test_mentions_in_gaps_between_citation_pieces_survive():
    text = "New LA York"
    locations = [TextSpan(0, 11, page=1, spans=((0, 3), (7, 11))), TextSpan(4, 6, page=1)]
    hits = []
    for i, loc in enumerate(locations):
        quote = loc.quote_of(text)
        cite = Citation(str(i), "unit", "p.pdf", loc, quote=quote)
        hits.append(Evidence(None, {}, quote, 1, None, cites=[cite]))
    assert [e.quote for e in _dedupe_and_sort(hits, _MentionColumns())] == ["New York", "LA"]
