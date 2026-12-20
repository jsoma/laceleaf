"""Wave 5 core tests: cp1252 text decoding, OOXML ZIP MIME sniffing, and uniform PDF File.cite()."""
from __future__ import annotations

import mimetypes
import zipfile
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, make_wav

import laceleaf
from laceleaf.media import formats as media

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
XLSM_MIME = "application/vnd.ms-excel.sheet.macroEnabled.12"
DOCM_MIME = "application/vnd.ms-word.document.macroEnabled.12"
PPTM_MIME = "application/vnd.ms-powerpoint.presentation.macroEnabled.12"


def _make_zip(path: Path, entries: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def test_cp1252_csv_end_to_end_ingest_text_chunks_and_citations(b: laceleaf.Bucket, tmp_path: Path) -> None:
    csv_path = tmp_path / "taxes.csv"
    csv_text = "item,amount\ntaxe de séjour,42.50\ncafé crème,5.00\n"
    csv_path.write_bytes(csv_text.encode("cp1252"))

    summary = b.add_files("files", [csv_path]).summary
    assert summary.added == 1
    assert summary.notices == []

    row = b.sql("SELECT kind, mime, error FROM files WHERE file = 'taxes.csv'").fetchone()
    assert row == ("text", "text/csv", None)

    @laceleaf.tool(columns={"body": str})
    def read_and_cite(file: laceleaf.File) -> dict[str, Any]:
        text = file.text()
        return {"body": text, "cite": file.cite("séjour")}

    res = b.run(read_and_cite, over="files", into="cited_files", strict=True)
    assert res.summary.with_results == 1
    body, cite_ref = b.sql("SELECT body, cite FROM cited_files").fetchone()
    assert body == csv_text
    assert "taxe de séjour" in body

    ev = b.read(cite_ref)
    assert isinstance(ev.location, laceleaf.TextSpan)
    assert ev.quote == "séjour"
    shown = ev.show()
    assert "séjour" in shown.text

    # b.chunks("files") must decode cp1252 rather than dropping the file.
    chunk_rows = b.chunks("files", chars=30, overlap=5).fetchall()
    assert len(chunk_rows) >= 2
    assert any("séjour" in str(r) for r in chunk_rows)

    @laceleaf.tool(columns={"snippet": str})
    def cite_chunk(chunk: laceleaf.Chunk) -> list[dict[str, Any]]:
        if "séjour" not in chunk.text:
            return []
        return [{"snippet": chunk.text, "cite": chunk.cite("séjour")}]

    chunk_res = b.run(cite_chunk, over=b.chunks("files", chars=30, overlap=5), into="chunk_cites", strict=True)
    assert chunk_res.summary.with_results >= 1
    chunk_cite_ref = b.sql("SELECT cite FROM chunk_cites LIMIT 1").fetchone()[0]
    chunk_ev = b.read(chunk_cite_ref)
    assert isinstance(chunk_ev.location, laceleaf.TextSpan)
    assert chunk_ev.quote == "séjour"
    assert "séjour" in chunk_ev.show().text


def test_cp1252_markup_and_binary_rejections(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # cp1252 HTML and XML are detected as text with markup MIME.
    html_path = tmp_path / "notice.html"
    html_path.write_bytes("<!DOCTYPE html><html><body>taxe de séjour</body></html>".encode("cp1252"))
    xml_path = tmp_path / "record.xml"
    xml_path.write_bytes('<?xml version="1.0" encoding="windows-1252"?><row>séjour</row>'.encode("cp1252"))

    # Arbitrary .bin containing cp1252-decodable high bytes must NOT become text.
    bin_path = tmp_path / "opaque.bin"
    bin_path.write_bytes(b"header\xe9payload\xe8end")

    # Control bytes (NUL, BEL, DEL) in .csv must remain kind="other".
    nul_csv = tmp_path / "nul.csv"
    nul_csv.write_bytes(b"a,b\n\x00s\xe9jour\n")
    del_csv = tmp_path / "del.csv"
    del_csv.write_bytes(b"a,b\n\x7fs\xe9jour\n")

    # Undefined cp1252 bytes (0x81, 0x8d, 0x8f, 0x90, 0x9d) in .csv must remain kind="other".
    undef_csv = tmp_path / "undef.csv"
    undef_csv.write_bytes(b"a,b\n\x81s\xe9jour\n")

    b.add_files("files", [html_path, xml_path, bin_path, nul_csv, del_csv, undef_csv])
    rows = {f: (k, m) for f, k, m in b.sql("SELECT file, kind, mime FROM files").fetchall()}

    assert rows["notice.html"] == ("text", "text/html")
    assert rows["record.xml"] == ("text", "application/xml")
    assert rows["opaque.bin"][0] == "other"
    assert rows["nul.csv"][0] == "other"
    assert rows["del.csv"][0] == "other"
    assert rows["undef.csv"][0] == "other"

    # decode_text_bytes decodes UTF-8, falls back to cp1252, and replaces undefined bytes as HTML decoding does.
    assert media.decode_text_bytes("séjour".encode()) == "séjour"
    assert media.decode_text_bytes("séjour".encode("cp1252")) == "séjour"
    assert media.decode_text_bytes(b"\x81") == "\ufffd"


def test_ooxml_zip_central_directory_detection(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # Extensionless OOXML files
    extless_xlsx = _make_zip(tmp_path / "budget", {"[Content_Types].xml": "<Types/>", "xl/workbook.xml": "<wb/>"})
    extless_docx = _make_zip(tmp_path / "memo", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})
    extless_pptx = _make_zip(tmp_path / "deck", {"[Content_Types].xml": "<Types/>", "ppt/presentation.xml": "<p/>"})
    prefix_xlsx = _make_zip(tmp_path / "sheet_prefix", {"[Content_Types].xml": "<Types/>", "xl/styles.xml": "<s/>"})

    # .zip-named OOXML files
    zip_xlsx = _make_zip(tmp_path / "workbook.zip", {"[Content_Types].xml": "<Types/>", "xl/workbook.xml": "<wb/>"})
    zip_docx = _make_zip(tmp_path / "letter.zip", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})
    zip_pptx = _make_zip(tmp_path / "slides.zip", {"[Content_Types].xml": "<Types/>", "ppt/presentation.xml": "<p/>"})

    # Plain ZIP, disguised plain ZIP, corrupt ZIP header, and macro-enabled .xlsm
    plain_zip = _make_zip(tmp_path / "archive.zip", {"data.csv": "id,v\n1,a\n"})
    disguised_zip = _make_zip(tmp_path / "export.pdf", {"data.csv": "id,v\n1,a\n"})
    corrupt_zip = tmp_path / "broken.zip"
    corrupt_zip.write_bytes(b"PK\x03\x04not a real zip central directory")
    xlsm = _make_zip(tmp_path / "macros.xlsm", {"[Content_Types].xml": "<Types/>", "xl/workbook.xml": "<wb/>"})

    b.add_files(
        "files",
        [
            extless_xlsx,
            extless_docx,
            extless_pptx,
            prefix_xlsx,
            zip_xlsx,
            zip_docx,
            zip_pptx,
            plain_zip,
            disguised_zip,
            corrupt_zip,
            xlsm,
        ],
    )
    rows = {f: (k, m, blob) for f, k, m, blob in b.sql("SELECT file, kind, mime, blob FROM files").fetchall()}

    assert rows["budget"][:2] == ("other", XLSX_MIME)
    assert rows["budget"][2].endswith(".xlsx")
    assert rows["memo"][:2] == ("other", DOCX_MIME)
    assert rows["memo"][2].endswith(".docx")
    assert rows["deck"][:2] == ("other", PPTX_MIME)
    assert rows["deck"][2].endswith(".pptx")
    assert rows["sheet_prefix"][:2] == ("other", XLSX_MIME)

    assert rows["workbook.zip"][:2] == ("other", XLSX_MIME)
    assert rows["letter.zip"][:2] == ("other", DOCX_MIME)
    assert rows["slides.zip"][:2] == ("other", PPTX_MIME)

    assert rows["archive.zip"][:2] == ("other", "application/zip")
    assert rows["export.pdf"][:2] == ("other", "application/zip")
    assert rows["broken.zip"][:2] == ("other", "application/zip")
    assert rows["macros.xlsm"][0] == "other"
    assert rows["macros.xlsm"][1] == XLSM_MIME
    assert rows["macros.xlsm"][2].endswith(".xlsm")


def test_ooxml_mismatched_filenames_and_plain_zip_disguised_as_office(b: laceleaf.Bucket, tmp_path: Path) -> None:
    wrong_xlsx = _make_zip(tmp_path / "wrong.xlsx", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})
    plain_docx = _make_zip(tmp_path / "plain.docx", {"data.csv": "id,v\n1,a\n"})
    wrong_xlsm = _make_zip(tmp_path / "wrong.xlsm", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})
    fake_xlsm = _make_zip(tmp_path / "fake.xlsm", {"data.csv": "id,v\n1,a\n"})
    corrupt_docx = tmp_path / "corrupt.docx"
    corrupt_docx.write_bytes(b"PK\x03\x04not a real zip central directory")
    vba_extless = _make_zip(
        tmp_path / "macro_sheet",
        {"[Content_Types].xml": "<Types/>", "xl/workbook.xml": "<wb/>", "xl/vbaProject.bin": b"\x00\x01"},
    )
    ods = _make_zip(
        tmp_path / "ledger.ods",
        {"mimetype": "application/vnd.oasis.opendocument.spreadsheet", "content.xml": "<office/>"},
    )

    b.add_files("files", [wrong_xlsx, plain_docx, wrong_xlsm, fake_xlsm, corrupt_docx, vba_extless, ods])
    rows = {f: (k, m, blob) for f, k, m, blob in b.sql("SELECT file, kind, mime, blob FROM files").fetchall()}

    assert rows["wrong.xlsx"][:2] == ("other", DOCX_MIME)
    assert rows["wrong.xlsx"][2].endswith(".docx")

    assert rows["plain.docx"][:2] == ("other", "application/zip")
    assert rows["plain.docx"][2].endswith(".zip")

    assert rows["wrong.xlsm"][:2] == ("other", DOCX_MIME)
    assert rows["wrong.xlsm"][2].endswith(".docx")

    assert rows["fake.xlsm"][:2] == ("other", "application/zip")
    assert rows["fake.xlsm"][2].endswith(".zip")

    assert rows["corrupt.docx"][:2] == ("other", "application/zip")
    assert rows["corrupt.docx"][2].endswith(".zip")

    assert rows["macro_sheet"][:2] == ("other", XLSM_MIME)
    assert rows["macro_sheet"][2].endswith(".xlsm")

    assert rows["ledger.ods"][0] == "other"
    if mimetypes.guess_type("ledger.ods", strict=False)[0] == "application/vnd.oasis.opendocument.spreadsheet":
        assert rows["ledger.ods"][1] == "application/vnd.oasis.opendocument.spreadsheet"


def test_ooxml_macro_mimes_independent_of_host_mime_db(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mimetypes, "guess_type", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(mimetypes, "guess_extension", lambda *_args, **_kwargs: None)

    xlsm = _make_zip(tmp_path / "macros.xlsm", {"[Content_Types].xml": "<Types/>", "xl/workbook.xml": "<wb/>"})
    docm = _make_zip(tmp_path / "macros.docm", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})
    pptm = _make_zip(tmp_path / "macros.pptm", {"[Content_Types].xml": "<Types/>", "ppt/presentation.xml": "<p/>"})
    wrong_xlsm = _make_zip(tmp_path / "wrong.xlsm", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})

    b.add_files("files", [xlsm, docm, pptm, wrong_xlsm])
    rows = {f: (k, m, blob) for f, k, m, blob in b.sql("SELECT file, kind, mime, blob FROM files").fetchall()}

    assert rows["macros.xlsm"][:2] == ("other", XLSM_MIME)
    assert rows["macros.xlsm"][2].endswith(".xlsm")

    assert rows["macros.docm"][:2] == ("other", DOCM_MIME)
    assert rows["macros.docm"][2].endswith(".docm")

    assert rows["macros.pptm"][:2] == ("other", PPTM_MIME)
    assert rows["macros.pptm"][2].endswith(".pptm")

    assert rows["wrong.xlsm"][:2] == ("other", DOCX_MIME)
    assert rows["wrong.xlsm"][2].endswith(".docx")


def test_ooxml_preserves_xlsb_and_dotx_subtypes(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mimetypes, "guess_type", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(mimetypes, "guess_extension", lambda *_args, **_kwargs: None)

    xlsb_mime = "application/vnd.ms-excel.sheet.binary.macroEnabled.12"
    dotx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.template"

    xlsb = _make_zip(tmp_path / "ledger.xlsb", {"[Content_Types].xml": "<Types/>", "xl/workbook.bin": b"\x00\x01"})
    xlsb_extless = _make_zip(
        tmp_path / "binary_wb",
        {"[Content_Types].xml": "<Types/>", "xl/workbook.bin": b"\x00\x01", "xl/styles.bin": b"\x02"},
    )
    xlsb_wrong_ext = _make_zip(
        tmp_path / "binary_as.xlsx",
        {"[Content_Types].xml": "<Types/>", "xl/workbook.bin": b"\x00\x01"},
    )
    dotx = _make_zip(tmp_path / "memo.dotx", {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"})

    b.add_files("files", [xlsb, xlsb_extless, xlsb_wrong_ext, dotx])
    rows = {f: (k, m, blob) for f, k, m, blob in b.sql("SELECT file, kind, mime, blob FROM files").fetchall()}

    assert rows["ledger.xlsb"][:2] == ("other", xlsb_mime)
    assert rows["ledger.xlsb"][2].endswith(".xlsb")

    assert rows["binary_wb"][:2] == ("other", xlsb_mime)
    assert rows["binary_wb"][2].endswith(".xlsb")

    assert rows["binary_as.xlsx"][:2] == ("other", xlsb_mime)
    assert rows["binary_as.xlsx"][2].endswith(".xlsb")

    assert rows["memo.dotx"][:2] == ("other", dotx_mime)
    assert rows["memo.dotx"][2].endswith(".dotx")


def test_pdf_file_cite_whole_file_uniform_and_guardrails(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "filing.pdf", ["Hello world from page one", "Second page text"])
    wav = make_wav(tmp_path / "audio.wav", 1.5)
    b.add_files("docs", [pdf, wav])

    @laceleaf.tool(
        columns={
            "whole_cite": laceleaf.Citation,
            "labeled_cite": laceleaf.Citation,
            "page_cite": laceleaf.Citation,
        }
    )
    def cite_pdf(file: laceleaf.File) -> dict[str, Any]:
        return {
            "whole_cite": file.cite(),
            "labeled_cite": file.cite(label="full", meta={"role": "primary"}),
            "page_cite": file.cite(page=1),
        }

    res = b.run(cite_pdf, over="SELECT unit_ref FROM docs WHERE file = 'filing.pdf'", into="pdf_cites", strict=True)
    assert res.summary.with_results == 1
    whole_ref, labeled_ref, page_ref = b.sql("SELECT whole_cite, labeled_cite, page_cite FROM pdf_cites").fetchone()

    assert whole_ref.endswith("#file")
    whole_ev = b.read(whole_ref)
    assert isinstance(whole_ev.location, laceleaf.WholeFile)
    assert whole_ev.quote is None and whole_ev.text is None
    assert whole_ev.found_in == "filing.pdf"
    assert "filing.pdf" in whole_ev.show().text

    assert "#file~" in labeled_ref
    labeled_ev = b.read(labeled_ref)
    assert isinstance(labeled_ev.location, laceleaf.WholeFile)
    assert labeled_ev.label == "full"
    assert labeled_ev.meta == {"role": "primary"}
    assert "filing.pdf" in labeled_ev.show().text

    page_ev = b.read(page_ref)
    assert isinstance(page_ev.location, laceleaf.TextSpan)
    assert page_ev.page == 1
    assert "Hello world from page one" in (page_ev.quote or "")

    # Audio files still default to TimeRange(0.0, duration).
    @laceleaf.tool(columns={"tag": str})
    def cite_audio(file: laceleaf.File) -> dict[str, Any]:
        return {"tag": "ok", "cite": file.cite()}

    audio_res = b.run(
        cite_audio, over="SELECT unit_ref FROM docs WHERE file = 'audio.wav'", into="audio_cites", strict=True
    )
    assert audio_res.summary.with_results == 1
    audio_ev = b.read(b.sql("SELECT cite FROM audio_cites").fetchone()[0])
    assert isinstance(audio_ev.location, laceleaf.TimeRange)
    assert audio_ev.t0 == 0.0 and audio_ev.t1 == pytest.approx(1.5, abs=0.05)

    # Guardrails: quote, start/end, bbox, or field= without page= on a PDF must still fail with citation_mismatch.
    bad_cases: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = [
        ("quote", ("Hello",), {}),
        ("span", (), {"start": 0, "end": 5}),
        ("bbox", (), {"bbox": (0.0, 0.0, 1.0, 1.0)}),
        ("field", (), {"field": "text"}),
    ]
    for name, args, kwargs in bad_cases:
        @laceleaf.tool(columns={"tag": str})
        def bad_cite(file: laceleaf.File, a: tuple[Any, ...] = args, kw: dict[str, Any] = kwargs) -> dict[str, Any]:
            return {"tag": "x", "cite": file.cite(*a, **kw)}

        s = b.run(
            bad_cite,
            over="SELECT unit_ref FROM docs WHERE file = 'filing.pdf'",
            into=f"bad_pdf_{name}",
        ).summary
        assert s.failed == 1, name
        assert b.sql(f"SELECT code FROM bad_pdf_{name}_status").fetchone()[0] == "citation_mismatch", name
