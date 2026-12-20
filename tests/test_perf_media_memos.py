"""Tests for media text probing fast paths, Page/File memos, and BMP pdfium_text_units parity."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, pdf_bytes
from PIL import Image

import laceleaf
from laceleaf import units
from laceleaf.media import blobs
from laceleaf.media import formats as media


def _ref_pdfium_text_units(raw: str) -> list[int]:
    """Reference char-by-char UTF-16 offset map matching the original algorithm."""
    out: list[int] = []
    pos = i = 0
    while i < len(raw):
        out.append(pos)
        step = 2 if raw.startswith("\r\n", i) else 1
        pos += sum(2 if ord(ch) > 0xFFFF else 1 for ch in raw[i : i + step])
        i += step
    out.append(pos)
    return out


def test_page_chars_and_rects_are_memoized_on_page(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    struck = tmp_path / "struck.pdf"
    struck.write_bytes(
        pdf_bytes(
            [
                b"BT /F1 12 Tf 72 720 Td (Hello world) Tj ET 0 0 0 rg 72 723 40 1 re f",
                b"",
            ]
        )
    )
    b.add_files("docs", [struck])

    char_calls: list[int] = []
    rect_calls: list[int] = []
    real_chars = units.pdf_page_chars
    real_rects = units.pdf_page_rects

    def counting_chars(path: str, page_number: int) -> tuple[units.PageChar, ...]:
        char_calls.append(page_number)
        return real_chars(path, page_number)

    def counting_rects(path: str, page_number: int) -> tuple[units.Box, ...]:
        rect_calls.append(page_number)
        return real_rects(path, page_number)

    monkeypatch.setattr(units, "pdf_page_chars", counting_chars)
    monkeypatch.setattr(units, "pdf_page_rects", counting_rects)

    seen: dict[int, tuple[tuple[units.PageChar, ...], tuple[units.Box, ...]]] = {}

    @laceleaf.tool(columns={"n": int})
    def inspect_page(page: laceleaf.Page) -> dict[str, Any]:
        c1, c2, c3 = page.chars(), page.chars(), page.chars()
        r1, r2, r3 = page.rects(), page.rects(), page.rects()
        assert c1 == c2 == c3 and c1 is c2 is c3
        assert r1 == r2 == r3 and r1 is r2 is r3
        seen[page.number] = (c1, r1)
        return {"n": len(c1), "cite": page.cite()}

    res = b.run(inspect_page, over=b.pages("docs"), into="page_geom", strict=True)
    assert res.summary.with_results == 2
    assert len(seen[1][0]) > 0 and len(seen[1][1]) == 1
    assert seen[2] == ((), ())
    assert sorted(char_calls) == [1, 2]
    assert sorted(rect_calls) == [1, 2]


def test_file_page_and_file_cite_share_page_text_memo(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p1_words = [f"alpha{i}" for i in range(10)]
    p2_words = [f"beta{i}" for i in range(10)]
    pdf = make_pdf(tmp_path / "memo.pdf", [" ".join(p1_words), " ".join(p2_words)])
    b.add_files("docs", [pdf])

    text_reads: list[tuple[str, int]] = []
    char_reads: list[int] = []
    real_text = blobs.pdf_page_text
    real_chars = units.pdf_page_chars

    def counting_text(path: str, number: int) -> str:
        text_reads.append((path, number))
        return real_text(path, number)

    def counting_chars(path: str, number: int) -> tuple[units.PageChar, ...]:
        char_reads.append(number)
        return real_chars(path, number)

    monkeypatch.setattr(blobs, "pdf_page_text", counting_text)
    monkeypatch.setattr(units, "pdf_page_chars", counting_chars)

    @laceleaf.tool(columns={"tag": str})
    def cite_many(f: laceleaf.File) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # Page 1: f.page(1).cite(...) 10x in a loop, then mixed with f.cite(..., page=1) and f.text(page=1)
        for word in p1_words:
            out.append({"tag": word, "cite": f.page(1).cite(word)})
        out.append({"tag": "p1_via_file", "cite": f.cite(p1_words[0], page=1)})
        assert p1_words[0] in f.text(page=1)

        # Page 2: f.cite(..., page=2) first, then f.page(2).cite(...) 10x in a loop
        out.append({"tag": "p2_via_file", "cite": f.cite(p2_words[0], page=2)})
        for word in p2_words:
            out.append({"tag": word, "cite": f.page(2).cite(word)})
        assert p2_words[0] in f.page(2).text()

        # Repeated f.page(1).chars() also reuses memoized Page
        assert f.page(1).chars() == f.page(1).chars()
        return out

    res = b.run(cite_many, over="docs", into="file_page_cites", strict=True)
    assert res.summary.with_results == 1
    assert b.sql("SELECT count(*) FROM file_page_cites").fetchone()[0] == 22
    assert [n for _, n in text_reads] == [1, 2], f"expected 1 read per page, got {text_reads}"
    assert char_reads == [1]

    for tag, ref in b.sql("SELECT tag, cite FROM file_page_cites").fetchall():
        ev = b.read(ref)
        assert ev.quote is not None and len(ev.quote) > 0
        if tag.startswith("alpha"):
            assert ev.quote == tag and ev.page == 1
        elif tag.startswith("beta"):
            assert ev.quote == tag and ev.page == 2


def test_inspect_file_skips_pil_on_plain_text_and_handles_disguised_images_and_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_calls: list[Path] = []
    real_open = media.Image.open

    def counting_open(fp: Any, *args: Any, **kwargs: Any) -> Any:
        open_calls.append(Path(fp))
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(media.Image, "open", counting_open)

    # 1. Plain text and CSV files must NOT invoke PIL.Image.open
    small_txt = tmp_path / "notes.txt"
    small_txt.write_text("Hello\tworld\nLine 2\r\nForm\ffeed\n", encoding="utf-8")

    large_txt = tmp_path / "large.txt"
    large_txt.write_text("Plain ASCII report line with numbers 12345.\n" * 2500, encoding="utf-8")

    boundary_txt = tmp_path / "boundary.txt"
    boundary_txt.write_bytes(b"a" * 4095 + "東京".encode() + b"\n")

    cp1252_csv = tmp_path / "ledger.csv"
    cp1252_csv.write_bytes("item,note\ncafé,crème\n".encode("cp1252"))

    for path, expected in (
        (small_txt, ("text", "text/plain")),
        (large_txt, ("text", "text/plain")),
        (boundary_txt, ("text", "text/plain")),
        (cp1252_csv, ("text", "text/csv")),
    ):
        probe = media.inspect_file(path, path.name)
        assert (probe.kind, probe.mime) == expected

    assert open_calls == [], f"PIL.Image.open should not be called for plain text/csv, got {open_calls}"

    # 2. C0 control bytes and 0x7F in UTF-8 / cp1252 files must be rejected as binary ("other")
    utf8_nul = tmp_path / "nul.txt"
    utf8_nul.write_bytes(b"hello\x00world\n")

    utf8_ctrl_late = tmp_path / "late_ctrl.txt"
    utf8_ctrl_late.write_bytes(b"a" * 5000 + b"\x07bell\n")

    utf8_trunc_4k = tmp_path / "trunc_4k.bin"
    utf8_trunc_4k.write_bytes(b"a" * 4095 + b"\xe6")  # truncated 3-byte UTF-8 right at 4096 EOF
    assert not media._is_utf8_text(utf8_trunc_4k)

    cp1252_undef_4k = tmp_path / "undef_4k.csv"
    cp1252_undef_4k.write_bytes(b"a" * 4095 + b"\x81")

    cp1252_del = tmp_path / "del.csv"
    cp1252_del.write_bytes(b"a,b\n\x7fs\xe9jour\n")

    cp1252_del_late = tmp_path / "del_late.csv"
    cp1252_del_late.write_bytes(b"a" * 5000 + b"\x7f\xe9\n")

    cp1252_nul = tmp_path / "nul.csv"
    cp1252_nul.write_bytes(b"a,b\n\x00s\xe9jour\n")

    for path in (utf8_nul, utf8_ctrl_late, utf8_trunc_4k, cp1252_undef_4k, cp1252_del, cp1252_del_late, cp1252_nul):
        probe = media.inspect_file(path, path.name)
        assert probe.kind == "other", f"expected {path.name} to be rejected as 'other', got {probe}"

    assert open_calls == [], f"PIL.Image.open should still not be called on text/control files, got {open_calls}"

    # 3. Disguised real images named .txt MUST still be detected as kind="image"
    img = Image.new("RGB", (6, 4), color=(10, 20, 30))
    disguised_specs = [
        ("disguised_png.txt", "PNG", "image/png"),
        ("disguised_jpg.txt", "JPEG", "image/jpeg"),
        ("disguised_gif.txt", "GIF", "image/gif"),
        ("disguised_tif.txt", "TIFF", "image/tiff"),
        ("disguised_bmp.txt", "BMP", "image/bmp"),
        ("disguised_webp.txt", "WEBP", "image/webp"),
    ]
    for filename, fmt, expected_mime in disguised_specs:
        path = tmp_path / filename
        img.save(path, format=fmt)
        probe = media.inspect_file(path, filename)
        assert (probe.kind, probe.mime) == ("image", expected_mime)
        assert (probe.width, probe.height) == (6, 4)

    assert len(open_calls) == len(disguised_specs)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "hello world",
        "line1\r\nline2\r\nline3",
        "\r\n",
        "\r\n\r\n",
        "\r\nleading",
        "trailing\r\n",
        "lone\rcarriage\rreturn",
        "trailing\r",
        "\r",
        "\r\r\n",
        "\r\n\r",
        "mixed\nline\r\nbreaks\rand\r\nend",
        "Café naïve résumé\r\nsecond line",
        "東京\r\n大阪\r京都\n",
        "a😀\r\nb\r\nc",
        "😀",
        "😀😁\r\n🎉",
        "a\r\n😀\r\r\n🚀",
        "Section 12.4 — Payment due for café.\r\n" * 90,
    ],
)
def test_pdfium_text_units_exact_parity(raw: str) -> None:
    got = blobs.pdfium_text_units(raw)
    assert type(got) is list
    assert got == _ref_pdfium_text_units(raw)
