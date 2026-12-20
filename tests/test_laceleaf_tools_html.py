"""Tests for selectolax-backed HTML parser and bundled `laceleaf_tools.files.html` tools."""
from __future__ import annotations

import sys
import time
import os
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf_tools.files.html import (
    HtmlBlock,
    HtmlDocument,
    HtmlLink,
    HtmlMark,
    decode_html_bytes,
    html_links,
    html_marks,
    html_passages,
    html_text,
    parse_html,
    resolve_href,
)

_TX_HB9_PATH = Path(os.environ.get("LACELEAF_TX_HB9_HTML") or "/nonexistent/tx_hb9.htm")
_WA_SB5105_PATH = Path(os.environ.get("LACELEAF_WA_SB5105_HTML") or "/nonexistent/wa_sb5105.htm")
_SEATTLE_HUB_PATH = Path(os.environ.get("LACELEAF_SEATTLE_HUB_HTML") or "/nonexistent/seattle_surveillance_hub.html")


@pytest.fixture
def _need_selectolax() -> None:
    pytest.importorskip("selectolax")


# ---------------------------------------------------------------------------
# Optional dependency & top-level export tests (always run without selectolax)
# ---------------------------------------------------------------------------


def test_laceleaf_tools_top_level_exports() -> None:
    import laceleaf_tools

    for name in (
        "HtmlBlock",
        "HtmlDocument",
        "HtmlLink",
        "HtmlMark",
        "decode_html_bytes",
        "html_links",
        "html_marks",
        "html_passages",
        "html_text",
        "parse_html",
        "resolve_href",
    ):
        assert hasattr(laceleaf_tools, name), f"laceleaf_tools missing export {name}"


def test_missing_selectolax_raises_clear_laceleaf_error(
    monkeypatch: pytest.MonkeyPatch, b: laceleaf.Bucket, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "selectolax", None)
    monkeypatch.setitem(sys.modules, "selectolax.lexbor", None)

    with pytest.raises(laceleaf.LaceleafError) as exc_info:
        parse_html("<p>hello</p>")
    assert exc_info.value.code == "missing_dependency"
    assert "laceleaf[html]" in str(exc_info.value)

    page = tmp_path / "page.html"
    page.write_text("<p>hello</p>", encoding="utf-8")
    b.add_files("files", [page])
    with pytest.raises(laceleaf.LaceleafError) as tool_exc:
        b.run(html_text, over="files", into="pages", strict=True)
    assert tool_exc.value.code == "missing_dependency"
    assert "laceleaf[html]" in str(tool_exc.value)


# ---------------------------------------------------------------------------
# Pure stdlib decoding & URL resolution (always run without selectolax)
# ---------------------------------------------------------------------------


def test_decode_html_bytes_utf8_bom_meta_and_cp1252_fallback() -> None:
    text, enc = decode_html_bytes(b"\xef\xbb\xbf<html><body>caf\xc3\xa9</body></html>")
    assert text == "<html><body>café</body></html>"
    assert not text.startswith("\ufeff")
    assert enc == "utf-8-sig"

    plain, enc_utf8 = decode_html_bytes(b"<html><body>hello</body></html>")
    assert plain == "<html><body>hello</body></html>"
    assert enc_utf8 == "utf-8"

    latin_bytes = b'<html><head><meta charset="iso-8859-1"></head><body>Se\xf1or</body></html>'
    decoded_latin, enc_latin = decode_html_bytes(latin_bytes)
    assert "Señor" in decoded_latin
    assert enc_latin.lower() in {"iso-8859-1", "iso8859-1", "latin-1", "latin1"}

    win_bytes = (
        b'<html><head><meta http-equiv="Content-Type" content="text/html; charset=windows-1252"></head>'
        b"<body>\x93Quoted\x94 \x96 dash</body></html>"
    )
    decoded_win, enc_win = decode_html_bytes(win_bytes)
    assert "\u201cQuoted\u201d \u2013 dash" in decoded_win
    assert enc_win.lower() in {"cp1252", "windows-1252"}

    fallback_bytes = b"<html><body>Smart \x93quotes\x94 and \x97 em-dash</body></html>"
    decoded_fb, enc_fb = decode_html_bytes(fallback_bytes)
    assert "Smart \u201cquotes\u201d and \u2014 em-dash" in decoded_fb
    assert enc_fb == "cp1252"


def test_resolve_href_base_precedence_and_special_schemes() -> None:
    assert (
        resolve_href(
            "documents/Departments/Tech/report.pdf",
            page_url="https://www.seattle.gov/tech/data-privacy/surveillance-technology",
            base_href="/",
        )
        == "https://www.seattle.gov/documents/Departments/Tech/report.pdf"
    )
    assert (
        resolve_href(
            "documents/Departments/Tech/report.pdf",
            page_url=None,
            base_href="/",
        )
        == "/documents/Departments/Tech/report.pdf"
    )
    assert (
        resolve_href(
            "report.pdf",
            page_url="https://example.org/a/b/page.html",
            base_href="sub/",
        )
        == "https://example.org/a/b/sub/report.pdf"
    )
    assert (
        resolve_href(
            "  docs/file.pdf  ",
            page_url="https://example.org/dir/index.html",
        )
        == "https://example.org/dir/docs/file.pdf"
    )
    for special in ("mailto:news@example.org", "tel:+12065550100", "javascript:void(0)", "#section-2"):
        assert (
            resolve_href(
                special,
                page_url="https://example.org/dir/page.html",
                base_href="/",
            )
            == special
        )


# ---------------------------------------------------------------------------
# Lexbor DOM parser unit tests
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_need_selectolax")
def test_parse_html_visible_text_skip_tags_chrome_and_cells() -> None:
    raw = (
        "<!DOCTYPE html><html><head>"
        "<title>  Sample   Page  </title>"
        "<style>.hidden { color: red; }</style>"
        "<script>var x = 'never visible';</script>"
        "</head><body>"
        "<header><nav><a href='/home'>Home Nav</a></nav></header>"
        "<!-- HTML comment should vanish -->"
        "<noscript>Enable JS</noscript>"
        "<template><p>Template content</p></template>"
        "<main>"
        "<h1>Headline&nbsp;One</h1>"
        "<p>First   paragraph\twith\n  spaces.</p>"
        "<table><tr><td>Alpha</td><td>Beta</td></tr><tr><td>Gamma</td><td>Delta</td></tr></table>"
        "</main>"
        "<footer>Copyright 2026</footer>"
        "<aside>Related sidebar</aside>"
        "</body></html>"
    )

    doc_full = parse_html(raw)
    assert isinstance(doc_full, HtmlDocument)
    assert doc_full.title == "Sample Page"
    assert "never visible" not in doc_full.text
    assert "color: red" not in doc_full.text
    assert "HTML comment" not in doc_full.text
    assert "Enable JS" not in doc_full.text
    assert "Template content" not in doc_full.text
    assert "Home Nav" in doc_full.text
    assert "Copyright 2026" in doc_full.text
    assert "Headline One" in doc_full.text
    assert "First paragraph with spaces." in doc_full.text
    assert "Alpha Beta" in doc_full.text
    assert "Gamma Delta" in doc_full.text
    assert "AlphaBeta" not in doc_full.text

    assert all(isinstance(blk, HtmlBlock) for blk in doc_full.blocks)
    for blk in doc_full.blocks:
        assert doc_full.text[blk.v_start : blk.v_end] == blk.text
        assert not hasattr(blk, "raw_start")
        assert not hasattr(blk, "raw_end")

    doc_clean = parse_html(raw, strip_chrome=True)
    assert "Home Nav" not in doc_clean.text
    assert "Copyright 2026" not in doc_clean.text
    assert "Related sidebar" not in doc_clean.text
    assert "Headline One" in doc_clean.text
    assert "Alpha Beta" in doc_clean.text
    assert doc_clean.links == ()


@pytest.mark.usefixtures("_need_selectolax")
def test_parse_html_base_href_first_wins_and_no_attr_double_unescape() -> None:
    raw = (
        "<html><head>"
        '<base target="_blank">'
        '<base href="/first-root/" />'
        '<base href="/second-ignored/">'
        "</head><body>"
        '<p><a href="docs/item.pdf?a=1&amp;b=2&amp;amp=3">Report &amp; Summary</a></p>'
        '<p><a href="mailto:tip@example.org">Email</a> <a href="#top">Top</a></p>'
        "</body></html>"
    )
    doc = parse_html(raw, page_url="https://example.org/deep/nested/page.html")
    assert doc.base_href == "/first-root/"
    assert len(doc.links) == 3

    first = doc.links[0]
    assert isinstance(first, HtmlLink)
    assert first.raw_href == "docs/item.pdf?a=1&b=2&amp=3"
    assert first.resolved_href == "https://example.org/first-root/docs/item.pdf?a=1&b=2&amp=3"
    assert first.text == "Report & Summary"
    assert not hasattr(first, "raw_start")

    assert doc.links[1].resolved_href == "mailto:tip@example.org"
    assert doc.links[2].resolved_href == "#top"


@pytest.mark.usefixtures("_need_selectolax")
def test_parse_html_semicolonless_entities_crlf_and_malformed_close_tags() -> None:
    raw = (
        "<html><body>\r\n"
        "<script>x = 1</script></script>\r\n"
        "<table><tr><td>AT&ampT &copy 2026</td></tr></tr>\r\n"
        "<tr><td>Next &amp; Final</td></tr></table>\r\n"
        "</body></html>\r\n"
    )
    doc = parse_html(raw)
    assert "AT&T © 2026" in doc.text
    assert "Next & Final" in doc.text
    assert len(doc.blocks) == 2


@pytest.mark.usefixtures("_need_selectolax")
def test_parse_html_multi_row_marks_unclosed_and_tx_style_merging() -> None:
    # HTML5 active formatting elements reconstruct unclosed <u> across <p>
    unclosed_p = "<p><u>line 1</p><p>line 2</u></p>"
    doc_unclosed = parse_html(unclosed_p)
    assert doc_unclosed.text == "line 1\nline 2"
    assert len(doc_unclosed.marks) == 1
    m = doc_unclosed.marks[0]
    assert isinstance(m, HtmlMark)
    assert m.tag == "u"
    assert m.text == "line 1\nline 2"
    assert doc_unclosed.text[m.v_start : m.v_end] == m.text
    assert not hasattr(m, "raw_start")

    # TX-style closed </u></td></tr> + margin <META>&#xA0; cell + reopened <u>
    tx_style_html = (
        "<table>"
        '<tr><td><META name="PGLN" contents="1-32">&#xA0;</td>'
        "<td>[<s>HAVING VALUE OF LESS THAN $2,500</s>]. (a) <u>In this section:</u></td></tr>"
        '<tr><td><META name="PGLN" contents="1-33">&#xA0;</td>'
        '<td>&#xA0;&#xA0;<u>(1)</u><u>&#xA0;</u><u>&#xA0;</u><u>"Related business entity" means a business entity </u></td></tr>'
        '<tr><td><META name="PGLN" contents="1-34">&#xA0;</td>'
        "<td><u>that:</u></td></tr>"
        "</table>"
    )
    doc_tx = parse_html(tx_style_html)
    assert len(doc_tx.marks) == 2
    s_mark, u_mark = doc_tx.marks
    assert s_mark.tag == "s"
    assert s_mark.text == "HAVING VALUE OF LESS THAN $2,500"
    assert doc_tx.text[s_mark.v_start : s_mark.v_end] == s_mark.text

    assert u_mark.tag == "u"
    assert u_mark.text == 'In this section:\n(1) "Related business entity" means a business entity\nthat:'
    assert doc_tx.text[u_mark.v_start : u_mark.v_end] == u_mark.text
    assert "</u>" not in u_mark.text
    assert "<META" not in u_mark.text

    doc_unmerged = parse_html(tx_style_html, merge_adjacent_marks=False)
    u_pieces = [mk for mk in doc_unmerged.marks if mk.tag == "u"]
    assert [mk.text for mk in u_pieces] == [
        "In this section:",
        "(1)",
        '"Related business entity" means a business entity',
        "that:",
    ]


@pytest.mark.usefixtures("_need_selectolax")
def test_parse_html_detect_style_marks_css_underline_and_linethrough() -> None:
    raw = (
        '<div>A person ((<span style="text-decoration:line-through;">eighteen</span>))'
        '<span style="text-decoration: underline;">18</span> years of age.</div>'
    )
    assert parse_html(raw, detect_style_marks=False).marks == ()

    doc_on = parse_html(raw, detect_style_marks=True)
    assert [(m.tag, m.text) for m in doc_on.marks] == [("s", "eighteen"), ("u", "18")]
    for m in doc_on.marks:
        assert doc_on.text[m.v_start : m.v_end] == m.text


# ---------------------------------------------------------------------------
# Blocker regressions, cross-nesting, SVG title, and performance
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_need_selectolax")
def test_blocker1_nested_plain_element_preserves_outer_style_mark() -> None:
    doc_span = parse_html(
        '<span style="text-decoration:underline">a <span>b</span> c</span>',
        detect_style_marks=True,
    )
    assert [(m.tag, m.text) for m in doc_span.marks] == [("u", "a b c")]
    assert doc_span.text[doc_span.marks[0].v_start : doc_span.marks[0].v_end] == "a b c"

    doc_div = parse_html(
        '<div style="text-decoration:line-through">a <div>b</div> c</div>',
        detect_style_marks=True,
    )
    assert [(m.tag, m.text) for m in doc_div.marks] == [("s", "a\nb\nc")]
    assert doc_div.text[doc_div.marks[0].v_start : doc_div.marks[0].v_end] == "a\nb\nc"


@pytest.mark.usefixtures("_need_selectolax")
def test_blocker2_pre_preserves_whitespace_and_newlines() -> None:
    doc = parse_html("<pre>line1\n    line2</pre>")
    assert doc.text == "line1\n    line2"
    assert len(doc.blocks) == 1
    assert doc.blocks[0].tag == "pre"
    assert doc.blocks[0].text == "line1\n    line2"

    doc_mixed = parse_html("<p>Intro</p><pre>  a\n    b\t\tc  </pre><p>Outro</p>")
    assert doc_mixed.text == "Intro\n  a\n    b\t\tc  \nOutro"

    doc_entity = parse_html("<pre>a &amp;  b</pre>")
    assert doc_entity.text == "a &  b"


@pytest.mark.usefixtures("_need_selectolax")
def test_blocker3_html5_block_elements_separate_blocks() -> None:
    doc = parse_html("<header>Site</header><main>Body</main>")
    assert doc.text == "Site\nBody"
    assert [(blk.tag, blk.text) for blk in doc.blocks] == [("header", "Site"), ("main", "Body")]

    html5_tags = (
        "header", "footer", "main", "nav", "aside", "figcaption", "center", "caption",
        "address", "form", "details", "summary", "figure", "dialog", "dl", "dt", "dd",
        "fieldset", "legend", "table",
    )
    doc_all = parse_html("".join(f"<{t}>item_{t}</{t}>" for t in html5_tags))
    assert [blk.text for blk in doc_all.blocks] == [f"item_{t}" for t in html5_tags]
    assert doc_all.text == "\n".join(f"item_{t}" for t in html5_tags)


@pytest.mark.usefixtures("_need_selectolax")
def test_blocker4_html_marks_rejects_parse_options_over_html_text_rows(b: laceleaf.Bucket, tmp_path: Path) -> None:
    page = tmp_path / "styled.html"
    page.write_text(
        '<nav><u>nav mark</u></nav><p><span style="text-decoration:line-through">old</span> <u>new</u></p>',
        encoding="utf-8",
    )
    b.add_files("files", [page])
    b.run(html_text(detect_style_marks=True, strip_chrome=True), over="files", into="pages", strict=True)

    for kwargs in (
        {"detect_style_marks": True},
        {"detect_style_marks": False},
        {"merge_adjacent_marks": False},
        {"strip_chrome": True},
    ):
        with pytest.raises(laceleaf.LaceleafError) as exc_info:
            b.run(html_marks(**kwargs), over="pages", into=f"bad_{next(iter(kwargs))}", strict=True)
        assert exc_info.value.code == "invalid_config"

    b.run(html_marks(mark_tags=("s",)), over="pages", into="row_s_marks", strict=True)
    assert b.sql("SELECT tag, text FROM row_s_marks").fetchall() == [("s", "old")]

    b.run(
        html_marks(mark_tags=("s",), detect_style_marks=True, strip_chrome=True),
        over="files",
        into="file_s_marks",
        strict=True,
    )
    assert b.sql("SELECT tag, text FROM file_s_marks").fetchall() == [("s", "old")]


@pytest.mark.usefixtures("_need_selectolax")
def test_blocker5_utf8_bom_and_cp1252_clean_text(b: laceleaf.Bucket, tmp_path: Path) -> None:
    bom_bytes = b"\xef\xbb\xbf<p>hello</p>"
    doc = parse_html(bom_bytes)
    assert doc.text == "hello"
    assert not doc.text.startswith("\ufeff")

    bom_file = tmp_path / "bom.html"
    bom_file.write_bytes(b'\xef\xbb\xbf<html><body><p><u>BOM Mark</u> <a href="next.html">BOM Link</a></p></body></html>')
    cp_file = tmp_path / "legacy_cp.html"
    cp_file.write_bytes(
        b'<html><body><p>Smart \x93quote\x94 <u>added</u> <a href="old.html">Old Link</a></p></body></html>'
    )
    b.add_files("files", [bom_file, cp_file])

    b.run(html_text, over="files", into="pages", strict=True)
    pages_by_file = {r[0]: (r[1], r[2]) for r in b.sql("SELECT file, encoding, text FROM pages").fetchall()}
    assert pages_by_file["bom.html"] == ("utf-8-sig", "BOM Mark BOM Link")
    assert not pages_by_file["bom.html"][1].startswith("\ufeff")
    assert pages_by_file["legacy_cp.html"][0] == "cp1252"
    assert "\u201cquote\u201d" in pages_by_file["legacy_cp.html"][1]


@pytest.mark.usefixtures("_need_selectolax")
def test_blocker6_binary_html_files_rejected_as_corrupt_file(b: laceleaf.Bucket, tmp_path: Path) -> None:
    good = tmp_path / "good.html"
    good.write_text('<p><u>valid</u> <a href="ok.html">ok</a></p>', encoding="utf-8")
    bad_nul = tmp_path / "bad_nul.html"
    bad_nul.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00")
    bad_ctrl = tmp_path / "bad_ctrl.html"
    bad_ctrl.write_bytes(bytes(range(1, 9)) * 10 + b"<html>hello</html>")
    b.add_files("files", [good, bad_nul, bad_ctrl])

    with pytest.raises(laceleaf.LaceleafError) as exc_info:
        b.run(html_text, over="files", into="strict_text", strict=True)
    assert exc_info.value.code == "corrupt_file"

    for tool, layer in (
        (html_text, "t_text"),
        (html_passages, "t_passages"),
        (html_links, "t_links"),
        (html_marks, "t_marks"),
    ):
        b.run(tool, over="files", into=layer, strict=False)
        files_emitted = {r[0] for r in b.sql(f"SELECT file FROM {layer}").fetchall()}
        assert files_emitted == {"good.html"}

    errs = b.errors().select("layer, code, message").fetchall()
    bad_codes_by_layer: dict[str, set[tuple[str, str]]] = {}
    for layer_name, code, msg in errs:
        for bad_name in ("bad_nul.html", "bad_ctrl.html"):
            if bad_name in str(msg):
                bad_codes_by_layer.setdefault(str(layer_name), set()).add((bad_name, str(code)))
    for layer in ("t_text", "t_passages", "t_links", "t_marks"):
        assert bad_codes_by_layer.get(layer) == {
            ("bad_nul.html", "corrupt_file"),
            ("bad_ctrl.html", "corrupt_file"),
        }


@pytest.mark.usefixtures("_need_selectolax")
def test_cross_nested_marks_merge() -> None:
    doc_nested = parse_html("<u>a <s>b</s></u> <u>c</u>")
    assert [(m.tag, m.text) for m in doc_nested.marks] == [("u", "a b c"), ("s", "b")]

    doc_sep = parse_html("<u>a</u> <s>b</s> <u>c</u>")
    assert [(m.tag, m.text) for m in doc_sep.marks] == [("u", "a"), ("s", "b"), ("u", "c")]


@pytest.mark.usefixtures("_need_selectolax")
def test_svg_title_ignored() -> None:
    doc_svg_only = parse_html("<svg><title>Chart Icon</title></svg><p>Body</p>")
    assert doc_svg_only.title == ""
    assert doc_svg_only.text == "Body"

    doc_svg_before = parse_html("<svg><title>Chart Icon</title></svg><title>Real Page</title><p>Body</p>")
    assert doc_svg_before.title == "Real Page"
    assert doc_svg_before.text == "Body"


@pytest.mark.usefixtures("_need_selectolax")
def test_perf_4000_unclosed_marks_under_1s() -> None:
    unclosed_4k = "".join(f"<p><u>Paragraph {i} text here" for i in range(4000))
    t0 = time.perf_counter()
    doc_4k = parse_html(unclosed_4k)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"4,000 unclosed <p><u> took {elapsed:.3f}s (expected < 1.0s)"
    assert len(doc_4k.blocks) == 4000
    assert len(doc_4k.marks) == 1


# ---------------------------------------------------------------------------
# End-to-end Laceleaf bucket tests
# ---------------------------------------------------------------------------


def _seed_mixed_html_files(b: laceleaf.Bucket, tmp_path: Path) -> None:
    html_file = tmp_path / "bill.htm"
    html_file.write_text(
        '<html><head><title>Bill 9</title><base href="/" /></head><body>'
        '<nav><a href="nav/skip">Nav Link</a></nav>'
        "<table>"
        "<tr><td>&nbsp;</td><td>[<s>OLD TEXT</s>] <u>First line</u></td></tr>"
        '<tr><td>&nbsp;</td><td><u>second line</u> <a href="docs/vote.pdf">Committee Vote</a></td></tr>'
        "</table>"
        "</body></html>",
        encoding="utf-8",
    )
    cp1252_file = tmp_path / "legacy.html"
    cp1252_file.write_bytes(
        b"<html><head><title>Legacy</title></head><body><p>Smart \x93quote\x94 <u>added</u></p></body></html>"
    )
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("plain text file", encoding="utf-8")
    pdf_file = make_pdf(tmp_path / "scan.pdf", ["PDF content"])
    b.add_files("files", [html_file, cp1252_file, txt_file, pdf_file])


@pytest.mark.usefixtures("_need_selectolax")
def test_laceleaf_tools_html_end_to_end_pipeline_and_citations(b: laceleaf.Bucket, tmp_path: Path) -> None:
    _seed_mixed_html_files(b, tmp_path)

    # Default html_text keeps strip_chrome=False so nav/header marks are never silently dropped
    default_pages = b.run(html_text, over="files", into="pages_default", strict=True)
    assert len(default_pages) == 2
    default_bill = b.sql("SELECT text FROM pages_default WHERE file = 'bill.htm'").fetchone()
    assert default_bill is not None and "Nav Link" in default_bill[0]

    pages = b.run(html_text(strip_chrome=True), over="files", into="pages", strict=True)
    assert len(pages) == 2
    page_rows = {
        r[0]: r[1:]
        for r in b.sql("SELECT file, title, base_href, encoding, text FROM pages").fetchall()
    }
    assert set(page_rows.keys()) == {"bill.htm", "legacy.html"}
    assert "Nav Link" not in page_rows["bill.htm"][3]
    assert "\u201cquote\u201d" in page_rows["legacy.html"][3]
    assert page_rows["legacy.html"][2] == "cp1252"

    b.run(html_marks, over="pages", into="marks", strict=True)
    mark_rows = b.sql("SELECT tag, text, v_start, v_end, cite FROM marks ORDER BY input_unit_ref, mark_index").fetchall()
    assert len(mark_rows) == 3
    tags_and_texts = [(r[0], r[1]) for r in mark_rows]
    assert ("s", "OLD TEXT") in tags_and_texts
    assert ("u", "First line\nsecond line") in tags_and_texts
    assert ("u", "added") in tags_and_texts

    for _tag, text, v_start, v_end, cite_ref in mark_rows:
        cite = b.read(cite_ref)
        assert isinstance(cite.location, laceleaf.TextSpan)
        assert cite.location.field == "text"
        assert (cite.location.start, cite.location.end) == (v_start, v_end)
        assert cite.quote == text
        assert "</u>" not in cite.quote and "</td>" not in cite.quote and "</tr>" not in cite.quote
        shown = cite.show()
        assert "<mark>" in shown.html
        assert "</u>" not in shown.text and "</td>" not in shown.text
        chain = cite.chain()
        assert len(chain) == 2
        assert isinstance(chain[-1].location, laceleaf.WholeFile)


@pytest.mark.usefixtures("_need_selectolax")
def test_laceleaf_tools_html_passages_and_links_wholefile_citations(b: laceleaf.Bucket, tmp_path: Path) -> None:
    _seed_mixed_html_files(b, tmp_path)
    bom_file = tmp_path / "bom.html"
    bom_file.write_bytes(b'\xef\xbb\xbf<html><body><p><a href="next.html">BOM Link</a></p></body></html>')
    b.add_files("files", [bom_file])

    passages = b.run(html_passages(strip_chrome=True), over="files", into="passages", strict=True)
    assert len(passages) >= 4
    for _fname, _tag, _text, cite_ref in b.sql("SELECT file, tag, text, cite FROM passages").fetchall():
        cite = b.read(cite_ref)
        assert isinstance(cite.location, laceleaf.WholeFile)

    b.add_table(
        "page_urls",
        [
            {"file": "bill.htm", "url": "https://example.gov/bills/2025/hb9"},
            {"file": "bom.html", "url": "https://example.gov/docs/index.html"},
            {"file": "legacy.html", "url": "https://example.gov/legacy/index.html"},
        ],
        key="file",
    )
    links = b.run(
        html_links(page_url_ref="page_urls", strip_chrome=True),
        over="files",
        reference={"page_urls": "file"},
        into="links",
        strict=True,
    )
    assert len(links) == 2
    by_file = {
        r[0]: r[1:]
        for r in b.sql("SELECT file, base_href, raw_href, resolved_href, anchor_text, cite FROM links").fetchall()
    }
    assert by_file["bill.htm"][:4] == ("/", "docs/vote.pdf", "https://example.gov/docs/vote.pdf", "Committee Vote")
    assert isinstance(b.read(by_file["bill.htm"][4]).location, laceleaf.WholeFile)
    assert by_file["bom.html"][:4] == (None, "next.html", "https://example.gov/docs/next.html", "BOM Link")
    assert isinstance(b.read(by_file["bom.html"][4]).location, laceleaf.WholeFile)


@pytest.mark.usefixtures("_need_selectolax")
def test_html_marks_direct_over_files_emits_wholefile_cite(b: laceleaf.Bucket, tmp_path: Path) -> None:
    html_file = tmp_path / "split.htm"
    html_file.write_text(
        "<table><tr><td><u>row one</u></td></tr><tr><td><u>row two</u></td></tr></table>",
        encoding="utf-8",
    )
    b.add_files("files", [html_file])
    marks = b.run(html_marks, over="files", into="file_marks", strict=True)
    assert len(marks) == 1
    row = b.sql("SELECT tag, text, cite FROM file_marks").fetchone()
    assert row is not None
    assert row[0] == "u"
    assert row[1] == "row one\nrow two"
    cite = b.read(row[2])
    assert isinstance(cite.location, laceleaf.WholeFile)
    assert cite.quote is None


# ---------------------------------------------------------------------------
# Real-corpus acceptance tests (skipped when local research corpus is absent)
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_need_selectolax")
@pytest.mark.skipif(not _TX_HB9_PATH.is_file(), reason="TX HB 9 corpus file not present")
def test_real_corpus_tx_hb9_marks_citations_and_reopen(tmp_path: Path) -> None:
    bucket_dir = tmp_path / "tx_hb9_bucket"
    b = laceleaf.open(bucket_dir, create=True)
    try:
        b.add_files("bills", [_TX_HB9_PATH])
        b.run(html_text, over="bills", into="bill_text", strict=True)
        b.run(html_marks, over="bill_text", into="bill_marks", strict=True)
        rows = b.sql("SELECT tag, text, v_start, v_end, cite FROM bill_marks ORDER BY mark_index").fetchall()
    finally:
        b.close()

    assert len(rows) == 23

    s_texts = [r[1] for r in rows if r[0] == "s"]
    u_texts = [r[1] for r in rows if r[0] == "u"]
    assert "HAVING VALUE OF LESS THAN $2,500" in s_texts

    combined_u = [t for t in u_texts if "In this section:" in t]
    assert len(combined_u) == 1
    assert '"Related business entity"' in combined_u[0]
    assert "that:" in combined_u[0]

    long_u = [r for r in rows if r[0] == "u" and r[1].startswith("(j-1) Notwithstanding Subsections (a) and (b)")]
    assert len(long_u) == 1
    assert len(long_u[0][1]) == 1962

    # Reopen persisted bucket from disk and verify every citation still highlights exact text
    reopened = laceleaf.open(bucket_dir)
    try:
        persisted = reopened.sql("SELECT tag, text, v_start, v_end, cite FROM bill_marks ORDER BY mark_index").fetchall()
        assert len(persisted) == 23
        for _tag, text, v_start, v_end, cite_ref in persisted:
            for forbidden in ("</u>", "</td>", "</tr>", "<META", "<s>", "<u>"):
                assert forbidden not in text
            cite = reopened.read(cite_ref)
            assert isinstance(cite.location, laceleaf.TextSpan)
            assert (cite.location.start, cite.location.end) == (v_start, v_end)
            assert cite.quote == text
            for forbidden in ("</u>", "</td>", "</tr>", "<META", "<s>", "<u>"):
                assert forbidden not in (cite.quote or "")
            view = cite.show()
            assert "<mark>" in view.html
            assert "</u></td></tr>" not in view.text
            chain = cite.chain()
            assert len(chain) == 2
            assert chain[-1].found_in == _TX_HB9_PATH.name
    finally:
        reopened.close()


@pytest.mark.usefixtures("_need_selectolax")
@pytest.mark.skipif(not _WA_SB5105_PATH.is_file(), reason="WA SB 5105 corpus file not present")
def test_real_corpus_wa_sb5105_css_style_marks(b: laceleaf.Bucket) -> None:
    b.add_files("bills", [_WA_SB5105_PATH])
    b.run(html_text(detect_style_marks=True), over="bills", into="wa_text", strict=True)
    b.run(html_marks, over="wa_text", into="wa_marks", strict=True)

    rows = b.sql("SELECT tag, text, cite FROM wa_marks").fetchall()
    s_texts = [r[1] for r in rows if r[0] == "s"]
    u_texts = [r[1] for r in rows if r[0] == "u"]
    assert "an identifiable" in s_texts
    assert "eighteen" in s_texts
    assert "NEW SECTION." in u_texts
    assert "18" in u_texts

    for _tag, text, cite_ref in rows:
        assert "<span" not in text and "</span>" not in text
        cite = b.read(cite_ref)
        assert cite.quote == text
        assert "<span" not in (cite.quote or "")


@pytest.mark.usefixtures("_need_selectolax")
@pytest.mark.skipif(not _SEATTLE_HUB_PATH.is_file(), reason="Seattle Surveillance Hub corpus file not present")
def test_real_corpus_seattle_surveillance_hub_base_href_links(b: laceleaf.Bucket) -> None:
    b.add_files("pages", [_SEATTLE_HUB_PATH])
    b.add_table(
        "page_meta",
        [{"file": _SEATTLE_HUB_PATH.name, "url": "https://www.seattle.gov/tech/data-privacy/surveillance-technology"}],
        key="file",
    )
    b.run(
        html_links(page_url_ref="page_meta"),
        over="pages",
        reference={"page_meta": "file"},
        into="seattle_links",
        strict=True,
    )

    rows = b.sql("SELECT base_href, raw_href, resolved_href, anchor_text FROM seattle_links").fetchall()
    assert len(rows) > 10
    assert all(r[0] == "/" for r in rows)

    tech_docs = [r for r in rows if r[1].startswith("documents/Departments/Tech/")]
    assert len(tech_docs) >= 3
    for _base, raw_href, resolved_href, _anchor in tech_docs:
        assert resolved_href == f"https://www.seattle.gov/{raw_href}"
        assert "/tech/data-privacy/documents/" not in resolved_href
