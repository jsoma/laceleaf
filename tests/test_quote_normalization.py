"""Quote matching across Unicode forms, whitespace, ligatures and line-break hyphens: offsets always index the stored
(unnormalized) text."""
from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import pytest
from conftest import found_fields, pdf_bytes
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.units.citation_model import locate
from laceleaf.units.locations import find_quote_spans


def _one(text: str, quote: str, *, case_sensitive: bool = True) -> str:
    spans = find_quote_spans(text, quote, case_sensitive=case_sensitive)
    assert len(spans) == 1, (text, quote, spans)
    start, end = spans[0]
    return text[start:end]


NFC_CAFE = unicodedata.normalize("NFC", "café crème")
NFD_CAFE = unicodedata.normalize("NFD", "café crème")
NFC_HANGUL = "한국어 문서"
NFD_HANGUL = unicodedata.normalize("NFD", NFC_HANGUL)


@pytest.mark.parametrize(
    ("stored", "quote", "expected"),
    [
        # NFC stored, NFD quote and the reverse.
        (f"Le {NFC_CAFE} du jour", NFD_CAFE, NFC_CAFE),
        (f"Le {NFD_CAFE} du jour", NFC_CAFE, NFD_CAFE),
        # Hangul syllables vs conjoining jamo.
        (f"제목: {NFC_HANGUL}.", NFD_HANGUL, NFC_HANGUL),
        (f"제목: {NFD_HANGUL}.", NFC_HANGUL, NFD_HANGUL),
        # PDF Arabic presentation forms vs base letters.
        ("اللغة ﺍﻟﻌﺮﺑﻴﺔ هنا", "العربية", "ﺍﻟﻌﺮﺑﻴﺔ"),
        ("اللغة العربية هنا", "ﺍﻟﻌﺮﺑﻴﺔ", "العربية"),
        # Lam-alef ligature (one stored char, two quote chars).
        ("قال ﻻ شيء", "لا شيء", "ﻻ شيء"),
        # Fullwidth digits and letters vs ASCII.
        ("Total: ＡＢＣ １２３ yen", "ABC 123", "ＡＢＣ １２３"),
        ("Total: ABC 123 yen", "ＡＢＣ １２３", "ABC 123"),
        # Arabic harakat present on one side only.
        ("في اللُّغَةُ العَرَبِيَّةُ اليوم", "اللغة العربية", "اللُّغَةُ العَرَبِيَّةُ"),
        ("في اللغة العربية اليوم", "اللُّغَةُ العَرَبِيَّةُ", "اللغة العربية"),
        # Hebrew niqqud present on one side only.
        ("אמר שָׁלוֹם עֲלֵיכֶם לכולם", "שלום עליכם", "שָׁלוֹם עֲלֵיכֶם"),
        ("אמר שלום עליכם לכולם", "שָׁלוֹם עֲלֵיכֶם", "שלום עליכם"),
        # Persian ZWNJ present on one side only.
        ("او می‌خواهد برود", "میخواهد برود", "می‌خواهد برود"),
        ("او میخواهد برود", "می‌خواهد برود", "میخواهد برود"),
        # Bidi control marks.
        ("Name: ‏محمد‏ ‫علي‬.", "محمد علي", "محمد‏ ‫علي"),
        ("Name: محمد علي.", "⁧محمد‎ علي⁩", "محمد علي"),
        # CJK wrapped across a newline.
        ("会議は東京\n都庁で開かれた。", "東京都庁で開かれた", "東京\n都庁で開かれた"),
        ("会議は東京都庁で\r\n開かれた。", "東京都庁で開かれた", "東京都庁で\r\n開かれた"),
    ],
)
def test_quote_matches_across_unicode_forms(stored: str, quote: str, expected: str) -> None:
    assert quote not in stored
    assert _one(stored, quote) == expected
    assert _one(stored, quote, case_sensitive=False) == expected
    start, end = locate(stored, quote, None, None, None)
    assert stored[start:end] == expected


def test_turkish_dotted_capital_i_case_insensitive() -> None:
    stored = "Uçak İstanbul’da indi."
    assert _one(stored, "istanbul'da", case_sensitive=False) == "İstanbul’da"
    assert _one(stored, "İSTANBUL'DA", case_sensitive=False) == "İstanbul’da"
    decomposed = unicodedata.normalize("NFD", stored)
    assert _one(decomposed, "istanbul'da", case_sensitive=False) == "İstanbul’da"


def test_turkish_dotless_i_stays_distinct() -> None:
    assert find_quote_spans("Kapı sık kapandı.", "sik  kapandi", case_sensitive=False) == []


def test_exact_match_wins_over_normalized() -> None:
    stored = f"{NFD_CAFE} / {NFC_CAFE}"
    assert find_quote_spans(stored, NFC_CAFE) == [(len(NFD_CAFE) + 3, len(stored))]
    text = "alpha beta and alpha\nbeta"
    assert locate(text, "alpha beta", None, None, None) == (0, 10)
    assert locate(text, "alpha\nbeta", None, None, None) == (15, 25)
    assert locate(text, "alpha beta", 0, None, None) == (0, 10)


def test_offsets_index_stored_text() -> None:
    stored = "x ﺍﻟﻌﺮﺑﻴﺔ‏ ＡＢ１ y"
    [(start, end)] = find_quote_spans(stored, "العربية AB1")
    assert (start, end) == (2, 14)
    assert stored[start:end] == "ﺍﻟﻌﺮﺑﻴﺔ‏ ＡＢ１"


def test_accented_latin_letters_stay_distinct() -> None:
    assert find_quote_spans(NFC_CAFE, "cafe creme") == []
    assert find_quote_spans(NFD_CAFE, "cafe  creme") == []


@pytest.mark.parametrize(
    ("stored", "quote"),
    [
        ("كَتَبَ الولد", "كتاب"),  # same root, different letters
        ("قال الولد", "قل الولد"),
        ("אמר שָׁלוֹם", "שלם"),
        ("会議は東京\n都庁で", "東京大"),
        ("Total: １２３", "124"),
    ],
)
def test_different_words_do_not_match(stored: str, quote: str) -> None:
    assert find_quote_spans(stored, quote) == []
    assert find_quote_spans(stored, quote, case_sensitive=False) == []


def test_cjk_newline_kept_when_not_between_cjk() -> None:
    assert find_quote_spans("Tokyo\nCity", "TokyoCity") == []
    assert _one("Tokyo\nCity", "Tokyo City") == "Tokyo\nCity"


def test_locate_reports_mismatch_for_different_words() -> None:
    with pytest.raises(LaceleafError):
        locate("قال الولد", "قل الولد", None, None, None)


def test_whitespace_linebreak_and_nbsp_map_to_raw_offsets() -> None:
    text = "First line\nsecond\r\nline with\u00a0nbsp\tand\u2009thin   spaces."
    start, end = locate(text, "First line second line with nbsp and thin spaces.", None, None, None)
    assert (start, end) == (0, len(text))
    assert text[start:end] == text

    s2, e2 = locate(text, "with nbsp and thin spaces", None, None, None)
    assert text[s2:e2] == "with\u00a0nbsp\tand\u2009thin   spaces"


def test_curly_quotes_and_pdf_ligatures_map_to_raw_offsets() -> None:
    text = "The \u201co\ufb03cial\u201d \u2018\ufb01ling\u2019 had \ufb02aws, \ufb00ects, and ba\ufb04es."
    start, end = locate(text, '"official" \'filing\' had flaws, ffects, and baffles', None, None, None)
    assert text[start:end] == "\u201co\ufb03cial\u201d \u2018\ufb01ling\u2019 had \ufb02aws, \ufb00ects, and ba\ufb04es"

    # Partial ligature match must be rejected (never slice mid-ligature).
    with pytest.raises(LaceleafError) as exc:
        locate("\ufb01le", "f", None, None, None)
    assert exc.value.code == "citation_mismatch"


def test_hyphenated_line_break_kept_preferred_and_joined_when_unique() -> None:
    # When both hyphen-kept normalized and hyphen-joined would match, hyphen-kept wins uniquely.
    both = "the\nreform plan and the re-\nform plan"
    s_kept, e_kept = locate(both, "the reform plan", None, None, None)
    assert both[s_kept:e_kept] == "the\nreform plan"

    # When only hyphen-joined matches uniquely, it succeeds and maps back to exact raw offsets.
    joined_lf = "The govern-\nment approved the budget."
    s1, e1 = locate(joined_lf, "government", None, None, None)
    assert joined_lf[s1:e1] == "govern-\nment"

    joined_crlf = "The govern-\r\n  ment approved the budget."
    s2, e2 = locate(joined_crlf, "government", None, None, None)
    assert joined_crlf[s2:e2] == "govern-\r\n  ment"


def test_ambiguous_normalized_collision_raises_unless_at_given() -> None:
    text = "foo\nbar and foo\u00a0bar"
    with pytest.raises(LaceleafError) as exc:
        locate(text, "foo bar", None, None, None)
    assert exc.value.code == "citation_ambiguous"

    second_offset = text.index("foo\u00a0bar")
    s, e = locate(text, "foo bar", second_offset, None, None)
    assert (s, e) == (second_offset, len(text))
    assert text[s:e] == "foo\u00a0bar"

    # Ambiguous hyphen-joined collision also raises unless disambiguated with at=.
    hyph = "first re-\nform and second re-\nform"
    with pytest.raises(LaceleafError) as exc2:
        locate(hyph, "reform", None, None, None)
    assert exc2.value.code == "citation_ambiguous"

    second_hyph = hyph.rindex("re-\nform")
    sh, eh = locate(hyph, "reform", second_hyph, None, None)
    assert hyph[sh:eh] == "re-\nform"


def test_dehyphenation_restricted_to_letter_to_letter_line_breaks() -> None:
    # Unconditional intra-word hyphen stripping must NOT turn "re-sign" into "resign".
    with pytest.raises(LaceleafError) as exc1:
        locate("Please re-sign today", "resign", None, None, None)
    assert exc1.value.code == "citation_mismatch"
    assert find_quote_spans("Please re-sign today", "resign", case_sensitive=False) == []

    # Digit-to-digit hyphenated line break must NOT strip the hyphen to fabricate "1234".
    with pytest.raises(LaceleafError) as exc2:
        locate("Accounts 12-\n34", "1234", None, None, None)
    assert exc2.value.code == "citation_mismatch"
    assert find_quote_spans("Accounts 12-\n34", "1234", case_sensitive=False) == []


def test_hyphen_kept_linebreak_selects_wrapped_hyphenated_word() -> None:
    text = "Please re-\nsign or resign."
    s_kept, e_kept = locate(text, "re-sign", None, None, None)
    assert text[s_kept:e_kept] == "re-\nsign"

    s_plain, e_plain = locate(text, "resign", None, None, None)
    assert text[s_plain:e_plain] == "resign"

    # Numeric hyphenated line break is also preserved when asking for "12-34".
    num_text = "Accounts 12-\n34"
    sn, en = locate(num_text, "12-34", None, None, None)
    assert num_text[sn:en] == "12-\n34"


def test_bucket_read_roundtrip_stores_source_spelling_for_rows_and_pdfs(
    b: laceleaf.Bucket, tmp_path: Path,
) -> None:
    raw_body = "Notice: \u201cNorthstar\u00a0Water\nAlliance\u201d \ufb01led the govern-\nment report."
    b.add_table("notes", [{"id": 1, "body": raw_body}], key="id")

    @laceleaf.tool(columns={"tag": str})
    def cite_norm(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "tag": "ok",
            "cite": row.cite('"Northstar Water Alliance" filed the government report', field="body"),
        }

    assert b.run(cite_norm, over="notes", into="cited", strict=True).summary.with_results == 1
    ref = b.sql("SELECT cite FROM cited").fetchone()[0]
    ev = b.read(ref)
    assert isinstance(ev.location, laceleaf.TextSpan)
    assert ev.quote == raw_body[ev.location.start : ev.location.end]
    assert ev.quote == "\u201cNorthstar\u00a0Water\nAlliance\u201d \ufb01led the govern-\nment report"

    # Embedded PDF page spanning two text lines (PDFium extracts a newline between Td lines).
    stream = b"BT /F1 12 Tf 72 720 Td (Harbor Pumps) Tj 0 -18 Td (Contract 2026) Tj ET"
    pdf = tmp_path / "wrapped.pdf"
    pdf.write_bytes(pdf_bytes([stream]))
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"found": str})
    def cite_pdf(page: laceleaf.Page) -> dict[str, Any]:
        return {"found": "yes", "cite": page.cite("Harbor Pumps Contract 2026")}

    assert b.run(cite_pdf, over=b.pages("pdfs"), into="pdf_cited", strict=True).summary.with_results == 1
    pdf_ref = b.sql("SELECT cite FROM pdf_cited").fetchone()[0]
    pdf_ev = b.read(pdf_ref)
    assert isinstance(pdf_ev.location, laceleaf.TextSpan)
    assert pdf_ev.text is not None
    assert pdf_ev.quote == pdf_ev.text[pdf_ev.location.start : pdf_ev.location.end]
    assert "\n" in (pdf_ev.quote or "")
    assert len(pdf_ev.highlights()) >= 1


def test_extract_locates_quotes_that_wrap_over_pdf_lines(
    b: laceleaf.Bucket, tmp_path: Path,
) -> None:
    stream = b"BT /F1 12 Tf 72 720 Td (Vendor: Harbor Pumps) Tj 0 -18 Td (Engineering LLC) Tj 0 -18 Td (Annual) Tj 0 -18 Td (maintenance contract) Tj ET"
    pdf = tmp_path / "extract_wrapped.pdf"
    pdf.write_bytes(pdf_bytes([stream]))
    b.add_files("docs", [pdf])

    class WrappedFiling(BaseModel):
        vendor: str
        kind: str

    def fake_extractor(_sys: str, _user: Any) -> dict[str, Any]:
        return found_fields({
            "vendor": {"value": "Harbor Pumps Engineering LLC", "quote": "Harbor Pumps Engineering LLC", "page": 1},
            "kind": {"value": "Annual maintenance contract", "quote": "Annual maintenance contract", "page": 1},
        })

    laceleaf_tools.register_extractor("wrapped_quotes", fake_extractor, version="1")
    try:
        b["docs"].run(
            laceleaf_tools.extract(schema=WrappedFiling, engine="wrapped_quotes"),
            into="extracted",
            strict=True,
        )
        by_label = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM extracted_evidence").fetchall()
        }
        assert set(by_label) == {"vendor", "kind"}
        for ev in by_label.values():
            assert isinstance(ev.location, laceleaf.TextSpan)
            assert ev.text is not None
            assert ev.quote == ev.text[ev.location.start : ev.location.end]
            assert len(ev.highlights()) >= 1
    finally:
        laceleaf_tools.unregister_extractor("wrapped_quotes")
