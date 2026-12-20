"""Full-text search finds words in scripts without spaces, past non-ASCII colons, and across Unicode forms."""
from __future__ import annotations

import unicodedata

import pytest

import laceleaf

THAI = (
    "ประกาศกระทรวงทรัพยากรธรรมชาติและสิ่งแวดล้อมเรื่องกำหนดประเภทและขนาดของโครงการหรือกิจการ"
    "ซึ่งต้องจัดทำรายงานการวิเคราะห์ผลกระทบสิ่งแวดล้อม"
)
ROWS = [
    {"id": 1, "text": "meeting at café:1 today"},
    {"id": 2, "text": "項目:テスト 結果"},
    {"id": 3, "text": "الوقت:12 مساء"},
    {"id": 4, "text": THAI},
    {"id": 5, "text": unicodedata.normalize("NFD", "le café est ouvert")},
    {"id": 6, "text": "Die Zusammenarbeit der Länder"},
    {"id": 7, "text": "ກະຊວງສຶກສາທິການ ແລະ ກິລາ"},
    {"id": 8, "text": "ក្រសួងអប់រំ យុវជន និងកីឡា"},
    {"id": 9, "text": "မြန်မာနိုင်ငံ ပညာရေးဝန်ကြီးဌာန"},
    {"id": 10, "text": unicodedata.normalize("NFD", "서울특별시 교육청")},
]


@pytest.fixture
def t(b: laceleaf.Bucket) -> laceleaf.Relation:
    b.add_table("t", ROWS, key="id")
    return b["t"]


def _ids(rel: laceleaf.Relation, query: str, **kw: object) -> list[int]:
    return sorted(r["id"] for r in rel.search(query, **kw).rows())


@pytest.mark.parametrize(("query", "want"), [("café:1", [1]), ("項目:テスト", [2]), ("الوقت:12", [3])])
def test_colon_after_a_non_ascii_word_is_literal(t: laceleaf.Relation, query: str, want: list[int]) -> None:
    assert _ids(t, query) == want


def test_column_selector_still_works(t: laceleaf.Relation) -> None:
    assert _ids(t, "text:Länder") == [6]


@pytest.mark.parametrize(
    ("query", "want"),
    [
        ("กระทรวง", [4]),  # a word inside a long unspaced Thai run
        ('"สิ่งแวดล้อม"', [4]),
        ("รายงานการวิเคราะห์", [4]),  # past byte 256 of the run
        ("ສຶກສາ", [7]),  # Lao
        ("អប់រំ", [8]),  # Khmer
        ("ပညာရေး", [9]),  # Myanmar
    ],
)
def test_words_inside_unspaced_scripts_are_found(t: laceleaf.Relation, query: str, want: list[int]) -> None:
    assert _ids(t, query) == want


def test_unspaced_script_match_spans_point_at_the_word(t: laceleaf.Relation) -> None:
    (hit,) = t.search("กระทรวง", snippets=True).rows()
    spans = [(s["start"], s["end"]) for s in hit["match_spans"]]
    start = THAI.index("กระทรวง")
    assert spans == [(start, start + len("กระทรวง"))]


def test_composed_and_decomposed_text_match(t: laceleaf.Relation) -> None:
    assert _ids(t, "café") == [1, 5]
    assert _ids(t, unicodedata.normalize("NFD", "café")) == [1, 5]
    assert _ids(t, "교육청") == [10]  # Hangul stored as decomposed jamo


def test_match_spans_index_the_stored_decomposed_text(t: laceleaf.Relation) -> None:
    (hit,) = t.filter("id = 5").search("ouvert", snippets=True).rows()
    text = ROWS[4]["text"]
    assert [(s["start"], s["end"]) for s in hit["match_spans"]] == [(text.index("ouvert"), len(text))]
    (hit,) = t.filter("id = 5").search("café", snippets=True).rows()
    (span,) = hit["match_spans"]
    assert text[span["start"] : span["end"]] == unicodedata.normalize("NFD", "café")


@pytest.mark.parametrize("lang", ["arabic", "greek", "romanian", "tamil", "turkish"])
def test_stopword_language_without_a_list_is_a_clear_error(t: laceleaf.Relation, lang: str) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        t.search("Länder", stopwords=lang, stemmer="none").rows()
    assert exc.value.code == "invalid_argument"
    assert "stopwords='none'" in str(exc.value)


def test_stemmer_languages_still_work_with_no_stopwords(t: laceleaf.Relation) -> None:
    assert _ids(t, "مساء", stemmer="arabic", stopwords="none") == [3]


@pytest.fixture
def ops(b: laceleaf.Bucket) -> laceleaf.Relation:
    b.add_table(
        "ops",
        [
            {"id": 1, "text": "foo meeting at 12:30:45 today", "title": "alpha"},
            {"id": 2, "text": "bar visit https://example.com:8080/p now", "title": "beta"},
            {"id": 3, "text": "foo and bar", "title": "gamma"},
            {"id": 4, "text": "ratio 3:2:1 and note:see", "title": "delta"},
        ],
        key="id",
    )
    return b["ops"]


@pytest.mark.parametrize(
    ("query", "want"),
    [
        ("foo -text:bar", [1]),
        ("foo -text:meeting", [3]),
        ("+text:foo", [1, 3]),
        ("12:30:45", [1]),
        ("https://example.com:8080/p", [2]),
        ("3:2:1", [4]),
        ('"ratio"note:see', [4]),
        ("(text:foo OR text:visit)", [1, 2, 3]),
    ],
)
def test_column_selectors_and_literal_colons_together(ops: laceleaf.Relation, query: str, want: list[int]) -> None:
    assert _ids(ops, query) == want


@pytest.mark.parametrize(
    ("text", "query", "want"),
    [
        ("社長のジョン・スミスが来た", "ジョン・スミス", ["ジョン", "スミス"]),
        ("時間と時々", "時々", ["時々"]),
        ("二人で 二〇二六年に", "二〇二六", ["二〇二六"]),
        ("李明", "李明 李", ["李明"]),
        ("李明", "李 李明", ["李明"]),
    ],
)
def test_cjk_spans_are_the_query_words(b: laceleaf.Bucket, text: str, query: str, want: list[str]) -> None:
    b.add_table("cjk", [{"id": 1, "text": text}], key="id")
    (hit,) = b["cjk"].search(query, snippets=True).rows()
    assert [text[s["start"] : s["end"]] for s in hit["match_spans"]] == want


@pytest.mark.parametrize("text", ["ཀཱེི", "áཱི", "x ཀཱེི y", "Việt"])
def test_nfc_offsets_agree_with_nfc(text: str) -> None:
    from laceleaf.search.fts_index import nfc_offsets

    norm, orig = nfc_offsets(text)
    assert norm == unicodedata.normalize("NFC", text)
    assert orig[0] == 0 and orig[-1] == len(text) and orig == sorted(orig)


LONG_HAN = "é" + "李的是了在人有我他明这个们中来上大为和国地到以说时要就出也得里后自会" * 40 + "李明在上海"


@pytest.mark.parametrize("text", [LONG_HAN, unicodedata.normalize("NFD", LONG_HAN)])
def test_snippet_of_a_long_doc_shows_the_word_not_scattered_chars(b: laceleaf.Bucket, text: str) -> None:
    b.add_table("long", [{"id": 1, "text": text}], key="id")
    (hit,) = b["long"].search("李明", snippets=True).rows()
    start, snippet = hit["snippet_start"], hit["snippet"]
    assert text[start : start + len(snippet)] == snippet
    assert len(snippet.encode()) <= 200
    assert [text[s["start"] : s["end"]] for s in hit["match_spans"]] == ["李明"]
    (span,) = hit["match_spans"]
    assert start <= span["start"] and span["end"] <= start + len(snippet)


@pytest.mark.parametrize(
    ("text", "query"),
    [("コーヒーを飲む", "コーヒー"), ("サーバーABC", "サーバー"), ("ｻｰﾊﾞｰABC", "ｻｰﾊﾞｰ")],
)
def test_prolonged_sound_mark_is_part_of_the_kana_word(b: laceleaf.Bucket, text: str, query: str) -> None:
    b.add_table("kana", [{"id": 1, "text": text}], key="id")
    (hit,) = b["kana"].search(query, snippets=True).rows()
    assert [text[s["start"] : s["end"]] for s in hit["match_spans"]] == [query]


@pytest.mark.parametrize(("mark", "a", "z"), [("་", "ཀ", "ཁ"), ("།", "ཀ", "ཁ"), ("။", "က", "ခ"), ("។", "ក", "ខ")])
def test_unspaced_script_punctuation_is_not_a_token(b: laceleaf.Bucket, mark: str, a: str, z: str) -> None:
    # Like 。 between ideographs: the mark is skipped, so a query with or without it finds both rows.
    b.add_table("punct", [{"id": 1, "text": f"{a}{mark}{z}"}, {"id": 2, "text": f"{a} {z}"}], key="id")
    assert _ids(b["punct"], f"{a}{mark}") == [1, 2]
    assert _ids(b["punct"], f"{a}{z}") == [1, 2]


@pytest.mark.parametrize(
    ("text", "query", "want"),
    [
        ("CEO李明在上海", "CEO 李", ["CEO", "李"]),
        ("上海李明", "上海 OR (中国 -李明)", ["上海"]),
        ("上海李明", "上海 OR (中国 NOT 李明)", ["上海"]),
        ("上海李明", '上海 OR (中国 -"李明")', ["上海"]),
    ],
)
def test_spans_skip_stray_chars_and_negated_words(b: laceleaf.Bucket, text: str, query: str, want: list[str]) -> None:
    b.add_table("neg", [{"id": 1, "text": text}], key="id")
    (hit,) = b["neg"].search(query, snippets=True).rows()
    assert [text[s["start"] : s["end"]] for s in hit["match_spans"]] == want


@pytest.mark.parametrize(
    ("query", "want"),
    [
        ("my-text:123", r"my-text\:123"),
        ("http://host/sub-title:8080", r"http\://host/sub-title\:8080"),
        ("foo+text:bar", r"foo+text\:bar"),
        ("-text:bar", "-f0:bar"),
        ("+text:foo", "+f0:foo"),
        ("(text:foo OR text:visit)", "(f0:foo OR f0:visit)"),
        ("12:30:45", r"12\:30\:45"),
        ("https://example.com:8080/p", r"https\://example.com\:8080/p"),
        ("3:2:1", r"3\:2\:1"),
        ('"ratio"note:see', r'"ratio"note\:see'),
        ("café:1", r"café\:1"),
        ("項目:テスト", r"項目\:テスト"),
        ('text:"a b"', 'f0:"a b"'),
        ("TEXT:foo", "f0:foo"),
        ("título:x", "f2:x"),
        (r"text\:foo", r"text\:foo"),
    ],
)
def test_only_a_token_start_selects_a_column(query: str, want: str) -> None:
    from laceleaf.search.fts_index import _prepare_tantivy_query

    assert _prepare_tantivy_query(query, {"text": "f0", "title": "f1", "título": "f2"}) == want


def test_hyphenated_word_before_a_colon_is_literal(b: laceleaf.Bucket) -> None:
    b.add_table("hy", [{"id": 1, "text": "code my-text:123 here"}, {"id": 2, "text": "text 123"}], key="id")
    assert _ids(b["hy"], "my-text:123") == [1]


def test_non_ascii_column_selector(b: laceleaf.Bucket) -> None:
    b.add_table("nc", [{"id": 1, "título": "hola", "cuerpo": "x"}, {"id": 2, "título": "x", "cuerpo": "hola"}], key="id")
    assert _ids(b["nc"], "título:hola", columns=["título", "cuerpo"]) == [1]


@pytest.mark.parametrize("lang", ["arabic", "klingon"])
def test_unsupported_stopwords_fail_before_any_search(t: laceleaf.Relation, lang: str) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        t.search("Länder", stopwords=lang, limit=0).rows()
    assert exc.value.code == "invalid_argument"
    assert "stopwords='none'" in str(exc.value)


def test_nfc_offsets_skips_the_map_for_nfc_text() -> None:
    from laceleaf.search.fts_index import nfc_offsets

    text = "x" * 1000
    norm, orig = nfc_offsets(text)
    assert norm is text and orig is None
