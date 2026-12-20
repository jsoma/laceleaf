"""Multilingual unit tests for laceleaf_tools.pdfs.forms and laceleaf_tools.pdfs._form_matcher.

Covers:
1. `_detect_page_rotation` and `_normalize_ocr_orientations` on upright and 180-degree rotated
   RTL (Arabic, Hebrew, Persian, Urdu) pages alongside 0/90/180/270 LTR pages.
2. Combining marks (`Mn`/`Mc`), NFC/NFD normalization, fullwidth colon (`：`), and standalone
   colon tokens in key anchors, boundary anchors, and form matching.
"""
from __future__ import annotations

import pytest

from laceleaf_tools import FormField, build_form_template, inspect_form
from laceleaf_tools.pdfs._form_matcher import (
    Box,
    ExtractionField,
    ExtractionTemplate,
    PageRegion,
    PositionedDocument,
    PositionedPage,
    PositionedToken,
    compile_template,
    extract_document,
)
from laceleaf_tools.pdfs.forms import _detect_page_rotation, _normalize_ocr_orientations


def _box(x0: float = 0.1, y0: float = 0.1, x1: float = 0.3, y1: float = 0.13) -> Box:
    return Box(x0=x0, y0=y0, x1=x1, y1=y1)


def _region(y: float = 0.1, x0: float = 0.1, x1: float = 0.3, height: float = 0.03, page: int = 1) -> PageRegion:
    return PageRegion(page=page, box=_box(x0, y, x1, y + height))


def _token(text: str, y: float = 0.1, x0: float = 0.1, x1: float | None = None) -> PositionedToken:
    return PositionedToken(
        text=text,
        box=_box(x0, y, x1 if x1 is not None else x0 + 0.18, y + 0.02),
        granularity="word",
    )


def _document(*pages: list[PositionedToken], fingerprint: str = "reference") -> PositionedDocument:
    return PositionedDocument(
        source_fingerprint=fingerprint,
        pages=[
            PositionedPage(page=index + 1, width=600.0, height=800.0, tokens=list(tokens))
            for index, tokens in enumerate(pages)
        ],
    )


def _rotate_cw(box: Box, rot: int) -> Box:
    if rot == 90:
        return Box(x0=1.0 - box.y1, y0=box.x0, x1=1.0 - box.y0, y1=box.x1)
    if rot == 180:
        return Box(x0=1.0 - box.x1, y0=1.0 - box.y1, x1=1.0 - box.x0, y1=1.0 - box.y0)
    if rot == 270:
        return Box(x0=box.y0, y0=1.0 - box.x1, x1=box.y1, y1=1.0 - box.x0)
    return box


def _rotated_page(tokens: list[PositionedToken], rot: int, *, width: float = 600.0, height: float = 800.0) -> PositionedPage:
    out_w, out_h = (height, width) if rot in (90, 270) else (width, height)
    return PositionedPage(
        page=1,
        width=out_w,
        height=out_h,
        tokens=[PositionedToken(text=t.text, box=_rotate_cw(t.box, rot), granularity=t.granularity) for t in tokens],
    )


def _rtl_multiline_tokens(lines: list[list[str]]) -> list[PositionedToken]:
    """Place RTL tokens in upright logical reading order: top-to-bottom lines, right-to-left words."""
    tokens: list[PositionedToken] = []
    xs = [(0.72, 0.88), (0.50, 0.66), (0.26, 0.42)]
    for row_idx, words in enumerate(lines):
        y0 = 0.10 + row_idx * 0.14
        for word, (x0, x1) in zip(words, xs, strict=False):
            tokens.append(PositionedToken(text=word, box=Box(x0=x0, y0=y0, x1=x1, y1=y0 + 0.025)))
    return tokens


def _ltr_multiline_tokens(lines: list[list[str]]) -> list[PositionedToken]:
    """Place LTR tokens in upright reading order: top-to-bottom lines, left-to-right words."""
    tokens: list[PositionedToken] = []
    xs = [(0.10, 0.26), (0.32, 0.48), (0.54, 0.70)]
    for row_idx, words in enumerate(lines):
        y0 = 0.10 + row_idx * 0.14
        for word, (x0, x1) in zip(words, xs, strict=False):
            tokens.append(PositionedToken(text=word, box=Box(x0=x0, y0=y0, x1=x1, y1=y0 + 0.025)))
    return tokens


_RTL_SAMPLES: list[tuple[str, list[list[str]]]] = [
    ("arabic", [["الرصيد", "المستحق:", "125"], ["المبلغ", "الإجمالي:", "450"], ["تاريخ", "الفاتورة:", "2025"]]),
    ("hebrew", [["יתרה", "לתשלום:", "125"], ["סכום", "כולל:", "450"], ["תאריך", "חשבונית:", "2025"]]),
    ("persian", [["مانده", "حساب:", "125"], ["جمع", "کل:", "450"], ["تاریخ", "فاکتور:", "2025"]]),
    ("urdu", [["واجب", "الادا:", "125"], ["کل", "رقم:", "450"], ["تاریخ", "رسید:", "2025"]]),
]


@pytest.mark.parametrize(("script", "lines"), _RTL_SAMPLES, ids=[s for s, _ in _RTL_SAMPLES])
def test_upright_rtl_pages_return_zero_rotation(script: str, lines: list[list[str]]) -> None:
    multi_page = _rotated_page(_rtl_multiline_tokens(lines), 0)
    assert _detect_page_rotation(multi_page) == 0, script

    single_line_page = _rotated_page(_rtl_multiline_tokens([lines[0]]), 0)
    assert _detect_page_rotation(single_line_page) == 0, script


@pytest.mark.parametrize(("script", "lines"), _RTL_SAMPLES, ids=[s for s, _ in _RTL_SAMPLES])
def test_upside_down_180_rtl_pages_return_180(script: str, lines: list[list[str]]) -> None:
    upside_down = _rotated_page(_rtl_multiline_tokens(lines), 180)
    assert _detect_page_rotation(upside_down) == 180, script


def test_upside_down_180_rtl_visual_order_returns_180() -> None:
    # OCR emitting visual LTR word order on an upright RTL page, then mapped back to 180-deg scan coords:
    # lines still step bottom-to-top while words step right-to-left.
    upright_visual = _ltr_multiline_tokens([["125", "المستحق:", "الرصيد"], ["450", "الإجمالي:", "المبلغ"]])
    upside_down = _rotated_page(upright_visual, 180)
    assert _detect_page_rotation(upside_down) == 180


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_ltr_rotations_0_90_180_270_preserved(rot: int) -> None:
    ltr_lines = [["Balance", "due:", "$125.00"], ["Invoice", "total:", "$450.00"]]
    multi = _rotated_page(_ltr_multiline_tokens(ltr_lines), rot)
    assert _detect_page_rotation(multi) == rot

    single = _rotated_page(_ltr_multiline_tokens([ltr_lines[0]]), rot)
    assert _detect_page_rotation(single) == rot


@pytest.mark.parametrize("rot", [90, 270])
@pytest.mark.parametrize(("script", "lines"), _RTL_SAMPLES, ids=[s for s, _ in _RTL_SAMPLES])
def test_sideways_90_270_rtl_pages_not_swapped(script: str, lines: list[list[str]], rot: int) -> None:
    multi = _rotated_page(_rtl_multiline_tokens(lines), rot)
    assert _detect_page_rotation(multi) == rot, f"{script} multi {rot}"

    single = _rotated_page(_rtl_multiline_tokens([lines[0]]), rot)
    assert _detect_page_rotation(single) == rot, f"{script} single {rot}"


def test_slightly_tilted_upright_forms_not_flipped_180() -> None:
    # Upright slightly tilted LTR form where values sit 0.71*h above labels (still overlapping vertically).
    ltr_tilted = PositionedPage(
        page=1,
        width=612.0,
        height=792.0,
        tokens=[
            PositionedToken(text="Name:", box=Box(x0=0.10, y0=0.100, x1=0.22, y1=0.120)),
            PositionedToken(text="Alice", box=Box(x0=0.45, y0=0.086, x1=0.58, y1=0.106)),
            PositionedToken(text="City:", box=Box(x0=0.10, y0=0.200, x1=0.22, y1=0.220)),
            PositionedToken(text="Boston", box=Box(x0=0.45, y0=0.186, x1=0.60, y1=0.206)),
            PositionedToken(text="Date:", box=Box(x0=0.10, y0=0.300, x1=0.22, y1=0.320)),
            PositionedToken(text="2025", box=Box(x0=0.45, y0=0.286, x1=0.58, y1=0.306)),
        ],
    )
    assert _detect_page_rotation(ltr_tilted) == 0

    # Upright slightly tilted RTL form with overlapping label/value offsets stays at 0.
    rtl_tilted = PositionedPage(
        page=1,
        width=612.0,
        height=792.0,
        tokens=[
            PositionedToken(text="الاسم:", box=Box(x0=0.72, y0=0.100, x1=0.88, y1=0.120)),
            PositionedToken(text="أحمد", box=Box(x0=0.35, y0=0.086, x1=0.50, y1=0.106)),
            PositionedToken(text="المدينة:", box=Box(x0=0.72, y0=0.200, x1=0.88, y1=0.220)),
            PositionedToken(text="عمان", box=Box(x0=0.35, y0=0.186, x1=0.50, y1=0.206)),
            PositionedToken(text="التاريخ:", box=Box(x0=0.72, y0=0.300, x1=0.88, y1=0.320)),
            PositionedToken(text="2025", box=Box(x0=0.35, y0=0.286, x1=0.50, y1=0.306)),
        ],
    )
    assert _detect_page_rotation(rtl_tilted) == 0


def test_rtl_left_adjacent_standalone_colon_helper() -> None:
    from laceleaf_tools.pdfs._form_matcher import _is_adjacent_colon

    word = PositionedToken(text="التاريخ", box=Box(x0=0.70, y0=0.10, x1=0.85, y1=0.125))
    left_colon = PositionedToken(text=":", box=Box(x0=0.68, y0=0.10, x1=0.695, y1=0.125))
    assert _is_adjacent_colon(word, left_colon) is True


def test_normalize_ocr_orientations_keeps_upright_rtl_and_unrotates_180_rtl() -> None:
    tokens = _rtl_multiline_tokens(_RTL_SAMPLES[0][1])
    upright_doc = PositionedDocument(source_fingerprint="rtl-0", pages=[_rotated_page(tokens, 0)])
    norm_upright, rots_upright = _normalize_ocr_orientations(upright_doc, {1})
    assert rots_upright == {}
    assert norm_upright == upright_doc

    rot180_doc = PositionedDocument(source_fingerprint="rtl-180", pages=[_rotated_page(tokens, 180)])
    norm_180, rots_180 = _normalize_ocr_orientations(rot180_doc, {1})
    assert rots_180 == {1: 180}
    for got, exp in zip(norm_180.pages[0].tokens, tokens, strict=True):
        assert got.text == exp.text
        assert (got.box.x0, got.box.y0, got.box.x1, got.box.y1) == pytest.approx(
            (exp.box.x0, exp.box.y0, exp.box.x1, exp.box.y1),
            abs=1e-6,
        )


@pytest.mark.parametrize(
    ("ref_label_tokens", "target_label_tokens", "expected_norm"),
    [
        (["दिनांक:"], ["दिनांक:"], "दिनांक"),
        (["कुल", "राशि:"], ["कुल", "राशि:"], "कुलराशि"),
        (["วันที่:"], ["วันที่:"], "วันที่"),
        (["วันที่", "ออก:"], ["วันที่", "ออก:"], "วันที่ออก"),
        (["التّاريخ:"], ["التّاريخ:"], "التّاريخ"),
        (["Cafe\u0301:"], ["Caf\u00e9:"], "caf\u00e9"),
        (["備考："], ["備考："], "備考"),
        (["備考："], ["備考:"], "備考"),
        (["ホ\u3099タン："], ["ボタン："], "ボタン"),
        (["氏\u3000名："], ["氏名："], "氏名"),
        (["کد\u200cملی:"], ["کد\u200cملی:"], "کد\u200cملی"),
    ],
)
def test_combining_marks_and_fullwidth_colon_boundary_anchors(
    ref_label_tokens: list[str],
    target_label_tokens: list[str],
    expected_norm: str,
) -> None:
    def _place_label(words: list[str], y: float) -> list[PositionedToken]:
        if len(words) == 1:
            return [_token(words[0], y=y, x0=0.10, x1=0.28)]
        return [
            _token(words[0], y=y, x0=0.10, x1=0.20),
            _token(words[1], y=y, x0=0.21, x1=0.31),
        ]

    item = ExtractionField(
        id="Description",
        name="Description",
        key=_region(0.10),
        value=_region(0.14, x0=0.10, x1=0.80, height=0.03),
    )
    tpl = ExtractionTemplate(
        reference_blob_id="blob-ref",
        reference_fingerprint="reference",
        fields=[item],
        expand_values=True,
    )
    reference = _document(
        [
            _token("Description", y=0.10),
            _token("short", y=0.14),
            *_place_label(ref_label_tokens, y=0.30),
        ]
    )
    compiled = compile_template(tpl, reference)
    assert compiled.fields[0].bottom is not None
    assert compiled.fields[0].bottom.text == expected_norm
    assert compiled.fields[0].bottom.requires_colon is True

    target = _document(
        [
            _token("Description", y=0.10),
            _token("one", y=0.14),
            _token("two", y=0.30),
            *_place_label(target_label_tokens, y=0.42),
            _token("after", y=0.50),
        ]
    )
    cell = extract_document(compiled, target).records[0].cells["Description"]
    assert cell.text == "one\ntwo"
    assert cell.regions[0].box.y1 == pytest.approx(0.42)


def test_fullwidth_colon_boundary_does_not_match_plain_word() -> None:
    item = ExtractionField(
        id="Description",
        name="Description",
        key=_region(0.10),
        value=_region(0.14, x0=0.10, x1=0.80, height=0.03),
    )
    tpl = ExtractionTemplate(
        reference_blob_id="blob-ref",
        reference_fingerprint="reference",
        fields=[item],
        expand_values=True,
    )
    reference = _document([_token("Description", 0.10), _token("short", 0.14), _token("備考：", 0.30)])
    target = _document(
        [
            _token("Description", 0.10),
            _token("first", 0.14),
            _token("備考", 0.22),
            _token("last", 0.30),
            _token("備考：", 0.42),
        ]
    )
    cell = extract_document(compile_template(tpl, reference), target).records[0].cells["Description"]
    assert cell.text == "first\n備考\nlast"
    assert cell.regions[0].box.y1 == pytest.approx(0.42)


def test_standalone_colon_tokens_in_keys_and_boundaries() -> None:
    # 1. Annotated key enclosing split ["氏名", "："] compiles and matches merged, bare, ASCII-colon, and split targets.
    key_field = ExtractionField(
        id="name",
        name="name",
        key=_region(0.09, x0=0.09, x1=0.25, height=0.04),
        value=_region(0.09, x0=0.34, x1=0.55, height=0.04),
    )
    key_tpl = ExtractionTemplate(
        reference_blob_id="blob-ref",
        reference_fingerprint="reference",
        fields=[key_field],
    )
    key_ref = _document(
        [
            _token("氏名", y=0.10, x0=0.10, x1=0.20),
            _token("：", y=0.10, x0=0.21, x1=0.23),
            _token("山田", y=0.10, x0=0.35, x1=0.50),
        ]
    )
    compiled_key = compile_template(key_tpl, key_ref)

    for target_tokens, expected in [
        ([_token("氏名：", y=0.10, x0=0.10, x1=0.22), _token("佐藤", y=0.10, x0=0.35, x1=0.50)], "佐藤"),
        ([_token("氏名", y=0.10, x0=0.10, x1=0.20), _token("鈴木", y=0.10, x0=0.35, x1=0.50)], "鈴木"),
        (
            [
                _token("氏名", y=0.10, x0=0.10, x1=0.20),
                _token("：", y=0.10, x0=0.21, x1=0.23),
                _token("高橋", y=0.10, x0=0.35, x1=0.50),
            ],
            "高橋",
        ),
        ([_token("氏名:", y=0.10, x0=0.10, x1=0.22), _token("田中", y=0.10, x0=0.35, x1=0.50)], "田中"),
    ]:
        cell = extract_document(compiled_key, _document(target_tokens)).records[0].cells["name"]
        assert cell.text == expected

    # 2. Unselected boundary with split ["備考", "："] learns boundary anchor and stops on split or merged colon, not bare word.
    desc_field = ExtractionField(
        id="Description",
        name="Description",
        key=_region(0.10),
        value=_region(0.14, x0=0.10, x1=0.80, height=0.03),
    )
    desc_tpl = ExtractionTemplate(
        reference_blob_id="blob-ref",
        reference_fingerprint="reference",
        fields=[desc_field],
        expand_values=True,
    )
    desc_ref = _document(
        [
            _token("Description", y=0.10),
            _token("short", y=0.14),
            _token("備考", y=0.30, x0=0.10, x1=0.20),
            _token("：", y=0.30, x0=0.21, x1=0.23),
        ]
    )
    compiled_desc = compile_template(desc_tpl, desc_ref)
    assert compiled_desc.fields[0].bottom is not None
    assert compiled_desc.fields[0].bottom.text == "備考"
    assert compiled_desc.fields[0].bottom.requires_colon is True

    split_target = _document(
        [
            _token("Description", y=0.10),
            _token("one", y=0.14),
            _token("備考", y=0.22, x0=0.10, x1=0.20),
            _token("two", y=0.30),
            _token("備考", y=0.42, x0=0.10, x1=0.20),
            _token("：", y=0.42, x0=0.21, x1=0.23),
            _token("after", y=0.50),
        ]
    )
    cell_split = extract_document(compiled_desc, split_target).records[0].cells["Description"]
    assert cell_split.text == "one\n備考\ntwo"
    assert cell_split.regions[0].box.y1 == pytest.approx(0.42)

    merged_target = _document(
        [
            _token("Description", y=0.10),
            _token("one", y=0.14),
            _token("two", y=0.30),
            _token("備考：", y=0.42, x0=0.10, x1=0.22),
            _token("after", y=0.50),
        ]
    )
    cell_merged = extract_document(compiled_desc, merged_target).records[0].cells["Description"]
    assert cell_merged.text == "one\ntwo"
    assert cell_merged.regions[0].box.y1 == pytest.approx(0.42)


@pytest.mark.parametrize(
    ("example_key", "target_key", "matches"),
    [
        ("氏名：", "氏名", True),
        ("氏名：", "氏名:", True),
        ("氏名", "氏名：", True),
        ("Caf\u00e9：", "Cafe\u0301:", True),
        ("ホ\u3099タン：", "ボタン", True),
        ("दिनांक:", "दिनांक：", True),
        ("วันที่:", "วันที่", True),
        ("التّاريخ:", "التّاريخ", True),
        ("दिन:", "दीन:", False),
    ],
)
def test_multilingual_key_matching_nfc_nfd_and_colons(
    example_key: str,
    target_key: str,
    matches: bool,
) -> None:
    item = ExtractionField(
        id="val",
        name="val",
        key=_region(0.10),
        value=_region(0.10, x0=0.35, x1=0.60),
    )
    tpl = ExtractionTemplate(
        reference_blob_id="blob-ref",
        reference_fingerprint="reference",
        fields=[item],
    )
    compiled = compile_template(tpl, _document([_token(example_key, 0.10), _token("12", 0.10, x0=0.36)]))
    result = extract_document(compiled, _document([_token(target_key, 0.25), _token("34", 0.25, x0=0.36)]))
    if matches:
        assert result.outcome == "extracted"
        assert result.records[0].cells["val"].text == "34"
    else:
        assert result.outcome == "zero_records"
        assert result.records == []


def test_forms_api_fullwidth_colon_and_combining_marks_end_to_end() -> None:
    exemplar = _document(
        [
            _token("氏名：", y=0.10, x0=0.10, x1=0.22),
            _token("山田太郎", y=0.10, x0=0.35, x1=0.55),
            _token("備考：", y=0.20, x0=0.10, x1=0.22),
            _token("初期メモ", y=0.24, x0=0.10, x1=0.30),
            _token("दिनांक:", y=0.34, x0=0.10, x1=0.26),
        ],
        fingerprint="ex-fp",
    )
    tpl = build_form_template(
        exemplar,
        [
            FormField("name", (0.33, 0.09, 0.60, 0.14), key=(0.08, 0.09, 0.25, 0.14)),
            FormField("notes", (0.08, 0.23, 0.70, 0.28), key=(0.08, 0.19, 0.25, 0.23)),
        ],
        expand_values=True,
    )
    target = _document(
        [
            _token("氏名", y=0.12, x0=0.10, x1=0.20),
            _token("佐藤花子", y=0.12, x0=0.35, x1=0.55),
            _token("備考:", y=0.22, x0=0.10, x1=0.22),
            _token("一行目", y=0.26, x0=0.10, x1=0.30),
            _token("二行目", y=0.36, x0=0.10, x1=0.30),
            _token("दिनांक：", y=0.46, x0=0.10, x1=0.26),
            _token("2025-01-01", y=0.52, x0=0.10, x1=0.30),
        ],
        fingerprint="target-fp",
    )
    res = inspect_form(tpl, target)
    assert res.outcome == "extracted"
    assert res.records[0].cells["name"].text == "佐藤花子"
    assert res.records[0].cells["notes"].text == "一行目\n二行目"
    assert res.records[0].cells["notes"].regions[0].box.y1 == pytest.approx(0.46)


def test_rtl_reference_standalone_left_colon_compiles_boundary_anchors() -> None:
    desc_field = ExtractionField(
        id="Description",
        name="Description",
        key=_region(0.10, x0=0.70, x1=0.88),
        value=_region(0.14, x0=0.10, x1=0.88, height=0.03),
    )
    desc_tpl = ExtractionTemplate(
        reference_blob_id="blob-ref",
        reference_fingerprint="reference",
        fields=[desc_field],
        expand_values=True,
    )

    # 1. Single-word RTL boundary with standalone left-side colon ["التاريخ", ":"].
    ref_single = _document(
        [
            _token("الوصف", y=0.10, x0=0.72, x1=0.86),
            _token("ملاحظة", y=0.14, x0=0.60, x1=0.86),
            _token("التاريخ", y=0.30, x0=0.72, x1=0.86),
            _token(":", y=0.30, x0=0.70, x1=0.715),
        ]
    )
    compiled_single = compile_template(desc_tpl, ref_single)
    assert compiled_single.fields[0].bottom is not None
    assert compiled_single.fields[0].bottom.text == "التاريخ"
    assert compiled_single.fields[0].bottom.requires_colon is True

    target_single = _document(
        [
            _token("الوصف", y=0.10, x0=0.72, x1=0.86),
            _token("سطر١", y=0.14, x0=0.60, x1=0.86),
            _token("التاريخ", y=0.22, x0=0.72, x1=0.86),  # bare word without colon must not stop value
            _token("سطر٢", y=0.30, x0=0.60, x1=0.86),
            _token("التاريخ", y=0.42, x0=0.72, x1=0.86),
            _token(":", y=0.42, x0=0.70, x1=0.715),
            _token("بعد", y=0.50, x0=0.60, x1=0.86),
        ]
    )
    cell_single = extract_document(compiled_single, target_single).records[0].cells["Description"]
    assert cell_single.text == "سطر١\nالتاريخ\nسطر٢"
    assert cell_single.regions[0].box.y1 == pytest.approx(0.42)

    # 2. Multi-word RTL boundary with standalone left-side colon ["تاريخ", "الفاتورة", ":"].
    ref_multi = _document(
        [
            _token("الوصف", y=0.10, x0=0.72, x1=0.86),
            _token("ملاحظة", y=0.14, x0=0.60, x1=0.86),
            _token("تاريخ", y=0.30, x0=0.80, x1=0.88),
            _token("الفاتورة", y=0.30, x0=0.70, x1=0.79),
            _token(":", y=0.30, x0=0.68, x1=0.695),
        ]
    )
    compiled_multi = compile_template(desc_tpl, ref_multi)
    assert compiled_multi.fields[0].bottom is not None
    assert compiled_multi.fields[0].bottom.text == "تاريخالفاتورة"
    assert compiled_multi.fields[0].bottom.requires_colon is True

    target_multi = _document(
        [
            _token("الوصف", y=0.10, x0=0.72, x1=0.86),
            _token("سطر١", y=0.14, x0=0.60, x1=0.86),
            _token("تاريخ", y=0.42, x0=0.80, x1=0.88),
            _token("الفاتورة:", y=0.42, x0=0.68, x1=0.79),
            _token("بعد", y=0.50, x0=0.60, x1=0.86),
        ]
    )
    cell_multi = extract_document(compiled_multi, target_multi).records[0].cells["Description"]
    assert cell_multi.text == "سطر١"
    assert cell_multi.regions[0].box.y1 == pytest.approx(0.42)


def test_compile_field_anchors_trims_edge_punctuation_and_keeps_punct_only_keys() -> None:
    # Leading & trailing standalone punctuation tokens are trimmed in O(K), tightening anchor box to core word.
    field_a = ExtractionField(
        id="label",
        name="label",
        key=_region(0.09, x0=0.05, x1=0.35, height=0.04),
        value=_region(0.09, x0=0.40, x1=0.60, height=0.04),
    )
    tpl_a = ExtractionTemplate(reference_blob_id="b", reference_fingerprint="reference", fields=[field_a])
    ref_a = _document(
        [
            _token("-", y=0.10, x0=0.06, x1=0.08),
            _token("氏名", y=0.10, x0=0.10, x1=0.20),
            _token("：", y=0.10, x0=0.21, x1=0.23),
            _token("山田", y=0.10, x0=0.42, x1=0.55),
        ]
    )
    compiled_a = compile_template(tpl_a, ref_a)
    assert compiled_a.fields[0].anchor is not None
    assert compiled_a.fields[0].anchor.text == "氏名"
    assert compiled_a.fields[0].anchor.region.box.x0 == pytest.approx(0.10)
    assert compiled_a.fields[0].anchor.region.box.x1 == pytest.approx(0.20)

    # Punctuation-only keys keep all punctuation tokens so anchor text stays non-empty and matchable.
    field_p = ExtractionField(
        id="sep",
        name="sep",
        key=_region(0.09, x0=0.05, x1=0.30, height=0.04),
        value=_region(0.09, x0=0.40, x1=0.60, height=0.04),
    )
    tpl_p = ExtractionTemplate(reference_blob_id="b", reference_fingerprint="reference", fields=[field_p])
    ref_p = _document(
        [
            _token("---", y=0.10, x0=0.08, x1=0.15),
            _token(":", y=0.10, x0=0.16, x1=0.18),
            _token("val", y=0.10, x0=0.42, x1=0.55),
        ]
    )
    compiled_p = compile_template(tpl_p, ref_p)
    assert compiled_p.fields[0].anchor is not None
    assert compiled_p.fields[0].anchor.text == "---:"
    assert compiled_p.fields[0].anchor.region.box.x0 == pytest.approx(0.08)
    assert compiled_p.fields[0].anchor.region.box.x1 == pytest.approx(0.18)


def test_normalize_ocr_orientations_respects_explicit_rotation_hint() -> None:
    # Single-word sparse page where heuristic cannot distinguish 0 vs 180; explicit rotation=180 wins.
    tok = PositionedToken(text="X", box=Box(x0=0.10, y0=0.10, x1=0.20, y1=0.15))
    doc = PositionedDocument(
        source_fingerprint="sparse",
        pages=[PositionedPage(page=1, width=600.0, height=800.0, tokens=[tok])],
    )
    norm, rots = _normalize_ocr_orientations(doc, {1}, explicit_rotations={1: 180})
    assert rots == {1: 180}
    assert norm.pages[0].tokens[0].box.x0 == pytest.approx(0.80)
    assert norm.pages[0].tokens[0].box.y0 == pytest.approx(0.85)
