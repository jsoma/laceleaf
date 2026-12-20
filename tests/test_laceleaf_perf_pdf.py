"""Regression, parity, and isolation tests for Laceleaf PDF/validation optimizations (P2, P3, P5a, P5b)."""
from __future__ import annotations

import decimal
import math
import threading
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf, pdf_bytes
from pydantic import ValidationError

import laceleaf
from laceleaf.core.spec import _check_nested_utf8, coerce_for
from laceleaf.errors import LaceleafError
from laceleaf.media.byte_facts import BYTE_FACTS
from laceleaf.pdfs.words import extract_page_embedded_words
from laceleaf.pipeline import results as results_mod
from laceleaf.pipeline.engine import _Pending
from laceleaf.pipeline.plan import RunOptions, build_spec
from laceleaf.pipeline.unit_build import _file, build_unit
from laceleaf.schema import LINES_COLUMN_TYPE, arrow_to_duck
from laceleaf.units.locations import _normalize_with_map, find_normalized_spans, find_quote_spans
from laceleaf_tools.pdfs import _pdf as _ocr_pdf
from laceleaf_tools.pdfs import forms as forms_mod

_OGE_PDF_DIR = Path(os.environ.get("LACELEAF_OGE_PDF_DIR") or "/nonexistent/oge-pdfs")
_OGE_PDFS: tuple[Path, ...] = (
    _OGE_PDF_DIR / "candeubadam-2025-annual-oge-278e-oge-certified.pdf",
    _OGE_PDF_DIR / "starks-geoffrey-278e.pdf",
)


def _reference_arrow_lines(value: object) -> Any:
    """Reference generic Arrow coercer for `LINES_COLUMN_TYPE`."""
    _check_nested_utf8(value)
    try:
        arr = pa.array([value], type=LINES_COLUMN_TYPE)
    except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
        raise TypeError(str(exc)) from None
    return arr[0].as_py()


def _same_lines_value(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_lines_value(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return list(a.keys()) == list(b.keys()) and all(_same_lines_value(a[k], b[k]) for k in a)
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return bool(a == b)


# ---- P2: Bounded LRU cache on _normalize_with_map ------------------------------------------------------------


def test_normalize_with_map_lru_cache_hit_bounds_and_immutability() -> None:
    _normalize_with_map.cache_clear()
    sample = "“First\u2014line”\n\ncon-\ntinued \ufb01ling"

    res1 = _normalize_with_map(sample, join_line_hyphens=False, case_sensitive=True)
    info1 = _normalize_with_map.cache_info()
    assert info1.misses == 1 and info1.hits == 0 and info1.maxsize == 16

    res2 = _normalize_with_map(sample, join_line_hyphens=False, case_sensitive=True)
    info2 = _normalize_with_map.cache_info()
    assert info2.hits == 1 and info2.misses == 1
    assert res2 is res1

    # Returned offset maps must be immutable tuples so callers cannot poison cached entries.
    norm, starts, ends = res1
    assert isinstance(norm, str)
    assert type(starts) is tuple and type(ends) is tuple
    assert all(type(i) is int for i in starts) and all(type(i) is int for i in ends)

    # Distinct flags are distinct cache keys.
    res_joined = _normalize_with_map(sample, join_line_hyphens=True, case_sensitive=False)
    assert res_joined[0] == '"first-line" continued filing'
    assert _normalize_with_map.cache_info().misses == 2

    # Cache stays bounded at maxsize=16.
    for idx in range(40):
        _normalize_with_map(f"entry-{idx}", join_line_hyphens=False, case_sensitive=True)
    assert _normalize_with_map.cache_info().currsize == 16


def test_normalize_with_map_bypasses_large_inputs() -> None:
    _normalize_with_map.cache_clear()
    for doc_id in range(4):
        large = ("Employee   directory and correspondence. " * 2600) + f"doc-{doc_id}"
        assert len(large) > 100_000
        spans = find_normalized_spans(large, "Employee directory and correspondence.")
        assert len(spans) == 2600
    # Large texts must bypass the process-wide LRU cache (only the short quote enters the cache).
    info = _normalize_with_map.cache_info()
    assert info.currsize <= 2


def test_find_quote_spans_drifted_quotes_parity_and_cache_reuse() -> None:
    _normalize_with_map.cache_clear()
    text = (
        "The \u201cof\ufb01cial\u201d report\u2014issued on\n"
        "multi-\nline terms\u2014covers   total   spend."
    )

    spans_kept = find_normalized_spans(text, '"official" report-issued on multi-line terms-covers total spend.')
    assert len(spans_kept) == 1
    assert text[spans_kept[0][0] : spans_kept[0][1]] == text[4:]

    spans_joined = find_quote_spans(text, "multiline terms", case_sensitive=False)
    assert len(spans_joined) == 1
    assert text[spans_joined[0][0] : spans_joined[0][1]] == "multi-\nline terms"

    # Second quote search against the same text hits the cached normalized haystack.
    before = _normalize_with_map.cache_info().hits
    spans_again = find_quote_spans(text, "TOTAL SPEND", case_sensitive=False)
    after = _normalize_with_map.cache_info().hits
    assert len(spans_again) == 1
    assert text[spans_again[0][0] : spans_again[0][1]] == "total   spend"
    assert after > before


# ---- P3: Fast native PDF token loading in forms._pdf_page_tokens ---------------------------------------------


@pytest.mark.parametrize("rotate", [0, 90, 270])
def test_pdf_page_tokens_matches_read_pages_and_uses_fast_cache(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rotate: int,
) -> None:
    stream = (
        b"BT /F1 12 Tf "
        b"60 700 Td (Balance) Tj 65 0 Td (due) Tj 75 0 Td ($125.00) Tj "
        b"-140 -36 Td (Invoice) Tj 65 0 Td (total) Tj 75 0 Td ($450.00) Tj "
        b"ET"
    )
    pdf_path = tmp_path / f"native_form_{rotate}.pdf"
    pdf_path.write_bytes(pdf_bytes([stream, b""], rotate=rotate))
    b.add_files("docs", [pdf_path], root=tmp_path)

    rows = b.pages("docs").rows()
    p1 = b.pages("docs").row(rows[0]["unit_ref"])
    p2_blank = b.pages("docs").row(rows[1]["unit_ref"])

    _, expected_words = _ocr_pdf.inspect_page_for_text(p1.path, 1)
    BYTE_FACTS.clear()

    open_calls = 0
    real_open_pdf = forms_mod.open_pdf
    lock_free_group: list[bool] = []
    real_group = forms_mod._group_raw_chars_to_words

    def counted_open(path: str) -> Any:
        nonlocal open_calls
        open_calls += 1
        return real_open_pdf(path)

    def spy_group(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        acquired: list[bool] = []

        def probe() -> None:
            got = forms_mod.PDFIUM_LOCK.acquire(blocking=False)
            if got:
                forms_mod.PDFIUM_LOCK.release()
            acquired.append(got)

        t = threading.Thread(target=probe)
        t.start()
        t.join()
        lock_free_group.append(acquired[0])
        return real_group(*args, **kwargs)

    monkeypatch.setattr(forms_mod, "open_pdf", counted_open)
    monkeypatch.setattr(forms_mod, "_group_raw_chars_to_words", spy_group)

    page_doc = forms_mod._pdf_page_tokens(p1)
    assert open_calls == 1
    assert lock_free_group == [True]
    assert [
        {"text": t.text, "x0": t.box.x0, "y0": t.box.y0, "x1": t.box.x1, "y1": t.box.y1}
        for t in page_doc.tokens
    ] == expected_words

    # Warm BYTE_FACTS hit skips PDFium completely and respects output_page override.
    page_doc_warm = forms_mod._pdf_page_tokens(p1, output_page=7)
    assert open_calls == 1
    assert page_doc_warm.page == 7
    assert page_doc_warm.tokens == page_doc.tokens
    assert page_doc_warm.width == page_doc.width and page_doc_warm.height == page_doc.height

    # Fast path never populates slow PageChar/char_layout entries, while seeding text and size.
    cached_kinds = {key[6] for key in BYTE_FACTS._entries if isinstance(key, tuple) and len(key) >= 7}
    assert "form_native_tokens" in cached_kinds
    assert "text" in cached_kinds and "size" in cached_kinds
    assert "chars" not in cached_kinds and "char_layout" not in cached_kinds

    # Blank page returns empty tokens with valid dimensions.
    blank_doc = forms_mod._pdf_page_tokens(p2_blank)
    assert blank_doc.page == 2 and blank_doc.tokens == []
    assert blank_doc.width > 0.0 and blank_doc.height > 0.0

    # Out-of-range page raises Pydantic ValidationError (0x0 dimensions), matching prior behavior.
    bad_page = SimpleNamespace(path=p1.path, number=99)
    with pytest.raises(ValidationError):
        forms_mod._pdf_page_tokens(bad_page)  # type: ignore[arg-type]


@pytest.mark.parametrize("pdf_path", _OGE_PDFS, ids=lambda p: p.name)
def test_pdf_page_tokens_real_oge_278e_parity(pdf_path: Path) -> None:
    if not pdf_path.is_file():
        pytest.skip(f"fixture PDF not present: {pdf_path}")

    with forms_mod.PDFIUM_LOCK:
        page_count = len(forms_mod.open_pdf(str(pdf_path)))

    for pg in range(1, page_count + 1):
        BYTE_FACTS.clear()
        page_stub = SimpleNamespace(path=str(pdf_path), number=pg)
        fast_page = forms_mod._pdf_page_tokens(page_stub)  # type: ignore[arg-type]
        fast_words = [
            {"text": t.text, "x0": t.box.x0, "y0": t.box.y0, "x1": t.box.x1, "y1": t.box.y1}
            for t in fast_page.tokens
        ]

        # Must match read_pages's fast affine word extraction identically.
        _, rp_words = _ocr_pdf.inspect_page_for_text(str(pdf_path), pg)
        assert fast_words == rp_words

        # Must match legacy extract_page_embedded_words in dims, count, text, and <= 1 device pixel (~2e-4).
        legacy_words, lw, lh = extract_page_embedded_words(str(pdf_path), pg)
        assert (fast_page.width, fast_page.height) == (lw, lh)
        assert len(fast_words) == len(legacy_words)
        for fw, ew in zip(fast_words, legacy_words, strict=True):
            assert fw["text"] == ew["text"]
            for coord in ("x0", "y0", "x1", "y1"):
                assert abs(fw[coord] - ew[coord]) <= 2e-4


# ---- P5a: Per-RunSpec file lookup cache in unit_build._file --------------------------------------------------


def _wrap_con_spy(con: Any) -> tuple[Any, list[str]]:
    queries: list[str] = []

    class SpyCon:
        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            queries.append(sql)
            return con.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(con, name)

    return SpyCon(), queries


def test_unit_build_file_cache_single_lookup_and_spec_isolation(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "eight_pages.pdf", 8)
    b.add_files("docs", [pdf_path], root=tmp_path)

    @laceleaf.tool(columns={"p": int})
    def dummy(page: laceleaf.Page) -> dict[str, int]:
        return {"p": page.number}

    page_rows = b.pages("docs").rows()
    file_ref = b["docs"].rows()[0]["unit_ref"]
    assert len(page_rows) == 8

    spec1 = build_spec(b, dummy, RunOptions(over=b.pages("docs")))
    spec2 = build_spec(b, dummy, RunOptions(over=b.pages("docs")))
    try:
        assert spec1.source is not None and spec2.source is not None
        real_con1, real_con2 = spec1.source.con, spec2.source.con
        spec1.source.con, queries1 = _wrap_con_spy(real_con1)
        try:
            units = [build_unit(spec1, row, None) for row in page_rows]
            assert [u.number for u in units] == list(range(1, 9))
            assert len(queries1) == 1

            # Returning a shallow copy prevents caller mutation from poisoning the cache.
            prefix = page_rows[0]["unit_ref"].partition(":")[0]
            row_a, path_a = _file(spec1, prefix, file_ref, page_rows[0]["unit_ref"])
            row_a["file"] = "CORRUPTED"
            row_b, path_b = _file(spec1, prefix, file_ref, page_rows[1]["unit_ref"])
            assert row_b["file"] == "eight_pages.pdf" and path_a == path_b
            assert len(queries1) == 1

            # Missing unit_ref still raises LaceleafError("gone") without caching failure.
            with pytest.raises(LaceleafError) as missing_exc:
                _file(spec1, prefix, f"{prefix}:999999.0", f"{prefix}:999999.0")
            assert missing_exc.value.code == "gone"
        finally:
            spec1.source.con = real_con1

        # Distinct RunSpec does not share spec1's cache.
        spec2.source.con, queries2 = _wrap_con_spy(real_con2)
        try:
            build_unit(spec2, page_rows[0], None)
            build_unit(spec2, page_rows[1], None)
            assert len(queries2) == 1
        finally:
            spec2.source.con = real_con2

        # Deleting the blob file mid-run still raises LaceleafError("gone") even on cache hit.
        Path(units[0].path).unlink()
        with pytest.raises(LaceleafError) as gone_exc:
            build_unit(spec1, page_rows[2], None)
        assert gone_exc.value.code == "gone" and page_rows[2]["unit_ref"] in str(gone_exc.value)
    finally:
        if spec1.pin is not None:
            spec1.pin.close()
        if spec2.pin is not None:
            spec2.pin.close()


# ---- P5b: Fast LINES_COLUMN_TYPE coercer & validate_unit_results mutation isolation -------------------------


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("valid_floats", [{"text": "hello", "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}]),
        ("valid_ints", [{"text": "box", "x0": 0, "y0": 0, "x1": 1, "y1": 1}]),
        ("valid_unicode", [{"text": "café 日本語", "x0": 0.0, "y0": 0.1, "x1": 0.9, "y1": 1.0}]),
        ("reordered_keys", [{"y1": 0.4, "x1": 0.3, "text": "reordered", "y0": 0.2, "x0": 0.1}]),
        ("tuple_outer", ({"text": "tup", "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4},)),
        ("empty_list", []),
        ("empty_tuple", ()),
        ("neg_zero", [{"text": "z", "x0": -0.0, "y0": 0.0, "x1": 0.5, "y1": 0.5}]),
        ("max_exact_int", [{"text": "big", "x0": 1 << 53, "y0": -(1 << 53), "x1": 1, "y1": 2}]),
        ("missing_field", [{"text": "partial", "x0": 0.1, "y0": 0.2, "x1": 0.3}]),
        ("extra_field", [{"text": "extra", "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "conf": 0.99}]),
        ("none_element", [None]),
        ("none_text", [{"text": None, "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}]),
        ("none_coord", [{"text": "hi", "x0": None, "y0": 0.2, "x1": 0.3, "y1": 0.4}]),
        ("bool_coord", [{"text": "hi", "x0": True, "y0": 0.2, "x1": 0.3, "y1": 0.4}]),
        ("nan_inf_coord", [{"text": "hi", "x0": float("nan"), "y0": float("inf"), "x1": float("-inf"), "y1": 0.4}]),
        ("tuple_element", [("tup_el", 0.1, 0.2, 0.3, 0.4)]),
    ],
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_lines_coercer_valid_parity_with_arrow(label: str, value: Any) -> None:
    coercer = coerce_for(arrow_to_duck(LINES_COLUMN_TYPE))
    got = coercer(value)
    expected = _reference_arrow_lines(value)
    assert _same_lines_value(got, expected), f"{label}: {got!r} != {expected!r}"
    if isinstance(value, list):
        assert got is not value
        for item_in, item_out in zip(value, got, strict=True):
            if isinstance(item_in, dict):
                assert item_out is not item_in


@pytest.mark.parametrize(
    ("label", "value", "expected_exc"),
    [
        ("surrogate_text", [{"text": "\ud800", "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}], UnicodeEncodeError),
        ("surrogate_extra", [{"text": "ok", "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "extra": "\ud800"}], UnicodeEncodeError),
        ("str_coord", [{"text": "hi", "x0": "0.1", "y0": 0.2, "x1": 0.3, "y1": 0.4}], TypeError),
        ("decimal_coord", [{"text": "hi", "x0": decimal.Decimal("0.1"), "y0": 0.2, "x1": 0.3, "y1": 0.4}], TypeError),
        ("int_text", [{"text": 123, "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}], TypeError),
        ("inexact_int", [{"text": "hi", "x0": (1 << 53) + 1, "y0": 0.2, "x1": 0.3, "y1": 0.4}], TypeError),
        ("huge_int", [{"text": "hi", "x0": 10**400, "y0": 0.2, "x1": 0.3, "y1": 0.4}], TypeError),
        ("outer_str", "hello", TypeError),
        ("outer_dict", {"text": "hi", "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}, TypeError),
    ],
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_lines_coercer_error_parity_with_arrow(label: str, value: Any, expected_exc: type[Exception]) -> None:
    coercer = coerce_for(arrow_to_duck(LINES_COLUMN_TYPE))
    with pytest.raises(expected_exc):
        _reference_arrow_lines(value)
    with pytest.raises(expected_exc):
        coercer(value)


def test_validate_unit_results_skips_deepcopy_on_lines_and_isolates_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines_duck = arrow_to_duck(LINES_COLUMN_TYPE)
    columns = [("text", "str"), ("score", "float"), ("tags", "list[str]"), ("lines", lines_duck)]
    coercers = results_mod.result_coercers(columns)

    deepcopy_calls: list[Any] = []
    real_deepcopy = results_mod.deepcopy

    def spy_deepcopy(val: Any) -> Any:
        deepcopy_calls.append(val)
        return real_deepcopy(val)

    monkeypatch.setattr(results_mod, "deepcopy", spy_deepcopy)

    lines_in = [
        {"text": "Line 1", "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.2},
        {"text": "Line 2", "x0": 0.1, "y0": 0.3, "x1": 0.6, "y1": 0.4},
    ]
    tags_in = ["a", "b"]
    raw_record = {"text": "Line 1\nLine 2", "score": 0.95, "tags": tags_in, "lines": lines_in}
    unit = _Pending(ref="t:1.0", row={"unit_ref": "t:1.0"}, sides={}, sig="", using_sig="", carried={}, file=None)

    validated = results_mod.validate_unit_results(
        core=SimpleNamespace(bucket_id="b1"),
        unit=unit,
        raw=raw_record,
        allowed_refs_fn=lambda *_args: {"t:1.0"},
        coercers=coercers,
        output_names={"text", "score", "tags", "lines", "key", "cite"},
        cite_cols=["cite"],
        doc_cols=[],
        effective_default_cite=True,
        effective_default_key=True,
        is_selection_target=False,
    )

    # Zero deepcopy calls for immutable scalars + copying coercers (list[str], LINES_COLUMN_TYPE).
    assert deepcopy_calls == []

    # Mutating caller inputs after validation must NOT affect validated outputs.
    lines_in[0]["text"] = "MUTATED"
    lines_in[0]["x0"] = 0.99
    lines_in.append({"text": "EXTRA", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0})
    tags_in.append("MUTATED")
    raw_record["text"] = "MUTATED"

    out_row = validated.completed[0]
    assert out_row["text"] == "Line 1\nLine 2"
    assert out_row["tags"] == ["a", "b"]
    assert out_row["lines"] == [
        {"text": "Line 1", "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.2},
        {"text": "Line 2", "x0": 0.1, "y0": 0.3, "x1": 0.6, "y1": 0.4},
    ]
    assert validated.records[0].values["lines"] == out_row["lines"]


def test_end_to_end_run_with_lines_column_isolates_tool_mutations(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
    shared_lines: list[dict[str, Any]] = []

    @laceleaf.tool(columns={"lines": LINES_COLUMN_TYPE})
    def emit_lines(row: laceleaf.Row) -> dict[str, Any]:
        # Deliberately reuse and mutate a shared list across calls to prove isolation.
        shared_lines.clear()
        shared_lines.append({"text": f"row-{row['id']}", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.3})
        return {"lines": shared_lines}

    b.run(emit_lines, over="items", into="boxed")
    rows = sorted(b["boxed"].rows(), key=lambda r: r["id"])
    assert rows[0]["lines"] == [{"text": "row-1", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.3}]
    assert rows[1]["lines"] == [{"text": "row-2", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.3}]
