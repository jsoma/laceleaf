"""`page.cite(spans=[...])`: one citation over several pieces of a PDF page's text, such as a phrase that wraps
from one printed line into the next past a margin line number."""
from pathlib import Path

import pytest
from conftest import pdf_bytes

import laceleaf
from laceleaf.errors import LaceleafError

EPS = 1e-9
# Text order puts the margin number "23" between the two halves, as PDFium does on Georgia bills:
# "exemption for (name of the political\n23 subdivision). All"
WRAPPED = (
    b"BT /F1 12 Tf 300 720 Td (exemption for \\(name of the political) Tj ET "
    b"BT /F1 10 Tf 40 706 Td (23) Tj ET "
    b"BT /F1 12 Tf 100 706 Td (subdivision\\). All) Tj ET"
)
PHRASE = "(name of the political subdivision)"


def wrapped_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "wrapped.pdf"
    path.write_bytes(pdf_bytes([WRAPPED]))
    return path


def pieces(text: str) -> list[tuple[int, int]]:
    first = text.index("(name")
    first_end = text.index("political") + len("political")
    second = text.index("subdivision")
    return [(first, first_end), (second, second + len("subdivision)"))]


def overlaps(a: laceleaf.Box, b: laceleaf.Box) -> bool:
    return a.x0 < b.x1 - EPS and b.x0 < a.x1 - EPS and a.y0 < b.y1 - EPS and b.y0 < a.y1 - EPS


def inside(inner: laceleaf.Box, outer: laceleaf.Box) -> bool:
    return (
        outer.x0 - EPS <= inner.x0 and inner.x1 <= outer.x1 + EPS
        and outer.y0 - EPS <= inner.y0 and inner.y1 <= outer.y1 + EPS
    )


def run_wrapped(b: laceleaf.Bucket, tmp_path: Path) -> dict[str, object]:
    """Cite the wrapped phrase both ways in a tool, store the multi-piece citation in layer `spans`."""
    b.add_files("bills", [wrapped_pdf(tmp_path)])
    seen: dict[str, object] = {}

    @laceleaf.tool(columns={"text": str})
    def spans(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        text = page.text()
        parts = pieces(text)
        single = page.cite(start=parts[0][0], end=parts[-1][1])
        multi = page.cite(spans=parts)
        seen.update(
            text=text, parts=parts, chars=page.chars(),
            single=(single.quote, single.highlights()), multi=(multi.quote, multi.highlights(), multi.ref),
        )
        yield {"text": multi.quote, "cite": multi}

    b.run(spans, over=b.pages("bills"), into="spans", strict=True)
    return seen


def test_wrapped_span_quote_and_highlights_skip_the_margin_number(b, tmp_path):
    seen = run_wrapped(b, tmp_path)
    text, chars = seen["text"], seen["chars"]
    assert text == "exemption for (name of the political\n23 subdivision). All"
    margin = text.index("23")
    margin_boxes = [c.box for c in chars if margin <= c.offset < margin + 2]
    assert len(margin_boxes) == 2

    # One contiguous range picks up the line break and the margin number, in its quote and its boxes.
    single_quote, single_boxes = seen["single"]
    assert single_quote == "(name of the political\n23 subdivision)"
    assert any(overlaps(m, h) for m in margin_boxes for h in single_boxes)

    quote, boxes, ref = seen["multi"]
    assert quote == PHRASE
    assert boxes
    assert not any(overlaps(m, h) for m in margin_boxes for h in boxes)
    for start, end in seen["parts"]:
        for c in chars:
            if start <= c.offset < end:
                assert any(inside(c.box, h) for h in boxes), (c, boxes)
    (s1, e1), (s2, e2) = seen["parts"]
    assert ref.endswith(f"#{s1}-{e1},{s2}-{e2}")


def test_multi_piece_citation_round_trips(b, tmp_path):
    seen = run_wrapped(b, tmp_path)
    quote, boxes, ref = seen["multi"]
    parts = tuple(seen["parts"])

    def check(cite: laceleaf.Citation) -> None:
        assert isinstance(cite, laceleaf.Citation)
        assert cite.ref == ref and cite.quote == quote and cite.page == 1
        assert cite.location.spans == parts
        assert (cite.start, cite.end) == (parts[0][0], parts[-1][1])
        assert cite.highlights() == boxes

    (row,) = b["spans"].rows()
    check(row["cite"][0])
    (stored,) = b.sql("SELECT cite FROM spans").fetchall()[0]
    assert stored == [ref]
    check(b.read(ref))
    assert len(b["spans"].citations()) == 1

    view = b.read(ref).show()
    assert PHRASE in str(view)
    assert "data:image/png;base64," in view.html
    assert b.read(ref).page_image().exists()

    b.snapshot("before")
    with laceleaf.open(b.path, snapshot="before") as old:
        check(old.read(ref))
        (old_row,) = old["spans"].rows()
        check(old_row["cite"][0])

    url = (tmp_path / "published").as_uri()
    b.publish(url)
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        check(copy.read(ref))


def test_row_citation_inside_a_multi_piece_quote_highlights_only_its_words(b, tmp_path):
    seen = run_wrapped(b, tmp_path)
    chars, text = seen["chars"], seen["text"]
    margin = text.index("23")
    margin_boxes = [c.box for c in chars if margin <= c.offset < margin + 2]

    @laceleaf.tool(columns={"n": int})
    def words(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        yield {"n": 1, "cite": row.cite("political subdivision", field="text")}

    b.run(words, over="spans", into="words", strict=True)
    (cite,) = b["words"].citations()
    boxes = cite.highlights()
    assert boxes
    assert not any(overlaps(m, h) for m in margin_boxes for h in boxes)
    wanted = [(text.index("political"), text.index("political") + 9), (text.index("subdivision"), text.index("subdivision") + 11)]
    for start, end in wanted:
        for c in chars:
            if start <= c.offset < end:
                assert any(inside(c.box, h) for h in boxes), (c, boxes)
    paren = text.index("(name")
    assert not any(inside(c.box, h) for c in chars if c.offset == paren for h in boxes)


def test_single_range_citation_is_unchanged(b, tmp_path):
    b.add_files("bills", [wrapped_pdf(tmp_path)])
    seen: dict[str, object] = {}

    @laceleaf.tool(columns={"n": int})
    def one(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        start = page.text().index("subdivision")
        plain = page.cite(start=start, end=start + 11)
        listed = page.cite(spans=[(start, start + 11)])
        seen.update(plain=plain, listed=listed, start=start, hl=(plain.highlights(), listed.highlights()))
        yield {"n": 1, "cite": plain}

    b.run(one, over=b.pages("bills"), into="one", strict=True)
    plain, listed, start = seen["plain"], seen["listed"], seen["start"]
    assert listed == plain
    assert plain.ref.endswith(f"#{start}-{start + 11}")
    assert plain.quote == "subdivision"
    assert plain.location == laceleaf.TextSpan(start, start + 11, page=1)
    assert plain.location.spans is None
    assert plain.record()[5] == f'{{"end":{start + 11},"field":null,"page":1,"start":{start}}}'
    assert seen["hl"][0] == seen["hl"][1] and len(seen["hl"][0]) == 1
    assert b.read(plain.ref).quote == "subdivision"


@pytest.mark.parametrize(
    ("spans", "message"),
    [
        ([], "at least one"),
        ([(5, 10), (8, 14)], "overlap"),
        ([(20, 25), (5, 10)], "order"),
        ([(5, 10), (10, 14)], "touch"),
        ([(5, 10), (12, 10_000)], "inside the text"),
        ([(-1, 3), (5, 8)], "inside the text"),
        ([(5, 5), (7, 9)], "empty"),
        ([(5, 10, 12)], "pairs"),
        ([(5.0, 10)], "whole-number"),
        ("5-10", "pairs"),
    ],
)
def test_invalid_pieces_raise(b, tmp_path, spans, message):
    b.add_files("bills", [wrapped_pdf(tmp_path)])
    errors: list[BaseException] = []

    @laceleaf.tool(columns={"n": int})
    def bad(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        try:
            page.cite(spans=spans)
        except LaceleafError as exc:
            errors.append(exc)
        yield {"n": 1, "cite": page.cite()}

    b.run(bad, over=b.pages("bills"), into="bad", strict=True)
    (exc,) = errors
    assert exc.code == "citation_mismatch"
    assert message in str(exc)


def test_spans_do_not_combine_with_other_span_arguments(b, tmp_path):
    b.add_files("bills", [wrapped_pdf(tmp_path)])
    errors: list[BaseException] = []

    @laceleaf.tool(columns={"n": int})
    def mixed(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        parts = pieces(page.text())
        for kwargs in ({"start": 0, "end": 3}, {"at": 0}, {"bbox": (0.1, 0.1, 0.2, 0.2)}):
            try:
                page.cite(spans=parts, **kwargs)
            except LaceleafError as exc:
                errors.append(exc)
        try:
            page.cite("wrong quote", spans=parts)
        except LaceleafError as exc:
            errors.append(exc)
        yield {"n": 1, "cite": page.cite(PHRASE.replace(" subdivision", "\n23 subdivision"))}

    b.run(mixed, over=b.pages("bills"), into="mixed", strict=True)
    assert len(errors) == 4
    assert all(e.code == "citation_mismatch" for e in errors)
    assert "wrong quote" in str(errors[-1])


def test_file_cite_takes_spans_with_page(b, tmp_path):
    b.add_files("bills", [wrapped_pdf(tmp_path)])
    seen: dict[str, object] = {}

    @laceleaf.tool(columns={"n": int})
    def whole(file: laceleaf.File):  # type: ignore[no-untyped-def]
        parts = pieces(file.text(page=1))
        cite = file.cite(page=1, spans=parts, quote=PHRASE)
        seen["cite"] = cite
        yield {"n": 1, "cite": cite}

    b.run(whole, over="bills", into="whole", strict=True)
    cite = seen["cite"]
    assert cite.quote == PHRASE and cite.page == 1
    assert b.read(cite.ref).quote == PHRASE


def derived_row_cite(b, tmp_path, make):  # type: ignore[no-untyped-def]
    """Store the multi-piece page citation in `spans`, then cite `make(row, text)` from each `spans` row."""
    seen = run_wrapped(b, tmp_path)

    @laceleaf.tool(columns={"n": int})
    def sub(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        yield {"n": 1, "cite": make(row, row["text"])}

    b.run(sub, over="spans", into="sub", strict=True)
    (cite,) = b["sub"].citations()
    return seen, cite


def char_ranges(seen, *words):  # type: ignore[no-untyped-def]
    text = seen["text"]
    return [(text.index(w), text.index(w) + len(w)) for w in words]


def boxes_of(seen, ranges):  # type: ignore[no-untyped-def]
    return [c.box for c in seen["chars"] if any(s <= c.offset < e for s, e in ranges)]


@pytest.mark.parametrize("how", ["location", "spans"])
def test_multi_piece_row_citation_over_a_page_quote_skips_what_it_skipped(b, tmp_path, how):
    def make(row, text):  # type: ignore[no-untyped-def]
        name = (text.index("name"), text.index("name") + 4)
        sub = (text.index("subdivision"), text.index("subdivision") + 11)
        if how == "location":
            loc = laceleaf.TextSpan(name[0], sub[1], field="text", spans=(name, sub))
            return row.cite(location=loc, quote="name subdivision")
        return row.cite(field="text", spans=[name, sub])

    seen, cite = derived_row_cite(b, tmp_path, make)
    assert cite.quote == "name subdivision"
    boxes = cite.highlights()
    assert boxes
    for box in boxes_of(seen, char_ranges(seen, "name", "subdivision")):
        assert any(inside(box, h) for h in boxes), (box, boxes)
    for box in boxes_of(seen, char_ranges(seen, "political", "(", "23", "of the")):
        assert not any(overlaps(box, h) for h in boxes), (box, boxes)


def test_contiguous_row_citation_over_a_page_quote_is_unchanged(b, tmp_path):
    seen, cite = derived_row_cite(b, tmp_path, lambda row, _text: row.cite("political", field="text"))
    assert cite.quote == "political"
    (box,) = cite.highlights()
    for c in boxes_of(seen, char_ranges(seen, "political")):
        assert inside(c, box)
    assert not any(overlaps(c, box) for c in boxes_of(seen, char_ranges(seen, "the", "subdivision")))


def _ocr_engine(_image):  # type: ignore[no-untyped-def]
    return [
        {"text": "for (name of the political", "x0": 0.5, "y0": 0.10, "x1": 0.9, "y1": 0.15},
        {"text": "23", "x0": 0.05, "y0": 0.20, "x1": 0.08, "y1": 0.25},
        {"text": "subdivision). All", "x0": 0.15, "y0": 0.20, "x1": 0.5, "y1": 0.25},
    ]


@pytest.mark.parametrize("how", ["location", "spans"])
def test_multi_piece_citation_over_ocr_lines_boxes_each_piece(b, tmp_path, how):
    from conftest import make_pdf

    import laceleaf_tools

    b.add_files("scans", [make_pdf(tmp_path / "scan.pdf", [""])])
    laceleaf_tools.register_ocr_engine("wrapped_ocr", _ocr_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="wrapped_ocr"), into="page_text", strict=True)
    finally:
        laceleaf_tools.unregister_ocr_engine("wrapped_ocr")

    @laceleaf.tool(columns={"n": int})
    def find(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        text = row["text"]
        first = (text.index("(name"), text.index("political") + 9)
        second = (text.index("subdivision"), text.index("subdivision") + 12)
        if how == "location":
            loc = laceleaf.TextSpan(first[0], second[1], field="text", spans=(first, second))
            yield {"n": 1, "cite": row.cite(location=loc, quote=PHRASE)}
        else:
            yield {"n": 1, "cite": row.cite(field="text", spans=[first, second])}

    b.run(find, over="page_text", into="found", strict=True)
    (cite,) = b["found"].citations()
    assert cite.quote == PHRASE
    rects = [tuple(round(v, 6) for v in box.rect) for box in cite.highlights()]
    assert rects == [(0.5, 0.1, 0.9, 0.15), (0.15, 0.2, 0.5, 0.25)]


def test_pieces_on_one_ocr_line_with_words_between_get_no_line_box(b, tmp_path):
    from conftest import make_pdf

    import laceleaf_tools

    b.add_files("scans", [make_pdf(tmp_path / "scan.pdf", [""])])
    laceleaf_tools.register_ocr_engine("wrapped_ocr", _ocr_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="wrapped_ocr"), into="page_text", strict=True)
    finally:
        laceleaf_tools.unregister_ocr_engine("wrapped_ocr")

    @laceleaf.tool(columns={"n": int})
    def find(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        text = row["text"]
        name, pol = text.index("name"), text.index("political")
        yield {"n": 1, "cite": row.cite(field="text", spans=[(name, name + 4), (pol, pol + 9)])}

    b.run(find, over="page_text", into="found", strict=True)
    (cite,) = b["found"].citations()
    assert cite.quote == "name political"
    # Line 0's box would also cover the skipped "of the", so the citation draws nothing rather than that.
    assert cite.highlights() == ()


def test_pieces_on_two_ocr_lines_that_skip_words_on_a_painted_line_get_no_boxes(b, tmp_path):
    from conftest import make_pdf

    import laceleaf_tools

    b.add_files("scans", [make_pdf(tmp_path / "scan.pdf", [""])])
    laceleaf_tools.register_ocr_engine("wrapped_ocr", _ocr_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="wrapped_ocr"), into="page_text", strict=True)
    finally:
        laceleaf_tools.unregister_ocr_engine("wrapped_ocr")

    @laceleaf.tool(columns={"n": int})
    def find(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        text = row["text"]
        name, sub = text.index("name"), text.index("subdivision")
        yield {"n": 1, "cite": row.cite(field="text", spans=[(name, name + 4), (sub, sub + 11)])}

    b.run(find, over="page_text", into="found", strict=True)
    (cite,) = b["found"].citations()
    assert cite.quote == "name subdivision"
    # Line 0's box would also cover the skipped "of the political", so the citation draws nothing.
    assert cite.highlights() == ()
