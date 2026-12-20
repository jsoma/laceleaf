"""`search(..., snippets=True)` gives `match_spans` for every match in the field's stored text, not only the snippet."""
from __future__ import annotations

import unicodedata

import laceleaf

FILLER = "The committee reviewed routine items and adjourned. " * 40
TEXT = f"Budget for the snowplow fleet. {FILLER}A second snowplow was approved. {FILLER}Snowplow drivers thanked."


def _spans(row: dict) -> list[tuple[int, int]]:
    return [(s["start"], s["end"]) for s in row["match_spans"]]


def test_matches_outside_the_snippet_window_get_spans(b: laceleaf.Bucket) -> None:
    b.add_table("pages", [{"id": 1, "text": TEXT}], key="id")
    (row,) = b["pages"].search("snowplow", snippets=True).rows()
    starts = [i for i in range(len(TEXT)) if TEXT[i : i + 8].lower() == "snowplow"]
    assert _spans(row) == [(i, i + 8) for i in starts]
    # The snippet itself is the same 200-char window as before; most spans fall outside it.
    assert len(row["snippet"]) <= 200
    assert TEXT[row["snippet_start"] : row["snippet_start"] + len(row["snippet"])] == row["snippet"]
    end = row["snippet_start"] + len(row["snippet"])
    assert sum(row["snippet_start"] <= a and z <= end for a, z in _spans(row)) == 1


def test_far_spans_index_decomposed_stored_text(b: laceleaf.Bucket) -> None:
    text = unicodedata.normalize("NFD", f"café ouvert. {FILLER}Le café ferme.")
    b.add_table("pages", [{"id": 1, "text": text}], key="id")
    (row,) = b["pages"].search("café", snippets=True).rows()
    cafe = unicodedata.normalize("NFD", "café")
    assert [text[a:z] for a, z in _spans(row)] == [cafe, cafe]
    assert _spans(row)[1][0] == text.rindex(cafe)


def test_far_unspaced_word_gets_one_span(b: laceleaf.Bucket) -> None:
    text = f"李明说。{'他们讨论了很多事情。' * 60}李明走了。"
    b.add_table("pages", [{"id": 1, "text": text}], key="id")
    (row,) = b["pages"].search("李明", snippets=True).rows()
    assert _spans(row) == [(0, 2), (text.rindex("李明"), text.rindex("李明") + 2)]
