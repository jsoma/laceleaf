"""Debugging one stored row as plain Python, and opening an unsaved run's citations while the handle is open.

Podcast fixture: `episodes` (files ep1, ep2), `turns` keyed (episode, turn_no) with 6 turns for ep1 and none for
ep2. `notes` is one counted "paid" call per episode with turns; `parse_claims` cites the turns it reads through
`reference={"turns": ("file", "episode")}`.
"""
from __future__ import annotations

import gc
import json
from typing import Any

import pytest

import laceleaf
from laceleaf.errors import LaceleafError

TURNS = {"turns": ("file", "episode")}
MARK = "[CLAIM] "
TURN_ROWS = [
    ("Dana Ruiz", "Welcome back. Today I'm talking with Sam Okafor about the city's water rates.", 0.0, 6.5),
    ("Sam Okafor", "Thanks for having me, Dana.", 6.5, 8.9),
    ("Dana Ruiz", "So how much have residential rates actually gone up?", 8.9, 13.2),
    ("Sam Okafor", MARK + "The council raised residential water rates by 14 percent in March 2025.", 13.2, 19.8),
    ("Dana Ruiz", "And where is that new money going?", 19.8, 22.4),
    ("Sam Okafor", MARK + "About 60 percent of the new revenue is set aside for replacing lead service lines.", 22.4, 29.1),
]

CALLS: list[str] = []
_record = CALLS.append   # a bound method: not hashed into the tool's identity


@laceleaf.tool(columns={"raw": str})
def ask_llm(episode: laceleaf.File) -> list[dict[str, str]]:
    turns = sorted(episode.reference_rows("turns"), key=lambda t: int(t["turn_no"]))
    if not turns:
        return []
    _record(episode.file)
    claims = [{"turn_no": int(t["turn_no"]), "text": t["text"][len(MARK):]} for t in turns if t["text"].startswith(MARK)]
    return [{"raw": json.dumps({"claims": claims})}]


@laceleaf.tool(columns={"episode": str, "turn_no": int, "text": str, "start": float, "end": float})
def parse_claims(note: laceleaf.Row) -> list[dict[str, Any]]:
    by_no = {int(t["turn_no"]): t for t in note.reference_rows("turns")}
    out = []
    for c in json.loads(note["raw"])["claims"]:
        t = by_no[c["turn_no"]]
        out.append({
            "episode": t["episode"], "turn_no": int(t["turn_no"]), "text": c["text"],
            "start": float(t["start"]), "end": float(t["end"]), "cite": t.cite(c["text"], field="text"),
        })
    return out


@pytest.fixture
def podcast(tmp_path):
    for name in ("ep1", "ep2"):
        (tmp_path / f"{name}.txt").write_text(f"audio stand-in for {name}\n", encoding="utf-8")
    CALLS.clear()
    b = laceleaf.open(tmp_path / "desk.bucket", create=True)
    b.add_files("episodes", {n: str(tmp_path / f"{n}.txt") for n in ("ep1", "ep2")})
    b.add_table(
        "turns",
        [{"episode": "ep1", "turn_no": i, "speaker": s, "text": t, "start": st, "end": en}
         for i, (s, t, st, en) in reversed(list(enumerate(TURN_ROWS, 1)))],   # stored out of key order
        key=["episode", "turn_no"],
    )
    b.define("notes", ask_llm, over="episodes", reference=TURNS)
    b.refresh(strict=True)
    assert CALLS == ["ep1"]
    yield b, tmp_path / "desk.bucket"
    b.close()


def _bound_note(b: laceleaf.Bucket) -> Any:
    """The stored ep1 note, bound to the claims parser's reference spec through the public API."""
    stored = b["notes"].filter("file = 'ep1'").rows()[0]
    row = getattr(b["notes"], "row", None)
    assert callable(row), "no public way to bind a stored row to reference= (expected Relation.row(unit_ref, reference=...))"
    return row(stored["unit_ref"], reference=TURNS)


def _claim_view(r: dict[str, Any]) -> tuple[Any, ...]:
    # A direct call returns the tool's own Citation; a saved layer's cite is a one-element list.
    c = r["cite"][0] if isinstance(r["cite"], list) else r["cite"]
    return (r["episode"], r["turn_no"], r["text"], r["start"], r["end"], c.ref, c.found_in, c.unit_ref, c.quote)


def test_stored_note_runs_through_the_parser_as_plain_python(podcast):
    b, _ = podcast
    note = _bound_note(b)
    rows = list(parse_claims(note))
    turn_refs = {int(r["turn_no"]): r["unit_ref"] for r in b["turns"].rows()}
    assert [(r["turn_no"], r["cite"].found_in, r["cite"].unit_ref) for r in rows] == [
        (4, "turns", turn_refs[4]),
        (6, "turns", turn_refs[6]),
    ]
    assert [r["cite"].quote for r in rows] == [r["text"] for r in rows]
    assert CALLS == ["ep1"], "debugging a stored row must not call any tool"


def test_direct_call_rows_equal_the_recipe_runs_rows(podcast):
    b, _ = podcast
    note = _bound_note(b)
    direct = [_claim_view(r) for r in parse_claims(note)]
    b.define("claims", parse_claims, over="notes", reference=TURNS)
    b.refresh(strict=True)
    stored = [_claim_view(r) for r in b["claims"].order("turn_no").rows()]
    assert direct == stored
    assert CALLS == ["ep1"]


def test_unsaved_run_citation_opens_while_the_handle_is_open(podcast):
    b, _ = podcast
    res = b["notes"].filter("file = 'ep1'").run(parse_claims, reference=TURNS)
    refs = [r["cite"][0].ref for r in res.rows]
    assert len(refs) == 2 and "claims" not in b.names()
    del res
    gc.collect()   # the handle, not the Preview, keeps them readable
    try:
        unsaved = [b.read(ref) for ref in refs]
    except LaceleafError as exc:
        pytest.fail(f"b.read on an unsaved run's citation raised {exc.code}: {exc}")
    turn_refs = {int(r["turn_no"]): r["unit_ref"] for r in b["turns"].rows()}
    assert [(c.found_in, c.unit_ref) for c in unsaved] == [("turns", turn_refs[4]), ("turns", turn_refs[6])]
    b.define("claims", parse_claims, over="notes", reference=TURNS)
    b.refresh(strict=True)
    saved = [b.read(ref) for ref in refs]
    assert [(c.ref, c.found_in, c.unit_ref, c.quote, c.location, c.path) for c in unsaved] == [
        (c.ref, c.found_in, c.unit_ref, c.quote, c.location, c.path) for c in saved
    ]
    assert CALLS == ["ep1"]


def test_unsaved_run_citation_is_gone_after_reopen(podcast):
    b, path = podcast
    res = b["notes"].filter("file = 'ep1'").run(parse_claims, reference=TURNS)
    ref = res.rows[0]["cite"][0].ref
    b.close()
    assert not b._unsaved_cites, "a closed handle must not keep its unsaved citations"
    with laceleaf.open(path) as again, pytest.raises(LaceleafError) as gone:
        again.read(ref)
    assert gone.value.code == "gone"


@laceleaf.tool(columns={"turn_no": int, "text": str})
def claims_in_turn_order(note: laceleaf.Row, turns: list[laceleaf.Row]) -> list[dict[str, Any]]:
    """A tool taking its declared reference as a parameter: a run passes the rows in the table's key order."""
    wanted = {c["turn_no"] for c in json.loads(note["raw"])["claims"]}
    return [{"turn_no": int(t["turn_no"]), "text": t["text"], "cite": t.cite(t["text"][len(MARK):], field="text")}
            for t in turns if int(t["turn_no"]) in wanted]


def test_direct_call_of_a_tool_taking_its_reference_as_a_parameter(podcast):
    b, _ = podcast
    note = _bound_note(b)
    # A direct call is plain Python: pass the declared reference yourself, by its name.
    direct = claims_in_turn_order(note, turns=note.reference_rows("turns"))
    res = b["notes"].filter("file = 'ep1'").run(claims_in_turn_order, reference=TURNS)
    view = [(r["turn_no"], r["text"], r["cite"][0].ref) for r in res.rows]
    assert [(r["turn_no"], r["text"], r["cite"].ref) for r in direct] == view
    assert [t for t, _, _ in view] == [4, 6]


@laceleaf.tool(columns={"n": int, "m": int})
def edits_its_reference(row: laceleaf.Row) -> list[dict[str, int]]:
    first = row.reference_rows("tags")[0]
    first["items"].append("edit")
    return [{"n": len(row.reference_rows("tags")[0]["items"]), "m": len(row.reference_row("tags", first.ref)["items"])}]


def test_held_reference_rows_are_fresh_on_every_lookup(b):
    b.add_table("docs", [{"id": 1, "text": "a note"}], key=["id"])
    b.add_table("tags", [{"id": 1, "items": ["one"]}], key=["id"])
    run = b["docs"].run(edits_its_reference, reference="tags")
    held = b["docs"].row(b["docs"].rows()[0]["unit_ref"], reference="tags")
    direct = edits_its_reference(held)
    assert [(r["n"], r["m"]) for r in direct] == [(r["n"], r["m"]) for r in run.rows] == [(1, 1)]


@laceleaf.tool(columns={})
def mark(row: laceleaf.Row) -> list[dict[str, Any]]:
    return [{"cite": row.cite("note", field="text")}]


def test_reused_unit_citations_stay_readable_after_their_saved_layer_goes(b):
    b.add_table("docs", [{"id": 1, "text": "a note"}], key=["id"])
    b["docs"].run(mark, into="saved")
    res = b["docs"].run(mark)
    assert res.reused == 1
    ref = res.rows[0]["cite"][0].ref
    b.drop("saved")
    try:
        cite = b.read(ref)
    except LaceleafError as exc:
        pytest.fail(f"b.read on a reused unsaved citation raised {exc.code}: {exc}")
    assert (cite.found_in, cite.quote) == ("docs", "note")
