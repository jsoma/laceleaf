"""Three usability gaps from the grain syntax preview.

1. A citation made on a row `Relation.row(...)` handed out, or on one of its reference rows, opens with `b.read`
   while the handle is open.
2. A summary row cites the layer rows it summarises through a selection tool grouped over that layer: the member
   row's own `row.cite(...)`; a group row with no `cite` has no citations. A layer row's
   `unit_ref` is not a citation, so `b.read(unit_ref)` raising `unknown_ref` is the specified behaviour. These pass
   on main and document the spelling.
3. A shown view is its text table as `str` and `repr`, so `print(x.show())` in a script and a REPL echo both show
   it; notebooks keep `_repr_html_`. `show()` itself prints nothing.

Fixture and tools are the podcast desk of `test_debug_rows.py`.
"""
from __future__ import annotations

from typing import Any

import pytest
from test_debug_rows import TURNS, parse_claims
from test_debug_rows import podcast as podcast  # noqa: F401  (fixture)

import laceleaf
from laceleaf.errors import LaceleafError


def _held_note(b: laceleaf.Bucket) -> Any:
    ref = b["notes"].filter("file = 'ep1'").rows()[0]["unit_ref"]
    return b["notes"].row(ref, reference=TURNS)


# Gap 1


def test_citation_from_a_held_rows_reference_row_opens(podcast):
    b, _ = podcast
    rows = parse_claims(_held_note(b))
    cite = rows[0]["cite"]
    assert cite.found_in == "turns"
    try:
        read = b.read(cite.ref)
    except LaceleafError as exc:
        pytest.fail(f"b.read of a held reference row's citation raised {exc.code}: {exc}")
    assert (read.unit_ref, read.quote) == (cite.unit_ref, cite.quote)


def test_citation_from_the_held_row_itself_opens(podcast):
    b, _ = podcast
    note = _held_note(b)
    cite = note.cite("claims", field="raw")
    try:
        read = b.read(cite.ref)
    except LaceleafError as exc:
        pytest.fail(f"b.read of a held row's own citation raised {exc.code}: {exc}")
    assert read.quote == "claims"


def test_held_citation_is_gone_after_the_handle_closes(podcast):
    b, path = podcast
    ref = parse_claims(_held_note(b))[0]["cite"].ref
    b.close()
    with laceleaf.open(path) as again, pytest.raises(LaceleafError) as err:
        again.read(ref)
    assert err.value.code == "gone"


# Gap 2: passes on main; the public spelling


@laceleaf.tool(columns={"n": int}, input="selection")
def count_claims(sel: laceleaf.Selection) -> dict[str, Any]:
    members = list(sel)
    return {"n": len(members), "cite": [r.cite(field="text") for r in members]}


@laceleaf.tool(columns={"n": int}, input="selection")
def count_claims_uncited(sel: laceleaf.Selection) -> dict[str, Any]:
    return {"n": len(sel)}


def test_group_row_cites_the_claim_rows_it_summarises(podcast):
    b, _ = podcast
    b.define("claims", parse_claims, over="notes", reference=TURNS)
    b.define("by_episode", count_claims, over="claims", group_by="episode")
    b.refresh(strict=True)
    claim_refs = {r["unit_ref"] for r in b["claims"].rows()}
    [group] = b["by_episode"].rows()
    assert (group["episode"], group["n"]) == ("ep1", 2)
    assert {c.unit_ref for c in group["cite"]} == claim_refs
    for c in group["cite"]:
        read = b.read(c.ref)
        assert read.unit_ref in claim_refs
        assert [p.found_in for p in read.chain()][-1] == "turns"   # claim row, then the turn it cites
    with pytest.raises(LaceleafError) as err:
        b.read(next(iter(claim_refs)))   # a row's unit_ref is not a citation
    assert err.value.code == "unknown_ref"


def test_uncited_group_row_falls_back_to_its_member_claims(podcast):
    b, _ = podcast
    b.define("claims", parse_claims, over="notes", reference=TURNS)
    b.define("by_episode", count_claims_uncited, over="claims", group_by="episode")
    b.refresh(strict=True)
    claim_refs = {r["unit_ref"] for r in b["claims"].rows()}
    assert len(claim_refs) == 2
    # Citations come only from citation columns: a group row whose tool wrote no `cite` has none, and nothing
    # is inferred from the group's members.
    [group] = b["by_episode"].rows()
    assert (group["episode"], group["n"], group["cite"]) == ("ep1", 2, None)
    assert b["by_episode"].citations() == []
    assert b.sql("SELECT count(*) FROM by_episode_evidence").fetchone() == (0,)


# Gap 3


def test_printed_show_in_a_script_is_the_table(podcast, capsys):
    b, _ = podcast
    view = b["turns"].show()
    assert str(view) == view.text
    capsys.readouterr()
    print(b["turns"].show())
    out = capsys.readouterr().out
    assert out == view.text + "\n" and "Sam Okafor" in out and "turn_no" in out


def test_printed_run_result_show_is_the_table(podcast, capsys):
    b, _ = podcast
    res = b["notes"].run(parse_claims, reference=TURNS)
    view = res.show()
    assert str(view) == view.text
    capsys.readouterr()
    print(res.show())
    out = capsys.readouterr().out
    assert out == view.text + "\n" and "turn_no" in out and "council raised" in out


def test_shown_view_reprs_as_its_text(podcast):
    b, _ = podcast
    view = b["turns"].show()
    assert repr(view) == str(view), "a REPL echoes the view's repr: it should be the text table"
    assert "<table" in view._repr_html_()   # notebooks keep the rich view


def test_render_does_not_print(podcast, capsys):
    b, _ = podcast
    capsys.readouterr()
    text = laceleaf.render(b["turns"], format="text")
    assert "Sam Okafor" in text and capsys.readouterr().out == ""
