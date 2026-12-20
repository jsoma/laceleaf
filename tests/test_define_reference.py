"""`define(..., reference=)`: a recipe reads whole tables, layers or other recipes as `run()` does, and
`refresh()` keeps it current with the same reasons."""
from collections import Counter

import pyarrow as pa
import pytest
from pr3_fakes import counts, in_new_process

import laceleaf
from laceleaf.pipeline import run as runs

CALLS: Counter = Counter()


@pytest.fixture
def pay(b):
    CALLS.clear()
    b.add_table("pay", pa.table({"id": [1, 2, 3], "x": [1, 2, 3], "vendor": ["a", "b", "c"],
                                 "memo": ["m1", "m2", "m3"]}), key="id")
    b.add_table("contracts", pa.table({"k": [1, 2], "vendor": ["a", "b"]}), key="k")
    return b


@pytest.fixture
def summaries(monkeypatch):
    """Each stage's refresh summary by recipe name, in the order the stages ran."""
    seen: dict[str, str] = {}
    real = runs.run

    def spy(*a, **k):
        s = real(*a, **k)
        name, _, rest = counts(s).partition(": ")
        seen[name.rpartition("_")[0]] = rest
        return s

    monkeypatch.setattr(runs, "run", spy)
    return seen


@laceleaf.tool(columns={"n": int})
def count_refs(row):
    """How many reference rows this unit sees, over every reference."""
    CALLS["count_refs"] += 1
    return {"n": sum(len(r.fetchall()) for r in row.reference.values())}


@laceleaf.tool(columns={"n": int})
def count_vendor(row):
    CALLS["count_vendor"] += 1
    return {"n": len(row.reference["contracts"].fetchall())}


def ns(b, sql):
    return sorted(r[0] for r in b.sql(sql).fetchall())


def test_a_recipe_with_a_reference_runs_and_refresh_reuses_it(pay):
    b = pay
    b.define("m", count_refs, over="pay", reference="contracts")
    assert counts(b.plan()) == "m: 3 to run"
    b.refresh()
    assert ns(b, "SELECT n FROM m") == [2, 2, 2] and CALLS["count_refs"] == 3
    assert counts(b.plan()) == "m: 3 reused"
    b.refresh()
    assert CALLS["count_refs"] == 3


def test_an_edited_reference_row_reruns_every_unit(pay, summaries):
    b = pay
    b.define("m", count_refs, over="pay", reference="contracts")
    b.refresh()
    b.add_table("contracts", pa.table({"k": [2], "vendor": ["B"]}), key="k")
    assert counts(b.plan()) == "m: 3 to run, 3 rerun (reference changed)"
    b.refresh()
    assert summaries["m"] == ("3 processed (3 with results, 0 nothing found, 0 failed), 3 rerun (reference changed), "
                              "0 reused, 0 waiting")


def test_a_keyed_reference_reruns_only_the_affected_unit(pay):
    b = pay
    b.define("m", count_vendor, over="pay", reference={"contracts": "vendor"})
    b.refresh()
    assert ns(b, "SELECT n FROM m") == [0, 1, 1]
    b.add_table("contracts", pa.table({"k": [3], "vendor": ["c"]}), key="k")
    assert counts(b.plan()) == "m: 1 to run, 1 rerun (reference changed), 2 reused"
    b.refresh()
    assert ns(b, "SELECT n FROM m") == [1, 1, 1] and CALLS["count_vendor"] == 4


def make_up(k):
    @laceleaf.tool(columns={"u": int}, name="up", version=k)
    def up_v(row):
        return {"u": row["x"] * k}
    return up_v


@laceleaf.tool(columns={"w": int})
def total_up(row):
    """The sum of every upstream result."""
    CALLS["total_up"] += 1
    return {"w": sum(u for u, in row.reference["up"].project("u").fetchall())}


@laceleaf.tool(columns={"w": int, "rows": int, "mine": int, "keys": str})
def by_name(row):
    """Reads a referenced recipe and a using= recipe by the names the recipe declared."""
    ups = row.reference_rows("up")
    first = row.reference_row("up", ups[0].ref)
    return {"w": sum(u for u, in row.reference["up"].project("u").fetchall()),
            "rows": len(ups) if first.ref == ups[0].ref else -1,
            "mine": row.using["up"][0]["u"], "keys": ",".join(sorted([*row.reference, *row.using]))}


def by_name_rows(b):
    return b.sql("SELECT w, rows, mine, keys FROM down ORDER BY mine").fetchall()


def test_a_recipe_tool_reads_its_inputs_by_their_declared_names(pay):
    b = pay
    b.define("up", make_up(1), over="pay")
    b.define("down", by_name, over="pay", using="up", reference=["up", "contracts"])
    b.refresh()
    assert b.sql("SELECT message FROM down_status WHERE message IS NOT NULL").fetchall() == []
    assert by_name_rows(b) == [(6, 3, 1, "contracts,up,up"), (6, 3, 2, "contracts,up,up"), (6, 3, 3, "contracts,up,up")]
    b.close()
    out = in_new_process(f"""
        import json, laceleaf, test_define_reference as t
        with laceleaf.open({str(b.path)!r}) as b:
            b.define("up", t.make_up(2), over="pay")
            b.refresh()
            print(json.dumps(t.by_name_rows(b)))
    """)
    assert out == [[12, 3, 2, "contracts,up,up"], [12, 3, 4, "contracts,up,up"], [12, 3, 6, "contracts,up,up"]]


def test_a_reference_to_an_upstream_recipe_refreshes_after_it(pay, summaries):
    b = pay
    b.define("up", make_up(1), over="pay")
    b.define("down", total_up, over="pay", reference="up")
    b.refresh()
    assert list(summaries) == ["up", "down"] and ns(b, "SELECT w FROM down") == [6, 6, 6]
    summaries.clear()
    b.define("up", make_up(2), over="pay")
    assert counts(b.plan()) == "up: 3 to run, 3 rerun (tool changed)\ndown: pending up"
    b.refresh()
    assert list(summaries) == ["up", "down"]
    assert summaries["down"] == ("3 processed (3 with results, 0 nothing found, 0 failed), "
                                 "3 rerun (reference changed), 0 reused, 0 waiting")
    assert ns(b, "SELECT w FROM down") == [12, 12, 12]


def test_a_reference_names_a_recipe_or_relation_that_exists(pay):
    b = pay
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.define("m", count_refs, over="pay", reference="nope")
    assert e.value.code == "unknown_name" and "'nope'" in str(e.value)
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.define("m", count_refs, over="pay", reference={"contracts": 3})
    assert e.value.code == "invalid_argument"
    assert "m" not in b.store.manifest.get("projects", {}).get("main", {}).get("names", {})


@laceleaf.tool(columns={"total": int}, input="selection")
def whole(sel):
    return [{"total": len(list(sel))}]


def test_a_reference_to_a_layer_run_refuses_is_refused_the_same_way(pay, tmp_path):
    """run() reads a selection layer whole as a reference, and refuses a files relation: so does a recipe."""
    b = pay
    b["pay"].run(whole, into="agg")
    b.define("m", count_refs, over="pay", reference="agg")
    b.refresh()
    assert ns(b, "SELECT n FROM m") == [1, 1, 1]
    (tmp_path / "a.txt").write_text("a note")
    b.add_files("files", [str(tmp_path / "a.txt")])
    with pytest.raises(laceleaf.LaceleafError) as run_err:
        b["pay"].run(count_refs, reference="files", into="direct")
    b.define("m2", count_refs, over="pay", reference="files")
    with pytest.raises(laceleaf.LaceleafError) as plan_err:
        b.plan()
    with pytest.raises(laceleaf.LaceleafError) as refresh_err:
        b.refresh()
    assert str(plan_err.value) == str(refresh_err.value) == str(run_err.value)
    assert plan_err.value.code == run_err.value.code


def test_project_define_takes_a_reference(pay):
    b = pay
    desk = b.project("desk")
    desk.define("up", make_up(1), over="pay")
    assert desk.define("m", count_refs, over="pay", reference=["contracts", "up"]) == "desk.m"
    desk.refresh()
    assert ns(b, "SELECT n FROM desk.m") == [5, 5, 5]
    assert counts(desk.plan()) == "desk.up: 3 reused\ndesk.m: 3 reused"


def test_a_recipe_with_a_reference_reopens_and_refreshes_in_a_new_process(pay):
    b = pay
    b.define("m", count_refs, over="pay", reference="contracts")
    b.refresh()
    b.close()
    out = in_new_process(f"""
        import json, pyarrow as pa, laceleaf, test_define_reference as t
        from pr3_fakes import counts
        with laceleaf.open({str(b.path)!r}) as b:
            b.add_table("contracts", pa.table({{"k": [3], "vendor": ["c"]}}), key="k")
            plan = counts(b.plan())
            b.refresh()
            print(json.dumps({{"plan": plan, "calls": dict(t.CALLS),
                              "n": sorted(n for n, in b.sql("SELECT n FROM m").fetchall())}}))
    """)
    assert out == {"plan": "m: 3 to run, 3 rerun (reference changed)", "calls": {"count_refs": 3}, "n": [3, 3, 3]}


# --- a ledger-match-shaped pipeline: parse each payment, then match it against two reference tables ------------


@laceleaf.tool(columns={"payee": str})
def parse(row):
    CALLS["parse"] += 1
    return {"payee": row["memo"].split(":")[1].strip()}


@laceleaf.tool(columns={"contract": str})
def match_contract(row):
    CALLS["match"] += 1
    (parsed,) = row.using.values()
    payee = parsed[0]["payee"]
    alias = {a: n for a, n in row.reference["contract_names"].project("alias, name").fetchall()}
    name = alias.get(payee, payee)
    ids = [c for c, n in row.reference["contracts"].project("cid, name").fetchall() if n == name]
    return {"contract": ids[0] if ids else "none"}


def test_a_ledger_match_pipeline_refreshes_with_one_call(b, summaries):
    CALLS.clear()
    b.add_table("payments", pa.table({"id": [1, 2], "memo": ["to: Acme Co", "to: Bolt"]}), key="id")
    b.add_table("contracts", pa.table({"cid": ["C1", "C2"], "name": ["Acme", "Bolt"]}), key="cid")
    b.add_table("contract_names", pa.table({"alias": ["Acme Co"], "name": ["Acme"]}), key="alias")
    b.define("parsed", parse, over="payments")
    b.define("matched", match_contract, over="payments", using="parsed", reference=["contracts", "contract_names"])
    b.refresh()
    assert b.sql("SELECT contract FROM matched ORDER BY contract").fetchall() == [("C1",), ("C2",)]
    b.add_table("contract_names", pa.table({"alias": ["Bolt"], "name": ["Acme"]}), key="alias")
    summaries.clear()
    b.refresh()
    assert summaries["parsed"].endswith("2 reused, 0 waiting")
    assert "2 rerun (reference changed)" in summaries["matched"]
    assert b.sql("SELECT contract FROM matched").fetchall() == [("C1",), ("C1",)]
    assert CALLS == {"parse": 2, "match": 4}


@laceleaf.tool(columns={"order": str})
def ref_order(row):
    return {"order": ",".join(row.reference)}


def orders(b):
    return sorted({o for o, in b.sql("SELECT \"order\" FROM m").fetchall()})


def test_reordered_references_are_a_new_declaration(pay):
    b = pay
    b.add_table("aliases", pa.table({"alias": ["A"]}), key="alias")
    b.define("m", ref_order, over="pay", reference=["contracts", "aliases"])
    b.refresh()
    assert orders(b) == ["contracts,aliases"]
    b.define("m", ref_order, over="pay", reference=["aliases", "contracts"])
    assert counts(b.plan()) == "m: 3 to run, 3 rerun (settings changed)"
    b.refresh()
    assert orders(b) == ["aliases,contracts"]
    b.close()
    out = in_new_process(f"""
        import json, laceleaf, test_define_reference as t
        from pr3_fakes import counts
        with laceleaf.open({str(b.path)!r}) as b:
            reopened = counts(b.plan())
            b.define("m", t.ref_order, over="pay", reference=["contracts", "aliases"])
            plan = counts(b.plan())
            b.refresh()
            print(json.dumps({{"reopened": reopened, "plan": plan, "orders": t.orders(b)}}))
    """)
    assert out == {"reopened": "m: 3 reused", "plan": "m: 3 to run, 3 rerun (settings changed)",
                   "orders": ["contracts,aliases"]}


# --- passed-on citations: the run checks them against the layers the recipe's names stand for -----------------


@laceleaf.tool(columns={"u": int})
def cite_up(row):
    return {"u": row["x"], "cite": [row.cite(field="vendor"), row.cite(field="memo")]}


@laceleaf.tool(columns={"z": int})
def cite_note(row):
    return {"z": 0, "cite": [row.cite(field="note")]}


@laceleaf.tool(columns={"n": int})
def pass_ref(row):
    mine = [r for r in row.reference_rows("up") if r["u"] == row["x"]][0]
    return {"n": 1, "cite": row.evidence("up", mine.ref)}


def quotes(b, layer):
    assert b.sql(f"SELECT message FROM {layer}_status WHERE message IS NOT NULL").fetchall() == []
    return sorted(b.read(c).quote for c, in b.sql(f"SELECT cite FROM {layer}_evidence").fetchall())


def test_a_citation_passed_on_from_a_referenced_recipe_is_its_own(pay):
    b = pay
    b.add_table("other", pa.table({"id": [1], "note": ["unrelated"]}), key="id")
    b["other"].run(cite_note, into="up")   # a root layer named like the project's recipe, without these citations
    desk = b.project("desk")
    desk.define("up", cite_up, over="pay")
    desk.define("down", pass_ref, over="pay", reference="up")
    desk.refresh()
    assert quotes(b, "desk.down") == ["a", "b", "c", "m1", "m2", "m3"]


def test_a_child_project_recipe_passes_on_its_using_citations(pay):
    b = pay

    @laceleaf.tool(columns={"n": int})
    def pass_using(row):
        (up,) = row.using["up"]
        cites = [c for c, in b.sql("SELECT cite FROM desk.up_evidence WHERE result_ref = ?", [up["unit_ref"]]).fetchall()]
        return {"n": len(cites), "cite": cites}

    desk = b.project("desk")
    desk.define("up", cite_up, over="pay")
    desk.define("down", pass_using, over="pay", using="up")
    desk.refresh()
    assert quotes(b, "desk.down") == ["a", "b", "c", "m1", "m2", "m3"]


# --- projects that share an upstream layer -----------------------------------------------------------------------


@laceleaf.tool(columns={"t": str})
def file_tag(file):
    return {"t": "x"}


@laceleaf.tool(columns={"n": int})
def count_tags(row):
    return {"n": len(row.reference["tags"].fetchall())}


def test_projects_sharing_a_referenced_layer_both_see_it_whole_after_one_refresh(b, tmp_path):
    for path in ("h/a.txt", "s/b.txt"):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(path)
    b.add_files("files", [str(tmp_path / "h/a.txt"), str(tmp_path / "s/b.txt")])
    for name, folder in (("pa", "h"), ("pb", "s")):
        p = b.project(name, files=f"SELECT file FROM files WHERE file LIKE '%{folder}/%'")
        p.define("tags", file_tag, over="files")
        p.define("down", count_tags, over="tags", reference="tags")
    assert b.project("pa").default("tags") == b.project("pb").default("tags")
    b.refresh()
    assert b.sql("SELECT n FROM pa.down").fetchall() == [(2,)] and b.sql("SELECT n FROM pb.down").fetchall() == [(2,)]
    plan = b.plan()
    assert [s.to_run for s in plan.values()] == [0, 0, 0, 0] and "rerun" not in counts(plan), counts(plan)


@laceleaf.tool(columns={"keys_seen": str})
def inspect_contracts(row, *, contracts):
    return {"keys_seen": ",".join(str(c["k"]) for c in contracts)}


def test_named_reference_receives_key_ordered_citable_rows(pay):
    pay.add_table("contracts", pa.table({"k": [32, 12], "vendor": ["a", "a"]}), key="k")
    pay.define("m", inspect_contracts, over="pay", reference={"contracts": "vendor"}, parallel=2)
    pay.refresh(strict=True)
    assert ns(pay, "SELECT keys_seen FROM m") == ["", "1,12,32", "2"]
    assert counts(pay.plan()) == "m: 3 reused"


def test_public_recipe_returns_independent_reusable_reference_spec(pay):
    pay.define("m", count_vendor, over="pay", reference={"contracts": "vendor"}, parallel=2)
    spec = pay.recipe("m")
    assert spec["reference"] == {"contracts": ("vendor", "vendor")}
    assert spec["parallel"] == 2
    spec["reference"].clear()
    assert pay.recipe("m")["reference"] == {"contracts": ("vendor", "vendor")}
    with pytest.raises(laceleaf.LaceleafError, match="there is no recipe"):
        pay.recipe("pay")


def test_named_recipe_input_parser_edit_reruns_once(pay):
    pay.define("up", make_up(1), over="pay")

    @laceleaf.tool(columns={"w": int})
    def parse(row, up):
        return {"w": sum(r["u"] for r in up)}

    pay.define("parsed", parse, over="pay", where="id = 1", reference="up")
    pay.refresh(strict=True)
    assert ns(pay, "SELECT w FROM parsed") == [6]

    @laceleaf.tool(columns={"w": int})
    def edited(row, up):
        return {"w": 10 + sum(r["u"] for r in up)}

    pay.define("parsed", edited, over="pay", where="id = 1", reference=pay.recipe("parsed")["reference"])
    assert pay.plan()["up"].to_run == 0
    assert pay.plan()["parsed"].to_run == 1
    pay.refresh(strict=True)
    assert ns(pay, "SELECT w FROM parsed") == [16]
    assert pay.plan()["parsed"].to_run == 0


def test_batch_receives_one_reference_list_per_unit(pay):
    @laceleaf.tool(columns={"matches": int})
    def match(batch, contracts):
        return [row.result(matches=len(refs)) for row, refs in zip(batch, contracts, strict=True)]

    pay["pay"].run(match, into="matched", reference={"contracts": "vendor"}, batch=2, strict=True)
    assert ns(pay, "SELECT matches FROM matched") == [0, 1, 1]
