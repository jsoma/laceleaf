"""Keyless tables: `add_table` without `key=` appends or replaces rows; a later `key=` keys the table in place."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest

import laceleaf
from laceleaf import LaceleafError
from laceleaf.ui.routes import citation_url, dispatch

CSV = "vendor,invoice,amount,note\nAcme,1,10.5,late fee waived\nAcme,2,20,net thirty\nBolt,7,3.25,rush order\n"


def _columns(b: laceleaf.Bucket, name: str) -> dict[str, str]:
    return {r["column_name"]: r["column_type"] for r in b.sql(f"DESCRIBE {name}").rows()}


def _err(code: str, *needles: str):
    class _Ctx:
        def __enter__(self):
            self.cm = pytest.raises(LaceleafError)
            self.info = self.cm.__enter__()
            return self.info

        def __exit__(self, *exc):
            handled = self.cm.__exit__(*exc)
            assert self.info.value.code == code, self.info.value
            for n in needles:
                assert n in str(self.info.value), (n, str(self.info.value))
            return handled

    return _Ctx()


def test_new_table_without_key_is_keyless_from_csv_and_survives_reopen(tmp_path: Path) -> None:
    csv = tmp_path / "contracts.csv"
    csv.write_text(CSV, encoding="utf-8")
    bpath = tmp_path / "b"
    b = laceleaf.open(bpath, create=True)
    rel = b.add_table("contracts", csv)
    assert rel.key_columns == ()
    assert _columns(b, "contracts") == {
        "unit_ref": "VARCHAR", "vendor": "VARCHAR", "invoice": "BIGINT", "amount": "DOUBLE", "note": "VARCHAR",
    }
    rows = b["contracts"].order("invoice").rows()
    assert [(r["vendor"], r["invoice"], r["amount"]) for r in rows] == [("Acme", 1, 10.5), ("Acme", 2, 20.0), ("Bolt", 7, 3.25)]
    assert len({r["unit_ref"] for r in rows}) == 3
    assert all(r["unit_ref"].startswith("contracts:") for r in rows)
    ref = rows[1]["unit_ref"]
    assert b.cite(ref).ref == f"unit:{ref}"
    b.close()

    b = laceleaf.open(bpath)
    try:
        assert b["contracts"].key_columns == ()
        assert b.sql("SELECT count(*) AS n FROM contracts").rows() == [{"n": 3}]
        recs = {r["unit_ref"]: r for r in b["contracts"].to_records()}
        assert recs[ref]["invoice"] == 2
        cite = b.cite(ref, field="note", start=0, end=3)
        assert cite.quote == "net"
        assert b.read(cite.ref).quote == "net"
        hits = b["contracts"].search("thirty", column="note").rows()
        assert [h["unit_ref"] for h in hits] == [ref]
        resp = dispatch(b, "GET", citation_url(f"unit:{ref}"))
        assert resp is not None and resp.status == 200, resp and resp.to_bytes()
        assert json.loads(resp.to_bytes())["ref"] == f"unit:{ref}"
    finally:
        b.close()


@pytest.mark.parametrize("kind", ["dicts", "parquet", "jsonl", "arrow"])
def test_other_inputs_create_keyless_tables(tmp_path: Path, kind: str) -> None:
    data = [{"vendor": "Acme", "amount": 1.5}, {"vendor": "Acme", "amount": 1.5}]
    src: object = data
    if kind == "parquet":
        import pyarrow.parquet as pq

        src = tmp_path / "in.parquet"
        pq.write_table(pa.Table.from_pylist(data), src)
    elif kind == "jsonl":
        src = tmp_path / "in.jsonl"
        src.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    elif kind == "arrow":
        src = pa.Table.from_pylist(data)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        rel = b.add_table("t", src)
        assert rel.key_columns == ()
        assert _columns(b, "t") == {"unit_ref": "VARCHAR", "vendor": "VARCHAR", "amount": "DOUBLE"}
        refs = [r["unit_ref"] for r in b["t"].rows()]
        assert len(refs) == 2 and len(set(refs)) == 2   # identical rows still get their own unit_ref


def test_append_adds_rows_and_replace_replaces_them_and_refs_stay_stable(tmp_path: Path) -> None:
    bpath = tmp_path / "b"
    with laceleaf.open(bpath, create=True) as b:
        b.add_table("t", [{"x": 1}, {"x": 1}])
        first = sorted(r["unit_ref"] for r in b["t"].rows())
        s = b.add_table("t", [{"x": 1}, {"x": 2}]).summary
        assert s.added == 2
        assert b.sql("SELECT count(*) AS n FROM t").rows() == [{"n": 4}]
        b.add_table("t", [{"x": 3}], mode="append")
    with laceleaf.open(bpath) as b:
        rows = b["t"].rows()
        assert sorted(r["x"] for r in rows) == [1, 1, 1, 2, 3]
        assert len({r["unit_ref"] for r in rows}) == 5
        assert set(first) <= {r["unit_ref"] for r in rows}   # earlier rows keep their unit_ref across appends
        s = b.add_table("t", [{"x": 9}, {"x": 9}], mode="replace").summary
        assert (s.added, s.removed) == (2, 5)
        assert [r["x"] for r in b["t"].rows()] == [9, 9]
    with laceleaf.open(bpath) as b:
        assert [r["x"] for r in b["t"].rows()] == [9, 9]
        assert b["t"].key_columns == ()


def test_rows_read_back_are_new_rows(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", [{"x": 1}, {"x": 2}])
        recs = b["t"].order("x").to_records(citations=False)
        old_refs = {r["unit_ref"] for r in recs}
        recs[1]["x"] = 20
        b.add_table("t", [recs[1]])   # append: an edited read-back row is added, the original stays
        assert sorted(r["x"] for r in b["t"].rows()) == [1, 2, 20]
        b.add_table("t", [*recs, {"x": 3}], mode="replace")
        after = b["t"].rows()
        assert sorted(r["x"] for r in after) == [1, 3, 20]
        assert not {r["unit_ref"] for r in after} & old_refs
        b.add_table("t", [{"unit_ref": "t:999.0", "x": 4}])
        assert sorted(r["x"] for r in b["t"].rows()) == [1, 3, 4, 20]


def test_adopting_a_key_named_n_checks_duplicates(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("nn", [{"n": 1}, {"n": 1}])
        with _err("invalid_argument", "repeat key values", "1 (2 rows)"):
            b.add_table("nn", [{"n": 2}], key="n")
        assert sorted(r["n"] for r in b["nn"].rows()) == [1, 1]
        b.add_table("uu", [{"n": 2}, {"n": 3}])
        b.add_table("uu", [{"n": 4}], key="n")
        assert sorted(r["n"] for r in b["uu"].rows()) == [2, 3, 4]


def test_keyless_errors_name_the_table(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", [{"x": 1}])
        with _err("invalid_argument", "'t'", "partial"):
            b.add_table("t", [{"x": 2}], partial=True)
        with _err("invalid_argument", "'t'", "no key"):
            b.delete_rows("t", [1])
        with _err("invalid_argument", "'new_t'", "key="):
            b.add_table("new_t", [{"x": 2}], sequence="id")
        assert "new_t" not in b.names()
        assert [r["x"] for r in b["t"].rows()] == [1]


def test_keyed_tables_unchanged(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("k", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], key="id")
        b.add_table("k", [{"id": 1, "v": "A"}])
        assert b["k"].key_columns == ("id",)
        assert sorted((r["id"], r["v"]) for r in b["k"].rows()) == [(1, "A"), (2, "b")]
        with _err("key_differs"):
            b.add_table("k", [{"id": 3, "v": "c"}], key="v")
        b.add_table("s", [{"v": "a"}], key="id", sequence="id")
        assert b["s"].rows()[0]["id"] == 1


def test_key_on_existing_keyless_table_adopts_it_in_place(tmp_path: Path) -> None:
    bpath = tmp_path / "b"
    with laceleaf.open(bpath, create=True) as b:
        b.add_table("t", [{"vendor": "Acme", "invoice": 1, "amount": 5.0}])
        b.add_table("t", [{"vendor": "Acme", "invoice": 2, "amount": 7.0}])   # a second part
        ref2 = b.sql("SELECT unit_ref FROM t WHERE invoice = 2").rows()[0]["unit_ref"]
        with _err("invalid_argument", "'t'", "'Acme'"):
            b.add_table("t", [{"vendor": "Acme", "invoice": 2, "amount": 9.0}], key=["vendor"])
        assert b["t"].key_columns == ()
        # unchanged values: the table is keyed, and the matched row keeps its exact unit_ref
        s = b.add_table("t", [{"vendor": "Acme", "invoice": 2, "amount": 7.0}], key=["vendor", "invoice"]).summary
        assert (s.added, s.changed, s.unchanged) == (0, 0, 1)
        assert b["t"].key_columns == ("vendor", "invoice")
        assert b.sql("SELECT unit_ref FROM t WHERE invoice = 2").rows()[0]["unit_ref"] == ref2
    with laceleaf.open(bpath) as b:
        assert b["t"].key_columns == ("vendor", "invoice")
        old_cite = b.cite(ref2, field="amount")
        b.add_table("t", [{"vendor": "Acme", "invoice": 2, "amount": 9.0}])   # now an upsert
        rows = b["t"].order("invoice").rows()
        assert [(r["invoice"], r["amount"]) for r in rows] == [(1, 5.0), (2, 9.0)]
        new_ref = rows[1]["unit_ref"]
        assert new_ref.rpartition(".")[0] == ref2.rpartition(".")[0] and new_ref != ref2   # same row, next revision
        with _err("gone"):   # as on any keyed table, a citation to the replaced revision reports it is gone
            b.read(old_cite.ref)
        b.delete_rows("t", [("Acme", 1)])
        assert [r["invoice"] for r in b["t"].rows()] == [2]


def test_key_adopted_with_a_change_and_replace_deletes_unmatched(tmp_path: Path) -> None:
    bpath = tmp_path / "b"
    with laceleaf.open(bpath, create=True) as b:
        b.add_table("t", [{"vendor": "Acme", "invoice": 1, "amount": 5.0}, {"vendor": "Acme", "invoice": 2, "amount": 7.0}])
        ref2 = b.sql("SELECT unit_ref FROM t WHERE invoice = 2").rows()[0]["unit_ref"]
        s = b.add_table(
            "t", [{"vendor": "Acme", "invoice": 2, "amount": 9.0}, {"vendor": "Bolt", "invoice": 3, "amount": 1.0}],
            key=["vendor", "invoice"], mode="replace",
        ).summary
        assert (s.added, s.changed, s.removed) == (1, 1, 1)
    with laceleaf.open(bpath) as b:
        assert b["t"].key_columns == ("vendor", "invoice")
        rows = b["t"].order("invoice").rows()
        assert [(r["vendor"], r["invoice"], r["amount"]) for r in rows] == [("Acme", 2, 9.0), ("Bolt", 3, 1.0)]
        assert rows[0]["unit_ref"].rpartition(".")[0] == ref2.rpartition(".")[0]


def test_key_adoption_refuses_nulls_and_unknown_columns_and_allows_partial(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", [{"a": 1, "b": None, "c": "x"}, {"a": 2, "b": "y", "c": "z"}])
        with _err("invalid_argument", "'t'", "NULL"):
            b.add_table("t", [{"a": 3, "b": "q", "c": "w"}], key="b")
        with _err("invalid_argument", "'t'", "'zz'"):
            b.add_table("t", [{"zz": 3}], key="zz")
        assert b["t"].key_columns == ()
        assert b.sql("SELECT count(*) AS n FROM t").rows() == [{"n": 2}]
        b.add_table("t", [{"a": 1, "c": "X"}], key="a", partial=True)
        assert sorted((r["a"], r["b"], r["c"]) for r in b["t"].rows()) == [(1, None, "X"), (2, "y", "z")]
        b.add_table("empty", [], types={"a": "BIGINT"})
        b.add_table("empty", [{"a": 1}], key="a")
        assert b["empty"].key_columns == ("a",)


def test_file_batches_commit_once_and_replace_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import laceleaf.sources.tables as ti

    monkeypatch.setattr(ti, "_TABLE_BATCH_ROWS", 2)
    path = tmp_path / "rows.csv"
    path.write_text("x\n1\n2\n1\n3\n4\n", encoding="utf8")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"x": 9}])
        rev = b.catalog.head_revision()
        rel = b.add_table("items", path, mode="replace")
        assert b.catalog.head_revision() == rev + 1
        assert (rel.summary.added, rel.summary.removed) == (5, 1)
        assert sorted(r["x"] for r in rel.rows()) == [1, 1, 2, 3, 4]
        b.add_table("items", path)
        assert len({r["unit_ref"] for r in b["items"].rows()}) == 10


def test_bad_later_file_batch_rolls_back_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import laceleaf.sources.tables as ti

    monkeypatch.setattr(ti, "_TABLE_BATCH_ROWS", 2)
    path = tmp_path / "rows.csv"
    path.write_text("x\n1\n2\nbad\n", encoding="utf8")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        original = b.add_table("items", [{"x": 9}]).rows()
        rev = b.catalog.head_revision()
        with pytest.raises(LaceleafError):
            b.add_table("items", path, types={"x": int}, infer_types=False, mode="replace")
        assert b.catalog.head_revision() == rev
        assert b["items"].rows() == original


@pytest.mark.parametrize("kind", ["arrow", "duckdb"])
def test_columnar_input_preserves_rows_across_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    import duckdb

    import laceleaf.sources.tables as ti

    monkeypatch.setattr(ti, "_TABLE_BATCH_ROWS", 2)
    data = pa.table({"x": [1, 2, 3, 1, 4]})
    source = data if kind == "arrow" else duckdb.from_arrow(data)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        rel = b.add_table("items", source)
        assert rel.summary.added == 5
        assert sorted(r["x"] for r in rel.rows()) == [1, 1, 2, 3, 4]


def test_many_batches_share_one_part_and_preserve_previous_rows(tmp_path: Path) -> None:
    batches = [pa.record_batch({"id": [i], "body": ["abc" * 5000]}) for i in range(40)]
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("books", pa.Table.from_batches(batches))
        assert len(list((tmp_path / "b/data/books").glob("*.parquet"))) == 1
        for i in range(40, 75):
            b.add_table("books", pa.table({"id": [i], "body": ["d"]}))
        assert sorted(row["id"] for row in b["books"].rows()) == list(range(75))


def test_jsonl_columns_first_seen_after_sample(tmp_path: Path) -> None:
    src = tmp_path / "late.jsonl"
    src.write_text('{"id":1}\n' * 25000 + '{"id":2,"late":"yes"}\n')
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", src)
        assert b.sql("select late from t where id=2").rows() == [{"late": "yes"}]


def test_keyless_scan_excludes_tombstones_across_parts(tmp_path: Path) -> None:
    from laceleaf.core.keyed_write import RowRef

    with laceleaf.open(tmp_path / "b", create=True) as b:
        ref = b.add_table("t", [{"x": 1}]).rows()[0]["unit_ref"]
        b.add_table("t", [{"x": 1}, {"x": 2}], mode="append")
        b.core.write_keyed("t", [], keys=(), delete_keys=[RowRef(unit_ref=ref)])
        rows = b["t"].rows()
        assert sorted(r["x"] for r in rows) == [1, 2]
        assert ref not in {r["unit_ref"] for r in rows}
