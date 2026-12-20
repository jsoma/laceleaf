"""Core v1 acceptance cases. Each client owns a separate process, bucket handle and stream."""

import json
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from select import select

import pytest

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures"


@pytest.fixture(params=["rust", "ctypes"])
def driver(request):
    if request.param == "rust":
        return [os.environ["LACELEAF_PROBE"]]
    return [sys.executable, str(HERE / "ffi_probe.py")]


@contextmanager
def client(driver, root):
    with subprocess.Popen(
        [*driver, str(root)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as child:

        def send(op, **args):
            print(json.dumps({"op": op, **args}, allow_nan=False), file=child.stdin, flush=True)
            assert select([child.stdout], [], [], 30)[0], f"{op} timed out (writer blocked by reader?)"
            line = child.stdout.readline()
            assert line, f"probe exited during {op}"
            return json.loads(line)

        def call(op, **args):
            reply = send(op, **args)
            assert "error" not in reply, (op, reply)
            if isinstance(reply["ok"], dict):
                assert not reply["ok"].get("conflicts"), reply
            return reply["ok"]

        try:
            yield call, send, child
            if child.poll() is None:
                child.stdin.close()
                assert child.wait(timeout=10) == 0
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def drain(call):
    import pyarrow as pa

    with pa.ipc.open_stream(call("drain")) as stream:
        return stream.read_all().to_pylist()


def query(call, sql):
    call("query", sql=sql)
    return drain(call)


def catalog(root, sql):
    with closing(sqlite3.connect((root / "project.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(sql).fetchall()


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_identity(driver, tmp_path):
    with client(driver, tmp_path) as (call, _, _):
        for category, cases in fixture("identity_v2.json").items():
            for case in cases:
                expected = case.pop("expected")
                quote = case.pop("expected_quote", None)
                result = call("identity", category=category, **case)
                assert result["result"] == expected, case
                if quote is not None:
                    assert result["quote"] == quote


def test_patch_fixture(driver, tmp_path):
    with client(driver, tmp_path) as (call, _send, _):
        patch = fixture("patch_v2.json")
        define(call, "labels", "mutable", ["page", "code"], page="BIGINT", code="VARCHAR", label="VARCHAR")
        call("write_mutable", relation="labels", rows=[dict(page=7, code="old", label="first")], overwrite=True)
        # First submit the original fixture with its exact composite delete precondition.
        actual = row_ref(tmp_path, "labels")
        if actual != "labels:1.0":
            response = _send("apply_patch_v2", patch=patch)
            [failed] = response["ok"]["conflicts"]
            assert failed["conflicts"][0]["key"] == [7, "old"]
            assert query(call, "SELECT code FROM labels") == [{"code": "old"}]
            patch["edits"][0]["expected_unit_refs"][1][1] = actual
        call("apply_patch_v2", patch=patch)
        assert query(call, "SELECT page, code, label FROM labels") == patch["edits"][0]["rows"]


def row_ref(root, table):
    [(ref,)] = catalog(root, f"SELECT unit_ref FROM mutable_rows WHERE relation='{table}' AND NOT deleted")
    return ref


def define(call, name, kind, keys, **columns):
    schema = [{"name": key, "type": value, "nullable": False} for key, value in columns.items()]
    call("define_relation", name=name, kind=kind, key_cols=keys, schema=schema)


def people(call, name="people"):
    define(
        call,
        name,
        "bulk",
        ["source_id", "item_key"],
        source_id="VARCHAR",
        item_key="VARCHAR",
        caption="VARCHAR",
        generation="VARCHAR",
    )


def views(call):
    call("define_relation", name="labeled_items", kind="view", sql_def="SELECT item_key, caption FROM people")
    call(
        "define_relation",
        name="labeled_summary",
        kind="view",
        sql_def="SELECT caption, count(*) AS n FROM labeled_items GROUP BY caption",
    )


def person(key, generation, page="page7"):
    return dict(source_id=page, item_key=key, caption=key, generation=generation)


def correction(value):
    return dict(target_relation="people", subject_key=["page7", "Alice"], field="caption", value=value)


def active_parts(root):
    return {
        root / path
        for (path,) in catalog(root, "SELECT rel_path FROM bulk_parts WHERE relation='people' AND retired_rev IS NULL")
    }


@pytest.mark.parametrize("kill", [False, True], ids=["close", "sigkill"])
def test_one_revision(driver, tmp_path, kill):
    sql = "SELECT generation, caption FROM people"
    with client(driver, tmp_path) as (write, send, _):
        people(write)
        bulk(write, [person("Alice", "old")], overrides=[correction("old edit")], overwrite_overrides=True)
        old = [{"generation": "old", "caption": "old edit"}]
        assert query(write, sql) == old
        previous = active_parts(tmp_path)
        assert previous
        with client(driver, tmp_path) as (read, _, child):
            read("query", sql=sql)
            args = dict(replace_all=True, overrides=[correction("new edit")])
            rows = [person("Alice", "new")]
            stale = [[[["page7", "Alice"], "caption"], "stale"]]
            reply = bulk(send, rows, expected_unit_refs=stale, **args)
            [conflict] = reply["ok"]["conflicts"]
            assert conflict["actual_row"] == "old edit"
            observed = conflict["actual_unit_ref"]
            assert observed
            assert active_parts(tmp_path) == previous
            assert query(write, sql) == old
            bulk(write, rows, expected_unit_refs=[[stale[0][0], observed]], **args)
            assert previous.isdisjoint(active_parts(tmp_path))
            assert write("gc")["skipped_busy"] is True
            assert all(p.exists() for p in previous)
            if kill:
                child.kill()
                assert child.wait(timeout=10) == -signal.SIGKILL
            else:
                assert drain(read) == old
            assert write("gc")["skipped_busy"] is False
            assert not any(p.exists() for p in previous)
        assert query(write, sql) == [{"generation": "new", "caption": "new edit"}]


def bulk(call, rows, *, relation="people", replaced=None, **options):
    return call(
        "commit_bulk_parquet",
        relation=relation,
        rows=[dict(row, _ll_unit_id=row["source_id"]) for row in rows],
        replaced_unit_ids=replaced if replaced is not None else sorted({r["source_id"] for r in rows}),
        **options,
    )


def citation(unit):
    return dict(unit_ref=unit, citation_ref="unit:" + unit, kind="WholeUnit", version=1, payload={})


def cite_page(unit):
    return dict(citation(unit), unit_id="page7")


def refs(call):
    return sorted(r["citation_ref"] for r in query(call, "SELECT citation_ref FROM citations"))


def test_replace_units(driver, tmp_path):
    with client(driver, tmp_path) as (call, _, _):
        people(call)
        people(call, "other")
        alice, bob = person("Alice", "A"), person("Bob", "A")
        carol = person("Carol", "A", "page8")
        bulk(call, [alice, bob, carol], citations=[cite_page("src:1.0")])
        bulk(call, [alice], relation="other", citations=[cite_page("src:2.0")])
        views(call)
        call("write_override", overrides=[correction("corrected")], overwrite=True)
        assert refs(call) == ["unit:src:1.0", "unit:src:2.0"]
        bulk(call, [bob, alice], citations=[cite_page("src:3.0")])
        assert refs(call) == ["unit:src:2.0", "unit:src:3.0"]
        sql = "SELECT item_key, caption FROM labeled_items ORDER BY item_key"
        assert query(call, sql) == [
            {"item_key": "Alice", "caption": "corrected"},
            {"item_key": "Bob", "caption": "Bob"},
            {"item_key": "Carol", "caption": "Carol"},
        ]
        bulk(call, [bob])
        assert query(call, sql) == [{"item_key": name, "caption": name} for name in ("Bob", "Carol")]
        assert refs(call) == ["unit:src:2.0"]
        [unmatched] = query(call, "SELECT subject_key_json FROM unmatched_overrides")
        assert json.loads(unmatched["subject_key_json"]) == ["page7", "Alice"]
        # 4 stale rows vs 2 live, so automatic compaction should have run.
        assert catalog(tmp_path, "SELECT live_rows, stale_rows FROM relations WHERE name='people'") == [(2, 0)]
        bulk(call, [], replaced=["page7"])
        call("compact_bulk", relation="people")
        assert query(call, sql) == [{"item_key": "Carol", "caption": "Carol"}]
        assert refs(call) == ["unit:src:2.0"]


def test_conflict(driver, tmp_path):
    with client(driver, tmp_path) as (call, send, _):
        define(call, "labels", "mutable", ["id"], id="BIGINT", label="VARCHAR")
        alice = {"id": 7, "label": "Alice"}
        bob = {"id": 7, "label": "Bob"}
        call("write_mutable", relation="labels", rows=[alice], expected_unit_refs=[[[7], None]])
        first = row_ref(tmp_path, "labels")
        edit = dict(relation="labels", rows=[alice], expected_unit_refs=[[[7], first]])
        patch = dict(fixture("patch_v2.json"), edits=[dict(edit, table="labels", key=["id"])], reviews=[])
        call("write_mutable", **dict(edit, rows=[bob]))
        latest = row_ref(tmp_path, "labels")
        assert first != latest
        for reply in (send("write_mutable", **edit), send("apply_patch_v2", patch=patch)):
            [conflict] = reply["ok"]["conflicts"]
            if "table" in conflict:
                [conflict] = conflict["conflicts"]
            assert conflict["key"] == [7]
            assert conflict["expected_unit_ref"] == first
            assert conflict["actual_unit_ref"] == latest
            assert conflict["actual_row"]["label"] == "Bob"
        assert query(call, "SELECT id, label FROM labels") == [bob]
        patch["edits"][0]["overwrite"] = True
        call("apply_patch_v2", patch=patch)
        assert query(call, "SELECT id, label FROM labels") == [alice]
        reviews = [dict(layer="labels", target=latest, reviewer=name, verdict="correct") for name in ("A", "B")]
        call("write_reviews", reviews=reviews)
        assert catalog(tmp_path, "SELECT reviewer FROM reviews ORDER BY reviewer") == [("A",), ("B",)]


def test_opaque(driver, tmp_path):
    payload = {"polygon": [[0, 0], [5, 0], [3, 4], [0, 0]], "bands": [3, 1]}
    with client(driver, tmp_path) as (call, _, _):
        define(call, "images", "mutable", ["id"], id="BIGINT", caption="VARCHAR")
        call("write_mutable", relation="images", rows=[dict(id=1, caption="original")], overwrite=True)
        parent = row_ref(tmp_path, "images")
        call(
            "write_citations",
            citations=[
                dict(
                    unit_ref=parent,
                    kind="raster_region",
                    version=2,
                    payload=payload,
                )
            ],
        )
        sql = "SELECT citation_ref, unit_ref, kind, version, payload_json FROM citations"
        [before] = query(call, sql)
        assert before["unit_ref"] == parent and before["version"] == 2
        assert before["kind"] == "raster_region" and before["citation_ref"]
        assert json.loads(before["payload_json"]) == payload
    with client(driver, tmp_path) as (call, _, _):
        call(
            "write_mutable", relation="images", rows=[dict(id=1, caption="edited")], expected_unit_refs=[[[1], parent]]
        )
    with client(driver, tmp_path) as (call, _, _):
        assert query(call, "SELECT caption FROM images") == [{"caption": "edited"}]
        assert query(call, sql) == [before]


def test_retention(driver, tmp_path):
    from hashlib import sha256

    root = tmp_path / "bucket"
    source = tmp_path / "input"
    source.mkdir()
    pdf = source / "a.pdf"
    original = b"%PDF-1.4\nA"
    digest = sha256(original).hexdigest()
    with client(driver, root) as (call, _, _):
        people(call)
        pdf.write_bytes(original)
        call("sync_folder", folder=str(source))
        bulk(
            call,
            [person("Alice", "A")],
            citations=[cite_page("src:1.0")],
            ledger_entries=[
                dict(
                    unit_id="page7",
                    produced_input_hash=digest,
                    tool_version="1",
                    settings_hash="s",
                    layer="people",
                    source_sha256s=[digest],
                )
            ],
        )
        pdf.write_bytes(b"%PDF-1.4\nreplacement B")
        call("sync_folder", folder=str(source))
        replacement = sha256(pdf.read_bytes()).hexdigest()
        assert catalog(root, "SELECT sha256 FROM files") == [(replacement,)]
        call("ledger_accept_changes", layer="people", entries=[dict(unit_id="page7", new_input_hash=replacement)])
        status = call(
            "ledger_pending",
            layer="people",
            tool_version="1",
            settings_hash="s",
            candidates=[dict(unit_id="page7", input_hash=replacement)],
        )
        assert status["settled"] == ["page7"]
        status = call(
            "ledger_pending",
            layer="people",
            tool_version="1",
            settings_hash="s",
            candidates=[dict(unit_id="page7", input_hash=sha256(b"C").hexdigest())],
        )
        assert status["pending"] == ["page7"]
        call("gc")
        assert catalog(
            root,
            "SELECT produced_input_hash, accepted_input_hash, tool_version FROM unit_ledger "
            "WHERE layer='people' AND unit_id='page7'",
        ) == [(digest, replacement, "1")]
        blob = Path("blobs") / digest[:2] / digest
        assert (root / blob).read_bytes() == original
        dest = tmp_path / "edition"
        call("publish_edition", out_dir=str(dest), include_blobs=True)
        assert (dest / blob).read_bytes() == original
        assert (dest / "blobs" / replacement[:2] / replacement).read_bytes() == pdf.read_bytes()


def test_publish(driver, tmp_path):
    import duckdb

    root, dest = tmp_path / "bucket", tmp_path / "edition"
    sql = "SELECT caption, n FROM labeled_summary ORDER BY caption"
    with client(driver, root) as (call, _, _):
        people(call)
        bulk(call, [person("Alice", "A"), person("Bob", "A")], citations=[cite_page("src:1.0")])
        views(call)
        call("write_override", overrides=[correction("Bob")], overwrite=True)
        call("write_citations", citations=[citation("src:2.0")])
        assert query(call, sql) == [{"caption": "Bob", "n": 2}]
        call("publish_edition", out_dir=str(dest))
    root.rename(tmp_path / "inaccessible")
    manifest = json.loads((dest / "manifest.json").read_text())
    with duckdb.connect(config={"threads": 1}) as db:
        for table in ["people", "citations"]:
            db.read_parquet(str(dest / manifest["tables"][table]["path"])).create_view(table)
        for view in ["labeled_items", "labeled_summary"]:
            db.execute(f"CREATE VIEW {view} AS " + manifest["views"][view])
        assert db.execute(sql).fetchall() == [("Bob", 2)]
        assert db.execute("SELECT citation_ref FROM citations ORDER BY 1").fetchall() == [
            ("unit:src:1.0",),
            ("unit:src:2.0",),
        ]


def test_full_replace_retires_only_own_citations(driver, tmp_path):
    with client(driver, tmp_path) as (call, _, _):
        for name, unit in [("people", "src:1.0"), ("other", "src:2.0")]:
            people(call, name)
            bulk(call, [person("Alice", "old")], relation=name, citations=[cite_page(unit)])
        bulk(call, [person("Bob", "new", "page8")], replace_all=True)
        assert refs(call) == ["unit:src:2.0"]


def test_partial_patch_preserves_other_fields(driver, tmp_path):
    with client(driver, tmp_path) as (call, _, _):
        define(call, "labels", "mutable", ["id"], id="BIGINT", caption="VARCHAR", note="VARCHAR")
        call("write_mutable", relation="labels", rows=[dict(id=1, caption="A", note="keep")], overwrite=True)
        edit = dict(
            table="labels",
            key=["id"],
            rows=[dict(id=1, caption="B")],
            partial=True,
            expected_unit_refs=[[[1], row_ref(tmp_path, "labels")]],
        )
        call("apply_patch_v2", patch=dict(fixture("patch_v2.json"), edits=[edit], reviews=[]))
        assert query(call, "SELECT caption, note FROM labels") == [{"caption": "B", "note": "keep"}]


def test_ipc_stream(driver, tmp_path):
    import pyarrow as pa

    with client(driver, tmp_path) as (call, _, _):
        call("query", sql="SELECT 1::BIGINT AS item WHERE false")
        with pa.ipc.open_stream(call("drain")) as stream:
            assert stream.schema.names == ["item"]
            assert stream.schema.field(0).type == pa.int64()
            assert stream.read_all().num_rows == 0
        call("query", sql="SELECT i FROM range(100000) t(i) ORDER BY i")
        with pa.ipc.open_stream(call("drain")) as stream:
            batches = list(stream)
            assert len(batches) > 1
            assert pa.Table.from_batches(batches).column("i").to_pylist() == list(range(100000))
