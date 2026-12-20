"""Named snapshots: a saved copy of the manifest that GC treats as live, opened read-only or restored."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf

CALLS: Counter = Counter()


def make_lab(version: int) -> Any:
    @laceleaf.tool(columns={"v": int}, name="lab", version=version)
    def lab(row: laceleaf.Row) -> dict[str, Any]:
        CALLS["lab"] += 1
        return {"v": int(row["id"]) * version, "cite": row.cite(str(row["text"]), field="text")}
    return lab


@laceleaf.tool(columns={"n": int})
def extra(row: laceleaf.Row) -> dict[str, Any]:
    return {"n": int(row["id"])}


def _parts(entry: Any) -> set[str]:
    if isinstance(entry, str):
        return {entry} if entry.endswith(".parquet") else set()
    if isinstance(entry, dict):
        entry = list(entry.values())
    if isinstance(entry, (list, tuple)):
        return set().union(*(_parts(v) for v in entry)) if entry else set()
    return set()


def _blobs(b: laceleaf.Bucket, manifest: Any) -> set[str]:
    files = [e["current"] for e in manifest["relations"].values() if e["kind"] == "files" and e["current"]]
    return {str(blob) for current in files
            for (blob,) in b.store.con.execute(f"SELECT blob FROM {b.store.scan(current)}").fetchall()}


def _rows(b: laceleaf.Bucket, sql: str) -> list[tuple[Any, ...]]:
    return sorted(b.sql(sql).fetchall())


def _status(b: laceleaf.Bucket) -> list[tuple[Any, ...]]:
    return sorted((r[0], r[1], r[2]) for r in b.status().fetchall())


def _seed(b: laceleaf.Bucket) -> None:
    CALLS.clear()
    b.add_table("t", pa.table({"id": [1, 2, 3], "text": ["alpha one", "beta two", "gamma three"]}), key="id")
    b.run(make_lab(1), over="t", into="lab")
    b.run(extra, over="t", into="extra")


def test_snapshot_handle_reads_old_rows_status_citations_and_search(b, tmp_path):
    _seed(b)
    old_t = _rows(b, "SELECT id, text FROM t")
    old_lab = _rows(b, "SELECT v FROM lab")
    old_status = _status(b)
    cite = b.sql("SELECT cite FROM lab_evidence ORDER BY result_ref").fetchall()[0][0]
    assert b.read(cite).quote == "alpha one"
    assert len(b.search("t", "alpha", column="text").fetchall()) == 1
    b.snapshot("published-dec-1")

    b.add_table("t", pa.table({"id": [1, 4], "text": ["delta changed", "epsilon four"]}), key="id")
    b.run(make_lab(2), over="t", into="lab")
    b.drop("extra")
    assert _rows(b, "SELECT v FROM lab") != old_lab
    assert b.search("t", "alpha", column="text").fetchall() == []
    indexes = sorted(p.name for p in (b.path / "indexes" / "fts").iterdir())

    with laceleaf.open(b.path, snapshot="published-dec-1") as old:
        assert _rows(old, "SELECT id, text FROM t") == old_t
        assert _rows(old, "SELECT v FROM lab") == old_lab
        assert _rows(old, "SELECT n FROM extra") == [(1,), (2,), (3,)]
        assert _status(old) == old_status
        assert old.read(cite).quote == "alpha one"
        assert len(old.search("t", "alpha", column="text").fetchall()) == 1
    assert sorted(p.name for p in (b.path / "indexes" / "fts").iterdir()) == indexes   # built in memory


def test_restore_is_a_new_commit_and_can_be_undone(b):
    _seed(b)
    b.snapshot("a")
    a_lab, a_status = _rows(b, "SELECT v FROM lab"), _status(b)
    b.add_table("t", pa.table({"id": [4], "text": ["delta four"]}), key="id")
    b.run(make_lab(2), over="t", into="lab")
    b.drop("extra")
    b.snapshot("b")
    b_lab, b_status = _rows(b, "SELECT v FROM lab"), _status(b)
    assert b_lab != a_lab

    version = b.store.manifest["version"]
    b.restore("a")
    assert b.store.manifest["version"] == version + 1
    assert _rows(b, "SELECT v FROM lab") == a_lab
    assert _status(b) == a_status
    assert _rows(b, "SELECT n FROM extra") == [(1,), (2,), (3,)]

    b.restore("b")
    assert b.store.manifest["version"] == version + 2
    assert _rows(b, "SELECT v FROM lab") == b_lab
    assert _status(b) == b_status
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.sql("SELECT * FROM extra")
    assert e.value.code in ("unknown_name", "invalid_sql")

    # A row added after a restore takes a fresh id: no unit ref handed out since the snapshot is reused.
    handed_out = {r for r, in b.sql("SELECT unit_ref FROM t").fetchall()}
    b.restore("a")
    b.add_table("t", pa.table({"id": [5], "text": ["eps"]}), key="id")
    assert b.sql("SELECT unit_ref FROM t WHERE id = 5").fetchone()[0] not in handed_out


def test_restore_brings_back_recipes_and_published_layers(b):
    CALLS.clear()
    b.add_table("t", pa.table({"id": [1, 2], "text": ["a", "b"]}), key="id")
    b.define("lab", make_lab(1), over="t")
    b.refresh()
    b.snapshot("v1")
    v1 = _rows(b, "SELECT v FROM lab")
    b.define("lab", make_lab(2), over="t")
    b.refresh()
    assert _rows(b, "SELECT v FROM lab") != v1
    calls = CALLS["lab"]

    b.restore("v1")
    assert _rows(b, "SELECT v FROM lab") == v1
    b.refresh()
    assert CALLS["lab"] == calls   # the old layer's results came back; nothing reran


def test_writes_through_a_snapshot_handle_are_read_only(b):
    _seed(b)
    b.snapshot("s")
    with laceleaf.open(b.path, snapshot="s") as old:
        attempts = [
            lambda: old.add_table("t", pa.table({"id": [9], "text": ["x"]}), key="id"),
            lambda: old.run(make_lab(1), over="t", into="lab"),
            lambda: old.drop("extra"),
            lambda: old.save_view("w", "SELECT * FROM t"),
            lambda: old.snapshot("s2"),
            lambda: old.restore("s"),
            lambda: old.drop_snapshot("s"),
        ]
        for attempt in attempts:
            with pytest.raises(laceleaf.LaceleafError) as e:
                attempt()
            assert e.value.code == "read_only"
    assert [s["name"] for s in b.snapshots()] == ["s"]
    assert "s2" not in {s["name"] for s in b.snapshots()}


@pytest.mark.parametrize("name", ["", "a/b", "a\\b", "..", ".hidden", "a\x00b", "x" * 200, 7, None])
def test_snapshot_names_are_plain(b, name):
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.snapshot(name)
    assert e.value.code == "invalid_argument"


def test_snapshot_repeat_is_a_noop_only_when_identical(b):
    _seed(b)
    b.snapshot("s")
    first = b.snapshots()
    b.snapshot("s")
    assert b.snapshots() == first
    b.add_table("t", pa.table({"id": [9], "text": ["x"]}), key="id")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.snapshot("s")
    assert e.value.code == "name_collision"
    for call in (lambda: laceleaf.open(b.path, snapshot="nope"), lambda: b.restore("nope"),
                 lambda: b.drop_snapshot("nope")):
        with pytest.raises(laceleaf.LaceleafError) as e:
            call()
        assert e.value.code == "unknown_name"
    with pytest.raises(laceleaf.LaceleafError) as e:
        laceleaf.open(b.path, create=True, snapshot="s")
    assert e.value.code == "invalid_argument"


def test_snapshots_survive_reopen(b):
    _seed(b)
    b.snapshot("one")
    version = b.store.manifest["version"]
    b.add_table("t", pa.table({"id": [4], "text": ["d"]}), key="id")
    b.snapshot("two")
    path = b.path
    b.close()
    with laceleaf.open(path) as again:
        listed = again.snapshots()
        assert [s["name"] for s in listed] == ["one", "two"]
        assert listed[0]["revision"] == version
        assert listed[0]["created"] <= listed[1]["created"]
        with laceleaf.open(path, snapshot="one") as old:
            assert len(old.sql("SELECT * FROM t").fetchall()) == 3


def test_snapshots_and_status_are_json_ready(b: laceleaf.Bucket) -> None:
    _seed(b)
    b.snapshot("initial")
    b.add_table("t", pa.table({"id": [4], "text": ["d"]}), key="id")
    b.snapshot("after-update")

    snaps = b.snapshots()
    assert json.loads(json.dumps(snaps)) == snaps
    assert [s["name"] for s in snaps] == ["initial", "after-update"]
    for s in snaps:
        assert isinstance(s["created"], str)
        parsed = datetime.fromisoformat(s["created"])
        assert parsed.tzinfo is not None

    status_recs = b.status().to_records()
    assert status_recs
    assert json.loads(json.dumps(status_recs)) == status_recs
    ran_ats = [r["ran_at"] for r in status_recs if r["ran_at"] is not None]
    assert ran_ats
    for ts in ran_ats:
        assert isinstance(ts, str)
        assert datetime.fromisoformat(ts).tzinfo is not None


class Ledger:
    """Every unit_ref a relation has shown, with the content it stood for. A ref must never stand for two."""

    def __init__(self, b: laceleaf.Bucket, sql: str) -> None:
        self.b, self.sql, self.seen = b, sql, {}

    def take(self) -> set[str]:
        refs = set()
        for ref, content in self.b.sql(self.sql).fetchall():
            assert self.seen.setdefault(ref, content) == content, f"{ref} reissued for different content"
            # the bound the revision floor rests on: no version issued exceeds the commit counter
            assert int(ref.rpartition(".")[2]) <= self.b.store.manifest["version"]
            refs.add(ref)
        return refs


def _table_ledger(b: laceleaf.Bucket) -> Ledger:
    return Ledger(b, "SELECT unit_ref, text FROM docs")


def test_restore_never_reissues_an_edited_rows_ref(b):
    b.add_table("docs", pa.table({"id": [1], "text": ["A"]}), key="id")
    ledger = _table_ledger(b)
    ledger.take()
    b.snapshot("s")
    b.add_table("docs", pa.table({"id": [1], "text": ["B"]}), key="id")
    before = ledger.take()
    b.restore("s")
    b.add_table("docs", pa.table({"id": [1], "text": ["C"]}), key="id")
    after = ledger.take()
    assert before.isdisjoint(after)


def test_restore_never_reissues_a_dropped_relations_ref(b):
    b.add_table("docs", pa.table({"id": [1], "text": ["A"]}), key="id")
    ledger = _table_ledger(b)
    b.snapshot("s")
    b.add_table("docs", pa.table({"id": [2], "text": ["B"]}), key="id")
    ledger.take()
    b.drop("docs")
    b.restore("s")
    b.add_table("docs", pa.table({"id": [3], "text": ["C"]}), key="id")
    ledger.take()


def test_restore_never_reissues_a_files_ref(b, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    a = folder / "a.txt"
    a.write_text("A")
    b.add_files("docs", [a])
    ledger = Ledger(b, "SELECT unit_ref, sha256 FROM docs")
    ledger.take()
    b.snapshot("s")
    a.write_text("BB")
    b.add_files("docs", [a])
    (folder / "b.txt").write_text("new after snapshot")
    b.add_files("docs", [folder / "b.txt"])
    ledger.take()
    b.drop("docs")
    b.restore("s")
    a.write_text("CCC")
    b.add_files("docs", [a])
    (folder / "c.txt").write_text("another new file")
    b.add_files("docs", [folder / "c.txt"])
    ledger.take()


def test_restore_never_reissues_a_synced_files_ref(b, tmp_path):
    folder = tmp_path / "drop"
    folder.mkdir()
    (folder / "a.txt").write_text("A")
    b.sync_folder("docs", folder)
    ledger = Ledger(b, "SELECT unit_ref, sha256 FROM docs")
    ledger.take()
    b.snapshot("s")
    (folder / "a.txt").write_text("BB")
    (folder / "b.txt").write_text("new")
    b.sync_folder("docs", folder)
    ledger.take()
    for content in ("CCC", "DDDD"):   # restore twice: the bound holds across repeated restores
        b.restore("s")
        (folder / "a.txt").write_text(content)
        (folder / "b.txt").write_text(content + " b")
        b.sync_folder("docs", folder)
        ledger.take()


def test_refs_before_and_after_repeated_restores_are_disjoint_where_data_differs(b):
    b.add_table("docs", pa.table({"id": [1, 2], "text": ["A1", "A2"]}), key="id")
    ledger = _table_ledger(b)
    ledger.take()
    b.snapshot("s")
    for i in range(3):
        b.add_table("docs", pa.table({"id": [1, 3 + i], "text": [f"B{i}", f"N{i}"]}), key="id")
        ledger.take()
        b.add_table("docs", pa.table({"id": [2], "text": [f"E{i}"]}), key="id", mode="replace")
        ledger.take()
        b.delete_rows("docs", [2])
        b.restore("s")
        assert ledger.take() == {r for r, in b.sql("SELECT unit_ref FROM docs").fetchall()}


def _listing(root: Any) -> list[tuple[str, int, int, bytes]]:
    import hashlib
    out = []
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        digest = hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b""
        out.append((str(p.relative_to(root)), st.st_mode, st.st_mtime_ns, digest))
    return out


def test_a_snapshot_handle_never_writes_into_the_bucket_directory(b, tmp_path):
    import os
    import stat

    from conftest import make_wav

    b.add_files("packets", [make_pdf(tmp_path / "p.pdf", ["Alpha", "Beta"])])
    b.add_table("t", pa.table({"id": [1], "text": ["a"]}), key="id")
    b.snapshot("s")
    path = b.path
    b.close()
    wav = make_wav(tmp_path / "w.wav", 1).read_bytes()

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def audio(row: laceleaf.Row) -> dict[str, Any]:
        return {"doc": row.new_document(wav, name="clip.wav")}

    dirs = {d: d.stat().st_mode for d in [path, *(p for p in path.rglob("*") if p.is_dir())]}
    before = _listing(path)
    for d in dirs:
        d.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with laceleaf.open(path, snapshot="s") as old:
            ref = old.sql("SELECT unit_ref FROM packets").fetchone()[0]
            png = old.render_page(ref, page=1)
            assert png.is_file() and path not in png.parents
            temp = old.sql("SELECT current_setting('temp_directory')").fetchone()[0]
            assert not str(temp).startswith(str(path))
            assert old.sql("SELECT count(*) FROM (SELECT * FROM range(300000) ORDER BY random())").fetchone()[0] == 300000
            result = old.run(audio, over="t")
            assert result.summary.failed == 0
        assert not png.exists()   # the private scratch directory goes with the handle
    finally:
        for d, mode in dirs.items():
            d.chmod(mode)
    assert _listing(path) == before
    assert os.access(path, os.W_OK)


def test_every_public_mutator_refuses_on_a_snapshot_handle(b):
    CALLS.clear()
    b.add_table("t", pa.table({"id": [1], "text": ["a"]}), key="id")
    lab = make_lab(1)
    b.define("r", lab, over="t")
    b.project("desk")
    b.refresh()
    b.snapshot("s")
    with laceleaf.open(b.path, snapshot="s") as old:
        attempts = {
            "define same": lambda: old.define("r", lab, over="t"),
            "define new": lambda: old.define("r2", lab, over="t"),
            "refresh all": lambda: old.refresh(),
            "refresh one": lambda: old.refresh("r"),
            "relation refresh": lambda: old["r"].refresh(),
            "project files": lambda: old.project("desk", files="SELECT 'x' AS file"),
            "project new": lambda: old.project("new"),
            "project refresh empty": lambda: old.project("desk").refresh(),
            "project define": lambda: old.project("desk").define("x", lab, over="t"),
            "run into": lambda: old.run(lab, over="t", into="lab2"),
            "relation run into": lambda: old["t"].run(lab, into="lab3"),
            "add_table": lambda: old.add_table("t", pa.table({"id": [2], "text": ["b"]}), key="id"),
            "delete_rows": lambda: old.delete_rows("t", [1]),
            "add_files": lambda: old.add_files("f", []),
            "sync_folder": lambda: old.sync_folder("f", b.path / "nope"),
            "format_views": lambda: old.format_views("f"),
            "save_view": lambda: old.save_view("w", "SELECT * FROM t"),
            "drop_view": lambda: old.drop_view("w"),
            "drop": lambda: old.drop("t"),
            "drop_files": lambda: old.drop_files("f", "x"),
            "snapshot": lambda: old.snapshot("s2"),
            "restore": lambda: old.restore("s"),
            "drop_snapshot": lambda: old.drop_snapshot("s"),
        }
        for label, attempt in attempts.items():
            with pytest.raises(laceleaf.LaceleafError) as e:
                attempt()
            assert e.value.code == "read_only", label
        assert old.project("desk").name == "desk"   # opening an existing project is a read
        assert _rows(old, "SELECT v FROM r") == [(1,)]
        assert old.run(lab, over="t").summary.failed == 0   # an unsaved preview run is a read too


def test_snapshot_names_differing_only_by_case_are_refused(b):
    _seed(b)
    b.snapshot("v1")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.snapshot("V1")
    assert e.value.code == "name_collision"


def test_listing_skips_a_snapshot_dropped_while_listing(b):
    import threading

    _seed(b)
    to_drop = [f"drop-{i}" for i in range(12)]
    for name in to_drop:
        b.snapshot(name)
    b.snapshot("keep")

    start = threading.Barrier(2, timeout=10.0)
    done = threading.Event()
    observed: list[list[str]] = []
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            with laceleaf.open(b.path) as other:
                start.wait()
                while not done.is_set():
                    snaps = other.snapshots()
                    assert all(set(s) == {"name", "created", "revision"} for s in snaps)
                    observed.append([s["name"] for s in snaps])
                observed.append([s["name"] for s in other.snapshots()])
        except BaseException as exc:
            errors.append(exc)
            start.abort()

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        try:
            start.wait()
        except threading.BrokenBarrierError:
            if not errors:
                raise
        if not errors:
            for name in to_drop:
                b.drop_snapshot(name)
    finally:
        done.set()
        start.abort()
        thread.join(timeout=10)

    assert not thread.is_alive()
    assert not errors, errors
    assert observed
    valid_names = set(to_drop) | {"keep"}
    prev = valid_names
    for names in observed:
        current = set(names)
        assert "keep" in current
        assert current <= prev, f"snapshot listing grew or saw unexpected names: {current - prev}"
        prev = current
    assert [s["name"] for s in b.snapshots()] == ["keep"]


def test_a_handle_never_switches_to_a_recreated_snapshot(b):
    b.add_table("t", pa.table({"id": [1], "text": ["a"]}), key="id")
    b.snapshot("a")
    with laceleaf.open(b.path, snapshot="a") as old:
        assert len(old.sql("SELECT * FROM t").fetchall()) == 1
        b.drop_snapshot("a")
        b.add_table("t", pa.table({"id": [2], "text": ["b"]}), key="id")
        b.snapshot("a")
        with pytest.raises(laceleaf.LaceleafError) as e:
            old.sql("SELECT * FROM t").fetchall()
        assert e.value.code == "gone"
    with laceleaf.open(b.path, snapshot="a") as fresh:
        assert len(fresh.sql("SELECT * FROM t").fetchall()) == 2


def test_a_handle_on_a_dropped_snapshot_says_so(b):
    b.add_table("t", pa.table({"id": [1], "text": ["a"]}), key="id")
    b.snapshot("a")
    with laceleaf.open(b.path, snapshot="a") as old:
        b.drop_snapshot("a")
        with pytest.raises(laceleaf.LaceleafError) as e:
            old.sql("SELECT * FROM t").fetchall()
        assert e.value.code == "gone"


def test_extract_in_images_mode_on_a_read_only_snapshot_writes_nothing(b, tmp_path, monkeypatch):
    import json
    import stat
    import sys
    from types import SimpleNamespace

    import pydantic

    import laceleaf_tools

    class Found(pydantic.BaseModel):
        entity: str

    def completion(**kwargs: Any) -> Any:
        content = json.dumps({"found": [{"field": "entity", "value": "Alpha", "quote": "", "page": 1, "bbox": []}]})
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                                        message=SimpleNamespace(content=content, refusal=None))])

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    b.add_files("packets", [make_pdf(tmp_path / "p.pdf", ["Alpha"])])
    b.snapshot("s")
    path = b.path
    b.close()
    dirs = {d: d.stat().st_mode for d in [path, *(p for p in path.rglob("*") if p.is_dir())]}
    before = _listing(path)
    for d in dirs:
        d.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with laceleaf.open(path, snapshot="s") as old:
            tool = laceleaf_tools.extract(schema=Found, input_mode="images", model="openai/fake", dpi=72)
            result = old.run(tool, over=old.pages("packets"))
            assert result.summary.failed == 0, result.failures
    finally:
        for d, mode in dirs.items():
            d.chmod(mode)
    assert _listing(path) == before
