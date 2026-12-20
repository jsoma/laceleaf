"""Garbage collection keeps every part and blob the catalog names, and removes unreferenced parts."""
from __future__ import annotations

from typing import Any

import pyarrow as pa
from conftest import make_pdf

import laceleaf


def _layer_parts(b: laceleaf.Bucket, *names: str) -> set[str]:
    """Every catalog Parquet part for the named layers and their status/scopes backings."""
    targets = {n for name in names for n in (name, f"_status__{name}", f"_scopes__{name}")}
    with b.core.catalog.read() as rev:
        return {part for name in targets if (desc := rev.relations.get(name)) is not None for part in desc.parts}


def _assert_live_files_exist(b: laceleaf.Bucket) -> None:
    with b.core.catalog.read() as rev:
        for name, desc in rev.relations.items():
            for part in desc.parts:
                assert (b.path / "data" / part).exists(), f"{name}: {part} named by the catalog but missing"
    for collection in ("packets", "bundled.doc"):
        for (ref,) in b.sql(f'SELECT unit_ref FROM "{collection}"').fetchall():
            assert b.file_path(ref).is_file(), f"{collection}: blob for {ref} missing"


def _build(b: laceleaf.Bucket, tmp_path: Any) -> list[str]:
    b.add_table("items", pa.table({"id": [1, 2, 3, 4], "grp": ["a", "a", "b", "b"], "keep": [True, True, True, False]}), key="id")
    b.add_files("packets", [make_pdf(tmp_path / "p1.pdf", ["Alpha", "Beta"])])
    b.save_view("kept", "SELECT unit_ref, id, grp FROM items WHERE keep")

    @laceleaf.tool(columns={"doc": laceleaf.Document}, input="selection")
    def bundle(selection: Any) -> Any:
        for f in selection:
            yield {"key": f.file, "doc": f.pages(1, 1)}

    b.run(_plain_tool(), over="items", into="plain")
    b.run(_whole_tool(), over="items", into="whole")
    b.run(_whole_tool(), over="SELECT unit_ref, grp FROM items WHERE keep", into="whole_kept")
    b["items"].filter("keep").per("grp").run(_grouped_tool(), into="grouped")
    b.run(_plain_tool(), over="kept", into="scoped")
    b.run(bundle, over="packets", into="bundled")
    return ["plain", "whole", "whole_kept", "grouped", "scoped"]


def _check_layers(b: laceleaf.Bucket, layers: list[str]) -> None:
    for layer in layers:
        assert b.sql(f"SELECT count(*) FROM {layer}").fetchone()[0] > 0
        cites = b.sql(f"SELECT cite FROM {layer}_evidence").fetchall()
        assert cites, layer
        assert b.read(cites[0][0]).quote
    assert b.sql('SELECT count(*) FROM "bundled.doc"').fetchone()[0] == 1


def _whole_tool() -> Any:
    @laceleaf.tool(columns={"n": int}, input="selection")
    def whole(selection: Any) -> list[dict[str, Any]]:
        rows = list(selection)
        return [{"key": "all", "n": len(rows), "cite": rows[0].cite(str(rows[0]["grp"]), field="grp")}]

    return whole


def _grouped_tool() -> Any:
    @laceleaf.tool(columns={"n": int}, input="selection")
    def grouped(group: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(group), "cite": [r.cite(str(r["grp"]), field="grp") for r in group]}

    return grouped


def _plain_tool() -> Any:
    @laceleaf.tool(columns={"v": int})
    def plain(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": int(row["id"]), "cite": row.cite(str(row["grp"]), field="grp")}

    return plain


def test_replaced_membership_is_retired_and_collected(tmp_path):
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        layers = _build(b, tmp_path)
        old_parts = _layer_parts(b, "whole_kept", "grouped", "scoped")
        assert old_parts and all((b.path / "data" / part).exists() for part in old_parts)

        b.add_table("items", pa.table({"id": [5], "grp": ["b"], "keep": [True]}), key="id")
        for name in ("whole_kept", "grouped", "scoped"):
            b.drop(name)
        b.run(_whole_tool(), over="SELECT unit_ref, grp FROM items WHERE keep", into="whole_kept")
        b["items"].filter("keep").per("grp").run(_grouped_tool(), into="grouped")
        b.run(_plain_tool(), over="kept", into="scoped")

        new_parts = _layer_parts(b, "whole_kept", "grouped", "scoped")
        assert new_parts and new_parts.isdisjoint(old_parts)

        summary = b.gc()
        assert summary.parts == 0  # Already retired at publish.
        for part in old_parts:
            assert not (b.path / "data" / part).exists(), part
        for part in new_parts:
            assert (b.path / "data" / part).exists(), part

        assert b.sql("SELECT n FROM whole_kept").fetchall() == [(4,)]
        assert b.sql("SELECT grp, n FROM grouped ORDER BY grp").fetchall() == [("a", 2), ("b", 2)]
        assert b.sql("SELECT v FROM scoped ORDER BY v").fetchall() == [(1,), (2,), (3,), (5,)]
        _assert_live_files_exist(b)
        _check_layers(b, layers)


def test_full_source_grouping_writes_no_membership(tmp_path):
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        _build(b, tmp_path)

        @laceleaf.tool(columns={"n": int}, input="selection")
        def count(group: laceleaf.Selection) -> dict[str, Any]:
            return {"n": len(group)}

        b.run(count, over="items", into="by_grp", group_by=("grp",))
        assert b.sql("SELECT grp, n FROM by_grp ORDER BY grp").fetchall() == [("a", 2), ("b", 2)]

        with b.core.catalog.read() as rev:
            desc = rev.relations["by_grp"]
            assert desc.meta.get("selection") is True
            assert desc.meta.get("group_by") == ["grp"]
            assert "scopes" not in desc.meta
            assert desc.parts and all(part.startswith("by_grp/part-") for part in desc.parts)
            assert "scopes" in rev.relations["scoped"].meta
        assert not list((b.path / "data" / "by_grp").glob("members-*"))

        # Membership is derived live from the full source: adding a row only invalidates that group.
        b.add_table("items", pa.table({"id": [5], "grp": ["b"], "keep": [True]}), key="id")
        rerun = b.run(count, over="items", into="by_grp", group_by=("grp",)).summary
        assert rerun.reused == 1 and rerun.processed == 1
        assert b.sql("SELECT grp, n FROM by_grp ORDER BY grp").fetchall() == [("a", 2), ("b", 3)]
        assert not list((b.path / "data" / "by_grp").glob("members-*"))


def test_drop_removes_every_part_of_a_grouped_layer(tmp_path):
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        layers = _build(b, tmp_path)
        parts = _layer_parts(b, "grouped")
        assert parts and all((b.path / "data" / part).exists() for part in parts)

        b.drop("grouped")
        assert "grouped" not in b.names()
        with b.core.catalog.read() as rev:
            assert "grouped" not in rev.relations
            assert "_status__grouped" not in rev.relations

        summary = b.gc()
        assert summary.parts == 0  # Already retired at publish.
        for part in parts:
            assert not (b.path / "data" / part).exists(), part

        _assert_live_files_exist(b)
        _check_layers(b, [layer for layer in layers if layer != "grouped"])


def test_ingest_reclaims_only_retired_parts_and_retries_pins(tmp_path):
    import sqlite3

    from laceleaf.core.engine import MAX_PARTS

    root = tmp_path / "ingest"
    data = root / "data"

    def files():
        return {p.relative_to(data).as_posix(): p.stat().st_size for p in data.rglob("*.parquet")}

    def parts(rev):
        return {p for desc in rev.relations.values() for p in desc.parts}

    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 0}], key="id")
        initial = files()
        with b.catalog.read() as reader:
            for i in range(1, 2 * MAX_PARTS + 2):
                b.add_table("items", [{"id": i}], key="id")
                if i == MAX_PARTS + 1:
                    b.snapshot("middle")
                    with b.catalog.read("middle") as snap:
                        saved = parts(snap)
                with b.catalog.read() as head:
                    live = parts(head) | parts(reader)
                    if i >= MAX_PARTS + 1:
                        live |= saved
                    disk = files()
                    assert set(disk) == live
                    assert sum(disk.values()) <= (2 * MAX_PARTS + 1) * sum(initial.values()) * 2
            assert b.core.query_rows("SELECT id FROM items", rev=reader) == [{"id": 0}]
        assert initial.keys() <= files().keys()  # pending until next publish
    with laceleaf.open(root) as b:
        b.snapshot("end")
        assert initial.keys().isdisjoint(files())
        with sqlite3.connect(root / "catalog.sqlite3") as db:
            assert db.execute("SELECT count(*) FROM pending_reclaim").fetchone() == (0,)
        b.restore("middle")
        assert b.sql("SELECT id FROM items ORDER BY id").fetchall() == [(i,) for i in range(MAX_PARTS + 2)]
        b.drop_snapshot("end")
        assert set(files()) == saved


def test_automatic_cleanup_retries_failed_unlink_without_scanning(tmp_path, monkeypatch):
    from pathlib import Path

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        (old,) = (b.path / "data" / "items").glob("*.parquet")
        orphan = old.with_name("orphan.parquet")
        orphan.touch()
        unlink = Path.unlink

        def fail_once(path, *args, **kwargs):
            if path == old:
                raise PermissionError(path)
            return unlink(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", fail_once)
            b.add_table("items", [{"id": 2}], key="id", mode="replace")
        assert old.exists()
        assert b.sql("SELECT id FROM items").fetchall() == [(2,)]
        b.snapshot("next")
        assert not old.exists()
        assert orphan.exists()
        assert b.gc().parts == 1
        assert not orphan.exists()


def test_pending_reclaim_skips_unchanged_pins(tmp_path, monkeypatch):
    with laceleaf.open(tmp_path / "pins", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        old, = (b.path / "data" / "items").glob("*.parquet")
        with b.catalog.read():
            b.add_table("items", [{"id": 2}], key="id", mode="replace")
            assert old.exists()
            with monkeypatch.context() as patch:
                def unexpected(*args, **kwargs):
                    raise AssertionError("rescanned a still-pinned revision")

                patch.setattr(b.catalog, "reclaim", unexpected)
                b.snapshot("while_pinned")
        b.snapshot("released")
        assert not old.exists()


def test_reclaim_continues_after_one_unlink_failure(tmp_path, monkeypatch):
    with laceleaf.open(tmp_path / "retry", create=True) as b:
        for i in range(2):
            b.add_table("items", [{"id": i}], key="id")
        parts = sorted((b.path / "data" / "items").glob("*.parquet"))
        assert len(parts) == 2
        original = b.catalog._unlink_retired

        def unlink(part):
            if part.endswith(parts[0].name):
                raise PermissionError(part)
            original(part)

        with monkeypatch.context() as patch:
            patch.setattr(b.catalog, "_unlink_retired", unlink)
            b.add_table("items", [{"id": 3}], key="id", mode="replace")
        assert parts[0].exists() and not parts[1].exists()
        b.snapshot("after_retry")
        assert not parts[0].exists()


def test_compaction_keeps_only_published_and_final_parts(tmp_path, monkeypatch):
    import shutil

    with laceleaf.open(tmp_path / "compact", create=True) as b:
        b.add_table("items", [{"id": 0}], key="id")
        root = b.path / "data"
        old, = (root / "items").glob("*.parquet")
        parts = [old.relative_to(root).as_posix()]
        for i in range(5):
            name = f"items/new{i}.parquet"
            shutil.copyfile(old, root / name)
            parts.append(name)
        monkeypatch.setattr("laceleaf.core.engine.MAX_PARTS", 2)
        packed = b.core._append_run_part("items", tuple(parts[:-1]), parts[-1])
        assert {p.relative_to(root).as_posix() for p in root.rglob("*.parquet")} == set(parts[:-1]) | set(packed)
