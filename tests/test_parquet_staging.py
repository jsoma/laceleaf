"""Interleave a second connection at the exact point the import writes Parquet."""
import sqlite3
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import laceleaf
from laceleaf.errors import LaceleafError


@pytest.mark.parametrize("key", [None, "x"])
@pytest.mark.parametrize("conflict", ["unrelated", "append", "restore"])
def test_import_interleaving(tmp_path, monkeypatch, conflict, key):
    from laceleaf.sources import tables

    monkeypatch.setattr(tables, "_TABLE_BATCH_ROWS", 2)
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as b, laceleaf.open(path) as peer:
        b.add_table("items", [{"x": 0}], key=key)
        b.snapshot("initial")
        original = pq.ParquetWriter.write_table
        connect = peer.catalog._connect

        def impatient():
            db = connect()
            db.execute("PRAGMA busy_timeout=10")
            return db

        monkeypatch.setattr(peer.catalog, "_connect", impatient)
        calls = []

        def write(writer, *args, **kwargs):
            if not calls:
                calls.append(True)
                peer.add_table("side" if conflict == "unrelated" else "items", [{"x": 9}], key=key)
                if conflict == "restore":
                    peer.restore("initial")
            return original(writer, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetWriter, "write_table", write)
        data = pa.table({"x": [1, 2, 3]})
        if conflict != "unrelated":
            with pytest.raises(LaceleafError) as exc:
                b.add_table("items", data, key=key)
            assert exc.value.code == "bucket_busy"
            if conflict == "append":
                assert len(list((path / "data" / "items").glob("*.parquet"))) == 2
            assert not list((path / "stage").iterdir())
        else:
            b.add_table("items", data, key=key)
            assert peer["side"].rows()[0]["x"] == 9
        rows = peer["items"].rows()
        assert sorted(r["x"] for r in rows) == {"unrelated": [0, 1, 2, 3], "append": [0, 9], "restore": [0]}[conflict]
        assert len({r["unit_ref"] for r in rows}) == len(rows)


def test_busy_catalog(tmp_path, monkeypatch):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        connect = b.catalog._connect
        with closing(connect()) as other:
            other.execute("BEGIN IMMEDIATE")

            def impatient():
                db = connect()
                db.execute("PRAGMA busy_timeout=10")
                return db

            monkeypatch.setattr(b.catalog, "_connect", impatient)
            with pytest.raises(LaceleafError) as exc:
                b.add_table("items", [{"x": 1}])
            assert exc.value.code == "bucket_busy"
            assert isinstance(exc.value.__cause__, sqlite3.OperationalError)
