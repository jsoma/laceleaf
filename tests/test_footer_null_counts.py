"""Metadata-only null counts require complete, current storage statistics."""


def test_footer_null_counts(b):
    b.add_table("docs", [{"id": 1, "body": None}, {"id": 2, "body": "x"}], key="id")
    rev = b.revision
    assert b.footer_null_counts("docs", ["id", "body", "missing", "unit_ref"], 2, rev) == {
        "id": 0, "body": 1, "unit_ref": 0,
    }
    assert b.footer_null_counts("docs", ["body"], 2, rev - 1) == {}
    assert b.footer_null_counts("docs", ["body"], 3, rev) == {}
    b.add_table("docs", [{"id": 3, "body": "y"}], key="id", mode="append")
    assert b.footer_null_counts("docs", ["body"], 3, b.revision) == {"body": 1}
    b.add_table("docs", [{"id": 1, "body": "z"}], key="id", mode="append")
    assert b.footer_null_counts("docs", ["body"], 3, b.revision) == {}


def test_footer_without_statistics_is_unknown(b, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    b.add_table("docs", [{"id": 1, "body": "x"}], key="id")
    path = tmp_path / "no-stats.parquet"
    pq.write_table(pa.table({"id": [1], "body": ["x"]}), path, write_statistics=["id"])
    footer = pq.read_metadata(path)
    monkeypatch.setattr(pq, "read_metadata", lambda _: footer)
    assert b.footer_null_counts("docs", ["id", "body"], 1, b.revision) == {"id": 0}
