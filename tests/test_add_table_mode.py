"""`add_table(mode=...)` takes 'append' (an upsert by key) or 'replace'; any other mode names both."""
import pytest

import laceleaf


def test_append_upserts_and_an_unknown_mode_points_to_append(b):
    b.add_table("t", [{"id": 1, "v": "a"}], key="id")
    b.add_table("t", [{"id": 1, "v": "b"}, {"id": 2, "v": "c"}], key="id", mode="append")
    assert b.sql("SELECT id, v FROM t ORDER BY id").fetchall() == [(1, "b"), (2, "c")]

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t", [{"id": 3, "v": "d"}], key="id", mode="upsert")
    assert exc.value.code == "invalid_argument"
    assert "not 'upsert': 'append' upserts by key" in str(exc.value)
