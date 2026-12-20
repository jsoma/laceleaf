from pathlib import Path

import laceleaf.sources.files as vf


def test_manual_add_reads_matches_only(b, tmp_path: Path, monkeypatch):
    a, other, moved = (tmp_path / name for name in ("a.txt", "other.txt", "moved.txt"))
    a.write_text("first")
    other.write_text("unrelated")
    moved.write_text("first")
    b.add_files("files", {"custom.txt": a, "other.txt": other})

    def reject_scan(*args, **kwargs):
        raise AssertionError("incremental writes should not fetch the full collection")

    monkeypatch.setattr(vf, "_state", reject_scan)
    monkeypatch.setattr(b.core, "_current_key_state", reject_scan)
    monkeypatch.setattr(b.core, "_current_files_sha", reject_scan)
    before = b["files"].filter("file = 'custom.txt'").fetchone()[0]
    assert b.add_files("files", {"custom.txt": moved}).summary.unchanged == 1
    assert b["files"].filter("file = 'custom.txt'").fetchone()[0] == before
    moved.write_text("changed")
    assert b.add_files("files", moved).summary.changed == 1
    assert b["files"].filter("file = 'custom.txt'").fetchone()[0] != before
    assert "source_path" not in b["files"].columns
    with b.core.catalog.read() as rev:
        assert not any(k.startswith("source:") for k in rev.relations["_files__files"].meta)


def test_keyed_upsert_only_fetches_matching_keys(b, monkeypatch):
    b.add_table("items", [{"id": i, "name": str(i)} for i in range(1000)], key="id")
    original = b.core._current_rows_for_keys
    fetched = []

    def observe(*args, **kwargs):
        rows = original(*args, **kwargs)
        fetched.extend(rows)
        return rows

    monkeypatch.setattr(b.core, "_current_rows_for_keys", observe)
    b.add_table("items", [{"id": 72, "name": "changed"}, {"id": 1001, "name": "new"}], key="id", mode="append")
    assert fetched == [(72,)]
    assert b["items"].filter("id = 72").project("name").fetchone() == ("changed",)
