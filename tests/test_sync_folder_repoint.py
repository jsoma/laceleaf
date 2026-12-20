"""`sync_folder` accepts suffixes without the dot, and syncing a collection to a new folder re-points its mirror."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest

import laceleaf


def _files(b: laceleaf.Bucket, name: str = "files") -> dict[str, str]:
    return dict(b.sql(f"SELECT file, unit_ref FROM {name}").fetchall())


@pytest.mark.parametrize("suffixes", ["pdf", ".pdf", "PDF", ".PDF", "pdf,txt", "pdf, .TXT", ["pdf", ".TXT"], ("PDF", "txt")])
def test_suffixes_with_or_without_dot_and_any_case(b: laceleaf.Bucket, tmp_path: Path, suffixes: object) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.pdf").write_bytes(b"%PDF-1.4\n")
    (src / "b.txt").write_text("note")
    (src / "c.csv").write_text("x\n1\n")
    b.sync_folder("files", src, suffixes=suffixes)  # type: ignore[arg-type]
    want = {"a.pdf"} if isinstance(suffixes, str) and "," not in suffixes else {"a.pdf", "b.txt"}
    assert set(_files(b)) == want


@pytest.mark.parametrize("bad", ["", ".", "a/b", ["pdf", ""], []])
def test_bad_suffixes_are_refused(b: laceleaf.Bucket, tmp_path: Path, bad: object) -> None:
    with pytest.raises(laceleaf.LaceleafError, match="suffixes"):
        b.sync_folder("files", tmp_path, suffixes=bad)  # type: ignore[arg-type]


def test_syncing_to_a_new_folder_repoints_the_mirror(
    b: laceleaf.Bucket, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    x = tmp_path / "x"
    x.mkdir()
    (x / "kept.txt").write_text("same bytes")
    (x / "only_x.txt").write_text("gone after the move")
    (x / "edited.txt").write_text("old")
    b.sync_folder("files", x)
    before = _files(b)

    y = tmp_path / "y"
    shutil.copytree(x, y)
    (y / "only_x.txt").unlink()
    (y / "edited.txt").write_text("new")
    (y / "only_y.txt").write_text("new file")
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        s = b.sync_folder("files", y).summary

    assert (s.added, s.changed, s.removed, s.unchanged) == (1, 1, 1, 1)
    after = _files(b)
    assert set(after) == {"kept.txt", "edited.txt", "only_y.txt"}
    assert after["kept.txt"] == before["kept.txt"]  # same content: same unit, nothing redone
    assert f"files: now mirrors {str(y.resolve())!r} (was {str(x.resolve())!r})" in caplog.messages

    # Now a mirror of y: a later change in x is not seen, one in y is.
    (x / "late.txt").write_text("x only")
    (y / "late.txt").write_text("y only")
    assert b.sync_folder("files", y).summary.added == 1
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        caplog.clear()
        b.sync_folder("files", y)
    assert not [m for m in caplog.messages if "now mirrors" in m]


def test_repointing_keeps_the_prefix_rule(b: laceleaf.Bucket, tmp_path: Path) -> None:
    x, y = tmp_path / "x", tmp_path / "y"
    x.mkdir()
    y.mkdir()
    b.sync_folder("files", x, prefix="county")
    with pytest.raises(laceleaf.LaceleafError, match="prefix"):
        b.sync_folder("files", y, prefix="city")
