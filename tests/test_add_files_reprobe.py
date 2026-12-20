"""Stale probe rows are re-read when a file is added or synced again, keeping its unit_ref."""
from __future__ import annotations

import sys
from pathlib import Path

import av
import numpy as np
import pytest

import laceleaf

PROBE_COLUMNS = "unit_ref, file, duration, error, kind, mime, width, height, page_count, has_audio, has_video, sha256, blob"


def _make_mp4(path: Path, seconds: float = 1.0) -> Path:
    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("mpeg4", rate=4)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for i in range(int(seconds * 4)):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), i * 40, dtype=np.uint8), format="rgb24")
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    return path


def _rows(b, name: str) -> dict[str, tuple]:
    return {r[1]: r for r in b.sql(f"SELECT {PROBE_COLUMNS} FROM {name} ORDER BY file").fetchall()}


@laceleaf.tool(columns={"v": str})
def cite_half_second(file):
    return {"v": file.file, "cite": file.cite(t0=0, t1=0.5)}


def test_reprobe_fills_media_details_and_keeps_unit_ref(b, tmp_path, monkeypatch):
    """a probe made without PyAV is stale once PyAV is present; adding the file again re-reads it."""
    drop = tmp_path / "drop"
    drop.mkdir()
    mp4 = _make_mp4(drop / "meeting.mp4")

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        first = b.add_files("meetings", [mp4], root=drop).summary
        absent = b.add_files("meetings", [mp4], root=drop).summary
        assert _rows(b, "meetings")["meeting.mp4"][2] is None
    before = _rows(b, "meetings")["meeting.mp4"]
    ref = before[0]
    assert before[2] is None
    assert "without PyAV" in before[3] and "add the file again" in before[3]
    assert "reprobe" not in before[3]
    assert any("add the file again" in n and "reprobe" not in n for n in first.notices)
    assert (absent.added, absent.changed, absent.unchanged, absent.notices) == (0, 0, 1, [])

    again = b.add_files("meetings", [mp4], root=drop).summary
    assert (again.added, again.changed, again.unchanged) == (0, 0, 1)
    after = _rows(b, "meetings")["meeting.mp4"]
    assert after[0] == ref
    assert after[2] is not None and after[2] > 0
    assert after[3] is None
    assert (after[4], after[5]) == ("video", "video/mp4")
    assert (after[11], after[12]) == (before[11], before[12])
    assert any("meeting.mp4" in n for n in again.notices)

    ev = b.read(b.cite(ref, t0=0, t1=0.5))
    assert isinstance(ev.location, laceleaf.TimeRange)
    assert (ev.t0, ev.t1) == (0, 0.5)

    same = b.add_files("meetings", [mp4], root=drop).summary
    assert (same.added, same.changed, same.unchanged) == (0, 0, 1)
    assert same.notices == []
    assert _rows(b, "meetings")["meeting.mp4"] == after


def test_sync_folder_reprobe_keeps_unit_ref(b, tmp_path, monkeypatch):
    """syncing again after PyAV is installed refreshes the stale probe, without reprobe=."""
    drop = tmp_path / "drop"
    drop.mkdir()
    _make_mp4(drop / "meeting.mp4")

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        b.sync_folder("meetings", drop)
        b.sync_folder("meetings", drop)
        before = _rows(b, "meetings")["meeting.mp4"]
    assert before[2] is None and "without PyAV" in before[3] and "reprobe" not in before[3]

    summary = b.sync_folder("meetings", drop).summary
    assert (summary.added, summary.changed, summary.unchanged, summary.removed) == (0, 0, 1, 0)
    after = _rows(b, "meetings")["meeting.mp4"]
    assert after[0] == before[0]
    assert after[2] > 0 and after[3] is None


def test_same_bytes_under_another_path_is_added_with_a_notice(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    mp4 = _make_mp4(drop / "meeting.mp4")
    b.add_files("meetings", [mp4], root=drop)

    summary = b.add_files("meetings", {"copies/meeting-copy.mp4": mp4}).summary
    assert summary.added == 1
    assert any("copies/meeting-copy.mp4" in n and "meeting.mp4" in n.replace("copies/meeting-copy.mp4", "")
               for n in summary.notices), summary.notices
    assert set(_rows(b, "meetings")) == {"meeting.mp4", "copies/meeting-copy.mp4"}


def test_reprobe_must_be_a_bool(b, tmp_path):
    """keeps reprobe=: True refreshes stale probes and keeps the unit_ref; a non-bool is refused."""
    f = tmp_path / "a.txt"
    f.write_text("hello")
    b.add_files("notes", [f])
    ref = b.sql("SELECT unit_ref FROM notes").fetchone()[0]
    s = b.add_files("notes", [f], reprobe=True).summary
    assert (s.added, s.changed, s.unchanged, s.notices) == (0, 0, 1, [])
    assert b.sql("SELECT unit_ref FROM notes").fetchone()[0] == ref
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.add_files("notes", [f], reprobe="yes")
    assert err.value.code == "invalid_argument"


def _same_bytes_notices(summary) -> list[str]:
    return [n for n in summary.notices if "same bytes" in n]


def test_overwrite_in_the_same_call_is_not_a_duplicate(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("bytes X")
    b.add_files("files", [drop / "a.txt"], root=drop)

    (drop / "a.txt").write_text("bytes Y, longer")
    (drop / "new_x.txt").write_text("bytes X")
    summary = b.add_files("files", [drop / "a.txt", drop / "new_x.txt"], root=drop).summary
    assert (summary.added, summary.changed) == (1, 1)
    assert _same_bytes_notices(summary) == []


def test_swapping_bytes_between_two_files_is_not_a_duplicate(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("bytes X")
    (drop / "b.txt").write_text("bytes Y, longer")
    b.add_files("files", [drop / "a.txt", drop / "b.txt"], root=drop)

    (drop / "a.txt").write_text("bytes Y, longer")
    (drop / "b.txt").write_text("bytes X")
    summary = b.add_files("files", [drop / "a.txt", drop / "b.txt"], root=drop).summary
    assert summary.changed == 2
    assert _same_bytes_notices(summary) == []


def test_duplicate_notice_names_the_moved_path_not_the_old_one(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("bytes X")
    (drop / "c.txt").write_text("bytes Z, other")
    b.sync_folder("files", drop)
    a_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'a.txt'").fetchone()[0]

    (drop / "a.txt").rename(drop / "moved.txt")
    (drop / "c.txt").write_text("bytes X")
    summary = b.sync_folder("files", drop).summary
    assert b.sql("SELECT unit_ref FROM files WHERE file = 'moved.txt'").fetchone()[0] == a_ref
    assert _same_bytes_notices(summary) == ["c.txt: same bytes as moved.txt in 'files'; both are kept"]


def test_sync_folder_reprobe_reads_a_moved_file_again(b, tmp_path, monkeypatch):
    """a moved file keeps its unit_ref, and its stale probe row (same sha256) is recomputed, without reprobe=."""
    drop = tmp_path / "drop"
    drop.mkdir()
    _make_mp4(drop / "meeting.mp4")

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        b.sync_folder("meetings", drop)
    before = _rows(b, "meetings")["meeting.mp4"]
    assert before[2] is None

    (drop / "meeting.mp4").rename(drop / "renamed.mp4")
    summary = b.sync_folder("meetings", drop).summary
    assert (summary.added, summary.removed) == (0, 0)
    rows = _rows(b, "meetings")
    assert set(rows) == {"renamed.mp4"}
    after = rows["renamed.mp4"]
    assert after[0] == before[0]
    assert after[2] is not None and after[2] > 0
    assert after[3] is None
