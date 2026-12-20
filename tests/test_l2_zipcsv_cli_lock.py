"""Tests for Wave 1 Lane L2: streaming zipcsv (A8), CLI defaults/exit/pkgutil (A9+B6d), and filelock (A10)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import pkgutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf import cli
from laceleaf.errors import LaceleafError
from laceleaf_tools import ZipRow, unzip_csv
from laceleaf_tools.files import zipcsv


def _make_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, body in members.items():
            zf.writestr(name, body)
    return path


def _run_cli(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---- A8: zipcsv 1-pass streaming, strict CSV validation, duplicate headers --------


def test_zipcsv_rejects_duplicate_csv_headers(tmp_path: Path) -> None:
    zpath = _make_zip(tmp_path / "dup_hdr.zip", {"dup.csv": "id,id\n01,02\n"})
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [zpath])
        summary = b.run(unzip_csv, over="zips", into="rows").summary
        assert summary.failed == 1
        errs = b.errors().filter("layer = 'rows'").project("code, message").fetchall()
        assert len(errs) == 1
        code, message = errs[0]
        assert code == "corrupt_file"
        assert "dup.csv" in message


def test_zipcsv_rejects_row_width_mismatch_bad_utf8_and_malformed_csv(tmp_path: Path) -> None:
    short_row = _make_zip(tmp_path / "short.zip", {"short.csv": "a,b\n1\n"})
    long_row = _make_zip(tmp_path / "long.zip", {"long.csv": "a,b\n1,2,3\n"})
    bad_utf8 = _make_zip(tmp_path / "bad_utf8.zip", {"bad.csv": b"a,b\n\xff\xfe,2\n"})
    bad_quote = _make_zip(tmp_path / "bad_quote.zip", {"quote.csv": b'a\n"unterminated\n'})
    empty_csv = _make_zip(tmp_path / "empty_csv.zip", {"empty.csv": b"", "header_only.csv": b"a,b\n"})

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [short_row, long_row, bad_utf8, bad_quote, empty_csv])
        summary = b.run(unzip_csv, over="zips", into="rows").summary
        assert summary.failed == 4
        assert summary.nothing_found == 1
        err_map = {
            b.sql(f"SELECT file FROM zips WHERE unit_ref = {u!r}").fetchone()[0]: code
            for u, code in b.errors().filter("layer = 'rows'").project("unit_ref, code").fetchall()
        }
        assert err_map == {
            "short.zip": "corrupt_file",
            "long.zip": "corrupt_file",
            "bad_utf8.zip": "corrupt_file",
            "bad_quote.zip": "corrupt_file",
        }
        assert b.sql("SELECT count(*) FROM rows").fetchone() == (0,)


def test_zipcsv_preserves_strings_empty_fields_quoted_commas_and_bom_sha(tmp_path: Path) -> None:
    raw_csv = b'\xef\xbb\xbfcode,vendor,note\n0042,"Acme, LLC",\n0007,"","line 1"\n'
    zpath = _make_zip(tmp_path / "clean.zip", {"items.csv": raw_csv})
    expected_sha = hashlib.sha256(raw_csv).hexdigest()

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [zpath])
        b.run(unzip_csv, over="zips", into="rows")
        rows = b.sql("SELECT member, row, values, member_sha256, cite FROM rows ORDER BY row").fetchall()
        assert len(rows) == 2
        assert rows[0][:4] == (
            "items.csv",
            1,
            json.dumps({"code": "0042", "note": "", "vendor": "Acme, LLC"}, ensure_ascii=False, sort_keys=True),
            expected_sha,
        )
        assert rows[1][:4] == (
            "items.csv",
            2,
            json.dumps({"code": "0007", "note": "line 1", "vendor": ""}, ensure_ascii=False, sort_keys=True),
            expected_sha,
        )
        assert b.read(rows[0][4]).location == ZipRow(member="items.csv", row=1)


def test_zipcsv_streams_one_member_at_a_time_without_archive_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zpath = _make_zip(
        tmp_path / "multi.zip",
        {
            "b.csv": "k,v\n02,beta\n",
            "a.csv": "k,v\n01,alpha\n",
        },
    )
    opened: list[str] = []
    active = 0
    max_active = 0
    orig_open = zipfile.ZipFile.open

    def forbid_read(self: zipfile.ZipFile, *args: Any, **kwargs: Any) -> bytes:
        raise AssertionError("unzip_csv must stream with archive.open(), not archive.read()")

    class _TrackedStream:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __enter__(self) -> Any:
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            nonlocal active
            active -= 1
            return self._inner.__exit__(exc_type, exc, tb)

        def close(self) -> None:
            self._inner.close()

    def tracked_open(self: zipfile.ZipFile, name: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        nonlocal active, max_active
        member_name = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
        opened.append(member_name)
        active += 1
        max_active = max(max_active, active)
        return _TrackedStream(orig_open(self, name, mode, *args, **kwargs))

    monkeypatch.setattr(zipfile.ZipFile, "read", forbid_read)
    monkeypatch.setattr(zipfile.ZipFile, "open", tracked_open)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [zpath])
        b.run(unzip_csv, over="zips", into="rows")
        assert opened == ["a.csv", "b.csv"]
        assert max_active == 1
        assert b.sql("SELECT member, values FROM rows ORDER BY member").fetchall() == [
            ("a.csv", '{"k": "01", "v": "alpha"}'),
            ("b.csv", '{"k": "02", "v": "beta"}'),
        ]


# ---- A9 + B6d: CLI defaults, exit code 1 on failure, pkgutil.resolve_name --------


def test_cli_runs_a_selection_tool_once_and_takes_group_by(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = str(tmp_path / "b")
    assert cli.main(["init", bucket]) == 0
    capsys.readouterr()

    with laceleaf.open(bucket) as b:
        b.add_table("items", [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}], key="id")

    mod_dir = tmp_path / "tools_mod"
    mod_dir.mkdir()
    (mod_dir / "l2_selection_tools.py").write_text(
        """
import laceleaf

@laceleaf.tool(columns={"count": int}, input="selection")
def count_all(selection):
    return [{"key": "all", "count": len(selection)}]
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    parsed = cli._build_parser().parse_args(
        ["run", bucket, "l2_selection_tools:count_all", "--over", "items", "--into", "totals"]
    )
    assert parsed.group_by is None
    assert parsed.parallel is None

    code, out, err = _run_cli(
        capsys,
        ["plan", bucket, "l2_selection_tools:count_all", "--over", "items", "--into", "totals"],
    )
    assert code == 0 and err == ""
    assert "totals: 1 to run" in out

    code, out, err = _run_cli(
        capsys,
        ["run", bucket, "l2_selection_tools:count_all", "--over", "items", "--into", "totals"],
    )
    assert code == 0 and err == ""
    assert "totals: 1 processed (1 with results, 0 nothing found, 0 failed)" in out
    with laceleaf.open(bucket) as b:
        assert b.sql("SELECT count FROM totals").fetchall() == [(2,)]

    code, out, err = _run_cli(
        capsys,
        ["run", bucket, "l2_selection_tools:count_all", "--over", "items", "--into", "by_name", "--group-by", "name"],
    )
    assert code == 0 and err == ""
    assert "by_name: 2 processed" in out


def test_cli_parallel_omitted_respects_configured_tool_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = str(tmp_path / "b")
    assert cli.main(["init", bucket]) == 0
    capsys.readouterr()

    with laceleaf.open(bucket) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")

    mod_dir = tmp_path / "par_mod"
    mod_dir.mkdir()
    (mod_dir / "l2_par_tools.py").write_text(
        """
import threading
import laceleaf

BARRIER = threading.Barrier(2, timeout=2.0)

@laceleaf.tool(columns={"val": int})
def _sync_work(row):
    BARRIER.wait()
    return {"val": row["id"] * 10}

parallel_work = laceleaf.ConfiguredTool(fn=_sync_work, parallel=2)
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    # Omitting --parallel must respect parallel_work.parallel == 2 (a serial run would time out on BARRIER)
    code, out, err = _run_cli(
        capsys,
        ["run", bucket, "l2_par_tools:parallel_work", "--over", "items", "--into", "par_out"],
    )
    assert code == 0 and err == ""
    assert "par_out: 2 processed (2 with results, 0 nothing found, 0 failed)" in out
    with laceleaf.open(bucket) as b:
        assert b.sql("SELECT val FROM par_out ORDER BY val").fetchall() == [(10,), (20,)]


def test_cli_run_returns_exit_code_1_when_units_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = str(tmp_path / "b")
    assert cli.main(["init", bucket]) == 0
    capsys.readouterr()

    with laceleaf.open(bucket) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")

    mod_dir = tmp_path / "fail_mod"
    mod_dir.mkdir()
    (mod_dir / "l2_fail_tools.py").write_text(
        """
import laceleaf

@laceleaf.tool(columns={"v": int})
def fail_on_two(row):
    if row["id"] == 2:
        raise ValueError("unit 2 boom")
    return {"v": row["id"]}
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    code, out, err = _run_cli(
        capsys,
        ["run", bucket, "l2_fail_tools:fail_on_two", "--over", "items", "--into", "checked"],
    )
    assert code == 1
    assert err == ""
    assert "checked: 2 processed (1 with results, 0 nothing found, 1 failed)" in out
    assert "failures:" in out
    assert "ValueError: unit 2 boom" in out


def test_cli_load_tool_uses_pkgutil_resolve_name_and_preserves_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod_dir = tmp_path / "res_mod"
    mod_dir.mkdir()
    (mod_dir / "l2_res_tools.py").write_text(
        """
import laceleaf

NOT_CALLABLE = 123

class NS:
    @staticmethod
    @laceleaf.tool(columns={"x": int})
    def nested(row):
        return {"x": row["id"]}
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    seen_specs: list[str] = []
    real_resolve = pkgutil.resolve_name

    def spy_resolve(name: str) -> Any:
        seen_specs.append(name)
        return real_resolve(name)

    monkeypatch.setattr(pkgutil, "resolve_name", spy_resolve)

    fn = cli._load_tool("l2_res_tools:NS.nested")
    assert callable(fn)
    assert "l2_res_tools:NS.nested" in seen_specs

    with pytest.raises(LaceleafError) as e_bad:
        cli._load_tool("no_colon")
    assert e_bad.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as e_missing:
        cli._load_tool("l2_res_tools:missing_fn")
    assert e_missing.value.code == "invalid_argument"
    assert "not found" in str(e_missing.value)

    with pytest.raises(LaceleafError) as e_noncall:
        cli._load_tool("l2_res_tools:NOT_CALLABLE")
    assert e_noncall.value.code == "invalid_argument"
    assert "not callable" in str(e_noncall.value)


# ---- A10: worker lock contention, timeout, concurrent reads/writes, and read-only snapshots ----


def _assert_readonly_snapshot_refuses_writes(ro_dir: Path, echo_id: Any) -> None:
    with laceleaf.open(ro_dir, create=True) as b_ro:
        b_ro.add_table("t", [{"id": 1}], key="id")
        b_ro.snapshot("s1")

    chmod_applied = os.geteuid() != 0
    if chmod_applied:
        os.chmod(ro_dir, 0o555)
    try:
        with laceleaf.open(ro_dir, snapshot="s1") as b_ro2:
            assert b_ro2.sql("SELECT count(*) FROM t").fetchone() == (1,)
            with pytest.raises(LaceleafError) as e_ro:
                b_ro2.add_table("t", [{"id": 2}], key="id")
            assert e_ro.value.code == "read_only"
            with pytest.raises(LaceleafError) as e_ro_run:
                b_ro2.run(echo_id, over="t", into="out_ro", strict=True)
            assert e_ro_run.value.code == "read_only"
            with pytest.raises(LaceleafError) as e_ro_lock, b_ro2.catalog.worker_lock():
                pass
            assert e_ro_lock.value.code == "read_only"
    finally:
        if chmod_applied:
            os.chmod(ro_dir, 0o755)


def test_waiting_saved_run_reuses_work_committed_by_lock_holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    @laceleaf.tool(columns={"v": int})
    def echo_id(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": row["id"]}

    with laceleaf.open(tmp_path / "bucket", create=True) as first, laceleaf.open(tmp_path / "bucket", lock_timeout=10) as second:
        first.add_table("items", [{"id": 1}], key="id")
        holder_ready = threading.Event()
        waiter_ready = threading.Event()
        first_lock = first.catalog.worker_lock
        second_lock = second.catalog.worker_lock

        @contextmanager
        def hold_until_waiter_arrives(*args: Any, **kwargs: Any):
            with first_lock(*args, **kwargs):
                holder_ready.set()
                assert waiter_ready.wait(10)
                yield

        def signal_arrival(*args: Any, **kwargs: Any):
            waiter_ready.set()
            return second_lock(*args, **kwargs)

        monkeypatch.setattr(first.catalog, "worker_lock", hold_until_waiter_arrives)
        monkeypatch.setattr(second.catalog, "worker_lock", signal_arrival)
        with ThreadPoolExecutor(max_workers=1) as executor:
            holder = executor.submit(first.run, echo_id, over="items", into="out")
            assert holder_ready.wait(10)
            waited = second.run(echo_id, over="items", into="out")
            assert holder.result().summary.processed == 1
        assert waited.summary.processed == 0
        assert waited.summary.reused == 1
        assert waited.project("v").fetchall() == [(1,)]


def test_store_writer_lock_reentry_contention_timeout_and_readonly(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"v": int})
    def echo_id(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": row["id"]}

    bucket_dir = tmp_path / "b"
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_table("t", [{"id": 1}], key="id")

        # Same-thread re-entry of worker_lock raises bucket_busy
        with b.catalog.worker_lock():
            with pytest.raises(LaceleafError) as e_reenter, b.catalog.worker_lock():
                pass
            assert e_reenter.value.code == "bucket_busy"

        # Cross-handle worker contention (timeout=0 and timeout=0.2) while reads and short catalog writes proceed
        locked = threading.Event()
        release = threading.Event()

        def hold() -> None:
            with laceleaf.open(bucket_dir) as holder, holder.catalog.worker_lock():
                locked.set()
                release.wait(timeout=3.0)

        t = threading.Thread(target=hold)
        t.start()
        try:
            assert locked.wait(timeout=2.0)
            assert b.sql("SELECT count(*) FROM t").fetchone() == (1,)
            b.add_table("t", [{"id": 2}], key="id")
            assert b.sql("SELECT count(*) FROM t").fetchone() == (2,)

            with laceleaf.open(bucket_dir, lock_timeout=0.0) as b0:
                with pytest.raises(LaceleafError) as e0:
                    b0.run(echo_id, over="t", into="out0", strict=True)
                assert e0.value.code == "bucket_busy"

            with laceleaf.open(bucket_dir, lock_timeout=0.2) as b_short:
                t0 = time.monotonic()
                with pytest.raises(LaceleafError) as e_short:
                    b_short.run(echo_id, over="t", into="out_short", strict=True)
                elapsed = time.monotonic() - t0
                assert e_short.value.code == "bucket_busy"
                assert elapsed >= 0.18

            threading.Timer(0.1, release.set).start()
            with laceleaf.open(bucket_dir, lock_timeout=1.5) as b_ok:
                b_ok.run(echo_id, over="t", into="out_ok", strict=True)
                assert b_ok.sql("SELECT v FROM out_ok ORDER BY v").fetchall() == [(1,), (2,)]
        finally:
            release.set()
            t.join(timeout=3.0)

    _assert_readonly_snapshot_refuses_writes(tmp_path / "ro_bucket", echo_id)


# ---- Codex #4476 review blockers: filelock 3.12.0, blank lines, 150k fields ------


def test_zipcsv_skips_blank_lines_preserves_quoted_empty_and_keeps_consecutive_rows(tmp_path: Path) -> None:
    zpath = _make_zip(
        tmp_path / "blanks.zip",
        {
            "notes.csv": 'id,label\n01,A\n\n02,B\r\n\r\n03,"line1\n\nline2"\n',
            "single.csv": 'label\n""\n\n"ok"\n',
        },
    )
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [zpath])
        summary = b.run(unzip_csv, over="zips", into="rows").summary
        assert summary.failed == 0
        rows = b.sql("SELECT member, row, values, cite FROM rows ORDER BY member, row").fetchall()
        assert [(m, r, json.loads(v)) for m, r, v, _ in rows] == [
            ("notes.csv", 1, {"id": "01", "label": "A"}),
            ("notes.csv", 2, {"id": "02", "label": "B"}),
            ("notes.csv", 3, {"id": "03", "label": "line1\n\nline2"}),
            ("single.csv", 1, {"label": ""}),
            ("single.csv", 2, {"label": "ok"}),
        ]
        assert b.read(rows[1][3]).location == ZipRow(member="notes.csv", row=2)
        assert b.read(rows[3][3]).location == ZipRow(member="single.csv", row=1)


def test_zipcsv_handles_150k_char_fields_without_mutating_csv_field_size_limit(tmp_path: Path) -> None:
    before_limit = csv.field_size_limit()
    big_unquoted = "x" * 150_000
    big_quoted = ('alpha, "beta"\n' * 11_000)  # >150,000 chars with commas, quotes, newlines
    escaped_quoted = big_quoted.replace('"', '""')
    # Normal row BEFORE and AFTER oversized rows ensures fallback emits consecutive rows 1..4 with zero duplicates
    body = f'id,body\n01,before\n02,{big_unquoted}\n03,"{escaped_quoted}"\n04,after\n'
    expected_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    zpath = _make_zip(tmp_path / "wide.zip", {"wide.csv": body})

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [zpath])
        summary = b.run(unzip_csv, over="zips", into="rows").summary
        assert summary.failed == 0
        rows = b.sql("SELECT row, values, member_sha256, cite FROM rows ORDER BY row").fetchall()
        assert [r[0] for r in rows] == [1, 2, 3, 4]
        assert json.loads(rows[0][1]) == {"id": "01", "body": "before"}
        assert json.loads(rows[1][1]) == {"id": "02", "body": big_unquoted}
        assert json.loads(rows[2][1]) == {"id": "03", "body": big_quoted}
        assert json.loads(rows[3][1]) == {"id": "04", "body": "after"}
        assert {r[2] for r in rows} == {expected_sha}
        assert b.read(rows[3][3]).location == ZipRow(member="wide.csv", row=4)
    assert csv.field_size_limit() == before_limit


def test_zipcsv_rejects_malformed_tail_identically_after_short_or_150k_row(tmp_path: Path) -> None:
    """Codex #4526 paired probe: unclosed quote after short row, 150k row, or mid-file 150k row must all fail closed."""
    before_limit = csv.field_size_limit()
    big = "x" * 150_000
    short_bad = _make_zip(tmp_path / "short_bad.zip", {"m.csv": 'id,body\n1,x\n2,"unclosed\n3,next row\n'})
    long_bad = _make_zip(tmp_path / "long_bad.zip", {"m.csv": f'id,body\n1,{big}\n2,"unclosed\n3,next row\n'})
    mid_bad = _make_zip(tmp_path / "mid_bad.zip", {"m.csv": f'id,body\n1,ok\n2,{big}\n3,"unclosed\n4,next\n'})

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("zips", [short_bad, long_bad, mid_bad])
        summary = b.run(unzip_csv, over="zips", into="rows").summary
        assert summary.failed == 3
        assert summary.with_results == 0
        assert b.sql("SELECT count(*) FROM rows").fetchone() == (0,)
        err_map = {
            b.sql(f"SELECT file FROM zips WHERE unit_ref = {u!r}").fetchone()[0]: code
            for u, code in b.errors().filter("layer = 'rows'").project("unit_ref, code").fetchall()
        }
        assert err_map == {
            "short_bad.zip": "corrupt_file",
            "long_bad.zip": "corrupt_file",
            "mid_bad.zip": "corrupt_file",
        }
    assert csv.field_size_limit() == before_limit


# ---- Follow-up: locked csv.field_size_limit retry without subprocess --------------


def test_zipcsv_has_no_subprocess_usage() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    text = (repo_root / "src" / "laceleaf_tools" / "files" / "zipcsv.py").read_text(encoding="utf-8")
    assert "import subprocess" not in text
    assert "subprocess." not in text
    assert "Popen" not in text


def test_zipcsv_restores_field_size_limit_after_malformed_oversized_input(tmp_path: Path) -> None:
    orig_limit = csv.field_size_limit()
    sentinel = 100_000
    body = f'id,body\n1,{"x" * 150_000}\n2,"unterminated\n'
    zpath = _make_zip(tmp_path / "malformed_wide.zip", {"wide.csv": body})

    csv.field_size_limit(sentinel)
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("zips", [zpath])
            summary = b.run(unzip_csv, over="zips", into="rows").summary
            assert summary.failed == 1
            assert summary.with_results == 0
            assert b.sql("SELECT count(*) FROM rows").fetchone() == (0,)
            errs = b.errors().filter("layer = 'rows'").project("code").fetchall()
            assert errs == [("corrupt_file",)]
        assert csv.field_size_limit() == sentinel
    finally:
        csv.field_size_limit(orig_limit)


def test_zipcsv_two_simultaneous_oversized_retries_and_unlocked_normal_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ordinary members must stay on the unlocked fast path.
    class _ForbidLock:
        def __enter__(self) -> None:
            raise AssertionError("ordinary CSV members must not acquire _CSV_LIMIT_LOCK")

        def __exit__(self, *args: Any) -> None:
            return None

    normal_zip = _make_zip(tmp_path / "normal.zip", {"normal.csv": "k,v\n1,ok\n"})
    with monkeypatch.context() as mp:
        mp.setattr(zipcsv, "_CSV_LIMIT_LOCK", _ForbidLock())
        with laceleaf.open(tmp_path / "b_normal", create=True) as b_norm:
            b_norm.add_files("zips", [normal_zip])
            norm_summary = b_norm.run(unzip_csv, over="zips", into="rows").summary
            assert norm_summary.failed == 0
            assert b_norm.sql("SELECT values FROM rows").fetchall() == [('{"k": "1", "v": "ok"}',)]

    # Two concurrent oversized retries must serialize cleanly and restore the prior limit.
    orig_limit = csv.field_size_limit()
    sentinel = 100_000
    big_a = "a" * 150_000
    big_b = 'b, "quoted"\n' * 15_000
    body_a = f"id,body\n1,head_a\n2,{big_a}\n3,tail_a\n"
    body_b = f'id,body\n1,head_b\n2,"{big_b.replace(chr(34), chr(34) * 2)}"\n3,tail_b\n'
    sha_a = hashlib.sha256(body_a.encode("utf-8")).hexdigest()
    sha_b = hashlib.sha256(body_b.encode("utf-8")).hexdigest()
    zip_a = _make_zip(tmp_path / "wide_a.zip", {"a.csv": body_a})
    zip_b = _make_zip(tmp_path / "wide_b.zip", {"b.csv": body_b})

    barrier = threading.Barrier(2, timeout=5.0)
    retry_calls = 0
    retry_lock = threading.Lock()
    orig_retry = zipcsv._read_member_oversized

    def synced_retry(*args: Any, **kwargs: Any) -> Any:
        nonlocal retry_calls
        with retry_lock:
            retry_calls += 1
        barrier.wait()
        return orig_retry(*args, **kwargs)

    monkeypatch.setattr(zipcsv, "_read_member_oversized", synced_retry)

    csv.field_size_limit(sentinel)
    try:
        with laceleaf.open(tmp_path / "b_parallel", create=True) as b:
            b.add_files("zips", [zip_a, zip_b])
            summary = b.run(unzip_csv, over="zips", into="rows", parallel=2).summary
            assert summary.failed == 0
            assert summary.with_results == 2
            assert retry_calls == 2
            rows = b.sql("SELECT member, row, values, member_sha256 FROM rows ORDER BY member, row").fetchall()
            assert [(m, r, json.loads(v), s) for m, r, v, s in rows] == [
                ("a.csv", 1, {"id": "1", "body": "head_a"}, sha_a),
                ("a.csv", 2, {"id": "2", "body": big_a}, sha_a),
                ("a.csv", 3, {"id": "3", "body": "tail_a"}, sha_a),
                ("b.csv", 1, {"id": "1", "body": "head_b"}, sha_b),
                ("b.csv", 2, {"id": "2", "body": big_b}, sha_b),
                ("b.csv", 3, {"id": "3", "body": "tail_b"}, sha_b),
            ]
        assert csv.field_size_limit() == sentinel
    finally:
        csv.field_size_limit(orig_limit)


