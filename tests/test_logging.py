"""Tests for the stdlib `laceleaf` logger and non-intrusive default stderr fallback handler."""
from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

import laceleaf
from laceleaf.log import _DefaultStderrHandler, get_logger


def _run_py(code: str, *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": repo_src}
    env.pop("LACELEAF_LOG", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)


def test_default_stderr_visible_when_unconfigured() -> None:
    proc = _run_py(
        "import logging, laceleaf; "
        "logging.getLogger('laceleaf').info('read_pages: 5 OCR pages'); "
        "logging.getLogger('laceleaf.read_pages').info('child summary')"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert proc.stderr.splitlines() == ["read_pages: 5 OCR pages", "child summary"]


def test_laceleaf_log_quiet_silences_default_stderr() -> None:
    proc = _run_py(
        "import logging, laceleaf; logging.getLogger('laceleaf').info('should be quiet')",
        extra_env={"LACELEAF_LOG": "quiet"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""


def test_laceleaf_log_level_env_filters_default_stderr() -> None:
    proc = _run_py(
        "import logging, laceleaf; "
        "log = logging.getLogger('laceleaf'); "
        "log.info('hidden info'); "
        "log.warning('shown warning')",
        extra_env={"LACELEAF_LOG": "warning"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.splitlines() == ["shown warning"]


def test_basic_config_before_or_after_import_has_no_duplicates() -> None:
    code_before = (
        "import logging; "
        "logging.basicConfig(level=logging.INFO, format='APP:%(message)s'); "
        "import laceleaf; "
        "logging.getLogger('laceleaf').info('hello')"
    )
    proc_before = _run_py(code_before)
    assert proc_before.returncode == 0, proc_before.stderr
    assert proc_before.stderr.splitlines() == ["APP:hello"]

    code_after = (
        "import logging, laceleaf; "
        "logging.basicConfig(level=logging.INFO, format='APP:%(message)s'); "
        "logging.getLogger('laceleaf').info('hello')"
    )
    proc_after = _run_py(code_after)
    assert proc_after.returncode == 0, proc_after.stderr
    assert proc_after.stderr.splitlines() == ["APP:hello"]


def test_custom_handler_on_laceleaf_logger_steps_aside_fallback() -> None:
    proc = _run_py(
        "import io, logging, laceleaf; "
        "buf = io.StringIO(); "
        "h = logging.StreamHandler(buf); "
        "h.setFormatter(logging.Formatter('CUSTOM:%(message)s')); "
        "log = logging.getLogger('laceleaf'); "
        "log.addHandler(h); "
        "log.info('once'); "
        "print(buf.getvalue().strip())"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "CUSTOM:once"
    assert proc.stderr == ""


def test_set_level_warning_suppresses_info() -> None:
    proc = _run_py(
        "import logging, laceleaf; "
        "log = logging.getLogger('laceleaf'); "
        "log.setLevel(logging.WARNING); "
        "log.info('suppressed'); "
        "log.warning('kept')"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.splitlines() == ["kept"]


def test_caplog_captures_without_stderr_noise(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    assert laceleaf is not None
    log = get_logger("laceleaf.read_pages")
    assert sum(isinstance(h, _DefaultStderrHandler) for h in logging.getLogger("laceleaf").handlers) == 1
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        log.info("read_pages: 10 pages")
    assert "read_pages: 10 pages" in caplog.text
    assert capsys.readouterr().err == ""


def test_install_is_idempotent_with_explicit_stream_handler() -> None:
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    log = get_logger("laceleaf")
    log.addHandler(h)
    try:
        get_logger("laceleaf")
        assert sum(isinstance(x, _DefaultStderrHandler) for x in log.handlers) == 1
    finally:
        log.removeHandler(h)
