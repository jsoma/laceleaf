from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import laceleaf

SRC = Path(__file__).resolve().parents[1] / "src"


def test_tests_import_the_laceleaf_in_this_tree_in_process_and_in_subprocesses(tmp_path: Path) -> None:
    """Subprocess tests run from tmp_path; a relative PYTHONPATH=src there would import another checkout's laceleaf."""
    assert Path(laceleaf.__file__).resolve().is_relative_to(SRC)
    done = subprocess.run(
        [sys.executable, "-c", "import laceleaf; print(laceleaf.__file__)"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=dict(os.environ),
        check=True,
    )
    assert Path(done.stdout.strip()).resolve().is_relative_to(SRC)
