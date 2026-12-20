"""Tests for laceleaf.tools alias, Bucket.__getattr__ hints, and empty add_table hints."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import laceleaf
import laceleaf_tools
from laceleaf import LaceleafError


@pytest.mark.parametrize("tool_name", ["read_pages", "ocr", "extract", "video_frames", "plain_text"])
def test_laceleaf_tools_alias_exposes_public_laceleaf_tools(tool_name: str) -> None:
    assert tool_name in laceleaf_tools.__all__
    assert laceleaf.tools is laceleaf_tools
    assert getattr(laceleaf.tools, tool_name) is getattr(laceleaf_tools, tool_name)


def test_laceleaf_tools_lazy_alias_dir_and_missing_attributes() -> None:
    assert "tools" in laceleaf.__all__ and "tools" in dir(laceleaf)
    assert "example_app" not in laceleaf.__all__ and "example_app" not in dir(laceleaf)
    from laceleaf import tools as imported_tools

    assert imported_tools is laceleaf_tools

    with pytest.raises(AttributeError):
        _ = laceleaf.tools.no_such_attr_xyz

    with pytest.raises(AttributeError):
        _ = laceleaf.tools._no_such_private_attr

    # Verify strict lazy loading in a fresh interpreter (both `laceleaf.tools.read_pages` and `from laceleaf import tools`).
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": repo_src}
    for code in (
        (
            "import sys, laceleaf; "
            "assert 'laceleaf_tools' not in sys.modules; "
            "assert 'tools' in dir(laceleaf); "
            "fn = laceleaf.tools.read_pages; "
            "import laceleaf_tools; "
            "assert laceleaf.tools is laceleaf_tools and fn is laceleaf_tools.read_pages"
        ),
        (
            "import sys; from laceleaf import tools; import laceleaf_tools; "
            "assert tools is laceleaf_tools and 'laceleaf_tools' in sys.modules"
        ),
        (
            "import sys, laceleaf.tools, laceleaf_tools; "
            "assert laceleaf.tools is laceleaf_tools and sys.modules['laceleaf.tools'] is laceleaf_tools"
        ),
        (
            "from laceleaf.tools import read_pages; import laceleaf, laceleaf_tools; "
            "assert read_pages is laceleaf_tools.read_pages and laceleaf.tools is laceleaf_tools"
        ),
    ):
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"


def test_bucket_getattr_mentions_b_names_and_preserves_catalog(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        # Empty bucket: missing discovery guesses mention both b[name] and b.names().
        for guess in ("keys", "tables", "relations", "list"):
            with pytest.raises(AttributeError) as exc:
                getattr(b, guess)
            msg = str(exc.value)
            assert "Access saved collections, layers, and views with b[name]" in msg
            assert "b.names()" in msg

        # Existing attribute b.catalog remains accessible.
        assert b.catalog is not None
        assert hasattr(b.catalog, "head_revision")

        # Non-empty bucket: missing attributes mention b[name], b.names(), and saved names.
        b.add_table("segments", [{"id": 1, "label": "intro"}], key="id")
        for guess in ("keys", "tables", "relations"):
            with pytest.raises(AttributeError) as exc:
                getattr(b, guess)
            msg = str(exc.value)
            assert "Access saved collections, layers, and views with b[name]" in msg
            assert "b.names()" in msg
            assert "segments" in msg

        # Existing relation name still recommends b['segments'].
        with pytest.raises(AttributeError) as exc_exact:
            _ = b.segments
        assert "did you mean b['segments']?" in str(exc_exact.value)


def test_add_table_empty_rows_key_hint_and_non_empty_missing_key(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        # Single key with empty rows -> includes legacy phrase + concrete self-correcting hint.
        with pytest.raises(LaceleafError) as exc_empty:
            b.add_table("clips", [], key="id")
        assert exc_empty.value.code == "invalid_argument"
        msg = exc_empty.value.message
        assert "key column 'id' missing from rows" in msg
        assert "cannot create keyed table 'clips' from empty rows" in msg
        assert "if 'clips' in b.names()" in msg
        assert "b.add_table('clips', rows, key='id', mode='append')" in msg

        # Composite key with empty rows -> formats list of keys cleanly.
        with pytest.raises(LaceleafError) as exc_comp:
            b.add_table("segments", [], key=["file", "clip_id"])
        assert exc_comp.value.code == "invalid_argument"
        comp_msg = exc_comp.value.message
        assert "key column 'file' missing from rows" in comp_msg
        assert "cannot create keyed table 'segments' from empty rows" in comp_msg
        assert "if 'segments' in b.names()" in comp_msg
        assert "b.add_table('segments', rows, key=['file', 'clip_id'], mode='append')" in comp_msg

        # Non-empty rows missing a key column keep the concise message without the empty-rows hint.
        with pytest.raises(LaceleafError) as exc_non_empty:
            b.add_table("clips", [{"label": "intro"}], key="id")
        assert exc_non_empty.value.code == "invalid_argument"
        assert exc_non_empty.value.message == "key column 'id' missing from rows"

        # Empty rows with explicit types= still succeeds as before.
        rel = b.add_table("typed_empty", [], key="id", types={"id": str, "label": str})
        assert rel.rows() == []
