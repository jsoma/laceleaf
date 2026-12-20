"""Errors on a builder's plausible first moves name the right call; help() leads with the recipe and the viewer."""
from __future__ import annotations

import inspect
import pydoc
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError


def _help_head(obj: object, lines: int = 30) -> str:
    return "\n".join(pydoc.render_doc(obj, renderer=pydoc.plaintext).splitlines()[:lines])


@pytest.mark.parametrize("obj", [laceleaf.open, laceleaf.Relation.search])
def test_help_head_has_render_page_read_pages_and_viewer(obj: object) -> None:
    # The first lines of the docstring, so a longer signature does not push the recipe out of the window.
    head = "\n".join(inspect.getdoc(obj).splitlines()[:15])
    for word in ("laceleaf-page-viewer", "render_page", "read_pages", "viewer.src = ", "viewer.highlights = "):
        assert word in head


def test_help_open_shows_viewer_markup_and_any_image_url() -> None:
    head = _help_head(laceleaf.open)
    assert '<laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>' in head
    assert "ui.handle_http(self, b)" in head
    assert "/api/page-image" in head


def test_redirect_first_lines() -> None:
    assert "b.render_page(unit_ref, page=n)" in laceleaf.render.__doc__.splitlines()[0]
    assert 'laceleaf_tools.read_pages(b, "files")' in laceleaf.Document.__doc__.splitlines()[0]
    assert 'hit["highlights"]' in laceleaf.Box.__doc__.splitlines()[0]


def test_relation_int_and_slice_index_name_rows(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b.bucket", create=True) as b:
        b.add_files("docs", str(make_pdf(tmp_path / "minutes.pdf", ["The water main broke."])))
        laceleaf_tools.read_pages(b, "docs", ocr=None)
        r = b["page_text"]
        for key, shown, kind in ((0, "0", "int"), (slice(0, 2), "0:2", "slice"), (slice(None, 3), ":3", "slice")):
            with pytest.raises(LaceleafError) as exc:
                r[key]
            assert exc.value.code == "invalid_argument"
            assert exc.value.message == (
                f"a relation is indexed by column name, not by {kind}; "
                f"for rows use r.rows()[{shown}] (rows() returns dicts), or r.limit(5).rows()"
            )
        assert r["file"].rows() == [{"file": "minutes.pdf"}]


def test_unknown_relation_names_the_call_that_makes_it(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b.bucket", create=True) as b:
        with pytest.raises(LaceleafError) as exc:
            b["page_text"]
        assert exc.value.message.endswith(
            "; b.add_files('files', 'docs/*.pdf'), then laceleaf_tools.read_pages(b, 'files') creates it"
        )
        b.add_files("docs", str(make_pdf(tmp_path / "minutes.pdf", ["The water main broke."])))
        with pytest.raises(LaceleafError) as exc:
            b["page_text"]
        assert exc.value.code == "unknown_name"
        assert exc.value.message == (
            "there is no relation named 'page_text' in this bucket (available relations: docs); "
            "laceleaf_tools.read_pages(b, 'docs') creates it"
        )
        with pytest.raises(LaceleafError) as exc:
            b["web_text"]
        assert exc.value.message.endswith(
            "; b.run(laceleaf_tools.html_text, over='docs', into='web_text') creates it from .html files, "
            "b.run(laceleaf_tools.plain_text, over='docs', into='web_text') from .txt files"
        )
        with pytest.raises(LaceleafError) as exc:
            b["vendors"]
        assert exc.value.message.endswith("(available relations: docs)")


def test_text_tools_over_non_files_show_usage(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b.bucket", create=True) as b:
        b.add_files("docs", str(make_pdf(tmp_path / "minutes.pdf", ["The water main broke."])))
        laceleaf_tools.read_pages(b, "docs", ocr=None)
        for tool, into in ((laceleaf_tools.html_text, "web_text"), (laceleaf_tools.plain_text, "notes")):
            name = tool.__name__
            with pytest.raises(LaceleafError) as exc:
                b.run(tool, over="page_text", into="x", strict=True)
            assert (
                f'{name} runs over files; usage: b.run(laceleaf_tools.{name}, over="files", into="{into}")'
                in exc.value.message
            )
