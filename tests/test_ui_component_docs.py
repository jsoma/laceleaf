"""Tests for Python doc-objects mirroring Laceleaf's bundled browser web components."""
from __future__ import annotations

import pydoc
import re
from pathlib import Path

import pytest

from laceleaf import ui
from laceleaf.ui.components import WebComponent, _read_jsdoc

_ASSETS_DIR = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
_DEFINE_RE = re.compile(r'customElements\.define\(\s*["\'](laceleaf-[a-z0-9-]+)["\']')


def _shipped_custom_elements() -> dict[str, Path]:
    """Return {tag: asset_path} for every custom element defined in assets/laceleaf-*.js."""
    found: dict[str, Path] = {}
    for asset_path in sorted(_ASSETS_DIR.glob("laceleaf-*.js")):
        text = asset_path.read_text(encoding="utf-8")
        for tag in _DEFINE_RE.findall(text):
            assert tag not in found, f"Duplicate customElements.define for {tag!r}"
            found[tag] = asset_path
    return found


def _exported_components() -> list[tuple[str, WebComponent]]:
    components: list[tuple[str, WebComponent]] = []
    for name in ui.__all__:
        obj = getattr(ui, name)
        if isinstance(obj, WebComponent):
            components.append((name, obj))
    return components


def test_every_shipped_custom_element_has_exported_python_component() -> None:
    shipped = _shipped_custom_elements()
    assert len(shipped) == 11

    exported = _exported_components()
    exported_by_tag = {comp.tag: (name, comp) for name, comp in exported}
    assert set(exported_by_tag) == set(shipped)

    ui_dir = set(dir(ui))
    ui_all = set(ui.__all__)
    for tag, asset_path in shipped.items():
        name, comp = exported_by_tag[tag]
        assert name in ui_all
        assert name in ui_dir
        assert comp.tag == tag
        assert comp.asset == asset_path.name
        assert type(comp).__name__ == name
        assert type(comp).__module__ == "laceleaf.ui.components"


def test_component_docstrings_match_js_headers_without_comment_markers() -> None:
    shipped = _shipped_custom_elements()
    for name, comp in _exported_components():
        asset_path = shipped[comp.tag]
        expected = _read_jsdoc(asset_path)
        assert expected, f"{asset_path.name} produced an empty JSDoc"
        assert comp.__doc__ == expected
        assert f"<{comp.tag}>" in comp.__doc__, f"{name}.__doc__ must mention <{comp.tag}>"
        first_line = comp.__doc__.splitlines()[0]
        assert first_line.startswith(f"`<{comp.tag}>`"), (
            f"{name}.__doc__ must start with `<{comp.tag}>` (not a helper docstring), got {first_line!r}"
        )
        for line in comp.__doc__.splitlines():
            stripped = line.lstrip()
            assert not stripped.startswith("/**"), f"Stray JSDoc opener in {name}"
            assert not stripped.startswith("*/"), f"Stray JSDoc closer in {name}"
            assert not stripped.startswith("* "), f"Stray leading '* ' in {name}: {line!r}"
            assert stripped != "*", f"Stray '*' line in {name}"

    assert "peaks" in (ui.Player.__doc__ or "")


def test_component_call_raises_helpful_type_error() -> None:
    for name, comp in _exported_components():
        with pytest.raises(TypeError) as exc_info:
            comp()
        msg = str(exc_info.value)
        assert f"<{comp.tag}>" in msg
        assert f"<{comp.tag}></{comp.tag}>" in msg
        assert "/laceleaf/ui/index.js" in msg
        assert f"help(laceleaf.ui.{name})" in msg

    with pytest.raises(TypeError, match="WebComponent"):
        WebComponent()


def test_pydoc_ui_is_concise_and_component_help_is_complete() -> None:
    renderer = pydoc.plaintext
    ui_doc = pydoc.render_doc(ui, renderer=renderer)
    ui_lines = ui_doc.splitlines()
    assert len(ui_lines) < 450, f"help(laceleaf.ui) grew too long: {len(ui_lines)} lines"
    assert "help(ui.PageViewer)" in ui_doc
    assert "help(ui.Player)" in ui_doc
    for snippet in ("<laceleaf-page-viewer", "<laceleaf-player"):
        assert snippet in ui_doc, f"{snippet!r} missing from help(laceleaf.ui)"

    data_section = ui_doc.split("\nDATA\n", 1)[1].split("\nFILE\n", 1)[0]
    for name, comp in _exported_components():
        expected_line = f"    {name} = <{comp.tag}> help(ui.{name})"
        assert expected_line in data_section, f"Expected compact DATA line {expected_line!r}"
        assert f"    class {name}(" not in ui_doc

    viewer_doc = pydoc.render_doc(ui.PageViewer, renderer=renderer)
    assert "<laceleaf-page-viewer>" in viewer_doc
    assert "highlights" in viewer_doc
    assert "laceleaf-page-viewer.js" in viewer_doc


def test_read_jsdoc_supports_jsdoc_line_comments_missing_and_corrupt_files(tmp_path: Path) -> None:
    jsdoc_file = tmp_path / "block.js"
    jsdoc_file.write_text(
        "\n/**\n * First line.\n *\n *   - indented item\n */\nexport const x = 1;\n",
        encoding="utf-8",
    )
    assert _read_jsdoc(jsdoc_file) == "First line.\n\n  - indented item"

    line_comment_file = tmp_path / "lines.js"
    line_comment_file.write_text(
        "// Line one.\n//\n//   Line two.\nexport const y = 2;\n",
        encoding="utf-8",
    )
    assert _read_jsdoc(line_comment_file) == "Line one.\n\n  Line two."

    no_comment_file = tmp_path / "none.js"
    no_comment_file.write_text("export const z = 3;\n", encoding="utf-8")
    assert _read_jsdoc(no_comment_file) == ""

    assert _read_jsdoc(tmp_path / "missing.js") == ""

    bad_utf8 = tmp_path / "bad.js"
    bad_utf8.write_bytes(b"\xff\xfe/** invalid utf-8 */")
    assert _read_jsdoc(bad_utf8) == ""
