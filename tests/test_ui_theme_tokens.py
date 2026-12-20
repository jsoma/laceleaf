"""laceleaf-ui.css theme tokens and laceleaf-base.css structural split contracts."""

from __future__ import annotations

import re
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
CSS = ASSETS / "laceleaf-ui.css"
BASE_CSS = ASSETS / "laceleaf-base.css"

TOKENS = {
    "--laceleaf-font",
    "--laceleaf-font-mono",
    "--laceleaf-bg",
    "--laceleaf-bg-muted",
    "--laceleaf-bg-selected",
    "--laceleaf-text",
    "--laceleaf-text-muted",
    "--laceleaf-border",
    "--laceleaf-accent",
    "--laceleaf-focus",
    "--laceleaf-highlight",
    "--laceleaf-highlight-bg",
    "--laceleaf-highlight-active",
    "--laceleaf-highlight-active-bg",
    "--laceleaf-radius",
    "--laceleaf-warn-text",
    "--laceleaf-warn-bg",
    "--laceleaf-warn-border",
    "--laceleaf-bad-text",
    "--laceleaf-band",
    "--laceleaf-band-fg",
    "--laceleaf-band-current",
    "--laceleaf-wave",
    "--laceleaf-playhead",
    "--laceleaf-marker",
}
SIZING_TOKENS = {
    "--tp-media-width",
    "--tp-map-height",
    "--tp-lane-height",
    "--tp-compact-height",
    "--tp-band-height",
    "--tc-page-width",
}
# All component colours come from --laceleaf-* tokens; zero raw literals outside :where(:root).
MAX_HEX_OUTSIDE_TOKENS = 0

_HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_RGB = re.compile(r"\brgba?\s*\(")
_BLOCK = re.compile(r":where\(:root\)\s*\{([^{}]*)\}")
_DECL = re.compile(r"(--laceleaf-[a-z0-9-]+)\s*:\s*([^;]+);")
_SIZING_DECL = re.compile(r"(--(?:tp|tc)-[a-z0-9-]+)\s*:\s*([^;]+);")
_BASE_SECTION = re.compile(r"/\*\s*=== laceleaf-base:start ===\s*\*/(.*?)/\*\s*=== laceleaf-base:end ===\s*\*/", re.S)


def _split(path: Path = CSS) -> tuple[str, str]:
    text = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    blocks = _BLOCK.findall(text)
    assert len(blocks) == 1, f"expected exactly one :where(:root) token block in {path.name}"
    return blocks[0], _BLOCK.sub("", text)


def test_token_block_defines_the_documented_tokens_once() -> None:
    block, _ = _split()
    names = [name for name, _ in _DECL.findall(block)]
    assert len(names) == len(set(names))
    assert set(names) == TOKENS

    sizing_names = [name for name, _ in _SIZING_DECL.findall(block)]
    assert len(sizing_names) == len(set(sizing_names))
    assert set(sizing_names) == SIZING_TOKENS


def test_component_rules_read_tokens_and_do_not_redefine_them() -> None:
    _, rules = _split()
    assert not _DECL.findall(rules), "component rules must not set --laceleaf-* so values set on :root reach them"
    assert not _SIZING_DECL.findall(rules), "component rules must not shadow --tp-* / --tc-* from :root"
    used = set(re.findall(r"var\((--laceleaf-[a-z0-9-]+)", rules))
    assert used == TOKENS, f"defined but unused: {sorted(TOKENS - used)}"
    used_sizing = set(re.findall(r"var\((--(?:tp|tc)-[a-z0-9-]+)", rules))
    assert used_sizing == SIZING_TOKENS, f"sizing tokens unused: {sorted(SIZING_TOKENS - used_sizing)}"


def test_component_rules_use_font_tokens() -> None:
    _, rules = _split()
    stacks = re.findall(r"font-family:\s*([^;]+);", rules)
    literal = [s for s in stacks if not s.startswith("var(--laceleaf-font")]
    assert len(literal) <= 1, literal


def test_hex_and_rgb_colour_literals_outside_token_block_stay_under_ceiling() -> None:
    _, rules = _split()
    hex_count = len(_HEX.findall(rules))
    assert hex_count <= MAX_HEX_OUTSIDE_TOKENS, f"{hex_count} hex colours in component rules; use a --laceleaf-* token"
    rgb_matches = _RGB.findall(rules)
    assert not rgb_matches, f"raw rgb()/rgba() in component rules: {rgb_matches}"


def test_base_css_has_zero_visual_chrome_and_matches_ui_css() -> None:
    assert BASE_CSS.exists(), "laceleaf-base.css must exist alongside laceleaf-ui.css"
    base_raw = BASE_CSS.read_text(encoding="utf-8")
    ui_raw = CSS.read_text(encoding="utf-8")
    assert "@layer laceleaf" in base_raw

    # Structural sizing tokens live in :where(:root) of laceleaf-base.css too, with no --laceleaf-* theme tokens.
    base_root, base_rules = _split(BASE_CSS)
    assert not _DECL.findall(base_root), "laceleaf-base.css must not declare --laceleaf-* theme tokens"
    assert {name for name, _ in _SIZING_DECL.findall(base_root)} == SIZING_TOKENS

    # Zero visual chrome in laceleaf-base.css: no colours, borders, radii, shadows, outlines, or font chrome.
    forbidden = re.compile(
        r"(?:^|[;{\s])("
        r"color|background(?:-color)?|border(?!-collapse)[a-z-]*|"
        r"outline[a-z-]*|box-shadow|font-family|font-size|font-weight"
        r")\s*:",
        re.I,
    )
    hits = forbidden.findall(base_rules)
    assert not hits, f"visual chrome properties found in laceleaf-base.css: {sorted(set(hits))}"
    assert not _HEX.findall(base_rules) and not _RGB.findall(base_rules)
    assert "color-mix(" not in base_rules
    assert "laceleaf-table [hidden]" in base_rules and "!important" in base_rules

    # Exact structural parity between laceleaf-base.css and laceleaf-ui.css (single source of truth).
    base_match = _BASE_SECTION.search(base_raw)
    ui_match = _BASE_SECTION.search(ui_raw)
    assert base_match is not None, "laceleaf-base.css missing laceleaf-base markers"
    assert ui_match is not None, "laceleaf-ui.css missing laceleaf-base markers"
    assert base_match.group(1).strip() == ui_match.group(1).strip(), (
        "structural base rules in laceleaf-ui.css drifted from laceleaf-base.css"
    )
