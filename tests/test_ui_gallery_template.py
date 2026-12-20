"""Headless-Chromium checks for <laceleaf-gallery> tiles drawn through an optional `<template>` child."""
from __future__ import annotations

from pathlib import Path

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'
PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
ITEMS = [
    {"key": "a", "src": PNG, "label": "Page 1", "sublabel": "agenda.pdf", "keep": True},
    {"key": "b", "src": PNG, "label": "Page 2", "sublabel": "minutes.pdf", "keep": False},
]


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, script: str) -> None:
    data = {"items": ITEMS}
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)


def test_untemplated_tiles_stay_buttons(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-gallery id="g"></laceleaf-gallery>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const g = document.getElementById("g");
    window.seen = [];
    g.addEventListener("item-select", (e) => seen.push(e.detail.key));
    g.items = DATA.items;
  });
  const tiles = await page.$$eval("#g .laceleaf-gallery-item", (els) => els.map((el) => ({
    tag: el.tagName, type: el.type, pressed: el.getAttribute("aria-pressed"), key: el.dataset.key,
    label: el.querySelector(".laceleaf-gallery-label")?.textContent, img: !!el.querySelector("img.laceleaf-gallery-img"),
  })));
  assert.deepEqual(tiles.map((t) => [t.tag, t.type, t.pressed, t.key, t.label, t.img]), [
    ["BUTTON", "button", "false", "a", "Page 1", true],
    ["BUTTON", "button", "false", "b", "Page 2", true],
  ]);
  await page.click('#g .laceleaf-gallery-item[data-key="b"]');
  await page.focus('#g .laceleaf-gallery-item[data-key="a"]');
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen), ["b", "a"]);
  assert.equal(await page.$eval('#g [data-key="a"]', (el) => el.getAttribute("aria-pressed")), "true");
  assert.equal(await page.$eval('#g [data-key="b"]', (el) => el.getAttribute("aria-pressed")), "false");
});
"""
    _run(bucket, tmp_path, body, script)


TEMPLATED = """<laceleaf-gallery id="g">
  <template><div class="card">
    <img class="thumb" data-attr="src alt:label">
    <span class="name" data-text="label"></span><span class="sub" data-text="sublabel"></span>
    <label><input type="checkbox" class="keep" data-checked="keep"> keep</label>
    <button type="button" class="more">more</button>
  </div></template>
</laceleaf-gallery>"""

SETUP = r"""
  await page.evaluate(() => {
    const g = document.getElementById("g");
    window.seen = [];
    g.addEventListener("item-select", (e) => seen.push(e.detail.key));
    g.items = DATA.items;
  });
"""


def test_templated_tile_is_not_a_button_and_binds_fields(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  const tiles = await page.$$eval("#g .laceleaf-gallery-item", (els) => els.map((el) => ({
    tag: el.tagName, card: el.classList.contains("card"), index: el.dataset.index, key: el.dataset.key,
    tabIndex: el.tabIndex, nestedButton: !!el.closest("button"),
    src: el.querySelector("img.thumb")?.getAttribute("src"), alt: el.querySelector("img.thumb")?.alt,
    name: el.querySelector(".name").textContent, sub: el.querySelector(".sub").textContent,
    keep: el.querySelector("input.keep").checked,
  })));
  assert.equal(tiles.length, 2);
  for (const t of tiles) {
    assert.notEqual(t.tag, "BUTTON");
    assert.equal(t.nestedButton, false);
    assert.equal(t.card, true);
    assert.equal(t.tabIndex, 0);
  }
  assert.deepEqual(tiles.map((t) => [t.index, t.key, t.src, t.alt, t.name, t.sub, t.keep]), [
    ["0", "a", DATA.items[0].src, "Page 1", "Page 1", "agenda.pdf", true],
    ["1", "b", DATA.items[1].src, "Page 2", "Page 2", "minutes.pdf", false],
  ]);
  // the template stays in the element so a later items change can redraw from it
  await page.evaluate(() => { document.getElementById("g").items = DATA.items.slice(1); });
  assert.deepEqual(await page.$$eval("#g .laceleaf-gallery-item .name", (els) => els.map((e) => e.textContent)), ["Page 2"]);
});
"""
    _run(bucket, tmp_path, TEMPLATED, script)


def test_templated_tile_selects_by_click_enter_and_space(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click('#g .laceleaf-gallery-item[data-key="b"] .name');
  assert.deepEqual(await page.evaluate(() => seen), ["b"]);
  assert.equal(await page.$eval("#g", (g) => g.selected), "b");
  const state = await page.$$eval("#g .laceleaf-gallery-item", (els) => els.map((el) => [el.dataset.key, el.hasAttribute("data-selected"), el.getAttribute("aria-current")]));
  assert.deepEqual(state, [["a", false, null], ["b", true, "true"]]);
  await page.focus('#g .laceleaf-gallery-item[data-key="b"]');
  await page.keyboard.press("ArrowLeft");
  assert.equal(await page.evaluate(() => document.activeElement.dataset.key), "a");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen), ["b", "a"]);
  await page.focus('#g .laceleaf-gallery-item[data-key="b"]');
  await page.keyboard.press(" ");
  assert.deepEqual(await page.evaluate(() => seen), ["b", "a", "b"]);
  assert.equal(await page.$eval("#g", (g) => g.selected), "b");
});
"""
    _run(bucket, tmp_path, TEMPLATED, script)


def test_templated_inner_controls_do_not_select(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.evaluate(() => {
    window.clicks = 0;
    document.querySelector('#g [data-key="b"] button.more').addEventListener("click", () => { clicks += 1; });
  });
  const box = '#g .laceleaf-gallery-item[data-key="b"] input.keep';
  await page.focus(box);
  await page.keyboard.press(" ");
  assert.equal(await page.$eval(box, (el) => el.checked), true);
  await page.keyboard.press("Enter");
  await page.keyboard.press("ArrowLeft");
  assert.equal(await page.evaluate(() => document.activeElement.className), "keep");
  await page.click('#g .laceleaf-gallery-item[data-key="b"] button.more');
  assert.equal(await page.evaluate(() => clicks), 1);
  await page.focus('#g .laceleaf-gallery-item[data-key="b"] button.more');
  await page.keyboard.press("Enter");
  await page.keyboard.press(" ");
  assert.equal(await page.evaluate(() => clicks), 3);
  await page.click('#g .laceleaf-gallery-item[data-key="a"] label');
  assert.equal(await page.$eval('#g [data-key="a"] input.keep', (el) => el.checked), false);
  assert.deepEqual(await page.evaluate(() => seen), []);
  assert.equal(await page.$eval("#g", (g) => g.selected), null);
});
"""
    _run(bucket, tmp_path, TEMPLATED, script)
