/**
 * `<laceleaf-gallery>`: thumbnail grid or horizontal filmstrip for pages, images, and video frames.
 *
 * Properties:
 * - `items`: `[{key, src, label?, sublabel?, badge?, alt?, boxes?}]`. Falls back to `id` or string index when `key` is
 *   omitted. Optional `boxes`: `[{id?, x0, y0, x1, y1, label?, group?, active?}]` in normalized `0..1` image coordinates
 *   (top-left origin), drawn over the image's rendered area as clickable `.laceleaf-gallery-box` buttons.
 * - `layout` (also an attribute): `"grid"` (default) or `"strip"` (horizontal filmstrip).
 * - `selected` (also an attribute): key of the selected item, or `null`.
 * - `shownCount`: how many tiles are shown (not rejected by a filter and not hidden by the template).
 *
 * Methods:
 * - `scrollToItem(key)`: scroll the item matching `key` into view; returns true if found.
 * - `setFilter(name, fn)`: add (fn, item => bool) or remove (null) a filter under a name. An item shows only when
 *   every filter accepts it; a hidden item is never selected. `<laceleaf-filter for="...">` uses this.
 *
 * Template: an optional `<template>` child draws each tile, filled from the item with the `<laceleaf-table>` binding
 * attributes (`data-text`, `data-attr`, `data-show`, `data-checked`, `data-value`, `data-each`). A templated tile is a focusable
 * list item instead of a `<button>`, so it may hold controls; clicks and keys on those controls do not select it.
 *
 * Events (bubbling, composed):
 * - `item-select` `{key, item, index}` (cancelable): emitted when an item is clicked or activated with Enter/Space;
 *   sets `selected = key` unless canceled.
 * - `box-select` `{key, item, index, box, boxIndex}` (cancelable): emitted when a box button inside an item is clicked
 *   or activated with Enter/Space; does not emit `item-select`.
 */

import { bind } from "./laceleaf-bind.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;
const INTERACTIVE = 'a, button, input, select, textarea, label, [contenteditable]:not([contenteditable="false"])';

/** What a tile shows, so an unchanged item keeps its tile (and focus, image, scroll) across `items` refreshes. */
function itemSignature(item) {
  try {
    return JSON.stringify(item);
  } catch {
    return null;
  }
}

function itemKey(item, index) {
  if (item && item.key != null && item.key !== "") {
    return String(item.key);
  }
  if (item && item.id != null && item.id !== "") {
    return String(item.id);
  }
  return String(index);
}

function normalizeBoxes(raw) {
  if (!Array.isArray(raw)) {
    return [];
  }
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const box = raw[i];
    if (!box || typeof box !== "object") {
      continue;
    }
    const x0 = Math.max(0, Math.min(1, Number(box.x0)));
    const y0 = Math.max(0, Math.min(1, Number(box.y0)));
    const x1 = Math.max(0, Math.min(1, Number(box.x1)));
    const y1 = Math.max(0, Math.min(1, Number(box.y1)));
    if (!Number.isFinite(x0) || !Number.isFinite(y0) || !Number.isFinite(x1) || !Number.isFinite(y1) || x1 <= x0 || y1 <= y0) {
      continue;
    }
    out.push({ box, boxIndex: i, x0, y0, x1, y1 });
  }
  return out;
}

/** Fit the box overlay to the image's drawn area inside an `object-fit: contain` frame. */
function syncBoxOverlay(frame, img, overlay) {
  const fw = frame?.clientWidth || 0;
  const fh = frame?.clientHeight || 0;
  const nw = img?.naturalWidth || 0;
  const nh = img?.naturalHeight || 0;
  if (!fw || !fh || !nw || !nh) {
    return;
  }
  const scale = Math.min(fw / nw, fh / nh);
  const w = nw * scale;
  const h = nh * scale;
  overlay.style.left = `${(fw - w) / 2}px`;
  overlay.style.top = `${(fh - h) / 2}px`;
  overlay.style.width = `${w}px`;
  overlay.style.height = `${h}px`;
  overlay.style.right = "auto";
  overlay.style.bottom = "auto";
}

export class LaceleafGallery extends BaseElement {
  static observedAttributes = ["layout", "selected"];

  constructor() {
    super();
    this._items = [];
    this._layout = null;
    this._selected = null;
    this._tiles = [];
    this._list = null;
    this._warned = new Set();
    this._filters = new Map();
    this._boxObserver = null;
  }

  get items() {
    return this._items;
  }

  set items(value) {
    if (value == null) {
      this._items = [];
    } else if (Array.isArray(value)) {
      this._items = value;
    } else if (typeof value === "object") {
      this._warn("items", "items should be an array of {key, src, label}; wrapping the single object in one.");
      this._items = [value];
    } else {
      this._warn("items", `items should be an array of {key, src, label}, got ${typeof value}; ignoring it.`);
      this._items = [];
    }
    this.render();
  }

  get layout() {
    const raw = this._layout ?? (typeof this.getAttribute === "function" ? this.getAttribute("layout") : null);
    return raw === "strip" ? "strip" : "grid";
  }

  set layout(value) {
    const norm = value === "strip" ? "strip" : "grid";
    if (value != null && value !== "" && value !== "grid" && value !== "strip") {
      this._warn("layout", `layout should be "grid" or "strip", got ${JSON.stringify(value)}; using "grid".`);
    }
    this._layout = value == null || value === "" ? null : norm;
    if (typeof this.setAttribute === "function") {
      if ((value == null || value === "") && this.hasAttribute("layout")) {
        this.removeAttribute("layout");
      } else if (value != null && value !== "" && this.getAttribute("layout") !== norm) {
        this.setAttribute("layout", norm);
      }
    }
    this._syncLayout();
  }

  get selected() {
    if (this._selected !== null) {
      return this._selected;
    }
    return typeof this.getAttribute === "function" ? this.getAttribute("selected") : null;
  }

  set selected(value) {
    const norm = value == null || value === "" ? null : String(value);
    this._selected = norm;
    if (typeof this.setAttribute === "function") {
      if (norm == null) {
        if (this.hasAttribute("selected")) {
          this.removeAttribute("selected");
        }
      } else if (this.getAttribute("selected") !== norm) {
        this.setAttribute("selected", norm);
      }
    }
    this._syncSelected();
  }

  setFilter(name, fn) {
    if (typeof fn === "function") {
      this._filters.set(name, fn);
    } else {
      this._filters.delete(name);
    }
    this._applyFilter();
  }

  get shownCount() {
    return this._tiles.filter((tile) => !tile.hidden).length;
  }

  _accepts(item) {
    for (const f of this._filters.values()) {
      if (!f(item)) {
        return false;
      }
    }
    return true;
  }

  // Hides the tiles the filters reject; a tile the template hid (data-show on its root) stays hidden whatever the
  // filters say. An item the filters reject is never selected, and focus on a tile that is now hidden moves to the
  // nearest shown tile.
  _applyFilter() {
    this.toggleAttribute("data-filtered", this._filters.size > 0);
    const focused = this._tiles.find((tile) => tile.contains(this.ownerDocument.activeElement));
    for (const tile of this._tiles) {
      tile._filteredOut = !this._accepts(this._items[Number(tile.dataset.index)]);
      tile.hidden = Boolean(tile._templateHidden || tile._filteredOut);
    }
    const sel = this.selected;
    if (sel != null && this._tiles.some((tile) => tile._filteredOut && tile.dataset.key === sel)) {
      this.selected = null;
    }
    if (focused?.hidden) {
      const pos = this._tiles.indexOf(focused);
      const next = this._tiles.slice(pos + 1).find((t) => !t.hidden) || this._tiles.slice(0, pos).reverse().find((t) => !t.hidden);
      next?.focus();
    }
  }

  _warn(key, message) {
    if (!this._warned.has(key)) {
      this._warned.add(key);
      console.warn(`<laceleaf-gallery>: ${message}`);
    }
  }

  _upgradeProperty(prop) {
    if (Object.prototype.hasOwnProperty.call(this, prop)) {
      const value = this[prop];
      delete this[prop];
      this[prop] = value;
    }
  }

  connectedCallback() {
    for (const prop of ["items", "layout", "selected"]) {
      this._upgradeProperty(prop);
    }
    this.render();
  }

  disconnectedCallback() {
    this._boxObserver?.disconnect();
    this._boxObserver = null;
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (oldValue === newValue) {
      return;
    }
    if (name === "layout") {
      this._layout = newValue === "strip" ? "strip" : newValue == null || newValue === "" ? null : "grid";
      this._syncLayout();
    } else if (name === "selected") {
      this._selected = newValue == null || newValue === "" ? null : String(newValue);
      this._syncSelected();
    }
  }

  scrollToItem(key) {
    const k = String(key);
    const tile = this._tiles.find((el) => el.dataset.key === k);
    if (!tile) {
      return false;
    }
    tile.scrollIntoView({ block: "nearest", inline: "nearest" });
    return true;
  }

  _syncLayout() {
    this.dataset.layout = this.layout;
  }

  _syncSelected() {
    const sel = this.selected;
    for (const tile of this._tiles) {
      const on = sel != null && tile.dataset.key === sel;
      if (on !== tile.hasAttribute("data-selected")) {
        tile.toggleAttribute("data-selected", on);
        if (tile.localName === "button") {
          tile.setAttribute("aria-pressed", on ? "true" : "false");
        } else if (on) {
          tile.setAttribute("aria-current", "true");
        } else {
          tile.removeAttribute("aria-current");
        }
      }
    }
  }

  _select(index) {
    const item = this._items[index];
    if (!item || typeof item !== "object") {
      return;
    }
    const key = itemKey(item, index);
    const event = new CustomEvent("item-select", {
      bubbles: true,
      composed: true,
      cancelable: true,
      detail: { key, item, index },
    });
    if (this.dispatchEvent(event)) {
      this.selected = key;
    }
  }

  _selectBox(index, boxIndex) {
    const item = this._items[index];
    const box = Array.isArray(item?.boxes) ? item.boxes[boxIndex] : null;
    if (!item || typeof item !== "object" || !box || typeof box !== "object") {
      return;
    }
    const key = itemKey(item, index);
    this.dispatchEvent(new CustomEvent("box-select", {
      bubbles: true,
      composed: true,
      cancelable: true,
      detail: { key, item, index, box, boxIndex },
    }));
  }

  _syncBoxOverlays() {
    if (typeof ResizeObserver !== "undefined") {
      if (!this._boxObserver) {
        this._boxObserver = new ResizeObserver((entries) => {
          for (const entry of entries) {
            const sync = entry.target._boxSync;
            if (sync) syncBoxOverlay(sync.frame, sync.img, sync.overlay);
          }
        });
      } else {
        this._boxObserver.disconnect();
      }
    }
    for (const tile of this._tiles) {
      const sync = tile._boxSync;
      if (!sync) continue;
      sync.frame._boxSync = sync;
      this._boxObserver?.observe(sync.frame);
      syncBoxOverlay(sync.frame, sync.img, sync.overlay);
    }
  }

  _moveFocus(currentTile, delta) {
    const shown = this._tiles.filter((tile) => !tile.hidden);
    const pos = shown.indexOf(currentTile);
    if (pos < 0) {
      return;
    }
    const next = shown[Math.max(0, Math.min(shown.length - 1, pos + delta))];
    if (next && next !== currentTile) {
      next.focus();
    }
  }

  _ensureList() {
    if (this._list && this._list.parentNode === this) {
      return this._list;
    }
    for (const node of [...this.childNodes]) {
      if (node.localName !== "template") {
        node.remove();
      }
    }
    const list = this.ownerDocument.createElement("div");
    list.className = "laceleaf-gallery-list";
    list.addEventListener("click", (e) => {
      const tile = e.target.closest?.(".laceleaf-gallery-item");
      const boxBtn = e.target.closest?.(".laceleaf-gallery-box");
      if (boxBtn && tile && list.contains(boxBtn)) {
        this._selectBox(Number(tile.dataset.index), Number(boxBtn.dataset.boxIndex));
        return;
      }
      const control = e.target.closest?.(INTERACTIVE);
      if (control && control !== tile && tile?.contains(control)) {
        return;
      }
      if (tile && list.contains(tile)) {
        this._select(Number(tile.dataset.index));
      }
    });
    list.addEventListener("keydown", (e) => {
      const tile = e.target.closest?.(".laceleaf-gallery-item");
      // Keys on a control inside a templated tile belong to that control.
      if (!tile || e.target !== tile || !list.contains(tile)) {
        return;
      }
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        this._select(Number(tile.dataset.index));
      } else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        e.preventDefault();
        this._moveFocus(tile, 1);
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        this._moveFocus(tile, -1);
      }
    });
    this.append(list);
    this._list = list;
    return list;
  }

  _templatedTile(tpl, item, index, key) {
    const tile = tpl.content.cloneNode(true).firstElementChild || this.ownerDocument.createElement("div");
    bind(tile, item);
    tile._templateHidden = tile.hidden;
    tile.classList.add("laceleaf-gallery-item");
    tile.dataset.index = String(index);
    tile.dataset.key = key;
    tile.tabIndex = 0;
    tile.setAttribute("role", "listitem");
    return tile;
  }

  render() {
    if (typeof document === "undefined" || !this.ownerDocument || !this.isConnected) {
      return;
    }
    this._syncLayout();
    const doc = this.ownerDocument;
    const list = this._ensureList();
    const tpl = this.querySelector(":scope > template");
    if (tpl) {
      list.setAttribute("role", "list");
    } else {
      list.removeAttribute("role");
    }
    const tiles = [];
    const tplHtml = tpl ? tpl.innerHTML : null;
    const sameTemplate = this._tileTemplate && this._tileTemplate.tpl === tpl && this._tileTemplate.html === tplHtml;
    const previous = sameTemplate && this._tileCache ? this._tileCache : new Map();
    const cache = new Map();

    this._items.forEach((item, index) => {
      if (!item || typeof item !== "object") {
        return;
      }
      const key = itemKey(item, index);
      const sig = itemSignature(item);
      const hit = previous.get(key);
      if (hit && sig !== null && hit.sig === sig && !cache.has(key)) {
        previous.delete(key);
        hit.tile.dataset.index = String(index);
        cache.set(key, hit);
        tiles.push(hit.tile);
        return;
      }
      if (tpl) {
        const tile = this._templatedTile(tpl, item, index, key);
        if (!cache.has(key)) cache.set(key, { tile, sig });
        tiles.push(tile);
        return;
      }
      const boxes = normalizeBoxes(item.boxes);
      const hasBoxes = boxes.length > 0;
      const tile = doc.createElement(hasBoxes ? "div" : "button");
      if (hasBoxes) {
        tile.tabIndex = 0;
        tile.setAttribute("role", "group");
        tile.setAttribute("aria-label", item.label != null && String(item.label) !== "" ? String(item.label) : item.alt != null && String(item.alt) !== "" ? String(item.alt) : key);
        tile.setAttribute("data-has-boxes", "");
      } else {
        tile.type = "button";
        tile.setAttribute("aria-pressed", "false");
      }
      tile.className = "laceleaf-gallery-item";
      tile.dataset.index = String(index);
      tile.dataset.key = key;

      const frame = doc.createElement("span");
      frame.className = "laceleaf-gallery-frame";
      let img = null;
      if (item.src != null && String(item.src) !== "") {
        img = doc.createElement("img");
        img.className = "laceleaf-gallery-img";
        img.loading = "lazy";
        img.alt = item.alt != null ? String(item.alt) : item.label != null ? String(item.label) : "";
        img.src = String(item.src);
        img.addEventListener("error", () => {
          tile.dataset.state = "error";
        });
        img.addEventListener("load", () => {
          tile.dataset.state = "loaded";
          if (tile._boxSync) {
            syncBoxOverlay(tile._boxSync.frame, tile._boxSync.img, tile._boxSync.overlay);
          }
        });
        frame.append(img);
      } else {
        tile.dataset.state = "empty";
      }
      if (hasBoxes) {
        const overlay = doc.createElement("span");
        overlay.className = "laceleaf-gallery-boxes";
        for (const { box, boxIndex, x0, y0, x1, y1 } of boxes) {
          const btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "laceleaf-gallery-box";
          btn.dataset.boxIndex = String(boxIndex);
          if (box.id != null && box.id !== "") btn.dataset.boxId = String(box.id);
          if (box.group != null && box.group !== "") btn.dataset.group = String(box.group);
          if (box.active) btn.setAttribute("data-active", "");
          btn.style.left = `${(x0 * 100).toFixed(4)}%`;
          btn.style.top = `${(y0 * 100).toFixed(4)}%`;
          btn.style.width = `${((x1 - x0) * 100).toFixed(4)}%`;
          btn.style.height = `${((y1 - y0) * 100).toFixed(4)}%`;
          const text = box.label != null && String(box.label) !== "" ? String(box.label) : "";
          btn.setAttribute("aria-label", text || (box.group != null && box.group !== "" ? String(box.group) : `Box ${boxIndex + 1}`));
          if (text || (box.group != null && box.group !== "")) {
            btn.title = text || String(box.group);
          }
          if (text) {
            const tag = doc.createElement("span");
            tag.className = "laceleaf-gallery-box-label";
            tag.textContent = text;
            btn.append(tag);
          }
          overlay.append(btn);
        }
        frame.append(overlay);
        tile._boxSync = { frame, img, overlay };
      }
      if (item.badge != null && String(item.badge) !== "") {
        const badge = doc.createElement("span");
        badge.className = "laceleaf-gallery-badge";
        badge.textContent = String(item.badge);
        frame.append(badge);
      }
      tile.append(frame);

      if (item.label != null && String(item.label) !== "") {
        const label = doc.createElement("span");
        label.className = "laceleaf-gallery-label";
        label.dir = "auto";
        label.textContent = String(item.label);
        label.title = String(item.label);
        tile.append(label);
      }
      if (item.sublabel != null && String(item.sublabel) !== "") {
        const sub = doc.createElement("span");
        sub.className = "laceleaf-gallery-sublabel";
        sub.dir = "auto";
        sub.textContent = String(item.sublabel);
        tile.append(sub);
      }

      if (!cache.has(key)) cache.set(key, { tile, sig });
      tiles.push(tile);
    });

    // Move only what changed: drop tiles that left, then place the rest; a tile already in place is never
    // detached, so it keeps focus.
    const active = doc.activeElement;
    const focused = active && list.contains(active) ? active : null;
    const keep = new Set(tiles);
    for (const child of [...list.children]) {
      if (!keep.has(child)) child.remove();
    }
    let cursor = list.firstChild;
    for (const tile of tiles) {
      if (tile === cursor) {
        cursor = cursor.nextSibling;
      } else {
        list.insertBefore(tile, cursor);
      }
    }
    while (cursor) {
      const next = cursor.nextSibling;
      cursor.remove();
      cursor = next;
    }
    if (focused && focused.isConnected && doc.activeElement !== focused) {
      focused.focus({ preventScroll: true }); // a moved tile keeps the focus it had
    }
    this._tileCache = cache;
    this._tileTemplate = { tpl, html: tplHtml };
    this._tiles = tiles;
    this.toggleAttribute("data-no-items", tiles.length === 0);
    this._syncSelected();
    this._applyFilter();
    this._syncBoxOverlays();
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-gallery")) {
  customElements.define("laceleaf-gallery", LaceleafGallery);
}
