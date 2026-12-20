/**
 * `<laceleaf-table>`: Tabulator 6.7.1-backed data grid web component.
 * Supports `<template>` rows/headers/groups/empty states, auto-inferred columns, `configure(opts)`/`.config`,
 * virtual scrolling, frozen columns, header menus (`col-action`), host-driven sort (`sort`), filtering,
 * grouping, selection (`selectable`/`selectable="many"`/`data-select`), keyboard nav, and `readonly` preview mode.
 */
import { bind, formatCellValue, isTextEntry, setDataAttrs, truthy } from "./laceleaf-bind.js";

export { bind, formatCellValue, setDataAttrs, truthy };

const Tabulator = typeof document !== "undefined" ? (await import("./tabulator.min.js")).TabulatorFull : null;
const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;
const INTERACTIVE = 'a, button, input, select, textarea, label, [contenteditable]:not([contenteditable="false"])';
const TYPED_INTO = 'select, textarea, input:not([type=checkbox], [type=radio], [type=button], [type=submit], [type=reset], [type=image])';
const NAV_KEYS = new Set([" ", "Enter", "Home", "End"]);
const SELECT_BOX = "input[type=checkbox][data-select]";
const AUTO_SKIP = new Set(["cite", "unit_ref", "input_unit_ref"]);
const BIND_ATTRS = new Set(["data-text", "data-digits", "data-show", "data-checked", "data-value", "data-attr", "data-each"]);
const REST_KEY = "__laceleaf_rest__";
const BOLT_SVG = '<svg viewBox="0 0 20 20" width="12" height="12" aria-hidden="true"><path d="M11.2 3 5.6 11h3.3l-1 6 5.5-8h-3.2l1-6z" fill="currentColor"/></svg>';

const el = (tag, props) => Object.assign(document.createElement(tag), props);
const parseKeys = (spec) => new Map(String(spec || "").trim().split(/\s+/).filter(Boolean).map((p) => { const i = p.lastIndexOf(":"); return i > 0 ? [p.slice(0, i), p.slice(i + 1)] : null; }).filter(Boolean));
const sameKeyOrder = (a, b, k) => Boolean(a && a.length === b.length && b.every((r, i) => a[i]?.[k] === r?.[k]));
const rowSnap = (r) => { try { return JSON.stringify(r); } catch { return null; } };
const moveKids = (n) => { const f = document.createDocumentFragment(); while (n.firstChild) f.append(n.firstChild); return f; };
const setsDiffer = (a, b) => a.size !== b.size || [...a].some((k) => !b.has(k));

function ensureTabulatorCss() {
  if (typeof document === "undefined" || !document.head || document.head.querySelector('link[href*="tabulator.min.css"], [data-laceleaf-vendor="tabulator"]')) return;
  const s = el("style", { textContent: `@layer tabulator, laceleaf;\n@import url(${JSON.stringify(new URL("./tabulator.min.css", import.meta.url).href)});` });
  s.dataset.laceleafVendor = "tabulator"; document.head.prepend(s);
}

function estimateColWidth(col, rows) {
  if (col.width != null) return col.width;
  let chars = String(col.label ?? col.key ?? "").length + (col.sortable ? 4 : 0) + (col.headerMenu?.length ? 3 : 0);
  for (let i = 0, n = Math.min(rows.length, 20); i < n; i++) chars = Math.max(chars, Math.min(formatCellValue(rows[i]?.[col.key], col.digits).length, 60));
  return Math.max(col.minWidth ?? 84, Math.min(440, Math.round(chars * 7.8 + 26)));
}

function copyAttrs(src, dst, track = false) {
  if (track) {
    for (const a of dst._tplAttrs || []) dst.removeAttribute(a);
    for (const c of dst._tplClasses || []) dst.classList.remove(c);
    dst._tplAttrs = []; dst._tplClasses = []; dst.hidden = src.hidden;
  }
  for (const a of src.attributes) {
    if (BIND_ATTRS.has(a.name)) continue;
    if (a.name === "class") { dst.classList.add(...src.classList); if (track) dst._tplClasses.push(...src.classList); }
    else if (a.name === "hidden") dst.hidden = true;
    else { dst.setAttribute(a.name, a.value); if (track) dst._tplAttrs.push(a.name); }
  }
}

function unwrapTemplate(tpl, obj, wrapTag = null) {
  const root = tpl.content.cloneNode(true).firstElementChild, out = wrapTag ? document.createElement(wrapTag) : document.createDocumentFragment();
  if (!root) return out;
  bind(root, obj);
  if (root.localName !== "tr") { out.append(root); return out; }
  for (const c of [...root.children]) {
    if (!c.childNodes.length && !c.textContent) continue;
    const sp = el("span", { className: c.className ? `tt-part-cell ${c.className}` : "tt-part-cell" });
    while (c.firstChild) sp.append(c.firstChild);
    out.append(sp);
  }
  return out;
}

function destroyTab(tab) {
  if (!tab) return;
  const host = tab.element;
  try { tab.dataLoader?.blockActiveLoad?.(); } catch {}
  if (tab.columnManager) tab.columnManager.verticalAlignHeaders = () => {};
  tab._create = () => {}; tab.destroy();
  if (host) host.style.height = host.style.minHeight = host.style.maxHeight = "";
}

export class LaceleafTable extends BaseElement {
  static observedAttributes = ["key", "readonly", "height"];
  _rows = []; _navOrder = []; _shownRows = []; _filters = new Map();
  _byKey = new Map(); _byString = new Map(); _tiByKey = new Map(); selected = new Set();
  focusKey = null; _anchor = null; _current = null; _tab = null; _hasOpenAction = false;
  _groups = null; _groupCfg = null; _filter = null; _columns = null; _cfgColumns = null;
  _keyCol = null; _readOnly = null; _emptyMessage = null; _renderedEmptyMsg = null; _lastConfig = null; _height = undefined; _layout = null;

  attributeChangedCallback(name) { if (name === "readonly") this._readOnly = this.hasAttribute("readonly"); if (this._mount) this.render(); }
  connectedCallback() {
    ensureTabulatorCss();
    this.classList.add("tt");
    this.dataset.engine = "tabulator";
    if (!this._parsedTpls) {
      const tpl = (p) => this.querySelector(`:scope > template[data-part=${p}]`);
      this._rowTpl = this.querySelector(":scope > template:not([data-part])");
      this._headTpl = tpl("head"); this._groupTpl = tpl("group"); this._restTpl = tpl("rest"); this._emptyTpl = tpl("empty");
      this._ownHead = Boolean(this._headTpl); this._parsedTpls = true;
    }
    if (!this._mount) {
      this._mount = el("div", { className: "tt-mount" });
      this.append(this._mount);
      this._mount.addEventListener("select", (e) => { if (!(e instanceof CustomEvent) && e.target !== this) e.stopPropagation(); });
      this.addEventListener("mousedown", (e) => {
        const row = !this.readOnly && e.shiftKey && e.button === 0 && this.getAttribute("selectable") === "many" && e.target.closest?.(".tt-row, .tt-group");
        if (row && this._mount.contains(row) && !e.target.closest(`[data-action], ${INTERACTIVE}`)) { e.preventDefault(); window.getSelection()?.removeAllRanges(); row.focus({ preventScroll: true }); }
      });
      this.addEventListener("click", (e) => this._click(e));
      this.addEventListener("change", (e) => {
        const t = !this.readOnly && e.target.closest?.("[data-action]"), row = t && e.target.closest?.(".tt-row, .tt-group");
        if (row && this._mount.contains(row)) this._action(t.dataset.action, row, { checked: "checked" in t ? t.checked : undefined });
      });
      this.addEventListener("keydown", (e) => this._key(e));
      this.addEventListener("focusin", (e) => {
        const row = e.target.closest?.(".tt-row, .tt-group"), hdr = e.target.closest?.(".tabulator-header");
        if (row && this._mount.contains(row)) { this.focusKey = this._elKey(row); this._rove(); }
        if (hdr && this._mount.contains(hdr)) {
          const hc = hdr.querySelector(".tabulator-header-contents"), h = this._mount.querySelector(".tabulator-tableholder");
          const left = (hc ? hc.scrollLeft : 0) + hdr.scrollLeft;
          if (hdr.scrollLeft) hdr.scrollLeft = 0;
          if (h) {
            if (left !== h.scrollLeft) { h.scrollLeft = left; h.dispatchEvent(new Event("scroll")); }
            if (hc && hc.scrollLeft !== h.scrollLeft) hc.scrollLeft = h.scrollLeft;
          }
        }
        this._ownsFocus = !hdr;
      });
      this.addEventListener("focusout", (e) => { if (e.relatedTarget && !this.contains(e.relatedTarget)) this._ownsFocus = false; });
    }
    if (!this._onDocKey) {
      this._onDocKey = (e) => { const p = this._tab?.modules?.menu?.rootPopup; if (e.key === "Escape" && p?.visible) { e.preventDefault(); p.hide(); } };
      this._onDocDown = (e) => { if (!this.contains(e.target)) this._ownsFocus = false; };
      document.addEventListener("keydown", this._onDocKey);
      document.addEventListener("pointerdown", this._onDocDown, true);
    }
    if (!this._ro && typeof ResizeObserver !== "undefined") {
      let wasZero = false;
      this._ro = new ResizeObserver((es) => { const r = es[0]?.contentRect, z = !r || !r.width || !r.height; if (wasZero && !z && this._tab) this._tab.redraw(true); wasZero = z; });
      this._ro.observe(this);
    }
    if (!this._tab || this._needsRender) { this._needsRender = false; this.render(); }
  }
  disconnectedCallback() {
    queueMicrotask(() => {
      if (this.isConnected) return;
      this._ro?.disconnect(); this._ro = null;
      if (this._onDocKey) { document.removeEventListener("keydown", this._onDocKey); this._onDocKey = null; }
      if (this._onDocDown) { document.removeEventListener("pointerdown", this._onDocDown, true); this._onDocDown = null; }
      destroyTab(this._tab);
      this._tab = this._renderedShown = this._renderedSnap = this._renderedColSig = this._sizedColSig = this._renderedGroupSig = this._renderedModeSig = this._renderedEmptyMsg = null;
    });
  }

  get table() { return this._mount || null; }
  get tabulator() { return this._tab; }
  get keyName() { return this._keyCol || this.getAttribute("key") || "id"; }
  get readOnly() { return this._readOnly ?? this.hasAttribute("readonly"); }
  set readOnly(v) { this._readOnly = Boolean(v); this.toggleAttribute("readonly", this._readOnly); if (this._mount) this.render(); }
  get rows() { return this._rows; }
  set rows(v) { this._rows = Array.isArray(v) ? v : []; this.render(); }
  get columns() { return this._cfgColumns ?? this._columns; }
  set columns(v) { this._columns = Array.isArray(v) ? v : null; this._cfgColumns = null; this.render(); }
  get groups() { return this._groups; }
  set groups(v) { this._groups = Array.isArray(v) ? v : null; this._groupCfg = null; this.render(); }
  get config() { return this._lastConfig; }
  set config(opts) { this._lastConfig = opts; if (opts) this.configure(opts); }
  get filter() { return this._filter; }
  set filter(fn) { this._filter = typeof fn === "function" ? fn : null; this.render(); }
  get shownCount() { return this.shownRows.length; }
  get shownRows() { return this._rows.filter((r) => this._accepts(r)); }
  get current() { return this._current ?? null; }
  set current(key) { this.setCurrent(key, { scroll: true }); }
  draw(rows, groups) { this._rows = Array.isArray(rows) ? rows : []; if (groups !== undefined) { this._groups = Array.isArray(groups) ? groups : null; this._groupCfg = null; } this.render(); }
  setFilter(name, fn) { if (typeof fn === "function") this._filters.set(name, fn); else this._filters.delete(name); this.render(); }
  keyOf(row) { return row == null ? null : row[this.keyName]; }
  rowByKey(key) { return this._byKey.get(key) ?? this._byString.get(String(key)) ?? null; }
  _inputKey(key) { return this.keyOf(this.rowByKey(key)) ?? key; }
  _elKey(node) { return node._row ? node._key : node.dataset.key; }
  _rowKeys(node) { return node._group ? (node._memberKeys || []) : [this._elKey(node)]; }
  _accepts(row) { return (!this._filter || this._filter(row)) && [...this._filters.values()].every((f) => f(row)); }
  _emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { bubbles: true, composed: true, detail })); }
  _emitSelect(group) { this._emit("select", this._detail({ group })); }

  configure(opts = {}) {
    this._lastConfig = opts;
    if (opts.keyCol !== undefined) this._keyCol = opts.keyCol || null;
    if (opts.readOnly !== undefined) this._readOnly = Boolean(opts.readOnly);
    if (opts.emptyMessage !== undefined) this._emptyMessage = opts.emptyMessage;
    if (opts.height !== undefined) this._height = opts.height;
    if (opts.layout !== undefined) this._layout = opts.layout || null;
    if (opts.columns !== undefined) this._cfgColumns = Array.isArray(opts.columns) ? opts.columns : null;
    if (opts.groups !== undefined) {
      this._groupCfg = opts.groups && !Array.isArray(opts.groups) && typeof opts.groups === "object" ? opts.groups : null;
      this._groups = Array.isArray(opts.groups) ? opts.groups : (this._groupCfg?.groups || null);
    }
    if (opts.groupBy !== undefined) this._groupCfg = { ...(this._groupCfg || {}), groupBy: opts.groupBy, groups: this._groups || [] };
    if (opts.rows !== undefined) this._rows = Array.isArray(opts.rows) ? opts.rows : [];
    if (!this.isConnected || !this._mount) return;
    this._pendingScrollReset = { top: Boolean(opts.resetScrollTop), left: Boolean(opts.resetScrollLeft) };
    this.render();
  }
  select(keys, { focus = false, emit = false } = {}) {
    this.selected = new Set((keys || []).map((k) => this._inputKey(k)));
    this._anchor = keys?.length ? this._inputKey(keys[0]) : null;
    this._paintSelection();
    if (focus && keys?.length) this.focusRow(keys[0]);
    if (emit) this._emitSelect(null);
  }
  setCurrent(key, { scroll = true } = {}) {
    this._current = key == null ? null : this._inputKey(key);
    if (!this._mount) return;
    for (const n of this._mount.querySelectorAll(".tt-row[aria-current]")) n.removeAttribute("aria-current");
    this._rowElByKey(this._current)?.setAttribute("aria-current", "true");
    this._rove();
    if (scroll && this._current != null) this.scrollToRow(this._current);
  }
  _holderScrolls() { const h = this._mount?.querySelector(".tabulator-tableholder"); return Boolean(this._tab?.rowManager?.fixedHeight && h && h.scrollHeight > h.clientHeight + 1); }
  _inView(node) {
    if (!node?.isConnected) return false;
    const box = this._holderScrolls() ? this._mount.querySelector(".tabulator-tableholder") : this;
    const br = box.getBoundingClientRect(), rr = node.getBoundingClientRect();
    const top = Math.max(0, br.top), bot = Math.min(window.innerHeight, br.bottom);
    return bot > top && rr.top >= top && rr.bottom <= bot;
  }
  scrollToRow(key) {
    const ti = key != null ? this._tiByKey.get(this._inputKey(key)) : null, rc = ti != null ? this._tab?.getRow(ti) : false;
    if (!rc) return false;
    const node = rc.getElement();
    if (!this._inView(node)) {
      if (this._holderScrolls()) rc.scrollTo("nearest", false).catch(() => {});
      else node?.scrollIntoView({ block: "nearest" });
    }
    return true;
  }
  focusRow(key) {
    if (key == null || !this._mount) return false;
    const k = this._inputKey(key), node = this._rowElByKey(k);
    this.focusKey = k;
    if (node?.isConnected) { node.focus({ preventScroll: true }); this._rove(); }
    if (node && this._inView(node)) return true;
    const ti = this._tiByKey.get(k), rc = ti != null ? this._tab?.getRow(ti) : false;
    if (!rc || !this._holderScrolls()) { if (node) { node.scrollIntoView({ block: "nearest" }); return true; } return false; }
    rc.scrollTo("nearest", false).catch(() => {}).finally(() => { if (this.focusKey === k) { this._rowElByKey(k)?.focus({ preventScroll: true }); this._rove(); } });
    return true;
  }
  _rowElByKey(key) {
    if (key == null) return null;
    const ti = this._tiByKey.get(key), rc = ti != null ? this._tab?.getRow(ti) : false;
    return rc ? rc.getElement() : (typeof key === "string" && key.startsWith("group:") ? this._mount?.querySelector(`.tt-group[data-key="${CSS.escape(key)}"]`) || null : null);
  }

  _normalizedColumns() {
    const src = this._cfgColumns ?? this._columns;
    if (src) return src.map((c) => typeof c === "string" ? { key: c, label: c } : (c?.key ?? c?.id ?? c?.field) != null ? { ...c, key: String(c.key ?? c.id ?? c.field), label: String(c.label ?? c.title ?? c.key ?? c.id ?? c.field) } : null).filter(Boolean);
    const first = this._rows.find((r) => r && typeof r === "object");
    return first ? Object.keys(first).filter((k) => !AUTO_SKIP.has(k) && !k.startsWith("_")).map((k) => ({ key: k, label: k })) : [];
  }
  _buildColumns(sampleRows, tplMode) {
    const ro = this.readOnly, headThs = this._headTpl ? [...(this._headTpl.content.querySelector("tr")?.children || [])] : [];
    if (tplMode) {
      const specs = [...(this._rowTpl.content.querySelector("tr")?.children || [])].map((tdTpl, i) => {
        const th = headThs[i], cls = th?.className || "", isCheck = tdTpl.children.length === 1 && tdTpl.firstElementChild?.matches("input[type=checkbox]") && !tdTpl.textContent.trim();
        const bindKeys = [tdTpl, ...tdTpl.querySelectorAll("[data-text]")].map((n) => n.getAttribute("data-text")).filter((k) => k && k !== ".");
        let maxDataChars = 0;
        for (let j = 0, n = Math.min(sampleRows.length, 20); j < n && bindKeys.length; j++) maxDataChars = Math.max(maxDataChars, bindKeys.reduce((s, k) => s + formatCellValue(sampleRows[j]?.[k]).length, 0));
        const isMainText = ["words", "text", "file", "tagtext"].some((c) => tdTpl.classList.contains(c));
        const hardCompact = isCheck || ["num", "act", "time", "mark-words"].some((c) => tdTpl.classList.contains(c)) || th?.classList.contains("num");
        const softCompact = sampleRows.length > 0 && bindKeys.length > 0 && !isMainText && maxDataChars <= 16;
        return { tdTpl, i, th, cls, isCheck, maxDataChars, isMainText, hardCompact, softCompact };
      });
      const hasFlex = specs.some((s) => !s.hardCompact && !s.softCompact);
      return specs.map(({ tdTpl, i, th, cls, isCheck, maxDataChars, isMainText, hardCompact, softCompact }) => {
        const compact = hardCompact || (hasFlex && softCompact);
        const chars = Math.max(th?.textContent?.trim().length || 3, compact && !isCheck ? maxDataChars : 0);
        const headW = Math.max(48, Math.min(132, Math.round(chars * 7.8 + 20)));
        return {
          field: `__c${i}`, title: th?.textContent ?? "", headerSort: false, resizable: false, variableHeight: true,
          ...(isCheck ? { width: 28, minWidth: 26 } : compact ? { width: headW, minWidth: 42 } : { minWidth: 50, widthGrow: isMainText ? 2 : 1 }),
          titleFormatter: (cell) => { if (cls) cell.getColumn().getElement().classList.add(...cls.split(/\s+/).filter(Boolean)); return th ? moveKids(th.cloneNode(true)) : el("span"); },
          formatter: (cell) => { const td = tdTpl.cloneNode(true); bind(td, cell.getData().__r); copyAttrs(td, cell.getElement()); return moveKids(td); },
        };
      });
    }
    return this._normalizedColumns().map((col, i) => {
      const sortable = !ro && Boolean(col.sortable);
      return {
        field: col.key, title: this._ownHead ? (headThs[i]?.textContent ?? "") : col.label,
        ...(col.width == null && col.widthGrow != null ? {} : { width: estimateColWidth(col, sampleRows) }),
        ...(col.widthGrow != null ? { widthGrow: col.widthGrow } : {}), ...(col.variableHeight ? { variableHeight: true } : {}),
        minWidth: col.minWidth ?? 60, frozen: Boolean(col.frozen),
        hozAlign: col.align || undefined, headerHozAlign: col.align || undefined, cssClass: col.cellClass || undefined,
        headerSort: false, resizable: !ro && col.resizable !== false,
        titleFormatter: (cell) => {
          const colEl = cell.getColumn().getElement();
          colEl.dataset.col = col.key;
          if (col.headerClass) colEl.classList.add(...String(col.headerClass).split(/\s+/).filter(Boolean));
          if (sortable) { colEl.classList.add("tabulator-sortable", "tabulator-col-sorter-element"); colEl.setAttribute("aria-sort", col.sortDir || "none"); colEl.tabIndex = 0; }
          if (this._ownHead) return headThs[i] ? moveKids(headThs[i].cloneNode(true)) : el("span");
          colEl.title = String(col.headerTooltip ?? col.label);
          if (!col.badge) return el("span", { className: "tt-head-label", textContent: col.label });
          const wrap = el("span", { className: "tt-head-wrap" }), b = col.badge;
          wrap.append(el("span", { className: "tt-head-label", textContent: col.label }));
          if (typeof b === "string" || b?.text) wrap.append(el("span", { className: "col-badge", textContent: typeof b === "string" ? b : b.text }));
          if (b?.populating) wrap.append(el("span", { className: "col-badge", textContent: "Populating\u2026" }));
          if (b?.generated) {
            const lbl = b.title || "Model-generated";
            if (b.action) {
              const btn = el("button", { type: "button", className: "col-bolt", title: lbl, ariaLabel: lbl, innerHTML: BOLT_SVG });
              btn.addEventListener("click", (e) => { e.stopPropagation(); this._emit("col-action", { col: col.key, action: b.action, item: b }); });
              wrap.append(btn);
            } else wrap.append(el("span", { className: "col-bolt", role: "img", title: lbl, ariaLabel: lbl, innerHTML: BOLT_SVG }));
          }
          return wrap;
        },
        formatter: (cell) => {
          const raw = cell.getData().__r, val = raw?.[col.key];
          if (typeof col.formatter === "function") return col.formatter(raw, val, cell.getElement());
          const text = formatCellValue(val, col.digits), div = el("div", { className: "cell-clamp", textContent: text });
          if (text) div.title = text;
          return div;
        },
        ...(!ro && col.headerMenu?.length ? { headerMenu: col.headerMenu.map((item) => item?.separator ? { separator: true } : { label: () => el("span", { textContent: String(item.label ?? "") }), disabled: Boolean(item.disabled), action: () => this._emit("col-action", { col: col.key, action: item.action, item }) }) } : {}),
      };
    });
  }
  _decorateHeaders() {
    if (!this._mount || this.readOnly) return;
    for (const btn of this._mount.querySelectorAll(".tabulator-header-popup-button")) {
      btn.tabIndex = 0; btn.setAttribute("role", "button"); btn.setAttribute("aria-label", "Column menu");
    }
    for (const h of this._mount.querySelectorAll(".tabulator-col.tabulator-sortable .tabulator-col-title-holder")) {
      if (!h.querySelector(".tabulator-col-sorter")) { const s = el("span", { className: "tabulator-col-sorter" }); s.append(el("span", { className: "tabulator-arrow" })); h.append(s); }
    }
  }
  _syncSort(normCols) {
    if (this.readOnly || !normCols || !this._tab) return;
    for (const col of normCols) if (col.sortable) this._tab.getColumn(col.key)?.getElement()?.setAttribute("aria-sort", col.sortDir || "none");
  }
  _groupSpec(wrapped) {
    const groupBy = this._groupCfg?.groupBy ?? this.getAttribute("group-by");
    if (!groupBy || this.readOnly) return null;
    const gk = this._groupCfg?.groupKey ?? this.getAttribute("group-key") ?? "id";
    const list = this._groupCfg?.groups ?? this._groups ?? [], known = new Map(list.map((g) => [String(g[gk]), g]));
    const getKey = (d) => { const g = typeof groupBy === "function" ? groupBy(d.__r) : d.__r?.[groupBy]; return g != null && known.has(String(g)) ? String(g) : REST_KEY; };
    const buckets = new Map();
    for (const w of wrapped) { const id = getKey(w); (buckets.get(id) || buckets.set(id, []).get(id)).push(w); }
    const ordered = list.map((g) => String(g[gk])).filter((id) => buckets.has(id));
    if (buckets.has(REST_KEY)) ordered.push(REST_KEY);
    return {
      groupBy: getKey, groupValues: [ordered], known, ordered, buckets,
      groupHeader: (val, count) => {
        if (val === REST_KEY) return this._restTpl ? unwrapTemplate(this._restTpl, { count }) : el("span", { textContent: `Rest (${count})` });
        const g = known.get(val) || { id: val, label: val };
        return this._groupTpl ? unwrapTemplate(this._groupTpl, { ...g, count: g.count ?? count }) : el("span", { textContent: `${g.label ?? val} (${count})` });
      },
    };
  }
  _formatRow(rowComp) {
    const node = rowComp.getElement(), { __r: raw, __k: key } = rowComp.getData();
    node.classList.add("tt-row"); node.dataset.key = String(key); node._row = raw; node._key = key;
    const trTpl = this._rowTpl?.content.querySelector("tr");
    if (trTpl?.attributes.length) { const c = trTpl.cloneNode(false); bind(c, raw); copyAttrs(c, node, true); }
    if (this.readOnly) return;
    node.tabIndex = -1;
    setDataAttrs(node, raw, (this.getAttribute("row-attrs") || "").split(/\s+/).filter(Boolean));
    const sel = this.selected.has(key);
    node.setAttribute("aria-selected", String(sel));
    for (const b of node.querySelectorAll(SELECT_BOX)) { b.checked = sel; b.indeterminate = false; }
    if (node.querySelector('[data-action="open"]')) this._hasOpenAction = true;
    if (this._current != null && key === this._current) node.setAttribute("aria-current", "true"); else node.removeAttribute("aria-current");
  }
  _keepFocus({ had, order }) {
    if (!had || this.focusKey == null || this.readOnly || isTextEntry(document.activeElement)) return;
    const live = new Set(this._navOrder.map((x) => x.key));
    let target = live.has(this.focusKey) ? this.focusKey : null;
    if (target == null) {
      const i = order.indexOf(this.focusKey);
      for (let j = i + 1; i >= 0 && j < order.length && target == null; j++) if (live.has(order[j])) target = order[j];
      for (let j = i - 1; j >= 0 && target == null; j--) if (live.has(order[j])) target = order[j];
      if (target == null && this._navOrder.length) target = this._navOrder[0].key;
    }
    if (target != null) { this.focusRow(target); return; }
    if (!this.hasAttribute("tabindex")) this.tabIndex = -1;
    this.focus({ preventScroll: true });
  }
  render() {
    this._byKey = new Map(); this._byString = new Map();
    for (const r of this._rows) { const k = this.keyOf(r); if (!this._byKey.has(k)) this._byKey.set(k, r); if (!this._byString.has(String(k))) this._byString.set(String(k), r); }
    if (!this.isConnected || !this._mount || !Tabulator) { this._needsRender = true; return; }
    const ro = this.readOnly, beforeSel = new Set(this.selected), a = document.activeElement;
    const inHeader = Boolean(a?.closest?.(".tabulator-header") && this.contains(a));
    const hadFocus = !inHeader && (this.contains(a) || (a === document.body && this._ownsFocus)), focus = { had: hadFocus, order: hadFocus ? this._navOrder.map((x) => x.key) : [] };
    this.classList.toggle("tt-preview", ro);
    const shown = this._rows.filter((r) => this._accepts(r)), seenTi = new Map();
    this._shownRows = shown; this._tiByKey = new Map();
    const wrapped = shown.map((r) => {
      const k = this.keyOf(r), base = `${typeof k}:${String(k)}`, n = (seenTi.get(base) || 0) + 1, ti = n === 1 ? base : `${base}#${n}`;
      seenTi.set(base, n); if (!this._tiByKey.has(k)) this._tiByKey.set(k, ti);
      return { __ti: ti, __r: r, __k: k };
    });
    const shownKeys = new Set(wrapped.map((w) => w.__k));
    for (const k of [...this.selected]) if (!shownKeys.has(k)) this.selected.delete(k);
    if (this._anchor != null && !shownKeys.has(this._anchor)) this._anchor = null;
    const tplMode = Boolean(this._rowTpl && !this._cfgColumns && !this._columns), normCols = tplMode ? null : this._normalizedColumns();
    const colCount = tplMode ? (this._rowTpl.content.querySelector("tr")?.children.length || 0) : normCols.length;
    const headerVisible = tplMode ? this._ownHead : (this._ownHead || colCount > 0), groupSpec = this._groupSpec(wrapped);
    const colSig = tplMode ? "tpl" : JSON.stringify(normCols.map((c) => [c.key, c.label, c.width, c.widthGrow, c.variableHeight, c.frozen, c.sortable, c.headerClass, c.cellClass, c.align, c.badge, c.headerTooltip || "", c.headerMenu?.map((m) => m?.separator ? "-" : [m.label, m.action, Boolean(m.disabled)])]));
    const groupSig = groupSpec ? JSON.stringify(groupSpec.ordered.map((id) => [id, groupSpec.known.get(id) ?? null])) : "", useVirtH = !ro && !tplMode && colCount > 25;
    const rawH = this._height !== undefined ? this._height : this.getAttribute("height");
    const height = ro || rawH === "auto" || rawH === false || !rawH ? undefined : rawH;
    const layout = this._layout || (tplMode ? "fitColumns" : "fitData");
    const modeSig = `${ro}|${tplMode}|${headerVisible}|${useVirtH}|${height ?? ""}|${this._layout || ""}`;
    this.toggleAttribute("data-fixed-height", Boolean(height));
    const nextSnap = shown.map(rowSnap), scrollReset = this._pendingScrollReset || { top: false, left: false };
    this._pendingScrollReset = null;
    let rebuilt = false;
    if (this._tab && !groupSpec && modeSig === this._renderedModeSig && colSig === this._renderedColSig && groupSig === this._renderedGroupSig && sameKeyOrder(this._renderedShown, shown, this.keyName)) {
      for (let i = 0; i < shown.length; i++) {
        const rc = this._tab.getRow(wrapped[i].__ti);
        if (rc) { const dirty = tplMode || nextSnap[i] === null || nextSnap[i] !== this._renderedSnap?.[i]; rc.getData().__r = shown[i]; if (dirty) { const n = rc.getElement(); if (n.hidden) n.hidden = false; rc.reformat(); } }
      }
      this._syncSort(normCols);
      const h = this._mount.querySelector(".tabulator-tableholder");
      if (h) {
        let moved = false;
        if (scrollReset.top && h.scrollTop) { h.scrollTop = 0; moved = true; }
        if (scrollReset.left && h.scrollLeft) { h.scrollLeft = 0; moved = true; }
        if (moved) h.dispatchEvent(new Event("scroll"));
      }
    } else {
      const colDefs = this._buildColumns(shown, tplMode), needsSize = shown.length > 0 && this._sizedColSig !== colSig;
      this._hasOpenAction = false;
      const oldHolder = this._tab ? this._mount.querySelector(".tabulator-tableholder") : null;
      const keepLeft = !scrollReset.left && oldHolder ? oldHolder.scrollLeft : 0, keepTop = !scrollReset.top && oldHolder ? oldHolder.scrollTop : 0;
      const keepSelf = !height && !scrollReset.top ? this.scrollTop : 0, keepWin = !height && !scrollReset.top ? window.scrollY : 0;
      rebuilt = !this._tab || modeSig !== this._renderedModeSig;
      if (rebuilt) {
        destroyTab(this._tab);
        const placeholder = () => {
          if (this._emptyTpl) { const d = unwrapTemplate(this._emptyTpl, {}, "div"); d.className = "tabulator-placeholder-contents"; return d; }
          return this._emptyMessage ? el("div", { className: "tabulator-placeholder-contents", textContent: String(this._emptyMessage) }) : undefined;
        };
        const tab = new Tabulator(this._mount, {
          data: false, index: "__ti", columns: colDefs, layout, nestedFieldSeparator: false, headerVisible, keybindings: false,
          ...(height ? { height } : {}), renderVertical: height ? "virtual" : "basic", renderHorizontal: useVirtH ? "virtual" : "basic",
          selectableRows: false, groupToggleElement: false,
          placeholder, rowFormatter: (rc) => this._formatRow(rc),
          ...(groupSpec ? { groupBy: groupSpec.groupBy, groupValues: groupSpec.groupValues, groupHeader: groupSpec.groupHeader } : {}),
        });
        if (!tab.initialized) { tab._create(); tab._create = () => {}; }
        for (const h of [...(tab.eventBus?.events?.["cell-dblclick"] || [])]) tab.eventBus.unsubscribe("cell-dblclick", h.callback);
        tab.on("scrollVertical", () => {
          if (this._ownsFocus && !this.readOnly && document.activeElement === document.body) {
            const h = this._mount?.querySelector(".tabulator-tableholder") || this;
            if (!h.hasAttribute("tabindex")) h.tabIndex = -1;
            h.focus({ preventScroll: true });
          }
        });
        tab.on("renderStarted", () => { const a = document.activeElement; this._refocusOnRender = !this.readOnly && this.contains(a) && !a?.closest?.(".tabulator-header"); });
        tab.on("renderComplete", () => {
          if (!this._refocusOnRender) return;
          this._refocusOnRender = false;
          if (document.activeElement !== document.body) return;
          const n = this._rowElByKey(this.focusKey);
          if (n?.isConnected) { n.focus({ preventScroll: true }); this._rove(); }
          else { const h = this._mount?.querySelector(".tabulator-tableholder") || this; if (!h.hasAttribute("tabindex")) h.tabIndex = -1; h.focus({ preventScroll: true }); }
        });
        this._tab = tab;
        this._decorateHeaders();
      }
      if (!rebuilt) {
        if (colSig !== this._renderedColSig || needsSize) { this._tab.rowManager.setData([], false); this._tab.setColumns(colDefs); this._decorateHeaders(); }
        if (groupSig !== this._renderedGroupSig) { this._tab.setGroupBy(groupSpec ? groupSpec.groupBy : false); if (groupSpec) { this._tab.setGroupValues(groupSpec.groupValues); this._tab.setGroupHeader(groupSpec.groupHeader); } }
      }
      this._tab.dataLoader.blockActiveLoad();
      this._tab.rowManager.setData(wrapped, false);
      this._syncSort(normCols);
      if (shown.length > 0) this._sizedColSig = colSig;
      if (groupSpec) {
        const gAttrs = (this.getAttribute("group-attrs") || "").split(/\s+/).filter(Boolean);
        for (const gComp of this._tab.getGroups()) {
          const node = gComp.getElement(), val = gComp.getKey(), members = gComp.getRows().map((r) => r.getData().__k);
          if (val === REST_KEY) { node.classList.add("tt-rest"); node.removeAttribute("data-key"); continue; }
          const g = groupSpec.known.get(val) || { id: val };
          node.classList.add("tt-group"); Object.assign(node.dataset, { key: "group:" + val, group: val, members: members.join(" ") });
          node.tabIndex = -1; node._group = g; node._memberKeys = members; setDataAttrs(node, g, gAttrs);
        }
      }
      if (!rebuilt) {
        const h = this._mount.querySelector(".tabulator-tableholder");
        if (h && (keepLeft || keepTop)) { if (keepLeft) h.scrollLeft = keepLeft; if (keepTop) h.scrollTop = keepTop; h.dispatchEvent(new Event("scroll")); }
        if (keepSelf) this.scrollTop = keepSelf;
        if (keepWin && window.scrollY !== keepWin) window.scrollTo(window.scrollX, keepWin);
      }
    }
    if (!rebuilt && this._emptyMessage !== this._renderedEmptyMsg) {
      const rm = this._tab.rowManager;
      rm._clearPlaceholder();
      rm.placeholder = null;
      rm.initializePlaceholder();
      if (!shown.length) rm.tableEmpty();
    }
    this._renderedShown = shown.slice(); this._renderedSnap = nextSnap; this._renderedColSig = colSig; this._renderedGroupSig = groupSig; this._renderedModeSig = modeSig; this._renderedEmptyMsg = this._emptyMessage;
    this._navOrder = groupSpec ? groupSpec.ordered.flatMap((id) => {
      const items = groupSpec.buckets.get(id) || [];
      return [...(id !== REST_KEY ? [{ kind: "group", key: "group:" + id, group: groupSpec.known.get(id), memberKeys: items.map((w) => w.__k) }] : []),
        ...items.map((w) => ({ kind: "row", key: w.__k, raw: w.__r }))];
    }) : wrapped.map((w) => ({ kind: "row", key: w.__k, raw: w.__r }));
    this.toggleAttribute("data-empty", !shown.length);
    this.toggleAttribute("data-filtered", Boolean(this._filter || this._filters.size));
    this._paintSelection(); this._keepFocus(focus);
    if (setsDiffer(beforeSel, this.selected)) this._emitSelect(null);
  }

  _rove() {
    if (!this._mount || this.readOnly) return;
    const els = [...this._mount.querySelectorAll(".tt-row, .tt-group")];
    const pick = els.find((n) => this._elKey(n) === this.focusKey) || els.find((n) => n.getAttribute("aria-selected") === "true") || els.find((n) => n.hasAttribute("aria-current")) || els[0];
    for (const n of els) n.tabIndex = n === pick ? 0 : -1;
  }
  _paintSelection() {
    if (!this._mount || this.readOnly) return;
    for (const n of this._mount.querySelectorAll(".tt-row")) n.setAttribute("aria-selected", String(this.selected.has(n._key)));
    for (const n of this._mount.querySelectorAll(".tt-group")) { const ks = n._memberKeys || []; n.setAttribute("aria-selected", String(ks.length > 0 && ks.every((k) => this.selected.has(k)))); }
    let shownKeys = null;
    for (const box of this.querySelectorAll(SELECT_BOX)) {
      if (box.closest("laceleaf-table") !== this) continue;
      const ks = this._boxKeys(box) ?? (shownKeys ??= this._shownRowKeys()), n = ks.filter((k) => this.selected.has(k)).length;
      box.checked = ks.length > 0 && n === ks.length; box.indeterminate = n > 0 && n < ks.length;
    }
    this._rove();
  }
  _boxKeys(box) { const row = box.closest(".tt-row, .tt-group"); return !row || !this._mount.contains(row) ? null : row._row ? [row._key] : row._group ? (row._memberKeys || []) : []; }
  _shownRowKeys() { return this._navOrder.filter((x) => x.kind === "row").map((x) => x.key); }
  _range(a, b) { const ks = this._shownRowKeys(), i = ks.indexOf(a), j = ks.indexOf(b); return i < 0 || j < 0 ? [b] : ks.slice(Math.min(i, j), Math.max(i, j) + 1); }
  _detail(extra = {}) { const live = new Set(this._shownRowKeys()), keys = [...this.selected].filter((k) => live.has(k)); return { keys, rows: keys.map((k) => this.rowByKey(k)).filter(Boolean), ...extra }; }
  _pickKeys(keys, e, allowCtrl = true) {
    const many = this.getAttribute("selectable") === "many";
    if (allowCtrl && many && (e.ctrlKey || e.metaKey)) { const all = keys.every((k) => this.selected.has(k)); for (const k of keys) all ? this.selected.delete(k) : this.selected.add(k); this._anchor = keys[0]; }
    else if (many && e.shiftKey && this._anchor != null) this.selected = new Set(this._range(this._anchor, keys[keys.length - 1]));
    else { this.selected = new Set(keys); this._anchor = keys[0]; }
  }
  _boxClick(box, e) {
    const mode = this.getAttribute("selectable"), many = mode === "many", before = new Set(this.selected);
    const row = box.closest(".tt-row, .tt-group"), inBody = Boolean(row && this._mount.contains(row));
    let keys = this._boxKeys(box) ?? this._shownRowKeys();
    if (mode != null && keys.length && (inBody || many)) {
      const on = box.checked;
      if (!many) { this.selected = on ? new Set(keys) : new Set([...this.selected].filter((k) => !keys.includes(k))); if (on) this._anchor = keys[0]; }
      else {
        if (inBody && e.shiftKey && this._anchor != null) { keys = this._range(this._anchor, keys[keys.length - 1]); window.getSelection()?.removeAllRanges(); }
        else if (inBody) this._anchor = keys[0];
        for (const k of keys) on ? this.selected.add(k) : this.selected.delete(k);
      }
    }
    this._paintSelection(); if (setsDiffer(before, this.selected)) this._emitSelect(inBody ? row?._group || null : null);
  }
  _click(e) {
    if (this.readOnly) return;
    const box = e.target.closest?.(SELECT_BOX);
    if (box && box.closest("laceleaf-table") === this) { this._boxClick(box, e); return; }
    const sortCol = e.target.closest?.(".tabulator-col.tabulator-sortable[aria-sort]");
    if (sortCol && this._mount.contains(sortCol)) {
      if (!e.target.closest(`.tabulator-col-resize-handle, .tabulator-header-popup-button, .col-bolt, ${INTERACTIVE}`)) this._emit("sort", { col: sortCol.dataset.col, dir: sortCol.getAttribute("aria-sort") === "ascending" ? "desc" : "asc" });
      return;
    }
    const row = e.target.closest?.(".tt-row, .tt-group");
    if (!row || !this._mount.contains(row)) return;
    const actionEl = e.target.closest("[data-action]"), interactive = e.target.closest(INTERACTIVE);
    if (actionEl && this.contains(actionEl)) {
      if (!actionEl.matches("input[type=checkbox], input[type=radio], select") && !(interactive && interactive !== actionEl && actionEl.contains(interactive))) this._action(actionEl.dataset.action, row, { checked: undefined });
      return;
    }
    if ((!interactive || !this.contains(interactive)) && !window.getSelection()?.toString().trim()) this._activate(row, e);
  }
  _activate(row, e) {
    const group = row._group || null, key = this._elKey(row);
    this._emit("row-click", { key, row: row._row || null, group });
    if (!this.hasAttribute("selectable")) return;
    this._pickKeys(this._rowKeys(row), e, true); this.focusKey = key; this._paintSelection(); this._emitSelect(group);
  }
  _action(action, row, extra) {
    const keys = this._rowKeys(row);
    this._emit("row-action", { action, key: this._elKey(row), row: row._row || null, group: row._group || null, keys, rows: keys.map((k) => this.rowByKey(k)).filter(Boolean), ...extra });
  }
  _key(e) {
    if (this.readOnly || e.defaultPrevented || isTextEntry(e.target) || e.target.closest?.(".tabulator-menu, .tabulator-popup-container")) return;
    if (e.target.closest?.(".tabulator-header")) {
      if ((e.key === "Enter" || e.key === " ") && !e.altKey && !e.ctrlKey && !e.metaKey) {
        if (e.target.classList?.contains("tabulator-header-popup-button")) { e.preventDefault(); e.stopPropagation(); e.target.click(); }
        else if (e.target.classList?.contains("tabulator-sortable") && e.target.hasAttribute("aria-sort")) { e.preventDefault(); e.stopPropagation(); this._emit("sort", { col: e.target.dataset.col, dir: e.target.getAttribute("aria-sort") === "ascending" ? "desc" : "asc" }); }
      }
      return;
    }
    const ctrl = e.target.closest?.(INTERACTIVE);
    if (ctrl && ctrl !== this && this.contains(ctrl) && (ctrl.matches(TYPED_INTO) || NAV_KEYS.has(e.key) || e.key.startsWith("Arrow"))) return;
    const holder = this._mount?.querySelector(".tabulator-tableholder");
    const cur = e.target.closest?.(".tt-row, .tt-group"), hostCur = !cur && (e.target === this || e.target === holder) && this.focusKey != null;
    const curKey = cur && this._mount.contains(cur) ? this._elKey(cur) : this.focusKey;
    const i = curKey != null ? this._navOrder.findIndex((x) => x.key === curKey) : -1;
    if ((e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Home" || e.key === "End") && !e.altKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault(); if (!this._navOrder.length) return;
      const item = this._navOrder[e.key === "Home" ? 0 : e.key === "End" ? this._navOrder.length - 1 : Math.max(0, Math.min(this._navOrder.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
      this.focusRow(item.key);
      if (this.hasAttribute("selectable")) { this._pickKeys(item.kind === "group" ? item.memberKeys : [item.key], e, false); this._paintSelection(); this._emitSelect(item.kind === "group" ? item.group : null); }
      return;
    }
    const keyMap = parseKeys(this.getAttribute("keys"));
    const curObj = cur || (hostCur ? { _key: this.focusKey, _row: this.rowByKey(this.focusKey), _group: null, dataset: { key: String(this.focusKey) } } : null);
    if (e.key === " " && ((cur && e.target === cur) || hostCur) && !e.ctrlKey && !e.metaKey) {
      if (keyMap.has("Space")) { e.preventDefault(); this._action(keyMap.get("Space"), curObj); return; }
      if (cur?.querySelector?.('[data-action="open"]') || (hostCur && this._hasOpenAction)) { e.preventDefault(); this._action("open", curObj); return; }
      if (this.getAttribute("selectable") === "many") { e.preventDefault(); const ks = this._rowKeys(curObj), all = ks.every((k) => this.selected.has(k)); for (const k of ks) all ? this.selected.delete(k) : this.selected.add(k); this._paintSelection(); this._emitSelect(curObj._group || null); return; }
    }
    if (e.key === "Enter") {
      if (((cur && e.target === cur) || hostCur) && !e.altKey) {
        if (e.ctrlKey || e.metaKey || !keyMap.has("Enter")) { e.preventDefault(); this._activate(curObj, e); return; }
      } else if (cur) return;
    }
    const action = !e.ctrlKey && !e.metaKey && !e.altKey && keyMap.get(e.key);
    if (!action) return;
    e.preventDefault();
    if (!this.selected.size && curObj) this.selected = new Set(this._rowKeys(curObj));
    this._emit("row-action", this._detail({ action, key: curObj ? this._elKey(curObj) : null, row: curObj?._row || null, group: curObj?._group || null }));
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-table")) customElements.define("laceleaf-table", LaceleafTable);
