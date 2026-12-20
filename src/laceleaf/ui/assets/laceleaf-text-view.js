/**
 * `<laceleaf-text-view>`: text with `<mark>` highlights for spans, using Python code-point offsets by default.
 *
 * Properties:
 * - `text`: string to display.
 * - `spans`: `[{start, end, label?, id?, kind?}]`. Search `match_spans` and TextSpan `location` dicts work as-is.
 * - `offsets` (also an attribute): `"py"` (default; Python code points) or `"js"` (UTF-16 code units).
 * - `window`: optional `{start, end}` in the same offsets; only that slice is shown and spans are clipped to it.
 * - `active`: index into `spans`, or `null`.
 *
 * Methods:
 * - `scrollToSpan(index, opts?)`: scroll the span's first `<mark>` into view; returns true if found.
 *
 * Events (bubbling, composed):
 * - `span-select` `{index, span}` (cancelable): emitted when a `<mark>` is clicked or activated with Enter/Space;
 *   sets `active = index` unless canceled.
 */
import {
  Compartment,
  Decoration,
  EditorState,
  EditorView,
  RangeSetBuilder,
  StateEffect,
  StateField,
  defaultKeymap,
  keymap,
  search,
  searchKeymap,
} from "./codemirror-text-view.js";
import { codePointLength, pyToJs, spanToJs } from "./laceleaf-offsets.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;

function isPlainObject(value) {
  return value != null && typeof value === "object" && !Array.isArray(value);
}

function hasTextSelection(el) {
  const sel = el.ownerDocument?.defaultView?.getSelection?.();
  return Boolean(sel && !sel.isCollapsed && sel.toString().length > 0);
}

/**
 * Split `[start, end)` UTF-16 ranges into non-overlapping segments. `ranges` is `[{index, start, end}]`;
 * returns `[{start, end, indices}]` covering only the highlighted parts, `indices` in ascending order.
 */
export function segmentRanges(ranges) {
  const points = [];
  for (const r of ranges) {
    if (r.end > r.start) {
      points.push([r.start, 1, r.index], [r.end, 0, r.index]);
    }
  }
  // Sort by position; at one position, closes (0) before opens (1).
  points.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const open = new Set();
  const out = [];
  let prev = 0;
  let k = 0;
  while (k < points.length) {
    const pos = points[k][0];
    if (open.size > 0 && pos > prev) {
      out.push({ start: prev, end: pos, indices: [...open].sort((a, b) => a - b) });
    }
    while (k < points.length && points[k][0] === pos) {
      const [, isOpen, index] = points[k];
      if (isOpen) {
        open.add(index);
      } else {
        open.delete(index);
      }
      k += 1;
    }
    prev = pos;
  }
  return out;
}

const CHUNK = 4096;
const CHUNK_THRESHOLD = 65536;

/**
 * Cut `text` into `[start, end)` UTF-16 pieces for block-level chunks. Retained as a utility export;
 * `<laceleaf-text-view>` itself uses CodeMirror 6 viewport virtualization.
 */
export function chunkBounds(text, size = CHUNK, threshold = CHUNK_THRESHOLD) {
  const n = text.length;
  if (n === 0) {
    return [];
  }
  if (n <= threshold) {
    return [[0, n]];
  }
  const out = [];
  let pos = 0;
  while (pos < n) {
    const nl = text.indexOf("\n", pos + size - 1);
    const end = nl === -1 ? n : nl + 1;
    out.push([pos, end]);
    pos = end;
  }
  return out;
}

const setSpansEffect = StateEffect.define();
const setActiveEffect = StateEffect.define();

function buildDecorations(metaSegments, active) {
  const builder = new RangeSetBuilder();
  for (const seg of metaSegments) {
    const isActive = active != null && seg.indices.includes(active);
    const attributes = isActive
      ? { ...seg.attributes, "data-active": "", "aria-pressed": "true" }
      : { ...seg.attributes, "aria-pressed": "false" };
    builder.add(
      seg.start,
      seg.end,
      Decoration.mark({
        tagName: "mark",
        class: "laceleaf-span",
        attributes,
      }),
    );
  }
  return builder.finish();
}

const spanField = StateField.define({
  create() {
    return { metaSegments: [], active: null, decorations: Decoration.none };
  },
  update(value, tr) {
    let metaSegments = value.metaSegments;
    let active = value.active;
    let changed = false;
    for (const effect of tr.effects) {
      if (effect.is(setSpansEffect)) {
        metaSegments = effect.value.metaSegments;
        active = effect.value.active;
        changed = true;
      } else if (effect.is(setActiveEffect)) {
        if (effect.value !== active) {
          active = effect.value;
          changed = true;
        }
      }
    }
    if (changed) {
      return { metaSegments, active, decorations: buildDecorations(metaSegments, active) };
    }
    if (tr.docChanged) {
      return { metaSegments, active, decorations: value.decorations.map(tr.changes) };
    }
    return value;
  },
  provide: (f) => EditorView.decorations.from(f, (v) => v.decorations),
});

// Strip CodeMirror's default editor chrome so host / laceleaf-base / laceleaf-ui styles apply cleanly.
const viewTheme = EditorView.theme({
  "&": {
    backgroundColor: "transparent",
    color: "inherit",
    fontFamily: "inherit",
    fontSize: "inherit",
    lineHeight: "inherit",
  },
  "&.cm-focused": {
    outline: "none",
  },
  ".cm-scroller": {
    fontFamily: "inherit",
    fontSize: "inherit",
    lineHeight: "inherit",
  },
  ".cm-content": {
    padding: "0",
    fontFamily: "inherit",
    caretColor: "transparent",
  },
  ".cm-line": {
    padding: "0",
  },
});

export class LaceleafTextView extends BaseElement {
  static observedAttributes = ["offsets", "dir"];

  constructor() {
    super();
    this._text = "";
    this._spans = [];
    this._active = null;
    this._offsets = null;
    this._window = null;
    this._rangesBySpan = new Map();
    this._shownSpanIndices = [];
    this._focusToken = 0;
    this._view = null;
    this._renderedText = null;
    this._dirCompartment = null;
    this._phrasesCompartment = null;
    this._isRemotePhrases = null;
    this._request = null;
    this._source = null;
    this._page = null;
    this._status = "";
    this._warned = new Set();
    this._renderQueued = false;
  }

  get text() {
    return this._text;
  }

  set text(value) {
    this._request?.abort();
    this._request = null;
    this._source = this._page = null;
    this._status = "";
    if (value != null && typeof value !== "string") {
      this._warn("text", `text should be a string, got ${describe(value)}; using String(value).`);
    }
    this._text = value == null ? "" : String(value);
    this._queueRender();
  }

  // Remote spans always use absolute code-point offsets.
  async open({ relation, column, unit_ref }, { start = 0, spans = [] } = {}) {
    this._source = { relation, column, unit_ref };
    this.spans = spans;
    this.active = null;
    this._window = null;
    return this._load(start);
  }

  async showSpan(index) {
    const span = this._spans[index];
    if (!isPlainObject(span)) return false;
    const start = Number(span.start);
    const end = Number(span.end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      return false;
    }
    if (this._source) {
      const pageStart = this._page?.start ?? null;
      const pageEnd = pageStart == null ? null : pageStart + codePointLength(this._text);
      const inPage = pageStart != null && start < pageEnd && end > pageStart;
      if (!inPage) {
        if (!await this._load(Math.max(0, start - 500))) return false;
      }
    }
    this.active = index;
    return this.scrollToSpan(index);
  }

  async _load(start) {
    this._request?.abort();
    const request = this._request = new AbortController();
    const params = new URLSearchParams({ ...this._source, start });
    this._page = null;
    this._text = "";
    this._status = "Loading…";
    this.render();
    try {
      let page;
      if (this.client) {
        const { relation, column, unit_ref } = this._source;
        page = await this.client.text({ relation, column, unitRef: unit_ref, start, signal: request.signal });
      } else {
        const prefix = this.getAttribute("prefix") || "/laceleaf";
        const response = await fetch(`${prefix}/text?${params}`, { signal: request.signal });
        if (!response.ok) throw new Error(response.status);
        page = await response.json();
      }
      if (request.signal.aborted) return false;
      this._text = page.text;
      this._page = page;
      this._status = "";
    } catch (error) {
      if (request.signal.aborted) return false;
      this._status = "Could not load text.";
    } finally {
      if (this._request === request) {
        this._request = null;
      }
    }
    this.render();
    this.scrollTop = 0;
    if (this._view) {
      this._view.scrollDOM.scrollTop = 0;
    }
    return !!this._page;
  }

  _navigation(body) {
    this._nav?.remove();
    if (!this._source) return;
    const nav = this._nav = this.ownerDocument.createElement("nav");
    nav.setAttribute("aria-label", "Text navigation");
    body.before(nav);
    if (!this._page) {
      nav.textContent = this._status;
      return;
    }
    const { start, total } = this._page;
    const end = start + codePointLength(this._text);
    const button = (label, disabled, click) => {
      const b = this.ownerDocument.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.disabled = disabled;
      b.onclick = click;
      nav.append(b);
    };
    button("Previous", !start, () => this._load(Math.max(0, start - 20000)));
    nav.append(` ${Math.min(start + 1, total)}–${end} of ${total} `);
    button("Next", end >= total, () => this._load(end));
    if (this._spans.length) {
      const jump = this.ownerDocument.createElement("select");
      jump.setAttribute("aria-label", "Jump to citation");
      jump.add(new Option("Jump to citation", ""));
      this._spans.forEach((span, i) => jump.add(new Option(span?.label || String(i + 1), i)));
      jump.onchange = () => {
        if (jump.value) this.showSpan(Number(jump.value));
        jump.value = "";
      };
      nav.append(jump);
    }
  }

  get spans() {
    return this._spans;
  }

  set spans(value) {
    if (value == null) {
      this._spans = [];
    } else if (Array.isArray(value)) {
      this._spans = value;
    } else if (isPlainObject(value)) {
      this._warn("spans", "spans should be an array of {start, end}; wrapping the single object in one.");
      this._spans = [value];
    } else {
      this._warn("spans", `spans should be an array of {start, end}, got ${describe(value)}; ignoring it.`);
      this._spans = [];
    }
    this._queueRender();
  }

  get offsets() {
    const raw = this._offsets ?? (typeof this.getAttribute === "function" ? this.getAttribute("offsets") : null);
    return raw === "js" ? "js" : "py";
  }

  set offsets(value) {
    if (value != null && value !== "py" && value !== "js") {
      this._warn("offsets", `offsets should be "py" or "js", got ${describe(value)}; using "py".`);
    }
    this._offsets = value === "js" ? "js" : value == null ? null : "py";
    this._queueRender();
  }

  get window() {
    return this._window;
  }

  set window(value) {
    if (value == null) {
      this._window = null;
    } else if (isPlainObject(value) && Number.isFinite(Number(value.start)) && Number.isFinite(Number(value.end))) {
      this._window = { start: Number(value.start), end: Number(value.end) };
    } else {
      this._warn("window", `window should be {start, end}, got ${describe(value)}; showing the whole text.`);
      this._window = null;
    }
    this._queueRender();
  }

  get active() {
    return this._active;
  }

  set active(value) {
    const n = value == null ? null : Number(value);
    if (value != null && !Number.isInteger(n)) {
      this._warn("active", `active should be a span index or null, got ${describe(value)}; clearing it.`);
    }
    this._active = n != null && Number.isInteger(n) ? n : null;
    this._syncActive();
  }

  _warn(key, message) {
    if (!this._warned.has(key)) {
      this._warned.add(key);
      console.warn(`<laceleaf-text-view>: ${message}`);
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
    for (const prop of ["text", "spans", "offsets", "window", "active"]) {
      this._upgradeProperty(prop);
    }
    this.render();
  }

  disconnectedCallback() {
    const pendingReq = this._request;
    this._renderQueued = false;
    this._focusToken += 1;
    if (this._view) {
      this._view.destroy();
      this._view = null;
      this._renderedText = null;
      this._dirCompartment = null;
      this._phrasesCompartment = null;
      this._isRemotePhrases = null;
    }
    if (pendingReq) {
      queueMicrotask(() => {
        if (!this.isConnected && this._request === pendingReq) {
          pendingReq.abort();
          this._request = null;
          if (!this._page) {
            this._status = "";
          }
        }
      });
    } else if (!this._page) {
      this._status = "";
    }
  }

  attributeChangedCallback(name) {
    if (name === "dir") {
      const body = this.querySelector?.(":scope > .laceleaf-text-body");
      if (body) {
        this._syncDir(body);
      }
      return;
    }
    this._queueRender();
  }

  // Setting text, spans and window back to back renders once.
  _queueRender() {
    if (this._renderQueued || !this.isConnected) {
      return;
    }
    this._renderQueued = true;
    queueMicrotask(() => {
      if (this._renderQueued) {
        this.render();
      }
    });
  }

  scrollToSpan(index, { behavior = "smooth", block = "center" } = {}) {
    if (this._renderQueued) {
      this.render();
    }
    const idx = Number(index);
    const range = this._rangesBySpan.get(idx);
    if (!range || !this._view) {
      return false;
    }
    const vp = this._view.viewport;
    const mark = Number.isInteger(idx) && range.start >= vp.from && range.start <= vp.to && this._view.dom.clientHeight > 0
      ? this._view.contentDOM.querySelector(`mark.laceleaf-span[data-spans~="${idx}"]`)
      : null;
    if (mark) {
      mark.scrollIntoView({ block, inline: "nearest", behavior });
    } else {
      const y = block === "start" || block === "end" || block === "nearest" ? block : "center";
      this._view.dispatch({ effects: EditorView.scrollIntoView(range.start, { y }) });
    }
    return true;
  }

  _select(index) {
    const span = this._spans[index];
    const event = new CustomEvent("span-select", {
      bubbles: true,
      composed: true,
      cancelable: true,
      detail: { index, span },
    });
    if (this.dispatchEvent(event)) {
      this.active = index;
    }
  }

  _resolvedDir() {
    const hostDir = typeof this.getAttribute === "function" ? this.getAttribute("dir") : null;
    return hostDir || "auto";
  }

  _syncDir(body) {
    const dir = this._resolvedDir();
    body.dir = dir;
    if (this._view && this._dirCompartment) {
      this._view.dispatch({
        effects: this._dirCompartment.reconfigure(EditorView.contentAttributes.of({ dir })),
      });
    }
  }

  _searchPhrases(isRemote) {
    return EditorState.phrases.of(isRemote ? { Find: "Find on this page" } : {});
  }

  _findSpanTabStop(index) {
    if (!this._view) {
      return null;
    }
    const content = this._view.contentDOM;
    return (
      content.querySelector(`mark.laceleaf-span[data-index="${index}"][tabindex="0"]`)
      || content.querySelector(`mark.laceleaf-span[data-spans~="${index}"][tabindex="0"]`)
      || content.querySelector(`mark.laceleaf-span[data-spans~="${index}"]`)
    );
  }

  _jumpAndFocusSpan(index) {
    const token = ++this._focusToken;
    const range = this._rangesBySpan.get(Number(index));
    const vpBefore = this._view?.viewport;
    const alreadyInViewport = Boolean(
      range && vpBefore && range.start >= vpBefore.from && range.start <= vpBefore.to,
    );
    if (!this.scrollToSpan(index, { block: "nearest", behavior: "instant" })) {
      return;
    }
    const tryFocus = (remaining) => {
      if (token !== this._focusToken || !this.isConnected || !this._view) {
        return;
      }
      const vp = this._view.viewport;
      const inViewport = Boolean(range && range.start >= vp.from && range.start <= vp.to);
      const mark = this._findSpanTabStop(index);
      if (mark && mark.tabIndex >= 0 && (inViewport || remaining <= 0)) {
        mark.focus({ preventScroll: true });
        return;
      }
      if (remaining > 0 && typeof requestAnimationFrame === "function") {
        requestAnimationFrame(() => tryFocus(remaining - 1));
      }
    };
    if (alreadyInViewport) {
      tryFocus(4);
    } else if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => tryFocus(6));
    } else {
      tryFocus(0);
    }
  }

  _onKeyDown(e) {
    const content = this._view?.contentDOM;
    if (!content) {
      return;
    }
    const mark = e.target?.closest?.("mark.laceleaf-span");
    const inContent = e.target === content || content.contains(e.target);
    if (!inContent) {
      return;
    }
    if (mark && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      e.stopPropagation();
      this._select(Number(mark.dataset.index));
      return;
    }
    if (e.key !== "Tab" || e.ctrlKey || e.altKey || e.metaKey) {
      return;
    }
    const list = this._shownSpanIndices;
    if (!list.length) {
      return;
    }
    let targetIdx = null;
    if (mark) {
      const idx = Number(mark.dataset.index);
      const pos = list.indexOf(idx);
      if (pos !== -1) {
        const nextPos = e.shiftKey ? pos - 1 : pos + 1;
        if (nextPos >= 0 && nextPos < list.length) {
          targetIdx = list[nextPos];
        }
      } else {
        const range = this._rangesBySpan.get(idx);
        const start = range ? range.start : 0;
        if (e.shiftKey) {
          for (let i = list.length - 1; i >= 0; i -= 1) {
            const r = this._rangesBySpan.get(list[i]);
            if (r && r.start <= start) {
              targetIdx = list[i];
              break;
            }
          }
        } else {
          for (let i = 0; i < list.length; i += 1) {
            const r = this._rangesBySpan.get(list[i]);
            if (r && r.start > start) {
              targetIdx = list[i];
              break;
            }
          }
        }
      }
    } else if (!e.shiftKey) {
      const selHead = this._view.state.selection.main.head;
      for (let i = 0; i < list.length; i += 1) {
        const r = this._rangesBySpan.get(list[i]);
        if (r && r.start >= selHead) {
          targetIdx = list[i];
          break;
        }
      }
    }
    if (targetIdx != null) {
      e.preventDefault();
      e.stopPropagation();
      this._jumpAndFocusSpan(targetIdx);
    }
  }

  _ensureBody() {
    let body = this.querySelector(":scope > .laceleaf-text-body");
    if (body) {
      this._syncDir(body);
      return body;
    }
    this.textContent = "";
    body = this.ownerDocument.createElement("div");
    body.className = "laceleaf-text-body";
    this._syncDir(body);
    body.addEventListener("click", (e) => {
      if (hasTextSelection(this)) {
        return;
      }
      const mark = e.target.closest?.("mark.laceleaf-span");
      if (mark && body.contains(mark)) {
        const idx = Number(mark.dataset.index);
        this._select(idx);
        const target = mark.isConnected && mark.tabIndex >= 0
          ? mark
          : body.querySelector(`mark.laceleaf-span[data-index="${idx}"][tabindex="0"]`);
        if (target && target.tabIndex >= 0) {
          target.focus({ preventScroll: true });
        }
      }
    });
    body.addEventListener("keydown", (e) => this._onKeyDown(e), true);
    this.append(body);
    return body;
  }

  _slice() {
    const text = this._text;
    if (this._page) {
      const { start, total } = this._page;
      return { shown: text, base: 0, cutBefore: start > 0, cutAfter: start + codePointLength(text) < total };
    }
    if (!this._window) {
      return { shown: text, base: 0, cutBefore: false, cutAfter: false };
    }
    const py = this.offsets === "py";
    const max = text.length;
    const rawStart = Number(this._window.start);
    const rawEnd = Number(this._window.end);
    const start = py ? pyToJs(text, rawStart) : Math.min(max, Math.max(0, Math.trunc(rawStart)));
    const end = py ? pyToJs(text, rawEnd) : Math.min(max, Math.max(0, Math.trunc(rawEnd)));
    if (end <= start) {
      return { shown: "", base: start, cutBefore: start > 0, cutAfter: start < max };
    }
    return {
      shown: text.slice(start, end),
      base: start,
      cutBefore: start > 0,
      cutAfter: end < max,
    };
  }

  _ranges(base, limit) {
    const text = this._text;
    const py = this.offsets === "py";
    const max = text.length;
    const ranges = [];
    let bad = 0;
    this._spans.forEach((span, index) => {
      if (!isPlainObject(span)) {
        bad += 1;
        return;
      }
      const s = Number(span.start) - (this._page?.start ?? 0);
      const e = Number(span.end) - (this._page?.start ?? 0);
      if (!Number.isFinite(s) || !Number.isFinite(e) || e < s) {
        bad += 1;
        return;
      }
      const js = (this._page || py)
        ? spanToJs(text, { start: s, end: e })
        : {
          start: Math.min(max, Math.max(0, Math.trunc(s))),
          end: Math.min(max, Math.max(0, Math.trunc(e))),
        };
      const start = Math.max(js.start, base) - base;
      const end = Math.min(js.end, base + limit) - base;
      if (end > start) {
        ranges.push({ index, start, end });
      }
    });
    if (bad) {
      this._warn("bad-span", `${bad} span(s) lack numeric start <= end and were skipped.`);
    }
    return ranges;
  }

  _buildMetaSegments(shown, segments) {
    const lengths = new Map();
    const seenSpans = new Set();
    const metaSegments = [];
    for (const seg of segments) {
      let lineStart = seg.start;
      while (lineStart < seg.end && shown.charCodeAt(lineStart) === 10) {
        lineStart += 1;
      }
      if (lineStart >= seg.end) {
        continue;
      }
      const index = this._innermost(seg.indices, lengths);
      const baseAttrs = {
        "data-spans": seg.indices.join(" "),
        "data-index": String(index),
        role: "button",
      };
      if (seg.indices.length > 1) {
        baseAttrs["data-overlap"] = String(seg.indices.length);
      }
      const primary = this._spans[index];
      if (primary.id != null && primary.id !== "") {
        baseAttrs["data-id"] = String(primary.id);
      }
      if (primary.kind != null && primary.kind !== "") {
        baseAttrs["data-kind"] = String(primary.kind);
      }
      if (primary.label != null && primary.label !== "") {
        baseAttrs.title = String(primary.label);
      }
      let first = false;
      for (const i of seg.indices) {
        if (!seenSpans.has(i)) {
          seenSpans.add(i);
          first = true;
        }
      }
      if (first) {
        // One tab stop per span, on its first visible segment (and first line if multi-line).
        const nl = shown.indexOf("\n", lineStart);
        if (nl > lineStart && nl < seg.end) {
          metaSegments.push({
            start: lineStart,
            end: nl,
            indices: seg.indices,
            attributes: { ...baseAttrs, tabindex: "0" },
          });
          if (nl + 1 < seg.end) {
            metaSegments.push({
              start: nl + 1,
              end: seg.end,
              indices: seg.indices,
              attributes: baseAttrs,
            });
          }
          continue;
        }
        baseAttrs.tabindex = "0";
      }
      metaSegments.push({
        start: lineStart,
        end: seg.end,
        indices: seg.indices,
        attributes: baseAttrs,
      });
    }
    return metaSegments;
  }

  render() {
    this._renderQueued = false;
    if (typeof document === "undefined" || !this.ownerDocument || !this.isConnected) {
      return;
    }
    const body = this._ensureBody();
    this._navigation(body);
    const { shown, base, cutBefore, cutAfter } = this._slice();
    const ranges = this._ranges(base, shown.length);
    const rangesBySpan = new Map();
    for (const r of ranges) {
      rangesBySpan.set(r.index, { start: r.start, end: r.end });
    }
    this._rangesBySpan = rangesBySpan;
    const segments = segmentRanges(ranges);
    const metaSegments = this._buildMetaSegments(shown, segments);
    const shownSpanIndices = [];
    const seenTabStop = new Set();
    for (const seg of metaSegments) {
      if (seg.attributes.tabindex === "0") {
        const idx = Number(seg.attributes["data-index"]);
        if (!seenTabStop.has(idx)) {
          seenTabStop.add(idx);
          shownSpanIndices.push(idx);
        }
      }
    }
    this._shownSpanIndices = shownSpanIndices;
    const isRemote = Boolean(this._source || this._page);

    if (!this._view) {
      const dirCompartment = new Compartment();
      const phrasesCompartment = new Compartment();
      this._dirCompartment = dirCompartment;
      this._phrasesCompartment = phrasesCompartment;
      this._isRemotePhrases = isRemote;
      const dir = this._resolvedDir();
      const state = EditorState.create({
        doc: shown,
        extensions: [
          EditorState.lineSeparator.of("\n"),
          EditorState.readOnly.of(true),
          EditorView.lineWrapping,
          search({ top: true }),
          keymap.of([...searchKeymap, ...defaultKeymap]),
          viewTheme,
          EditorView.contentAttributes.of({
            spellcheck: "false",
            "aria-readonly": "true",
          }),
          dirCompartment.of(EditorView.contentAttributes.of({ dir })),
          phrasesCompartment.of(this._searchPhrases(isRemote)),
          spanField.init(() => ({
            metaSegments,
            active: this._active,
            decorations: buildDecorations(metaSegments, this._active),
          })),
        ],
      });
      this._view = new EditorView({ state, parent: body });
      this._renderedText = shown;
    } else {
      const effects = [setSpansEffect.of({ metaSegments, active: this._active })];
      if (this._phrasesCompartment && isRemote !== this._isRemotePhrases) {
        this._isRemotePhrases = isRemote;
        effects.push(this._phrasesCompartment.reconfigure(this._searchPhrases(isRemote)));
      }
      const spec = { effects };
      if (shown !== this._renderedText) {
        spec.changes = { from: 0, to: this._view.state.doc.length, insert: shown };
        this._renderedText = shown;
      }
      this._view.dispatch(spec);
    }

    body.toggleAttribute("data-cut-before", cutBefore);
    body.toggleAttribute("data-cut-after", cutAfter);
    this.toggleAttribute("data-no-spans", rangesBySpan.size === 0);
  }

  // The span a click on a shared segment selects: the shortest one covering it (ties: the later index).
  _innermost(indices, lengths) {
    if (indices.length === 1) {
      return indices[0];
    }
    let best = indices[0];
    let bestLen = Infinity;
    for (const i of indices) {
      let len = lengths.get(i);
      if (len === undefined) {
        const s = this._spans[i];
        len = Number(s.end) - Number(s.start);
        lengths.set(i, len);
      }
      if (len <= bestLen) {
        best = i;
        bestLen = len;
      }
    }
    return best;
  }

  _syncActive() {
    if (!this._view || this._renderQueued) {
      return;
    }
    this._view.dispatch({ effects: setActiveEffect.of(this._active) });
  }
}

function describe(value) {
  if (Array.isArray(value)) {
    return "an array";
  }
  return value === null ? "null" : typeof value;
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-text-view")) {
  customElements.define("laceleaf-text-view", LaceleafTextView);
}
