/**
 * `<laceleaf-citation>`: the cited spots behind one value, each with where it is from, the quote, and whether it was found.
 *
 * Attribute `ref` / property `ref`: a citation ref string (such as a SQL row's `cite`), or via the `ref` property
 * an array of ref strings (such as a `VARCHAR[]` `cite` cell; null or empty clears). The element fetches
 * `<prefix>/citation?ref=...` (laceleaf's citation route, `ui.handle_http`) in parallel and shows the results; with
 * `ref`, `prefix` defaults to `/laceleaf`. While it loads the element has `data-loading`; a failed fetch shows a
 * `.tc-item` with `data-status="error"` (or `gone`) and the message. Changing `ref` again drops any answer still
 * in flight.
 *
 * Property `citation`: one `Citation.to_dict()` object or a list of them (a value can have several sources); null
 * clears. Each spot is drawn by the piece that already shows that kind of evidence:
 * - On a PDF page or image (`surface` set): a small `<laceleaf-page-viewer>` with the citation's `highlights`. The
 *   image URL is the citation's `src` key when the host set one, else `<prefix>/page/...` when the `prefix`
 *   attribute is set (laceleaf's page route, `ui.handle_http`). With neither, nothing is fetched: the spot shows a
 *   `.tc-noimage` placeholder and the console gets one warning naming the fix.
 * - `time_range`: a Play button that emits `citation-play` `{citation, index, t0, t1}`; the host plays it, for
 *   example `player.playRange(e.detail.t0, e.detail.t1)` on a `<laceleaf-player>`. A citation of another kind with a
 *   `time_range` key (a span in a transcript) gets the same button for its recording's span.
 * - `text_span` in a row or text: the field text with the quote marked when the host adds the full text as the
 *   citation's `text` key (offsets count code points, as Python does), else the quote alone, marked.
 *
 * The source line of each spot is a button that emits `citation-open` `{citation, index}` (`index` into the list).
 * Attribute `for`: the id of the element that shows a clicked spot, looked up in the citation's own root (its
 * shadow root or document). A source-line click calls that element's `show(citation)`, for example a
 * `<laceleaf-page-viewer id="source">` paired with `<laceleaf-citation for="source">`; a Play click calls its
 * `playRange(t0, t1)`, for example a `<laceleaf-player>`. The events still fire. Without `for`, the host handles them.
 * Attributes: `prefix` (page-route prefix; opt-in for a `citation` object, `/laceleaf` by default with `ref`), `dpi`
 * (page image size, default 100).
 * Property `labels`: status text keyed by `status` or approximate `grounding`, merged over the defaults; null resets.
 * A citation whose `meta.grounding_reason` is "ambiguous" (its quote matched more than one place) shows the
 * `ambiguous` label instead.
 * Parts: `.tc-item` (one per spot; `data-kind`, `data-status` = `located`, `not_located`, `gone` or `error`,
 * `data-approximate` for `ocr_match`/`model_bbox` grounding, `data-ambiguous`), `.tc-open`, `.tc-status`, `.tc-quote`, `.tc-text`
 * (with `mark` around the quote), `.tc-play`, `laceleaf-page-viewer.tc-page`, `.tc-noimage`. The element has `data-empty` with no spots.
 */
import { boxBounds } from "./laceleaf-page-viewer.js";
import { fmtSpan } from "./laceleaf-player.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;
// How long a click waits for the page to mount its `for` element (a choice, not a measured limit).
const FOR_WAIT_MS = 5000;
// Per root, per `for` id: the cancel function of the click still waiting for that element.
const PENDING_FOR = new WeakMap();

// Status text by `status`, then by `grounding` for approximate finds; a page overrides any of them with `labels`.
const LABELS = Object.freeze({
  located: "found",
  not_located: "not found",
  gone: "source gone",
  error: "could not load",
  ocr_match: "found by OCR match",
  model_bbox: "found by model box",
  ambiguous: "Found in several places",
});
const APPROXIMATE = new Set(["ocr_match", "model_bbox"]);
const CONTEXT = 120; // code points of field text shown on each side of the quote

function str(value) {
  return value == null || value === "" ? null : String(value);
}

function cleanRef(value) {
  if (value == null) return null;
  const s = String(value).trim();
  return s || null;
}

/** A ref string from a ref or a citation object (`{ref, ...}`, as in a `to_records()` `cite` cell). */
function refOf(value) {
  return cleanRef(value && typeof value === "object" ? value.ref : value);
}

/** The refs in a `ref` attribute: one ref, or a JSON list (or object) of refs or citation objects, as
 * `setAttribute("ref", JSON.stringify(row.cite))` writes; `[]` means none. */
function refsFromAttr(value) {
  const s = cleanRef(value);
  if (!s) return [];
  if (s[0] === "[" || s[0] === "{") {
    try {
      const parsed = JSON.parse(s);
      return (Array.isArray(parsed) ? parsed : [parsed]).map(refOf).filter((r) => r != null);
    } catch {
      // not JSON: a ref that happens to start with a bracket
    }
  }
  return [s];
}

function asList(value) {
  if (Array.isArray(value)) return value.filter((c) => c && typeof c === "object");
  return value && typeof value === "object" ? [value] : [];
}

/** `{t0, t1}` a Play button plays: a `time_range` citation's own span, else the recording span it sits in
 * (`time_range` key of `Citation.to_dict()`), or null. */
export function playSpan(c) {
  const loc = c?.kind === "time_range" && c.location && typeof c.location === "object" ? c.location : c?.time_range;
  if (!loc || typeof loc !== "object" || loc.t0 == null || loc.t1 == null || loc.t0 === "" || loc.t1 === "") return null;
  const t0 = Number(loc.t0), t1 = Number(loc.t1);
  return Number.isFinite(t0) && Number.isFinite(t1) ? { t0, t1 } : null;
}

/** One line for where a citation is from: file or table, then page, time, or field. */
export function citationWhere(c) {
  const loc = c && typeof c.location === "object" && c.location ? c.location : {};
  const parts = [];
  const file = str(c?.file);
  const table = str(c?.found_in);
  if (file) parts.push(file);
  if (c?.page != null) parts.push(`p. ${c.page}`);
  if (c?.kind === "time_range" && loc.t0 != null) parts.push(fmtSpan(Number(loc.t0), Number(loc.t1 ?? loc.t0)));
  else if (c?.time_range) {
    const span = playSpan(c);
    if (span) parts.push(fmtSpan(span.t0, span.t1));
  }
  const rowLike = c?.kind === "whole_unit" || (c?.kind === "text_span" && loc.page == null && c?.page == null);
  if (rowLike && table && table !== "files") {
    parts.push(loc.field ? `${table}.${loc.field}` : `${table} row`);
  } else if (!file && table) {
    parts.push(table);
  }
  return parts.join(" · ") || str(c?.unit_ref) || "unknown source";
}

/** `{text, ranges}` cut down to the field text around the quote, ranges counted in code points of the result. */
export function quoteInText(text, location) {
  const chars = Array.from(String(text));
  const loc = location && typeof location === "object" ? location : {};
  const raw = Array.isArray(loc.spans) && loc.spans.length ? loc.spans : [[loc.start, loc.end]];
  const ranges = raw
    .map(([s, e]) => [Number(s), Number(e)])
    .filter(([s, e]) => Number.isInteger(s) && Number.isInteger(e) && s >= 0 && e > s && e <= chars.length);
  if (!ranges.length) return null;
  const from = Math.max(0, ranges[0][0] - CONTEXT);
  const to = Math.min(chars.length, ranges[ranges.length - 1][1] + CONTEXT);
  return {
    before: from > 0,
    after: to < chars.length,
    chars: chars.slice(from, to),
    ranges: ranges.map(([s, e]) => [s - from, e - from]),
  };
}

// Crop rule, in page fractions: frame all the cited boxes plus CROP_MARGIN on each side, then grow the frame to at
// least CROP_MIN_WIDTH x CROP_MIN_HEIGHT around its centre, sliding it back inside the page at the edges. Half the
// page width reaches a row's label from a figure in the middle of the line, and 0.12 of the height is about six
// lines of body text, so a short token like "$128,400" shows the line and label it belongs to instead of filling
// the preview. Larger boxes keep the plain margin.
const CROP_MARGIN = 0.04;
const CROP_MIN_WIDTH = 0.5;
const CROP_MIN_HEIGHT = 0.12;

// One axis of the crop: [start, size] for the span lo..hi, kept within 0..1.
function cropSpan(lo, hi, min) {
  const size = Math.min(1, Math.max(hi - lo + 2 * CROP_MARGIN, min));
  const start = (lo + hi) / 2 - size / 2;
  return [Math.min(Math.max(0, start), 1 - size), size];
}

// The page region to show around the cited boxes, `{left, top, width, height}` in page fractions, or null.
export function previewCrop(highlights) {
  let left = 1, top = 1, right = 0, bottom = 0;
  for (const box of highlights || []) {
    const b = boxBounds(box);
    if (!b || b.left === b.right || b.top === b.bottom) continue;
    left = Math.min(left, b.left);
    top = Math.min(top, b.top);
    right = Math.max(right, b.right);
    bottom = Math.max(bottom, b.bottom);
  }
  if (right <= left || bottom <= top) return null;
  const [x, width] = cropSpan(left, right, CROP_MIN_WIDTH);
  const [y, height] = cropSpan(top, bottom, CROP_MIN_HEIGHT);
  return { left: x, top: y, width, height };
}

function cropPreview(viewer, image) {
  const crop = previewCrop(viewer.highlights);
  if (!crop) return;
  const { left, top, width, height } = crop;
  viewer.style.aspectRatio = `${width * image.naturalWidth} / ${height * image.naturalHeight}`;
  viewer.style.overflow = "hidden";
  const frame = image.parentElement;
  frame.style.width = `${100 / width}%`;
  frame.style.transform = `translate(${-left * 100}%, ${-top * 100}%)`;
}

let warnedNoImage = false;

function warnNoImage() {
  if (warnedNoImage) return;
  warnedNoImage = true;
  console.warn(
    '<laceleaf-citation>: a page citation has no image. Set prefix="/laceleaf" on the element when the page is served ' +
      "with ui.handle_http, or give each citation a src URL.",
  );
}

function cleanPrefix(prefix) {
  const clean = String(prefix).trim().replace(/^\/+|\/+$/g, "");
  return clean ? `/${clean}` : "";
}

function pageSrc(c, prefix, dpi) {
  if (str(c.src)) return String(c.src);
  if (prefix == null || !c.surface || !c.surface.unit_ref) return null;
  const params = new URLSearchParams();
  if (c.surface.page != null) params.set("page", String(c.surface.page));
  params.set("dpi", String(dpi));
  return `${cleanPrefix(prefix)}/page/${encodeURIComponent(String(c.surface.unit_ref))}?${params}`;
}

// Elements rendered together share requests. Retiring one element must not
// cancel another element's request.
const pending = new Map();
function requestCitation(ref, prefix, signal) {
  return new Promise((resolve) => {
    if (!pending.has(prefix)) {
      pending.set(prefix, []);
      queueMicrotask(() => {
        const items = pending.get(prefix);
        pending.delete(prefix);
        let batch = [], size = 0;
        for (const item of items) {
          if (item.signal.aborted) { item.resolve(null); continue; }
          const length = encodeURIComponent(item.ref).length + 5;
          if (batch.length && size + length > 6000) {
            fetchBatch(prefix, batch);
            batch = [];
            size = 0;
          }
          batch.push(item);
          size += length;
        }
        if (batch.length) fetchBatch(prefix, batch);
      });
    }
    pending.get(prefix).push({ ref, signal, resolve });
  });
}

async function fetchBatch(prefix, items) {
  const request = new AbortController();
  const signals = new Set(items.map((i) => i.signal));
  const cancel = () => {
    if (items.every((i) => i.signal.aborted)) request.abort();
  };
  for (const signal of signals) signal.addEventListener("abort", cancel);
  try {
    const query = items.map((i) => "ref=" + encodeURIComponent(i.ref)).join("&");
    const route = items.length === 1 ? "citation" : "citations";
    const response = await fetch(`${cleanPrefix(prefix)}/${route}?${query}`, {signal: request.signal});
    const body = await response.json();
    const results = items.length === 1 ? [body] : body.citations;
    if (!Array.isArray(results) || results.length !== items.length) throw new Error("invalid citation response");
    items.forEach((item, i) => item.resolve(results[i]));
  } catch (err) {
    for (const { ref, resolve } of items) {
      resolve({ ref, status: "error", error: { message: `could not load citation: ${err.message}` } });
    }
  } finally {
    for (const signal of signals) signal.removeEventListener("abort", cancel);
  }
}

export class LaceleafCitation extends BaseElement {
  static observedAttributes = ["ref", "prefix", "dpi"];

  constructor() {
    super();
    this._items = [];
    this._labels = LABELS;
    this._wired = false;
    this._token = 0; // bumped by every ref fetch and every direct `citation` set; a stale answer never shows
    this._refs = null; // non-empty string[] when `ref` was assigned an array
    this._mixed = null; // mixed string/object entries set via `_setMixed`
    this._loadedKey = null;
    this._syncingRef = false;
  }

  _activeRefs() {
    if (this._refs) return this._refs;
    return refsFromAttr(this.getAttribute("ref"));
  }

  _hasRefs() {
    return this._activeRefs().length > 0 || Boolean(this._mixed);
  }

  _refKey() {
    const refs = this._activeRefs();
    return refs.length ? JSON.stringify([this._prefix(), refs]) : null;
  }

  _setRefAttr(value) {
    this._syncingRef = true;
    try {
      if (value == null) this.removeAttribute?.("ref");
      else this.setAttribute?.("ref", value);
    } finally {
      this._syncingRef = false;
    }
  }

  get ref() {
    if (this._refs) return [...this._refs];
    return this.getAttribute("ref");
  }

  set ref(value) {
    this._mixed = null;
    if (Array.isArray(value)) {
      const refs = value.map(refOf).filter((r) => r != null);
      this._refs = refs.length ? refs : null;
      this._setRefAttr(null);
    } else {
      const single = refOf(value);
      this._refs = null;
      this._setRefAttr(single);
    }
    if (!this._hasRefs()) {
      this._loadedKey = null;
      this._request?.abort();
      this._token += 1;
      this.removeAttribute?.("data-loading");
      this._items = [];
      this.render();
      return;
    }
    if (this.isConnected) {
      if (this._loadedKey !== this._refKey()) this._resolve();
    } else {
      this._loadedKey = null;
    }
  }

  _setMixed(entries) {
    this._refs = null;
    this._setRefAttr(null);
    this._mixed = Array.isArray(entries) && entries.length ? [...entries] : null;
    this._loadedKey = null;
    if (!this._mixed) {
      this._request?.abort();
      this._token += 1;
      this.removeAttribute?.("data-loading");
      this._items = [];
      this.render();
      return;
    }
    if (this.isConnected) this._resolve();
  }

  // The page-route prefix: the attribute, else `/laceleaf` when the element resolves a `ref` itself, else none.
  _prefix() {
    const prefix = this.getAttribute("prefix");
    return prefix ?? (this._hasRefs() ? "/laceleaf" : null);
  }

  disconnectedCallback() {
    if (this.hasAttribute("data-loading")) {
      this._request?.abort();
      this._loadedKey = null;
      this._token++;
    }
  }

  async _resolve() {
    const entries = this._mixed ?? this._activeRefs();
    this._request?.abort();
    const request = this._request = new AbortController();
    const token = ++this._token;
    if (!entries.length) {
      this._loadedKey = null;
      this.removeAttribute("data-loading");
      this._items = [];
      this.render();
      return;
    }
    const prefix = this._prefix();
    this._loadedKey = this._mixed ? null : this._refKey();
    this.setAttribute("data-loading", "");
    this._items = [];
    this.render();
    const results = await Promise.all(
      entries.map((entry) => (typeof entry !== "string" ? entry
        : this.client ? this._clientCitation(entry) : requestCitation(entry, prefix, request.signal))),
    );
    if (token !== this._token) return; // `ref` changed, or the page set `citation` itself, while this was in flight
    this.removeAttribute("data-loading");
    this._items = results.flatMap(asList);
    this.render();
  }

  _clientCitation(ref) {
    return Promise.resolve(this.client.citation(ref)).catch((err) => (
      { ref, status: "error", error: { message: `could not load citation: ${err.message}` } }));
  }

  get citation() {
    return this._items.length === 1 ? this._items[0] : this._items;
  }

  set citation(value) {
    this._refs = null;
    this._mixed = null;
    this._loadedKey = null;
    this._setRefAttr(null);
    this._request?.abort();
    this._token += 1;
    this.removeAttribute?.("data-loading");
    this._items = asList(value);
    this.render();
  }

  get citations() {
    return this._items;
  }

  /** Status text: the defaults with the page's own entries (an object keyed like `LABELS`) merged over them. */
  get labels() {
    return this._labels;
  }

  set labels(value) {
    this._labels = Object.freeze({ ...LABELS, ...(value && typeof value === "object" ? value : {}) });
    this.render();
  }

  connectedCallback() {
    for (const name of ["labels", "ref", "citation"]) {
      if (Object.prototype.hasOwnProperty.call(this, name)) {
        const value = this[name];
        delete this[name];
        this[name] = value;
      }
    }
    if (!this._wired) {
      this._wired = true;
      this.addEventListener("click", (e) => {
        const button = e.target.closest?.(".tc-open, .tc-play");
        if (!button || !this.contains(button)) return;
        const index = Number(button.closest(".tc-item")?.dataset.index);
        const citation = this._items[index];
        if (!citation) return;
        if (button.classList.contains("tc-open")) {
          this._emit("citation-open", { citation, index });
          this._sendToTarget("show", (el) => el.show(citation));
        } else {
          const { t0, t1 } = playSpan(citation) ?? { t0: NaN, t1: NaN };
          this._emit("citation-play", { citation, index, t0, t1 });
          this._sendToTarget("playRange", (el) => el.playRange(t0, t1));
        }
      });
    }
    if (this._hasRefs() && (this._mixed || this._loadedKey !== this._refKey())) this._resolve();
    else this.render();
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (oldValue === newValue) return;
    if (name === "ref") {
      if (this._syncingRef) return;
      this._refs = null;
      this._mixed = null;
      if (this.isConnected) this._resolve();
      else this._loadedKey = null;
      return;
    }
    if (name === "prefix" && this._hasRefs()) {
      if (this.isConnected) this._resolve();
      else this._loadedKey = null;
      return;
    }
    this.render();
  }

  // The element named by the `for` attribute, if it has `method`.
  _target(method) {
    const id = this.getAttribute("for");
    if (!id) return null;
    const root = this.getRootNode();
    const el = (typeof root.getElementById === "function" ? root.getElementById(id) : null)
      ?? this.ownerDocument.getElementById(id);
    return el && typeof el[method] === "function" ? el : null;
  }

  // Hands a click to the `for` element. A page often mounts that element in its own handler for the same click
  // (which runs after this one, as the event bubbles, and may wait on a query before it redraws), so a missing
  // target is watched for until it appears. A newer click for the same id in the same root, from any citation,
  // replaces the wait, as does removing this citation. Warns once if nothing appears within FOR_WAIT_MS.
  _sendToTarget(method, act) {
    const id = this.getAttribute("for");
    if (!id) return;
    const root = this.getRootNode();
    const byId = PENDING_FOR.get(root) ?? new Map();
    PENDING_FOR.set(root, byId);
    byId.get(id)?.();
    const el = this._target(method);
    if (el) return act(el);
    const done = () => {
      observers.forEach((o) => o.disconnect());
      clearTimeout(timer);
      if (byId.get(id) === done) byId.delete(id);
    };
    const check = () => {
      if (!this.isConnected) return done();
      const found = this._target(method);
      if (found) { done(); act(found); }
    };
    const observers = [...new Set([root, this.ownerDocument])].map((node) => {
      const o = new MutationObserver(check);
      o.observe(node, { childList: true, subtree: true, attributes: true, attributeFilter: ["id"] });
      return o;
    });
    const timer = setTimeout(() => {
      done();
      if (!this._warnedFor) {
        this._warnedFor = true;
        console.warn(`laceleaf-citation: for="${id}" names no element with ${method}()`);
      }
    }, FOR_WAIT_MS);
    byId.set(id, done);
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { bubbles: true, composed: true, detail }));
  }

  _el(tag, className, text) {
    const el = this.ownerDocument.createElement(tag);
    if (className) el.className = className;
    if (text != null) {
      el.textContent = text;
      el.dir = "auto";
    }
    return el;
  }

  render() {
    if (!this.ownerDocument || !this.isConnected) return;
    this.textContent = "";
    const loading = this.hasAttribute("data-loading");
    this.toggleAttribute("data-empty", !this._items.length && !loading);
    if (!this._items.length) {
      this.append(this._el("div", loading ? "tc-loading" : "tc-none", loading ? "Loading citation…" : "No citation"));
      return;
    }
    const prefix = this._prefix();
    const dpi = Number(this.getAttribute("dpi")) || 100;
    this._items.forEach((c, index) => this.append(this._item(c, index, prefix, dpi)));
  }

  _item(c, index, prefix, dpi) {
    const item = this._el("div", "tc-item");
    item.dataset.index = String(index);
    if (str(c.kind)) item.dataset.kind = c.kind;
    const status = str(c.status) ?? "located";
    item.dataset.status = status;
    const labels = this._labels;
    const approx = status === "located" && APPROXIMATE.has(c.grounding);
    item.toggleAttribute("data-approximate", approx);
    const ambiguous = c.meta?.grounding_reason === "ambiguous" && status !== "error" && status !== "gone";
    item.toggleAttribute("data-ambiguous", ambiguous);

    const head = this._el("div", "tc-head");
    const open = this._el("button", "tc-open", citationWhere(c));
    open.type = "button";
    head.append(open);
    if (str(c.label)) head.append(this._el("span", "tc-label", c.label));
    const statusText = status === "error" ? str(c.error?.message) ?? labels.error
      : (ambiguous ? labels.ambiguous : approx ? labels[c.grounding] : labels[status]) ?? status;
    head.append(this._el("span", "tc-status", statusText));
    item.append(head);

    const quote = str(c.quote);
    const attempted = str(c.attempted_quote);
    const loc = c.location && typeof c.location === "object" ? c.location : {};
    const span = playSpan(c);
    if (span) {
      const play = this._el("button", "tc-play", "Play");
      play.type = "button";
      play.setAttribute("aria-label", `Play ${fmtSpan(span.t0, span.t1)}`);
      head.insertBefore(play, open);
    }

    const src = c.surface ? pageSrc(c, prefix, dpi) : null;
    const body = this._el("div", "tc-body");
    if (c.surface && !str(c.src) && this.client && c.surface.unit_ref) {
      const viewer = this.ownerDocument.createElement("laceleaf-page-viewer");
      viewer.className = "tc-page";
      viewer.addEventListener("load", (event) => cropPreview(viewer, event.target), { capture: true, once: true });
      this.client.pageImage(String(c.surface.unit_ref), c.surface.page ?? null, { dpi }).then((url) => {
        viewer.src = url;
        viewer.highlights = Array.isArray(c.highlights) ? c.highlights : [];
      }, () => viewer.setAttribute("data-state", "error"));
      body.append(viewer);
    } else if (src) {
      const viewer = this.ownerDocument.createElement("laceleaf-page-viewer");
      viewer.className = "tc-page";
      viewer.addEventListener("load", (event) => cropPreview(viewer, event.target), { capture: true, once: true });
      viewer.src = src;
      viewer.highlights = Array.isArray(c.highlights) ? c.highlights : [];
      body.append(viewer);
    } else if (c.surface) {
      warnNoImage();
      body.append(this._el("div", "tc-noimage", 'No page image: set prefix="/laceleaf" or a src'));
    }

    const placed = quote && str(c.text) != null && c.kind === "text_span" ? quoteInText(c.text, loc) : null;
    if (placed) {
      const text = this._el("div", "tc-text", "");
      if (placed.before) text.append("…");
      let at = 0;
      for (const [s, e] of placed.ranges) {
        text.append(placed.chars.slice(at, s).join(""));
        text.append(this._el("mark", "", placed.chars.slice(s, e).join("")));
        at = e;
      }
      text.append(placed.chars.slice(at).join(""));
      if (placed.after) text.append("…");
      body.append(text);
    } else if (quote) {
      const q = this._el("div", "tc-quote", "");
      q.append(this._el("mark", "", quote));
      body.append(q);
    } else if (attempted) {
      const q = this._el("div", "tc-quote", attempted);
      q.dataset.missing = "";
      body.append(q);
    }
    if (body.childNodes.length) item.append(body);
    return item;
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-citation")) {
  customElements.define("laceleaf-citation", LaceleafCitation);
}
