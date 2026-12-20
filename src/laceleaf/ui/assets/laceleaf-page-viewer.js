/**
 * `<laceleaf-page-viewer>`: one page image with normalized highlight boxes drawn over it.
 *
 * Properties: `src` (also an attribute; image URL or data URI), `highlights` (`[{x0, y0, x1, y1, label?, id?}]`,
 * 0-1, origin top-left, or null for none), `words` / `textLayer` (`[{text, x0, y0, x1, y1}]`, `{words, rotation?}`,
 * or null; when unset on a `/page/` URL, the viewer fetches `<prefix>/page-text/<ref>?page=<n>` automatically unless
 * `no-text-layer` is set or the element is a `.tc-page` citation thumbnail), `citation` (a plain `Citation.to_dict()`
 * object: sets `highlights` and a quote caption directly with zero server requests; null clears them), `active`
 * (index into `highlights`, or null).
 * Events: `laceleaf-highlight-select` `{index, box}` and `laceleaf-page-error` `{src}`. The host sets `active`; selecting
 * a box also sets it unless the event is canceled.
 *
 * Changing `src` clears `highlights` and `active`, so boxes never sit over the wrong page: set `src` first, then
 * `highlights`. After a `laceleaf-page-error`, `reload()` (or setting the same `src` again) retries the image.
 * `scrollToHighlight(i)` called while the image is loading scrolls once it has loaded.
 *
 * `show(thing)` does all of that in one call: `viewer.show(e.detail.citation)` or `viewer.show(row.cite)`. `thing` is a
 * citation (as a component event hands it over, or its JSON from Python), a citation `ref` string, a search hit from
 * `search(..., highlights=True)`, or an array of those (such as a row's `cite` column). When an array spans multiple
 * pages or documents, targets are grouped by `(surface.unit_ref, surface.page)` in input order with their highlights
 * merged per page and a compact `"1 of N sources"` previous/next bar shown when more than one page is cited. It asks
 * laceleaf's own route (`ui.handle_http`; `prefix` attribute, default `/laceleaf`) for whatever page or boxes `thing` does
 * not carry, then sets the image and the boxes and scrolls to the first box. A citation on the page already showing
 * keeps the image and only swaps the boxes. Resolves to true when shown.
 *
 * `note` (also an attribute): one short line shown above the image, or null for none. It is the page's to set and
 * survives `src` changes; for example, from a `b["page_text"].search(...)` hit, whose rows carry `garbled`:
 *
 *     viewer.src = url; viewer.highlights = hit.highlights;
 *     viewer.note = hit.garbled ? "Stored text for this page looks garbled; search may miss words on it." : null;
 */

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;
let warnedHighlights = false;
const SHOW_FORMS = "pass a citation (or its ref string), a search hit from search(..., highlights=True), or an array of them";
const MEASURE_FONT_PX = 100;
const DEFAULT_PAGE_ASPECT = 8.5 / 11;
const RTL_CHAR_RE = /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]/g;
const LTR_CHAR_RE = /[A-Za-z\u00C0-\u024F\u0400-\u04FF]/g;
let measureCtx = null;

function getMeasureCtx(fontFamily) {
  if (typeof document === "undefined") {
    return null;
  }
  if (!measureCtx) {
    const canvas = document.createElement("canvas");
    measureCtx = canvas.getContext?.("2d") ?? null;
  }
  if (measureCtx) {
    measureCtx.font = `${MEASURE_FONT_PX}px ${fontFamily || "sans-serif"}`;
  }
  return measureCtx;
}

function normalizeRotation(value) {
  const n = Number(value);
  return n === 90 || n === 180 || n === 270 ? n : 0;
}

function cleanPrefix(raw) {
  const stripped = String(raw ?? "/laceleaf").trim().replace(/^\/+|\/+$/g, "");
  return stripped ? `/${stripped}` : "";
}

function routePrefix(el) {
  const raw = (typeof el.getAttribute === "function" ? el.getAttribute("prefix") : null) ?? "/laceleaf";
  return cleanPrefix(raw);
}

/** Derive `<prefix>/page-text/<ref>[?page=<n>]` from a `/page/` URL, or null for static/data/other URLs. */
export function pageTextUrl(src, prefix = "/laceleaf") {
  if (typeof src !== "string" || !src) {
    return null;
  }
  const base = cleanPrefix(prefix);
  const pageSeg = `${base}/page/`;
  let origin = "";
  let pathname = "";
  let search = "";
  if (src.startsWith(pageSeg)) {
    const noHash = src.split("#", 1)[0];
    const qIdx = noHash.indexOf("?");
    pathname = qIdx >= 0 ? noHash.slice(0, qIdx) : noHash;
    search = qIdx >= 0 ? noHash.slice(qIdx + 1) : "";
  } else if (/^https?:\/\//i.test(src)) {
    try {
      const parsed = new URL(src);
      if (!parsed.pathname.startsWith(pageSeg)) {
        return null;
      }
      origin = parsed.origin;
      pathname = parsed.pathname;
      search = parsed.search.startsWith("?") ? parsed.search.slice(1) : parsed.search;
    } catch {
      return null;
    }
  } else {
    return null;
  }
  const rawRef = pathname.slice(pageSeg.length);
  if (!rawRef) {
    return null;
  }
  const params = new URLSearchParams(search);
  const page = params.get("page");
  const query = page ? `?page=${encodeURIComponent(page)}` : "";
  return `${origin}${base}/page-text/${rawRef}${query}`;
}

function isLineRtl(words) {
  let rtl = 0;
  let ltr = 0;
  for (const w of words) {
    const r = w.text.match(RTL_CHAR_RE);
    const l = w.text.match(LTR_CHAR_RE);
    if (r) rtl += r.length;
    if (l) ltr += l.length;
  }
  return rtl > ltr;
}

/** Group normalized word boxes into visual lines in reading order for rotation 0/90/180/270. */
export function groupWordLines(words, rotation = 0) {
  if (!Array.isArray(words) || !words.length) {
    return [];
  }
  const rot = normalizeRotation(rotation);
  const items = [];
  for (let i = 0; i < words.length; i++) {
    const raw = words[i];
    if (!raw || typeof raw !== "object" || typeof raw.text !== "string" || !raw.text.trim()) {
      continue;
    }
    const b = boxBounds(raw);
    if (!b || b.right <= b.left || b.bottom <= b.top) {
      continue;
    }
    let cross0;
    let cross1;
    let inline0;
    let inline1;
    if (rot === 90) {
      cross0 = 1 - b.right;
      cross1 = 1 - b.left;
      inline0 = b.top;
      inline1 = b.bottom;
    } else if (rot === 180) {
      cross0 = 1 - b.bottom;
      cross1 = 1 - b.top;
      inline0 = 1 - b.right;
      inline1 = 1 - b.left;
    } else if (rot === 270) {
      cross0 = b.left;
      cross1 = b.right;
      inline0 = 1 - b.bottom;
      inline1 = 1 - b.top;
    } else {
      cross0 = b.top;
      cross1 = b.bottom;
      inline0 = b.left;
      inline1 = b.right;
    }
    items.push({
      text: raw.text,
      left: b.left,
      right: b.right,
      top: b.top,
      bottom: b.bottom,
      cross0,
      cross1,
      crossMid: (cross0 + cross1) / 2,
      crossH: cross1 - cross0,
      inline0,
      inline1,
      index: i,
    });
  }
  if (!items.length) {
    return [];
  }
  items.sort((a, b) => a.crossMid - b.crossMid || a.inline0 - b.inline0 || a.index - b.index);
  const lines = [];
  for (const w of items) {
    let best = null;
    let bestDist = Infinity;
    for (let i = lines.length - 1; i >= 0; i--) {
      const line = lines[i];
      const dist = Math.abs(w.crossMid - line.crossMid);
      if (dist > 2 * Math.max(line.avgH, w.crossH)) {
        if (w.crossMid - line.crossMid > 2 * Math.max(line.avgH, w.crossH)) {
          break;
        }
        continue;
      }
      const overlap = Math.min(line.cross1, w.cross1) - Math.max(line.cross0, w.cross0);
      const minH = Math.min(line.avgH, w.crossH);
      const maxH = Math.max(line.avgH, w.crossH);
      if ((minH > 0 && overlap >= 0.4 * minH) || dist <= 0.4 * maxH) {
        if (dist < bestDist) {
          best = line;
          bestDist = dist;
        }
      }
    }
    if (best) {
      const n = best.words.length;
      best.words.push(w);
      best.cross0 = (best.cross0 * n + w.cross0) / (n + 1);
      best.cross1 = (best.cross1 * n + w.cross1) / (n + 1);
      best.crossMid = (best.cross0 + best.cross1) / 2;
      best.avgH = (best.avgH * n + w.crossH) / (n + 1);
    } else {
      lines.push({
        cross0: w.cross0,
        cross1: w.cross1,
        crossMid: w.crossMid,
        avgH: w.crossH,
        words: [w],
      });
    }
  }
  lines.sort((a, b) => a.crossMid - b.crossMid);
  return lines.map((line) => {
    const rtl = isLineRtl(line.words);
    if (rtl && rot === 0) {
      line.words.sort((a, b) => b.inline1 - a.inline1 || a.index - b.index);
    } else {
      line.words.sort((a, b) => a.inline0 - b.inline0 || a.index - b.index);
    }
    return { rtl, words: line.words };
  });
}

function pageSurface(value) {
  return value && typeof value === "object" && value.unit_ref ? value : null;
}

/**
 * What `show()` needs from a citation or search hit: `{surface, highlights, ref, noPage}`. `surface` and `highlights`
 * are null when the argument does not carry them (a citation from `to_dict()` without `highlights=True` has a surface
 * and no boxes). `noPage` means a citation that says outright it has no page image (`surface: null`: gone, or text).
 */
export function showTarget(thing) {
  if (typeof thing === "string" && thing) {
    return { surface: null, highlights: null, ref: thing, noPage: false };
  }
  if (!thing || typeof thing !== "object" || Array.isArray(thing)) {
    return null;
  }
  // a hit's `cite` (a list from to_records(), or one value) and an event's `citation` are a ref string or a citation
  const nested = [thing.citation, ...(Array.isArray(thing.cite) ? thing.cite : [thing.cite])].find((c) => c);
  const inner = nested && typeof nested === "object" ? nested : null;
  const explicitSurface = pageSurface(thing.surface) ?? pageSurface(inner?.surface);
  // a search hit's own boxes (its matched words) come before its citation's
  const highlights = [thing.highlights, inner?.highlights].find((h) => Array.isArray(h)) ?? null;
  const ref = [thing.ref, inner?.ref, nested].find((r) => typeof r === "string" && r) ?? null;
  const noPage = !explicitSurface && ("surface" in thing || (inner !== null && "surface" in inner));
  const surface =
    explicitSurface ??
    (!noPage && !ref && typeof thing.unit_ref === "string" && thing.unit_ref && thing.page != null
      ? { unit_ref: thing.unit_ref, page: thing.page }
      : null);
  return surface || ref || noPage ? { surface, highlights, ref, noPage } : null;
}

function clamp01(n) {
  return Math.min(1, Math.max(0, n));
}

export function boxBounds(box) {
  if (!box || typeof box !== "object") {
    return null;
  }
  const nums = [box.x0, box.y0, box.x1, box.y1].map(Number);
  if (!nums.every(Number.isFinite)) {
    return null;
  }
  const [x0, y0, x1, y1] = nums.map(clamp01);
  return { left: Math.min(x0, x1), right: Math.max(x0, x1), top: Math.min(y0, y1), bottom: Math.max(y0, y1) };
}

export function boxStyle(box) {
  const bounds = boxBounds(box);
  if (!bounds) return null;
  const { left, right, top, bottom } = bounds;
  return {
    left: `${left * 100}%`,
    top: `${top * 100}%`,
    width: `${(right - left) * 100}%`,
    height: `${(bottom - top) * 100}%`,
  };
}

export class LaceleafPageViewer extends BaseElement {
  static observedAttributes = ["src", "note", "no-text-layer"];

  constructor() {
    super();
    this._highlights = [];
    this._citation = null;
    this._caption = "";
    this._active = null;
    this._sources = [];
    this._sourceIndex = 0;
    this._applyingSource = false;
    // undefined, not null: the first render must set data-state even with no src
    this._loadedSrc = undefined;
    this._pendingScroll = null;
    this._words = [];
    this._textRotation = 0;
    this._explicitTextLayer = false;
    this._loadedTextUrl = null;
    this._textToken = 0;
    this._textAbort = null;
    this._textLayerAspect = null;
    this._resizeObserver = null;
  }

  get zoom() { return this._zoom ?? 1; }
  set zoom(value) {
    if (!Number.isFinite(value) || value <= 0) return;
    this._zoom = value;
    this.render();
  }

  get src() {
    return typeof this.getAttribute === "function" ? this.getAttribute("src") : this._src ?? null;
  }

  set src(value) {
    this._showToken = (this._showToken ?? 0) + 1; // the page chose an image; a show() still waiting must not replace it
    if (typeof this.setAttribute !== "function") {
      this._src = value == null ? null : String(value);
      return;
    }
    if (value == null || value === "") {
      this.removeAttribute("src");
    } else {
      this.setAttribute("src", String(value));
    }
  }

  get note() {
    return typeof this.getAttribute === "function" ? this.getAttribute("note") : this._note ?? null;
  }

  set note(value) {
    if (typeof this.setAttribute !== "function") {
      this._note = value == null || value === "" ? null : String(value);
      return;
    }
    if (value == null || value === "") {
      this.removeAttribute("note");
    } else {
      this.setAttribute("note", String(value));
    }
  }

  get highlights() {
    return this._highlights;
  }

  set highlights(value) {
    if (!Array.isArray(value) && value !== null && !warnedHighlights) {
      warnedHighlights = true;
      console.warn("<laceleaf-page-viewer>: highlights must be an array of boxes, or null for none; showing no boxes.");
    }
    this._highlights = Array.isArray(value) ? value : [];
    this.render();
  }

  get words() {
    return this._words;
  }

  set words(value) {
    this._setTextLayer(value);
  }

  get textLayer() {
    return this._words;
  }

  set textLayer(value) {
    this._setTextLayer(value);
  }

  _setTextLayer(value) {
    this._abortTextFetch();
    this._explicitTextLayer = true;
    this._loadedTextUrl = null;
    if (Array.isArray(value)) {
      this._words = value;
      this._textRotation = 0;
    } else if (value && typeof value === "object" && Array.isArray(value.words)) {
      this._words = value.words;
      this._textRotation = normalizeRotation(value.rotation);
    } else {
      this._words = [];
      this._textRotation = 0;
    }
    this._renderTextLayer();
  }

  get citation() {
    return this._citation;
  }

  set citation(c) {
    this._citation = c && typeof c === "object" ? c : null;
    if (this._citation?.src) {
      this.src = this._citation.src;
    }
    this._highlights = (this._citation?.highlights || []).map((h) => ({
      ...h,
      label: h.label || this._citation.quote || this._citation.label || "",
    }));
    this._caption = this._citation ? this._formatCaption(this._citation) : "";
    this._active = null;
    this.render();
  }

  _formatCaption(c) {
    if (!c.quote) {
      return "";
    }
    const where = c.file ? ` — ${c.file}${c.page != null ? ` p.${c.page}` : ""}` : "";
    return `“${c.quote}”${where}`;
  }

  get active() {
    return this._active;
  }

  set active(value) {
    const n = value == null ? null : Number(value);
    this._active = n != null && Number.isInteger(n) ? n : null;
    this._syncActive();
  }

  connectedCallback() {
    // src first: a src change clears highlights, citation, text layer and active
    for (const prop of ["src", "citation", "highlights", "textLayer", "words", "active", "note"]) {
      this._upgradeProperty(prop);
    }
    this.render();
    const frame = this.querySelector?.(":scope > .laceleaf-page-frame");
    if (frame && !this._resizeObserver) {
      this._observeFrame(frame);
    }
    if (this._words.length > 0 && !frame?.querySelector(".laceleaf-page-text")?.childNodes.length) {
      this._renderTextLayer();
    }
  }

  disconnectedCallback() {
    this._abortTextFetch();
    this._resizeObserver?.disconnect();
    this._resizeObserver = null;
  }

  // a property set before the element was defined shadows the class accessor; re-run it through the setter
  _upgradeProperty(prop) {
    if (Object.prototype.hasOwnProperty.call(this, prop)) {
      const value = this[prop];
      delete this[prop];
      this[prop] = value;
    }
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (name === "note") {
      this._renderNote();
      return;
    }
    if (name === "no-text-layer") {
      if (newValue !== null) {
        if (!this._explicitTextLayer) {
          this._clearTextLayer({ resetExplicit: false });
        }
      } else if (this.dataset?.state === "loaded") {
        this._maybeFetchTextLayer();
      }
      return;
    }
    if (oldValue !== newValue) {
      this._highlights = [];
      this._citation = null;
      this._caption = "";
      this._active = null;
      this._pendingScroll = null;
      if (!this._applyingSource) {
        this._sources = [];
        this._sourceIndex = 0;
        this._showToken = (this._showToken ?? 0) + 1; // an in-flight show() must not replace this page
      }
      this._clearTextLayer();
    } else if (this.dataset?.state === "error") {
      this._loadedSrc = null;
      if (!this._explicitTextLayer) {
        this._loadedTextUrl = null;
      }
    }
    this.render();
  }

  async _resolveShowTarget(target) {
    let { surface, highlights } = target;
    if (!target.noPage && target.ref && (!surface || !highlights)) {
      let found = null;
      try {
        if (this.client) {
          found = await this.client.citation(target.ref);
        } else {
          const res = await fetch(`${routePrefix(this)}/citation?ref=${encodeURIComponent(target.ref)}`);
          found = res.ok ? await res.json() : null;
        }
      } catch {
        found = null;
      }
      surface = surface ?? pageSurface(found?.surface);
      highlights = highlights ?? (Array.isArray(found?.highlights) ? found.highlights : null);
    }
    return { surface, highlights: highlights ?? [] };
  }

  _applySourceGroup(group, dpi, token) {
    const { surface, highlights } = group;
    const params = new URLSearchParams();
    if (surface.page !== null && surface.page !== undefined) {
      params.set("page", String(surface.page));
    }
    params.set("dpi", String(dpi));
    const src = group.src ?? `${routePrefix(this)}/page/${encodeURIComponent(String(surface.unit_ref))}?${params.toString()}`;
    if (group.src) this._clientPage = { src, ref: String(surface.unit_ref), page: surface.page ?? null };
    this._applyingSource = true;
    try {
      if (src !== this.src) {
        this.src = src;
      } else if (this.dataset?.state === "error") {
        this.reload();
      }
    } finally {
      this._applyingSource = false;
    }
    this._showToken = token; // setting `src` above counted as a change; this call is still the current one
    this.highlights = highlights ?? [];
    this.active = this._highlights.length ? 0 : null;
    this.scrollToHighlight(0);
    this._renderSources();
    return true;
  }

  /** Show a citation, a citation ref, a search hit, or an array of them: its page image with its boxes. With
   * `silent: true`, nothing showable (such as an empty list) clears the viewer without a console warning. */
  async show(thing, { dpi = 150, silent = false } = {}) {
    const warn = silent ? () => {} : (msg) => console.warn(msg);
    const token = (this._showToken = (this._showToken ?? 0) + 1);
    this._sources = [];
    this._sourceIndex = 0;
    if (Array.isArray(thing)) {
      const targets = thing.map((item) => showTarget(item)).filter(Boolean);
      if (!targets.length) {
        this.src = null;
        this._renderSources();
        warn(`<laceleaf-page-viewer>.show(): ${SHOW_FORMS}; showing nothing.`);
        return false;
      }
      const resolved = await Promise.all(targets.map((t) => this._resolveShowTarget(t)));
      if (token !== this._showToken) {
        return false;
      }
      const byKey = new Map();
      const groups = [];
      for (const item of resolved) {
        if (!item.surface) continue;
        const key = `${item.surface.unit_ref}\0${item.surface.page ?? ""}`;
        let group = byKey.get(key);
        if (!group) {
          group = { surface: item.surface, highlights: [], seen: new Set(), dpi };
          byKey.set(key, group);
          groups.push(group);
        }
        for (const box of item.highlights) {
          const b = boxBounds(box);
          const sig = b ? `${b.left.toFixed(6)},${b.top.toFixed(6)},${b.right.toFixed(6)},${b.bottom.toFixed(6)}` : null;
          if (sig && group.seen.has(sig)) continue;
          if (sig) group.seen.add(sig);
          group.highlights.push(box);
        }
      }
      if (!groups.length) {
        this.src = null;
        this._renderSources();
        warn(`<laceleaf-page-viewer>.show(): no page image for ${JSON.stringify(targets[0].ref)}; showing nothing.`);
        return false;
      }
      this._sources = groups.map(({ surface, highlights }) => ({ surface, highlights, dpi }));
      this._sourceIndex = 0;
      if (this.client && !(await this._clientSrc(this._sources[0], dpi, token))) return false;
      return this._applySourceGroup(this._sources[0], dpi, token);
    }

    const target = showTarget(thing);
    if (!target) {
      this.src = null; // never leave another citation's page up
      this._renderSources();
      warn(`<laceleaf-page-viewer>.show(): ${SHOW_FORMS}; showing nothing.`);
      return false;
    }
    const { surface, highlights } = await this._resolveShowTarget(target);
    if (token !== this._showToken) {
      return false; // a later show(), or the page setting `src` itself, won
    }
    if (!surface) {
      this.src = null;
      this._renderSources();
      warn(`<laceleaf-page-viewer>.show(): no page image for ${JSON.stringify(target.ref)}; showing nothing.`);
      return false;
    }
    const group = { surface, highlights };
    if (this.client && !(await this._clientSrc(group, dpi, token))) return false;
    return this._applySourceGroup(group, dpi, token);
  }

  /** With `client` set, ask it for the group's page image URL; false when a later show() won meanwhile. */
  async _clientSrc(group, dpi, token) {
    if (!group.src) {
      try {
        group.src = await this.client.pageImage(String(group.surface.unit_ref), group.surface.page ?? null, { dpi });
      } catch {
        group.src = "";
      }
    }
    return token === this._showToken;
  }

  /** Load the current `src` again, for example after a `laceleaf-page-error`. */
  reload() {
    this._loadedSrc = null;
    if (!this._explicitTextLayer) {
      this._loadedTextUrl = null;
    }
    this.render();
  }

  scrollToHighlight(index, { behavior = "smooth" } = {}) {
    const box = this.querySelector?.(`.laceleaf-page-box[data-index="${Number(index)}"]`);
    if (!box) {
      return false;
    }
    if (this.dataset.state === "loading") {
      this._pendingScroll = { index: Number(index), behavior };
      return true;
    }
    this._pendingScroll = null;
    box.scrollIntoView({ block: "center", inline: "nearest", behavior });
    return true;
  }

  _select(index) {
    const box = this._highlights[index];
    const event = new CustomEvent("laceleaf-highlight-select", {
      bubbles: true,
      composed: true,
      cancelable: true,
      detail: { index, box },
    });
    if (this.dispatchEvent(event)) {
      this.active = index;
    }
  }

  _skipAutoTextLayer() {
    return Boolean(
      this.classList?.contains("tc-page") ||
        this.hasAttribute?.("no-text-layer") ||
        this.closest?.("laceleaf-citation"),
    );
  }

  _abortTextFetch() {
    this._textToken = (this._textToken ?? 0) + 1;
    if (this._textAbort) {
      this._textAbort.abort();
      this._textAbort = null;
    }
  }

  _clearTextLayer({ resetExplicit = true } = {}) {
    this._abortTextFetch();
    this._words = [];
    this._textRotation = 0;
    this._loadedTextUrl = null;
    this._textLayerAspect = null;
    if (resetExplicit) {
      this._explicitTextLayer = false;
    }
    const textEl = this.querySelector?.(":scope > .laceleaf-page-frame > .laceleaf-page-text");
    if (textEl) {
      textEl.textContent = "";
    }
  }

  _syncFrameSize(frame, height) {
    if (!frame) {
      return;
    }
    const h = Number.isFinite(height) && height > 0 ? height : (frame.getBoundingClientRect?.().height ?? 0);
    if (h > 0) {
      frame.style.setProperty("--tpv-page-h", `${h}px`);
    }
  }

  _observeFrame(frame) {
    if (!frame || typeof ResizeObserver === "undefined") {
      return;
    }
    this._resizeObserver?.disconnect();
    this._resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const h = entry.contentBoxSize?.[0]?.blockSize ?? entry.contentRect?.height ?? 0;
        if (h > 0) {
          this._syncFrameSize(frame, h);
        }
      }
    });
    this._resizeObserver.observe(frame);
    this._syncFrameSize(frame);
  }

  _pageAspect(frame, img) {
    if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
      return img.naturalWidth / img.naturalHeight;
    }
    const rect = frame?.getBoundingClientRect?.();
    if (rect && rect.width > 0 && rect.height > 0) {
      return rect.width / rect.height;
    }
    return DEFAULT_PAGE_ASPECT;
  }

  async _maybeFetchTextLayer() {
    if (typeof fetch !== "function" || !this.isConnected) {
      return;
    }
    if (this._explicitTextLayer || this._skipAutoTextLayer()) {
      return;
    }
    const viaClient = this.client && this._clientPage?.src === this.src ? this._clientPage : null;
    const url = viaClient ? `client:${viaClient.src}` : pageTextUrl(this.src, routePrefix(this));
    if (!url || url === this._loadedTextUrl) {
      return;
    }
    this._abortTextFetch();
    const token = this._textToken;
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    this._textAbort = controller;
    this._loadedTextUrl = url;
    try {
      let data;
      if (viaClient) {
        data = await this.client.pageText(viaClient.ref, viaClient.page, { signal: controller?.signal });
        if (!data) return;
      } else {
        const res = await fetch(url, controller ? { signal: controller.signal } : undefined);
        if (!res.ok) {
          return;
        }
        data = await res.json();
      }
      if (token !== this._textToken || !this.isConnected || this._explicitTextLayer || this._skipAutoTextLayer()) {
        return;
      }
      this._words = Array.isArray(data?.words) ? data.words : [];
      this._textRotation = normalizeRotation(data?.rotation);
      this._renderTextLayer();
    } catch {
      // Fail silently on 404/network/abort errors without console.error or laceleaf-page-error
    } finally {
      if (this._textAbort === controller) {
        this._textAbort = null;
      }
    }
  }

  _renderTextLayer() {
    if (typeof document === "undefined" || !this.ownerDocument || !this.isConnected) {
      return;
    }
    const frame = this.querySelector(":scope > .laceleaf-page-frame");
    const textEl = frame?.querySelector(":scope > .laceleaf-page-text");
    if (!frame || !textEl) {
      return;
    }
    if (!this._words.length) {
      textEl.textContent = "";
      this._textLayerAspect = null;
      return;
    }
    const img = frame.querySelector(":scope > .laceleaf-page-image");
    const aspect = this._pageAspect(frame, img);
    this._textLayerAspect = img && img.naturalWidth > 0 && img.naturalHeight > 0 ? aspect : null;
    this._syncFrameSize(frame);

    const fontFamily =
      typeof getComputedStyle === "function" ? getComputedStyle(textEl).fontFamily || "sans-serif" : "sans-serif";
    const ctx = getMeasureCtx(fontFamily);
    const rot = normalizeRotation(this._textRotation);
    const lines = groupWordLines(this._words, rot);
    const doc = this.ownerDocument;
    const frag = doc.createDocumentFragment();

    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      const lineWords = line.words;
      for (let wi = 0; wi < lineWords.length; wi++) {
        const w = lineWords[wi];
        const bw = w.right - w.left;
        const bh = w.bottom - w.top;
        const wordRot =
          rot !== 0
            ? rot
            : w.text.length >= 2 && bh > bw * aspect * 1.8
              ? 270
              : 0;
        const measured = ctx ? ctx.measureText(w.text).width : 0;
        const span = doc.createElement("span");
        span.textContent = w.text;
        span.dir = "auto";
        if (wordRot === 0) {
          span.style.left = `${w.left * 100}%`;
          span.style.top = `${w.top * 100}%`;
          span.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${bh.toFixed(6)})`;
          if (measured > 0) {
            const sx = (bw * aspect * MEASURE_FONT_PX) / (bh * measured);
            if (Number.isFinite(sx) && sx > 0) {
              span.style.transform = `scaleX(${Math.min(10, Math.max(0.1, sx)).toFixed(4)})`;
            }
          }
        } else if (wordRot === 180) {
          span.style.left = `${w.right * 100}%`;
          span.style.top = `${w.bottom * 100}%`;
          span.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${bh.toFixed(6)})`;
          const sx = measured > 0 ? Math.min(10, Math.max(0.1, (bw * aspect * MEASURE_FONT_PX) / (bh * measured))) : 1;
          span.style.transform = `rotate(180deg) scaleX(${sx.toFixed(4)})`;
        } else if (wordRot === 90) {
          const fontFrac = bw * aspect;
          span.style.left = `${w.right * 100}%`;
          span.style.top = `${w.top * 100}%`;
          span.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${fontFrac.toFixed(6)})`;
          const sx =
            measured > 0 ? Math.min(10, Math.max(0.1, (bh * MEASURE_FONT_PX) / (fontFrac * measured))) : 1;
          span.style.transform = `rotate(90deg) scaleX(${sx.toFixed(4)})`;
        } else {
          const fontFrac = bw * aspect;
          span.style.left = `${w.left * 100}%`;
          span.style.top = `${w.bottom * 100}%`;
          span.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${fontFrac.toFixed(6)})`;
          const sx =
            measured > 0 ? Math.min(10, Math.max(0.1, (bh * MEASURE_FONT_PX) / (fontFrac * measured))) : 1;
          span.style.transform = `rotate(-90deg) scaleX(${sx.toFixed(4)})`;
        }
        frag.append(span);

        if (wi + 1 < lineWords.length) {
          const next = lineWords[wi + 1];
          const sep = doc.createElement("span");
          sep.className = "laceleaf-page-sep";
          sep.textContent = " ";
          if (rot === 90) {
            sep.style.left = `${w.left * 100}%`;
            sep.style.top = `${w.bottom * 100}%`;
            sep.style.height = `${Math.max(0, next.top - w.bottom) * 100}%`;
            sep.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${(bw * aspect).toFixed(6)})`;
          } else if (rot === 270) {
            sep.style.left = `${w.left * 100}%`;
            sep.style.top = `${next.bottom * 100}%`;
            sep.style.height = `${Math.max(0, w.top - next.bottom) * 100}%`;
            sep.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${(bw * aspect).toFixed(6)})`;
          } else if (rot === 180 || line.rtl) {
            sep.style.left = `${next.right * 100}%`;
            sep.style.top = `${w.top * 100}%`;
            sep.style.width = `${Math.max(0, w.left - next.right) * 100}%`;
            sep.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${bh.toFixed(6)})`;
          } else {
            sep.style.left = `${w.right * 100}%`;
            sep.style.top = `${w.top * 100}%`;
            sep.style.width = `${Math.max(0, next.left - w.right) * 100}%`;
            sep.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${bh.toFixed(6)})`;
          }
          frag.append(sep);
        }
      }
      if (li + 1 < lines.length && lineWords.length) {
        const last = lineWords[lineWords.length - 1];
        const nl = doc.createElement("span");
        nl.className = "laceleaf-page-sep";
        nl.textContent = "\n";
        nl.style.left = `${(line.rtl && rot === 0 ? last.left : last.right) * 100}%`;
        nl.style.top = `${last.top * 100}%`;
        nl.style.fontSize = `calc(var(--tpv-page-h, 0px) * ${(last.bottom - last.top).toFixed(6)})`;
        frag.append(nl);
      }
    }
    textEl.textContent = "";
    textEl.append(frag);
  }

  _ensureFrame() {
    let frame = this.querySelector(":scope > .laceleaf-page-frame");
    if (frame) {
      return frame;
    }
    const doc = this.ownerDocument;
    this.textContent = "";
    frame = doc.createElement("div");
    frame.className = "laceleaf-page-frame";
    const img = doc.createElement("img");
    img.className = "laceleaf-page-image";
    img.alt = "";
    img.decoding = "async";
    img.draggable = false;
    img.addEventListener("load", () => {
      this.dataset.state = "loaded";
      this._syncFrameSize(frame);
      if (this._words.length > 0 && img.naturalWidth > 0 && img.naturalHeight > 0) {
        const aspect = img.naturalWidth / img.naturalHeight;
        if (this._textLayerAspect === null || Math.abs(aspect - this._textLayerAspect) >= 0.02) {
          this._renderTextLayer();
        }
      }
      this._maybeFetchTextLayer();
      this._renderMessage();
      const pending = this._pendingScroll;
      if (pending) {
        this._pendingScroll = null;
        // the boxes become visible with the loaded state; scroll after that layout
        requestAnimationFrame(() => this.scrollToHighlight(pending.index, { behavior: pending.behavior }));
      }
    });
    img.addEventListener("error", () => {
      if (!img.getAttribute("src")) {
        return;
      }
      this._pendingScroll = null;
      this.dataset.state = "error";
      this._renderMessage();
      this.dispatchEvent(
        new CustomEvent("laceleaf-page-error", { bubbles: true, composed: true, detail: { src: this.src } }),
      );
    });
    const textLayer = doc.createElement("div");
    textLayer.className = "laceleaf-page-text";
    const boxes = doc.createElement("div");
    boxes.className = "laceleaf-page-boxes";
    boxes.addEventListener("click", (e) => {
      const el = e.target.closest(".laceleaf-page-box");
      if (el) {
        this._select(Number(el.dataset.index));
      }
    });
    boxes.addEventListener("keydown", (e) => {
      const el = e.target.closest(".laceleaf-page-box");
      if (el && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        this._select(Number(el.dataset.index));
      }
    });
    frame.append(img, textLayer, boxes);
    const message = doc.createElement("p");
    message.className = "laceleaf-page-message";
    message.setAttribute("role", "status");
    const caption = doc.createElement("p");
    caption.className = "laceleaf-page-caption";
    caption.hidden = true;
    const note = doc.createElement("p");
    note.className = "laceleaf-page-note";
    note.setAttribute("role", "note");
    note.hidden = true;
    const sources = doc.createElement("div");
    sources.className = "laceleaf-page-sources";
    sources.setAttribute("role", "group");
    sources.setAttribute("aria-label", "Cited sources");
    sources.hidden = true;
    const prevBtn = doc.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "laceleaf-page-sources-prev";
    prevBtn.setAttribute("aria-label", "Previous source");
    prevBtn.textContent = "‹";
    prevBtn.addEventListener("click", () => this._stepSource(-1));
    const sourcesLabel = doc.createElement("span");
    sourcesLabel.className = "laceleaf-page-sources-label";
    const nextBtn = doc.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "laceleaf-page-sources-next";
    nextBtn.setAttribute("aria-label", "Next source");
    nextBtn.textContent = "›";
    nextBtn.addEventListener("click", () => this._stepSource(1));
    sources.append(prevBtn, sourcesLabel, nextBtn);
    this.append(note, sources, frame, caption, message);
    this._observeFrame(frame);
    return frame;
  }

  _stepSource(delta) {
    if (this._sources.length <= 1) return;
    const next = this._sourceIndex + delta;
    if (next < 0 || next >= this._sources.length) return;
    this._sourceIndex = next;
    const group = this._sources[next];
    const token = this._showToken ?? 0;
    if (this.client && !group.src) {
      this._clientSrc(group, group.dpi ?? 150, token).then((ok) => {
        if (ok && this._sourceIndex === next) this._applySourceGroup(group, group.dpi ?? 150, token);
      });
      return;
    }
    this._applySourceGroup(group, group.dpi ?? 150, token);
  }

  _renderSources() {
    const bar = this.querySelector?.(":scope > .laceleaf-page-sources");
    if (!bar) return;
    const total = this._sources.length;
    bar.hidden = total <= 1;
    if (total <= 1) return;
    const label = bar.querySelector(".laceleaf-page-sources-label");
    if (label) label.textContent = `${this._sourceIndex + 1} of ${total} sources`;
    const prev = bar.querySelector(".laceleaf-page-sources-prev");
    const next = bar.querySelector(".laceleaf-page-sources-next");
    if (prev) prev.disabled = this._sourceIndex <= 0;
    if (next) next.disabled = this._sourceIndex >= total - 1;
  }

  _renderCaption() {
    const caption = this.querySelector?.(":scope > .laceleaf-page-caption");
    if (!caption) {
      return;
    }
    caption.textContent = this._caption;
    caption.hidden = !this._caption;
  }

  _renderNote() {
    const note = this.querySelector?.(":scope > .laceleaf-page-note");
    if (!note) {
      return;
    }
    const text = this.note ?? "";
    note.textContent = text;
    note.hidden = !text;
  }

  render() {
    if (typeof document === "undefined" || !this.ownerDocument || !this.isConnected) {
      return;
    }
    const frame = this._ensureFrame();
    const img = frame.querySelector(".laceleaf-page-image");
    frame.style.width = this.zoom === 1 ? "" : `${this.zoom * 100}%`;
    this._syncFrameSize(frame);
    let src = this.src;
    if (this.zoom > 1 && src?.startsWith(`${routePrefix(this)}/page/`)) {
      const [path, query] = src.split("?");
      const params = new URLSearchParams(query);
      if (Number(params.get("dpi")) < 300) params.set("dpi", "300");
      src = `${path}?${params}`;
    }
    if (src !== this._loadedSrc) {
      this._loadedSrc = src;
      if (src) {
        this.dataset.state = "loading";
        img.src = src;
      } else {
        this.dataset.state = "empty";
        img.removeAttribute("src");
      }
    }

    const boxes = frame.querySelector(".laceleaf-page-boxes");
    boxes.textContent = "";
    this._highlights.forEach((box, index) => {
      const style = boxStyle(box);
      if (!style) {
        return;
      }
      const el = this.ownerDocument.createElement("div");
      el.className = "laceleaf-page-box";
      el.dataset.index = String(index);
      if (box.id != null && box.id !== "") {
        el.dataset.id = String(box.id);
      }
      if (box.kind != null && box.kind !== "") {
        el.dataset.kind = String(box.kind);
      }
      el.tabIndex = 0;
      el.setAttribute("role", "button");
      const label = box.label != null && box.label !== "" ? String(box.label) : `Highlight ${index + 1}`;
      el.setAttribute("aria-label", label);
      el.title = label;
      Object.assign(el.style, style);
      boxes.append(el);
    });
    this.toggleAttribute("data-no-highlights", boxes.childElementCount === 0);
    this._syncActive();
    this._renderCaption();
    this._renderMessage();
    this._renderNote();
    this._renderSources();
  }

  _syncActive() {
    if (typeof this.querySelectorAll !== "function") {
      return;
    }
    for (const el of this.querySelectorAll(".laceleaf-page-box")) {
      const on = Number(el.dataset.index) === this._active;
      el.toggleAttribute("data-active", on);
      el.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }

  _renderMessage() {
    const message = this.querySelector(":scope > .laceleaf-page-message");
    if (!message) {
      return;
    }
    const state = this.dataset.state;
    message.textContent =
      state === "error"
        ? "Page image could not be loaded."
        : state === "loading"
          ? "Loading page…"
          : state === "empty"
            ? "No page selected."
            : this.hasAttribute("data-no-highlights")
              ? "No highlights on this page."
              : "";
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-page-viewer")) {
  customElements.define("laceleaf-page-viewer", LaceleafPageViewer);
}
