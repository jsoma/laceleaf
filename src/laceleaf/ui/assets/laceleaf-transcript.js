/**
 * `<laceleaf-transcript>`: scrollable, clickable list of timed transcript lines; works standalone or synced to a player.
 *
 * Properties:
 * - `segments`: `[{t0, t1, text, speaker?, id?, ref?}]` in seconds; `transcribe_audio` rows work as-is.
 * - `time` (also an attribute): current playback position in seconds, or `null` to clear. Highlights the covering
 *   line and scrolls the list to keep it visible unless the reader scrolled manually in the last few seconds.
 * - `active`: active segment index into `segments`, or `null` (read/write; updated automatically by `time`).
 * - `activeSegment` (read-only): the active segment object, or `null`.
 *
 * Methods:
 * - `scrollToSegment(index)`: scroll the transcript list to segment `index`; returns true if found.
 *
 * Events (bubbling, composed):
 * - `segment-select` `{index, segment, t0, t1}` (cancelable): emitted when a segment is clicked or activated with
 *   Enter/Space (ignored when dragging a text selection); sets `active = index` unless canceled.
 */

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;
const USER_SCROLL_HOLD_MS = 4000;

function hasTextSelection(el) {
  const sel = el.ownerDocument?.defaultView?.getSelection?.();
  return Boolean(sel && !sel.isCollapsed && sel.toString().length > 0);
}

/** `m:ss`, or `h:mm:ss` from an hour on. */
export function formatTime(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

/**
 * Index into `segments` of the latest-starting segment covering time `t`, or `null` in a gap.
 * `order` lists valid indices into `segments` sorted by ascending `t0`.
 */
export function segmentAt(segments, order, t) {
  let lo = 0;
  let hi = order.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (segments[order[mid]].t0 <= t) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  for (let k = found; k >= 0; k -= 1) {
    const index = order[k];
    if (t < segments[index].t1) {
      return index;
    }
  }
  return null;
}

export class LaceleafTranscript extends BaseElement {
  static observedAttributes = ["time"];

  constructor() {
    super();
    this._segments = [];
    this._valid = [];
    this._order = [];
    this._time = null;
    this._active = null;
    this._items = [];
    this._list = null;
    this._warned = new Set();
    this._lastUserScroll = -Infinity;
    this._expectedScrollTop = null;
  }

  get segments() {
    return this._segments;
  }

  set segments(value) {
    if (value == null) {
      this._segments = [];
    } else if (Array.isArray(value)) {
      this._segments = value;
    } else if (typeof value === "object") {
      this._warn("segments", "segments should be an array of {t0, t1, text}; wrapping the single object in one.");
      this._segments = [value];
    } else {
      this._warn("segments", `segments should be an array of {t0, t1, text}, got ${typeof value}; ignoring it.`);
      this._segments = [];
    }
    this._indexSegments();
    this.render();
    if (this._time != null) {
      this._follow(this._time, { scroll: false });
    }
  }

  get time() {
    return this._time;
  }

  set time(value) {
    if (value == null || value === "") {
      this._time = null;
      this._setActive(null, { scroll: false });
      return;
    }
    const t = typeof value === "boolean" ? NaN : Number(value);
    if (!Number.isFinite(t) || t < 0) {
      this._warn("time", `time needs a non-negative number of seconds or null, got ${JSON.stringify(value)}.`);
      return;
    }
    this._time = t;
    this._follow(t, { scroll: true });
  }

  get active() {
    return this._active;
  }

  set active(value) {
    const n = value == null ? null : Number(value);
    if (value != null && !Number.isInteger(n)) {
      this._warn("active", `active should be a segment index or null, got ${JSON.stringify(value)}; clearing it.`);
    }
    this._setActive(n != null && Number.isInteger(n) ? n : null, { scroll: false });
  }

  get activeSegment() {
    return this._active == null ? null : this._segments[this._active] ?? null;
  }

  _warn(key, message) {
    if (!this._warned.has(key)) {
      this._warned.add(key);
      console.warn(`<laceleaf-transcript>: ${message}`);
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
    for (const prop of ["segments", "time", "active"]) {
      this._upgradeProperty(prop);
    }
    if (this._time == null && this.hasAttribute("time")) {
      this.time = this.getAttribute("time");
    }
    this.render();
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (oldValue === newValue) {
      return;
    }
    if (name === "time") {
      this.time = newValue;
    }
  }

  _indexSegments() {
    const valid = [];
    let bad = 0;
    this._segments.forEach((seg, index) => {
      const t0 = seg && typeof seg === "object" ? Number(seg.t0) : NaN;
      const t1 = seg && typeof seg === "object" ? Number(seg.t1) : NaN;
      if (Number.isFinite(t0) && Number.isFinite(t1) && t1 > t0 && t0 >= 0) {
        valid[index] = { t0, t1 };
      } else {
        bad += 1;
      }
    });
    if (bad) {
      this._warn("bad-segment", `${bad} segment(s) lack numeric 0 <= t0 < t1 and cannot be seeked.`);
    }
    this._valid = valid;
    this._order = Object.keys(valid)
      .map(Number)
      .sort((a, b) => valid[a].t0 - valid[b].t0 || a - b);
  }

  _follow(time, { scroll = true } = {}) {
    const index = this._order.length ? segmentAt(this._valid, this._order, time) : null;
    if (index !== this._active) {
      this._setActive(index, { scroll });
    }
  }

  _setActive(index, { scroll = false } = {}) {
    this._active = index;
    let el = null;
    for (const item of this._items) {
      const on = Number(item.dataset.index) === index;
      if (on !== item.hasAttribute("data-active")) {
        item.toggleAttribute("data-active", on);
        item.setAttribute("aria-current", on ? "true" : "false");
      }
      if (on) {
        el = item;
      }
    }
    if (el && scroll) {
      this._scrollListTo(el);
    }
  }

  scrollToSegment(index) {
    const el = this._items.find((item) => Number(item.dataset.index) === Number(index));
    if (!el || !this._list) {
      return false;
    }
    this._scrollListTo(el, { force: true });
    return true;
  }

  // Scroll only the segment list, never the page, and never while the reader is scrolling manually.
  _scrollListTo(item, { force = false } = {}) {
    const list = this._list;
    if (!list || list.hidden) {
      return;
    }
    if (!force && Date.now() - this._lastUserScroll < USER_SCROLL_HOLD_MS) {
      return;
    }
    if (list.scrollHeight <= list.clientHeight) {
      return;
    }
    const top = item.offsetTop - list.offsetTop;
    const bottom = top + item.offsetHeight;
    if (!force && top >= list.scrollTop && bottom <= list.scrollTop + list.clientHeight) {
      return;
    }
    const nextTop = Math.max(0, top - (list.clientHeight - item.offsetHeight) / 2);
    this._expectedScrollTop = nextTop;
    list.scrollTop = nextTop;
  }

  _select(index) {
    const range = this._valid[index];
    if (!range) {
      return;
    }
    const segment = this._segments[index];
    const event = new CustomEvent("segment-select", {
      bubbles: true,
      composed: true,
      cancelable: true,
      detail: { index, segment, t0: range.t0, t1: range.t1 },
    });
    if (this.dispatchEvent(event)) {
      this._setActive(index, { scroll: false });
    }
  }

  _moveFocus(currentItem, delta) {
    const focusable = this._items.filter((el) => el.getAttribute("aria-disabled") !== "true");
    const pos = focusable.indexOf(currentItem);
    if (pos < 0) {
      return;
    }
    const next = focusable[Math.max(0, Math.min(focusable.length - 1, pos + delta))];
    if (next && next !== currentItem) {
      next.focus();
    }
  }

  _ensureList() {
    if (this._list && this._list.parentNode === this) {
      return this._list;
    }
    this.textContent = "";
    const list = this.ownerDocument.createElement("ol");
    list.className = "laceleaf-transcript-segments";
    list.addEventListener("click", (e) => {
      if (hasTextSelection(this)) {
        return;
      }
      const item = e.target.closest?.(".laceleaf-segment");
      if (item && list.contains(item)) {
        this._select(Number(item.dataset.index));
      }
    });
    list.addEventListener("keydown", (e) => {
      const item = e.target.closest?.(".laceleaf-segment");
      if (!item || !list.contains(item)) {
        return;
      }
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        this._select(Number(item.dataset.index));
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        this._moveFocus(item, 1);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        this._moveFocus(item, -1);
      }
    });
    const noteUserScroll = () => {
      this._lastUserScroll = Date.now();
    };
    list.addEventListener("wheel", noteUserScroll, { passive: true });
    list.addEventListener("touchstart", noteUserScroll, { passive: true });
    list.addEventListener("scroll", () => {
      if (this._expectedScrollTop == null || Math.abs(list.scrollTop - this._expectedScrollTop) > 2) {
        this._lastUserScroll = Date.now();
      }
      this._expectedScrollTop = null;
    });
    this.append(list);
    this._list = list;
    return list;
  }

  render() {
    if (typeof document === "undefined" || !this.ownerDocument || !this.isConnected) {
      return;
    }
    const doc = this.ownerDocument;
    const list = this._ensureList();
    const frag = doc.createDocumentFragment();
    const items = [];
    this._segments.forEach((seg, index) => {
      if (!seg || typeof seg !== "object") {
        return;
      }
      const item = doc.createElement("li");
      item.className = "laceleaf-segment";
      item.dataset.index = String(index);
      if (seg.id != null && seg.id !== "") {
        item.dataset.id = String(seg.id);
      }
      const range = this._valid[index];
      if (range) {
        item.tabIndex = 0;
        item.setAttribute("role", "button");
        const time = doc.createElement("span");
        time.className = "laceleaf-segment-time";
        time.textContent = formatTime(range.t0);
        item.append(time);
      } else {
        item.setAttribute("aria-disabled", "true");
      }
      if (seg.speaker != null && seg.speaker !== "") {
        const speaker = doc.createElement("span");
        speaker.className = "laceleaf-segment-speaker";
        speaker.dir = "auto";
        speaker.textContent = String(seg.speaker);
        item.append(speaker);
      }
      const text = doc.createElement("span");
      text.className = "laceleaf-segment-text";
      text.dir = "auto";
      text.textContent = seg.text == null ? "" : String(seg.text);
      item.append(text);
      frag.append(item);
      items.push(item);
    });
    list.replaceChildren(frag);
    this._items = items;
    this.toggleAttribute("data-no-segments", items.length === 0);
    this._setActive(this._active, { scroll: false });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-transcript")) {
  customElements.define("laceleaf-transcript", LaceleafTranscript);
}
