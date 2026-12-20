/**
 * `<laceleaf-player>`: audio/video media player with waveform peaks, overview map, and timeline bands.
 *
 * Pure component: `src` is always a media URL (audio or video); waveform peaks come from `.peaks`
 * (`{peaks, duration}` or `[0.1, ...]`) or optional `peaks-src` URL; time ranges (`rows`) and point
 * `markers` are plain objects. Makes zero implicit `/laceleaf/*` requests.
 *
 * Attributes: `src`, `peaks-src`, `audio`, `compact`, `stacked` (video above the timeline at full width), `keys`, `label-key`, `band-attrs`.
 * Properties: `src`, `audio`, `compact`, `stacked`, `rows`, `markers`, `peaks`, `current`, `currentRow`, `time`, `duration`, `paused`, `loop`, `rate`, `view`.
 * Methods: `playRange(t0, t1)`, `seek(t)`, `play()`, `pause()`, `toggle()`, `step(dir)`, `rangeAt(t)`, `redraw()`.
 * Events: `time-change` `{t, duration, paused}`, `range-change` `{id, row, cause, t}`, `play-state` `{paused}`, `marker-click` `{index, marker, t}`. See `ELEMENTS.md`.
 */

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;

const TEXT_ENTRY = [
  "input:not([type])", "input[type=text]", "input[type=search]", "input[type=email]", "input[type=url]",
  "input[type=tel]", "input[type=password]", "input[type=number]", "textarea",
  "[contenteditable='']", "[contenteditable=true]", "[contenteditable=plaintext-only]",
].join(",");

function isTextEntry(el) {
  return Boolean(el && el.nodeType === 1 && el.matches(TEXT_ENTRY));
}

function setDataAttrs(el, obj, keys) {
  for (const k of keys) {
    const name = "data-" + k.replace(/[A-Z_]/g, (c) => "-" + (c === "_" ? "" : c.toLowerCase())).replace(/-+/g, "-");
    const v = obj[k];
    if (v == null || v === false || (Array.isArray(v) && !v.length)) el.removeAttribute(name);
    else el.setAttribute(name, v === true ? "" : Array.isArray(v) ? v.join(" ") : String(v));
  }
}

const EPS = 1e-4; // seconds; a range covers [t0, t1), and float noise at a shared boundary goes to the later one
const RATES = [1, 1.25, 1.5, 2, 0.75];
const TICK_STEPS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
const DEFAULT_VIEW = 180;
const MIN_VIEW = 20;
const STEP_BACK = 1;
const LOOP_PAUSE_MS = 500;

/** m:ss (h:mm:ss past an hour); with tenths when asked. Never rounds up across a second. */
export function fmtTime(t, tenths = false) {
  const v = Math.max(0, Number(t) || 0);
  const whole = tenths ? Math.floor(Math.round(v * 10) / 10) : Math.floor(v);
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const base = h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
  return tenths ? `${base}.${Math.round(v * 10) % 10}` : base;
}

/** "0:06.3 – 0:07.3": tenths when the span fits inside one second of length or one whole second. */
export function fmtSpan(t0, t1) {
  const tenths = t1 - t0 <= 1 + 1e-9 || Math.floor(t0) === Math.floor(t1);
  return `${fmtTime(t0, tenths)} – ${fmtTime(t1, tenths)}`;
}

const ICON_PLAY = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/></svg>';
const ICON_PREV = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3h2v10H3zM13 3v10L6 8z" fill="currentColor"/></svg>';
const ICON_NEXT = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M11 3h2v10h-2zM3 3v10l7-5z" fill="currentColor"/></svg>';
const ICON_LOOP = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 5h7l-2-2M12 11H5l2 2M2.5 8a3 3 0 0 1 3-3M13.5 8a3 3 0 0 1-3 3" stroke="currentColor" stroke-width="1.5" fill="none"/></svg>';

export class LaceleafPlayer extends BaseElement {
  constructor() {
    super();
    this._rows = [];
    this._vis = [];
    this._markers = [];
    this._peaks = null;
    this._peaksExplicit = false;
    this._peaksReq = 0;
    this._view = null; // {t0, t1}
    this._seekT = null; // the exact time last asked for, while the media sits there
    this._pending = null; // a seek asked before metadata loaded
    this._loop = false;
    this._loopRange = null;
    this._loopWait = null;
    this._stopAt = null; // end of a one-off range
    this._currentId = undefined;
    this._lastEmittedTime = null;
    this._resumeOnLoad = false;
    this._timer = null;
    this._src = null;
  }

  connectedCallback() {
    if (this.hasAttribute("keys") && !this._onKey) {
      this._onKey = (e) => this._key(e);
      document.addEventListener("keydown", this._onKey);
    }
    if (this.media) return;
    this.classList.add("tp");
    const tag = this.hasAttribute("audio") ? "audio" : "video";
    this.innerHTML = `
      <div class="tp-media"><${tag} class="tp-video" preload="metadata" playsinline></${tag}></div>
      <div class="tp-bar">
        <button type="button" class="tp-prev" title="Previous range (Left)" aria-label="Previous range">${ICON_PREV}</button>
        <button type="button" class="tp-play" title="Play / pause (Space)" aria-label="Play">${ICON_PLAY}</button>
        <button type="button" class="tp-next" title="Next range (Right)" aria-label="Next range">${ICON_NEXT}</button>
        <span class="tp-time" aria-live="off">0:00.0 / 0:00</span>
        <button type="button" class="tp-loop" title="Loop the current range (Alt+L)" aria-pressed="false">${ICON_LOOP}<span>Loop</span></button>
        <button type="button" class="tp-rate" title="Playback speed">1×</button>
        <span class="tp-extra"></span>
      </div>
      <div class="tp-map" title="Whole recording: click to jump"><div class="tp-mbands"></div><div class="tp-window"></div><div class="tp-mhead"></div></div>
      <div class="tp-lane">
        <canvas class="tp-wave"></canvas>
        <span class="tp-wave-status" aria-live="polite"></span>
        <div class="tp-ticks"></div>
        <div class="tp-bands"></div>
        <div class="tp-markers"></div>
        <div class="tp-playhead"></div>
      </div>`;
    this.media = this.querySelector(".tp-video");
    this.$ = (sel) => this.querySelector(sel);
    this._wireControls();
    this._wireMedia(this.media);
    this.toggleAttribute("data-has-rows", this._vis.length > 0);
    if (this.hasAttribute("src")) this._load(this.getAttribute("src"));
    else if (this._peaksExplicit || this.hasAttribute("peaks-src")) this._loadPeaksForCurrent();
    this._resize = new ResizeObserver(() => this._drawAll());
    this._resize.observe(this.$(".tp-lane"));
  }

  disconnectedCallback() {
    if (this.media) this.pause();
    this._stopTimer();
    this._resize?.disconnect();
    if (this._onKey) {
      document.removeEventListener("keydown", this._onKey);
      this._onKey = null;
    }
  }

  static get observedAttributes() { return ["src", "peaks-src", "audio", "compact"]; }
  attributeChangedCallback(name, _old, value) {
    if (!this.media || this._opening) return;
    if (name === "src" && value !== this._src) this._load(value);
    else if (name === "peaks-src" && !this._peaksExplicit) this._loadPeaksForCurrent();
    else if (name === "audio") this._syncMediaTag();
    else if (name === "compact") {
      if (!this._explicitView) this._view = null;
      this._drawAll();
    }
  }

  // ---- public properties ----

  open({ src, audio = false, peaksSrc = null }) {
    this._opening = true;
    try {
      this.audio = audio;
      if (peaksSrc) this.setAttribute("peaks-src", peaksSrc);
      else this.removeAttribute("peaks-src");
      this.src = src;
      this._peaksExplicit = false;
    } finally {
      this._opening = false;
    }
    if (this.media) {
      this._syncMediaTag(false);
      this._load(this.getAttribute("src"));
    }
  }

  get src() { return this._src; }
  set src(v) {
    if (v) this.setAttribute("src", v);
    else this.removeAttribute("src");
  }

  get audio() { return this.hasAttribute("audio"); }
  set audio(v) { this.toggleAttribute("audio", Boolean(v)); }

  get compact() { return this.hasAttribute("compact"); }
  set compact(v) { this.toggleAttribute("compact", Boolean(v)); }
  get stacked() { return this.hasAttribute("stacked"); }
  set stacked(v) { this.toggleAttribute("stacked", Boolean(v)); }

  /** Waveform peaks: `{peaks: [...], duration?}` (from `b.render_peaks`) or a plain numeric array `[0.1, ...]`. */
  get peaks() { return this._peaks; }
  set peaks(v) {
    this._peaksReq++;
    if (v == null) {
      this._peaks = null;
      this._peaksExplicit = false;
      if (this.media) { this._peaksState("none"); this._drawWave(); }
      return;
    }
    this._peaksExplicit = true;
    this._peaks = Array.isArray(v) ? { peaks: v, duration: null } : v;
    if (this.media) {
      this._peaksState(this._peaks?.peaks?.length ? "ready" : "none");
      this._drawWave();
    }
  }

  /** Ranges: plain objects; key names come from the id-key, t0-key, t1-key, label-key, hidden-key attributes. */
  get rows() { return this._rows; }
  set rows(list) {
    const hadRows = this._vis.length > 0;
    this._rows = Array.isArray(list) ? list : [];
    const k = this._keys();
    this._vis = this._rows.filter((r) => !r[k.hidden]).slice().sort((a, b) => a[k.t0] - b[k.t0]);
    const hasRows = this._vis.length > 0;
    this.toggleAttribute("data-has-rows", hasRows);
    if (!this._explicitView && hadRows !== hasRows) this._view = null;
    this._drawMap();
    this._drawLane();
    this._updateCurrent("rows", true);
  }

  /** Point markers [{t, label}] (extra keys are kept and handed back on click). */
  get markers() { return this._markers; }
  set markers(list) {
    this._markers = Array.isArray(list) ? list : [];
    this._drawMarkers();
  }

  get duration() {
    const d = this.media && Number.isFinite(this.media.duration) ? this.media.duration : 0;
    if (d) return d;
    const k = this._keys();
    return this._rows.reduce((m, r) => Math.max(m, Number(r[k.t1]) || 0), 0);
  }

  get time() {
    if (this._pending != null) return this._pending;
    const m = this.media ? this.media.currentTime : 0;
    if (this._seekT != null && Math.abs(m - this._seekT) < 0.002) return this._seekT;
    return m;
  }
  set time(t) { this.seek(t); }

  get paused() { return !this.media || (this.media.paused && !this._loopWait); }

  get loop() { return this._loop; }
  set loop(on) {
    this._loop = Boolean(on);
    this._loopRange = this._loop ? this.rangeAt(this.time) : null;
    if (!this._loop && this._loopWait) { this._cancelLoopWait(); this.media.play().catch(() => {}); }
    this.$(".tp-loop").setAttribute("aria-pressed", String(this._loop));
    this.toggleAttribute("data-loop", this._loop);
  }

  get rate() { return this.media ? this.media.playbackRate : 1; }
  set rate(r) {
    const rate = Number(r) || 1;
    this.media.defaultPlaybackRate = rate;
    this.media.playbackRate = rate;
    this.$(".tp-rate").textContent = `${this.media.playbackRate}×`;
  }

  /** The id of the range under the playhead (null between ranges or past the last). */
  get current() { return this._currentId ?? null; }
  get currentRow() { return this._rowById(this.current); }

  _hasMediaDuration() {
    return Boolean(this.media && Number.isFinite(this.media.duration) && this.media.duration > 0);
  }

  /** The visible window of the timeline, in seconds. */
  get view() {
    if (this._explicitView && this._src && !this._hasMediaDuration()) return { ...this._explicitView };
    return { ...this._viewNow() };
  }
  set view(v) {
    this._explicitView = { t0: Number(v.t0) || 0, t1: Number(v.t1) || 0 };
    this._view = null;
    this._drawLane();
    this._drawWindow();
  }

  // ---- public methods ----

  play() {
    this._cancelLoopWait();
    return this.media.play().catch(() => {});
  }
  pause() {
    this._cancelLoopWait();
    this._stopAt = null;
    this.media.pause();
  }
  toggle() { return this.paused ? this.play() : this.pause(); }

  /** Jump to t (seconds). `cause` is reported in range-change: seek, click, step, map, loop. */
  seek(t, cause = "seek") {
    const d = this.duration;
    const to = Math.max(0, d ? Math.min(Number(t) || 0, d) : Number(t) || 0);
    if (this._stopAt != null && (to < this._stopFrom - EPS || to >= this._stopAt)) this._stopAt = null;
    this._seekT = to;
    if (this.media.readyState >= 1) this.media.currentTime = to;
    else this._pending = to;
    if (cause !== "loop") {
      this._loopRange = this._loop ? this.rangeAt(to) : null;
      if (this._loopWait) { this._cancelLoopWait(); this.media.play().catch(() => {}); } // keep playing from here
    }
    this._follow(to, true);
    this._drawHead();
    this._drawTime();
    this._emitTime();
    this._updateCurrent(cause);
  }

  /** Play t0..t1 once, then pause. A seek outside it cancels the stop. */
  playRange(t0, t1) {
    this.seek(t0);
    this._stopFrom = t0;
    this._stopAt = t1;
    this.play();
  }

  /** Step to the next (+1) or previous (-1) visible range. Returns the new range id or null. */
  step(dir) {
    const k = this._keys();
    const t = this.time;
    let to = null;
    if (dir > 0) {
      const r = this._vis.find((x) => x[k.t0] > t + 0.001);
      if (r) to = r[k.t0];
    } else {
      const cur = this.rangeAt(t);
      if (cur && t - cur[k.t0] > STEP_BACK) to = cur[k.t0];
      else {
        const before = cur ? cur[k.t0] - 0.001 : t - 0.001;
        const prev = this._vis.filter((x) => x[k.t0] < before).pop();
        if (prev) to = prev[k.t0];
      }
    }
    if (to == null) return null;
    this.seek(to, "step");
    return this.current;
  }

  /** Re-render the timeline, markers, waveform canvas, and playhead (e.g. after a CSS transform scale change). */
  redraw() {
    if (!this.media) return;
    this._drawAll();
  }

  /** The visible range covering t: [t0, t1). */
  rangeAt(t) {
    const k = this._keys();
    let hit = null;
    for (const r of this._vis) {
      if (r[k.t0] - EPS <= t && t < r[k.t1] - EPS) hit = r;
      else if (r[k.t0] - EPS > t) break;
    }
    return hit;
  }

  // ---- internals ----

  _keys() {
    const a = (n, d) => this.getAttribute(n) || d;
    return { id: a("id-key", "id"), t0: a("t0-key", "t0"), t1: a("t1-key", "t1"), label: a("label-key", "label"),
      hidden: a("hidden-key", "hidden"), title: a("title-key", "") };
  }

  _rowById(id) {
    if (id == null) return null;
    const k = this._keys();
    return this._rows.find((r) => String(r[k.id]) === String(id)) || null;
  }

  _emit(name, detail) {
    this.dispatchEvent(new CustomEvent(name, { bubbles: true, composed: true, detail }));
  }

  _emitTime(force = false) {
    const t = this.time;
    if (!force && this._lastEmittedTime === t) return;
    this._lastEmittedTime = t;
    this._emit("time-change", { t, duration: this.duration, paused: this.paused });
  }

  _syncMediaTag(keep = true) {
    if (!this.media) return;
    const want = this.hasAttribute("audio") ? "audio" : "video";
    if (this.media.tagName.toLowerCase() === want) return;
    const old = this.media;
    const wasPlaying = !old.paused && !old.ended;
    const prevTime = this.time;
    const prevRate = old.playbackRate || 1;
    const prevSrc = keep && this._src;
    this._stopTimer();
    this._cancelLoopWait();
    old.pause();
    old.removeAttribute("src");
    old.load();
    const next = this.ownerDocument.createElement(want);
    next.className = "tp-video";
    next.preload = "metadata";
    next.playsInline = true;
    next.defaultPlaybackRate = prevRate;
    next.playbackRate = prevRate;
    old.replaceWith(next);
    this.media = next;
    this._wireMedia(next);
    this._resumeOnLoad = wasPlaying && Boolean(prevSrc);
    if (prevSrc) {
      this._pending = prevTime;
      this._seekT = prevTime;
      next.src = prevSrc;
      next.load();
    } else {
      this._paintPlay();
    }
    this._drawAll();
  }

  _load(src) {
    this._peakFetch?.abort();
    this._src = src;
    this._resumeOnLoad = false;
    this._peaksReq++;
    this._stopTimer();
    this._cancelLoopWait();
    this._stopAt = null;
    if (!this._peaksExplicit) this._peaks = null;
    this._view = null;
    this._explicitView = null;
    this._seekT = 0;
    this._pending = 0;
    this._currentId = undefined;
    this._lastEmittedTime = null;
    this.media.pause();
    if (!src) {
      this.media.removeAttribute("src");
      this.media.load();
      if (!this._peaksExplicit) this._peaksState("none");
      return;
    }
    this.media.src = src;
    this.media.load();
    this._drawAll();
    this._emitTime(true);
    this._updateCurrent("load", true);
    this._loadPeaksForCurrent();
  }

  _loadPeaksForCurrent() {
    if (this._peaksExplicit) {
      this._peaksState(this._peaks?.peaks?.length ? "ready" : "none");
      this._drawWave();
      return;
    }
    const peaksUrl = this.getAttribute("peaks-src");
    if (peaksUrl) {
      this._peaksState("loading", "Waveform loading…");
      this._fetchPeaks(peaksUrl, ++this._peaksReq);
      return;
    }
    this._peaks = null;
    this._peaksState("none");
    this._drawWave();
  }

  // data-peaks on the element: loading, ready, none or error; the lane says so in .tp-wave-status until ready.
  _peaksState(state, text = "") {
    this.dataset.peaks = state;
    this.$(".tp-wave-status").textContent = text;
  }

  async _fetchPeaks(url, req) {
    // Peaks can take a while the first time; the timeline works without them meanwhile.
    try {
      this._peakFetch?.abort();
      this._peakFetch = new AbortController();
      const r = await fetch(url, { signal: this._peakFetch.signal });
      if (!r.ok) throw new Error(`peaks HTTP ${r.status}`);
      const p = await r.json();
      if (req !== this._peaksReq) return;
      this._peaks = Array.isArray(p) ? { peaks: p, duration: null } : p;
      this._peaksState(this._peaks?.peaks?.length ? "ready" : "none");
      this._drawWave();
    } catch {
      if (req !== this._peaksReq) return;
      this._peaksState("error", "No waveform (the timeline still works)");
    }
  }

  _wireMedia(m) {
    m.addEventListener("loadedmetadata", () => {
      if (m !== this.media) return;
      if (this._pending != null) {
        const t = this._pending;
        this._pending = null;
        this._seekT = t;
        m.currentTime = t;
      }
      this._view = null;
      this._drawAll();
      this._emitTime(true);
      this._updateCurrent("load", true);
      if (this._resumeOnLoad) {
        this._resumeOnLoad = false;
        m.play().catch(() => {});
      }
    });
    m.addEventListener("play", () => { if (m !== this.media) return; this._startTimer(); this._paintPlay(); });
    m.addEventListener("pause", () => { if (m !== this.media) return; this._paintPlay(); if (!this._loopWait) this._stopTimer(); this._tick(); });
    m.addEventListener("ended", () => { if (m !== this.media) return; this._paintPlay(); this._emitTime(true); });
    m.addEventListener("seeked", () => { if (m !== this.media) return; this._drawHead(); this._drawTime(); this._emitTime(); });
    m.addEventListener("timeupdate", () => { if (m !== this.media) return; if (m.paused) this._drawTime(); this._emitTime(); });
  }

  _wireControls() {
    this.$(".tp-play").addEventListener("click", () => this.toggle());
    this.$(".tp-prev").addEventListener("click", () => this.step(-1));
    this.$(".tp-next").addEventListener("click", () => this.step(1));
    this.$(".tp-loop").addEventListener("click", () => { this.loop = !this._loop; });
    this.$(".tp-rate").addEventListener("click", () => {
      this.rate = RATES[(RATES.indexOf(this.rate) + 1) % RATES.length];
    });
    const lane = this.$(".tp-lane");
    lane.addEventListener("click", (e) => this._laneClick(e));
    lane.addEventListener("wheel", (e) => this._wheel(e), { passive: false });
    this.$(".tp-map").addEventListener("click", (e) => {
      const r = this.$(".tp-map").getBoundingClientRect();
      const t = ((e.clientX - r.left) / r.width) * this.duration;
      this.seek(t, "map");
    });
    this.$(".tp-markers").addEventListener("click", (e) => {
      const el = e.target.closest(".tp-marker");
      if (!el) return;
      e.stopPropagation();
      const i = Number(el.dataset.index);
      this._emit("marker-click", { index: i, marker: this._markers[i], t: this._markers[i]?.t });
    });
  }

  _key(e) {
    if (e.defaultPrevented || e.isComposing) return;
    const inText = isTextEntry(e.target);
    const empty = !inText || !(e.target.value ?? e.target.textContent);
    if (e.altKey && !e.ctrlKey && !e.metaKey && e.code === "KeyL") {
      e.preventDefault();
      this.loop = !this._loop;
      return;
    }
    if (e.altKey || e.ctrlKey || e.metaKey || !empty) return;
    const t = e.target;
    const onControl = !inText && t && t.matches && t.matches("button, input, select, a[href], [role=button]");
    if (e.key === " " && !onControl) {
      e.preventDefault();
      this.toggle();
    } else if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && !e.shiftKey) {
      if (!inText && t && t.closest && t.closest("laceleaf-table")) return; // let tables use their arrows
      e.preventDefault();
      this.step(e.key === "ArrowRight" ? 1 : -1);
    }
  }

  _laneClick(e) {
    if (e.target.closest(".tp-marker")) return;
    const r = this.$(".tp-lane").getBoundingClientRect();
    if (!r.width) return;
    const v = this._viewNow();
    const t = v.t0 + ((e.clientX - r.left) / r.width) * (v.t1 - v.t0);
    this.seek(t, "click");
  }

  _wheel(e) {
    const d = this.duration;
    if (!d) return;
    e.preventDefault();
    const v = this._viewNow();
    const w = v.t1 - v.t0;
    if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      const dt = ((e.shiftKey ? e.deltaY : e.deltaX) / 600) * w;
      this.view = { t0: v.t0 + dt, t1: v.t1 + dt };
      return;
    }
    const r = this.$(".tp-lane").getBoundingClientRect();
    if (!r.width) return;
    const at = v.t0 + ((e.clientX - r.left) / r.width) * w;
    const nw = w * (e.deltaY > 0 ? 1.25 : 0.8);
    const f = (at - v.t0) / w;
    const c = this._clampView(at - f * nw, nw);
    this.view = c;
  }

  _minView() {
    const d = this.duration;
    return Math.min(MIN_VIEW, d || MIN_VIEW);
  }

  _clampView(t0, w) {
    const d = this.duration || 1;
    const width = Math.max(this._minView(), Math.min(w, d));
    const start = Math.max(0, Math.min(t0, d - width));
    return { t0: start, t1: start + width };
  }

  _viewNow() {
    if (!this._view) {
      if (this._explicitView) {
        this._view = this._clampView(this._explicitView.t0, this._explicitView.t1 - this._explicitView.t0);
      } else {
        const d = this.duration;
        const defaultW = (this.compact && this._vis.length === 0 && d > 0) ? d : DEFAULT_VIEW;
        this._view = this._clampView(0, defaultW);
      }
    }
    return this._view;
  }

  // Keep t in view: while playing the view keeps its width and moves on as the playhead nears the edge.
  _follow(t, centre) {
    const v = this._viewNow();
    const w = v.t1 - v.t0;
    if (t >= v.t0 && t <= v.t1 - w * 0.03) return;
    this._view = this._clampView(centre ? t - w / 2 : t - w * 0.1, w);
    if (this._explicitView) this._explicitView = { ...this._view };
    this._drawLane();
    this._drawWindow();
  }

  _startTimer() {
    if (this._timer) return;
    this._timer = setInterval(() => this._tick(), 25);
  }
  _stopTimer() {
    clearInterval(this._timer);
    this._timer = null;
  }

  _tick() {
    const m = this.media;
    let t = m.currentTime;
    if (this._seekT != null && Math.abs(t - this._seekT) >= 0.002) this._seekT = null;
    t = this.time;
    if (!m.paused) {
      const k = this._keys();
      if (this._stopAt != null && t >= this._stopAt - 0.01) {
        this._stopAt = null;
        m.pause();
      } else if (this._loop && this._loopRange && !this._loopWait && (t >= this._loopRange[k.t1] - 0.02 || t < this._loopRange[k.t0] - 0.3)) {
        const range = this._loopRange;
        m.pause();
        this._loopWait = setTimeout(() => {
          this._loopWait = null;
          if (!this._loop) return;
          this.seek(range[k.t0], "loop");
          m.play().catch(() => {});
        }, LOOP_PAUSE_MS);
      }
      this._follow(t, false);
    }
    this._drawHead();
    this._drawTime();
    this._emitTime();
    this._updateCurrent("play");
  }

  _cancelLoopWait() {
    if (this._loopWait) clearTimeout(this._loopWait);
    this._loopWait = null;
  }

  _updateCurrent(cause, force = false) {
    const k = this._keys();
    const row = this.rangeAt(this.time);
    const id = row ? row[k.id] : null;
    if (!force && id === this._currentId) return;
    const changed = id !== this._currentId;
    this._currentId = id;
    if (this._loop && cause === "play" && changed && !this._loopWait && row && this._loopRange == null) this._loopRange = row;
    for (const el of this.querySelectorAll(".tp-band.is-current, .tp-mband.is-current")) el.classList.remove("is-current");
    if (id != null) {
      for (const el of this.querySelectorAll(`[data-id="${CSS.escape(String(id))}"]`)) el.classList.add("is-current");
    }
    this.dataset.current = id ?? "";
    this._emit("range-change", { id, row, cause, t: this.time });
  }

  _paintPlay() {
    const playing = !this.media.paused || Boolean(this._loopWait);
    const b = this.$(".tp-play");
    b.innerHTML = playing ? ICON_PAUSE : ICON_PLAY;
    b.setAttribute("aria-label", playing ? "Pause" : "Play");
    this.toggleAttribute("data-playing", playing);
    this._emit("play-state", { paused: !playing });
  }

  _drawAll() {
    this._drawMap();
    this._drawLane();
    this._drawHead();
    this._drawTime();
  }

  _drawTime() {
    const el = this.$(".tp-time");
    if (el) el.textContent = `${fmtTime(this.time, true)} / ${fmtTime(this.duration)}`;
  }

  _drawHead() {
    const d = this.duration || 1;
    const t = this.time;
    const v = this._viewNow();
    const ph = this.$(".tp-playhead");
    const x = (t - v.t0) / (v.t1 - v.t0);
    ph.style.left = `${x * 100}%`;
    ph.hidden = x < 0 || x > 1;
    this.$(".tp-mhead").style.left = `${(t / d) * 100}%`;
    if (this._hasPlayedWave) this._drawWave();
  }

  _drawWindow() {
    const d = this.duration || 1;
    const v = this._viewNow();
    const w = this.$(".tp-window");
    w.style.left = `${(v.t0 / d) * 100}%`;
    w.style.width = `${((v.t1 - v.t0) / d) * 100}%`;
  }

  _bandAttrs() {
    return (this.getAttribute("band-attrs") || "").split(/\s+/).filter(Boolean);
  }

  _drawMap() {
    if (!this.media) return;
    const d = this.duration || 1;
    const k = this._keys();
    const attrs = this._bandAttrs();
    const frag = document.createDocumentFragment();
    for (const r of this._vis) {
      const el = document.createElement("div");
      el.className = "tp-mband";
      el.dataset.id = r[k.id];
      el.style.left = `${(r[k.t0] / d) * 100}%`;
      el.style.width = `${((r[k.t1] - r[k.t0]) / d) * 100}%`;
      setDataAttrs(el, r, attrs);
      if (String(r[k.id]) === String(this._currentId)) el.classList.add("is-current");
      frag.append(el);
    }
    this.$(".tp-mbands").replaceChildren(frag);
    this._drawWindow();
    this._drawHead();
  }

  _drawLane() {
    if (!this.media) return;
    const v = this._viewNow();
    const w = v.t1 - v.t0;
    const k = this._keys();
    const attrs = this._bandAttrs();
    const frag = document.createDocumentFragment();
    for (const r of this._vis) {
      if (r[k.t1] <= v.t0 || r[k.t0] >= v.t1) continue;
      const el = document.createElement("div");
      el.className = "tp-band";
      el.dataset.id = r[k.id];
      el.style.left = `${((r[k.t0] - v.t0) / w) * 100}%`;
      el.style.width = `${((r[k.t1] - r[k.t0]) / w) * 100}%`;
      setDataAttrs(el, r, attrs);
      if (String(r[k.id]) === String(this._currentId)) el.classList.add("is-current");
      const label = r[k.label];
      const span = document.createElement("span");
      span.className = "tp-label";
      span.textContent = label == null ? "" : String(label);
      el.append(span);
      el.title = `${label == null || label === "" ? "" : label + "  "}${fmtSpan(r[k.t0], r[k.t1])}${k.title && r[k.title] ? "\n" + r[k.title] : ""}`;
      frag.append(el);
    }
    this.$(".tp-bands").replaceChildren(frag);
    this._drawTicks();
    this._drawMarkers();
    this._drawWave();
    this._drawHead();
  }

  _drawTicks() {
    const v = this._viewNow();
    const w = v.t1 - v.t0;
    const step = TICK_STEPS.find((s) => w / s <= 12) || 3600;
    const frag = document.createDocumentFragment();
    for (let t = Math.ceil(v.t0 / step) * step; t <= v.t1; t += step) {
      const el = document.createElement("span");
      el.className = "tp-tick";
      el.style.left = `${((t - v.t0) / w) * 100}%`;
      el.textContent = fmtTime(t, step < 1);
      frag.append(el);
    }
    this.$(".tp-ticks").replaceChildren(frag);
  }

  _drawMarkers() {
    if (!this.media) return;
    const v = this._viewNow();
    const w = v.t1 - v.t0;
    const frag = document.createDocumentFragment();
    this._markers.forEach((mk, i) => {
      const t = Number(mk.t);
      if (!(t >= v.t0 && t <= v.t1)) return;
      const el = document.createElement("button");
      el.type = "button";
      el.className = "tp-marker";
      el.dataset.index = i;
      el.dataset.t = t;
      el.style.left = `${((t - v.t0) / w) * 100}%`;
      el.title = `${fmtTime(t, true)} ${mk.label ?? ""}`;
      const s = document.createElement("span");
      s.className = "tp-marker-label";
      s.textContent = mk.label ?? "";
      el.append(s);
      frag.append(el);
    });
    this.$(".tp-markers").replaceChildren(frag);
  }

  _drawWave() {
    const c = this.$(".tp-wave");
    const rect = c.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(c.clientWidth || 0, rect.width);
    const cssH = Math.max(c.clientHeight || 0, rect.height);
    const W = Math.max(1, Math.round(cssW * dpr));
    const H = Math.max(1, Math.round(cssH * dpr));
    if (c.width !== W) c.width = W;
    if (c.height !== H) c.height = H;
    const g = c.getContext("2d");
    g.clearRect(0, 0, W, H);
    const p = this._peaks;
    const dur = p?.duration || this.duration;
    if (!p || !p.peaks || !p.peaks.length || !dur) return;
    const v = this._viewNow();
    const per = p.peaks.length / dur;
    const cs = getComputedStyle(this);
    const waveColor = cs.getPropertyValue("--laceleaf-wave").trim() || "#9aa7b4";
    const playedColor = cs.getPropertyValue("--laceleaf-wave-played").trim();
    this._hasPlayedWave = Boolean(playedColor);
    const splitX = playedColor ? ((this.time - v.t0) / (v.t1 - v.t0)) * W : -1;
    const mid = H / 2;
    g.fillStyle = waveColor;
    for (let x = 0; x < W; x++) {
      const a = Math.floor((v.t0 + ((v.t1 - v.t0) * x) / W) * per);
      const b = Math.max(a + 1, Math.floor((v.t0 + ((v.t1 - v.t0) * (x + 1)) / W) * per));
      let peak = 0;
      for (let i = a; i < b && i < p.peaks.length; i++) if (p.peaks[i] > peak) peak = p.peaks[i];
      const h = peak * (H - 2);
      if (playedColor) g.fillStyle = x < splitX ? playedColor : waveColor;
      g.fillRect(x, mid - h / 2, 1, Math.max(1, h));
    }
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-player")) {
  customElements.define("laceleaf-player", LaceleafPlayer);
}
