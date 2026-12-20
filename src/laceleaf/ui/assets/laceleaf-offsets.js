/**
 * Offset conversion between Python code points (what laceleaf reports in `match_spans`, `snippet_start` and
 * TextSpan `location.start/end`) and JavaScript UTF-16 code units (what `String.prototype.slice` uses).
 *
 * The two only differ after a character outside the Basic Multilingual Plane (most emoji, astral CJK such as
 * U+2000B), which Python counts as one and JavaScript as two. A lone surrogate counts as one in both.
 * Offsets past either end clamp to the string. A UTF-16 offset that falls inside a surrogate pair maps to the
 * code point that pair encodes.
 */

const SURROGATE = /[\uD800-\uDFFF]/;
const CACHE_SIZE = 4;
const cache = [];

function tablesFor(text) {
  for (let i = 0; i < cache.length; i += 1) {
    if (cache[i].text === text) {
      return cache[i];
    }
  }
  const entry = buildTables(text);
  cache.unshift(entry);
  if (cache.length > CACHE_SIZE) {
    cache.length = CACHE_SIZE;
  }
  return entry;
}

function buildTables(text) {
  const len = text.length;
  if (!SURROGATE.test(text)) {
    return { text, cpLength: len, cpToU16: null, u16ToCp: null };
  }
  const cpToU16 = new Uint32Array(len + 1);
  const u16ToCp = new Uint32Array(len + 1);
  let cp = 0;
  let i = 0;
  while (i < len) {
    cpToU16[cp] = i;
    u16ToCp[i] = cp;
    const c = text.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < len) {
      const d = text.charCodeAt(i + 1);
      if (d >= 0xdc00 && d <= 0xdfff) {
        u16ToCp[i + 1] = cp;
        i += 2;
        cp += 1;
        continue;
      }
    }
    i += 1;
    cp += 1;
  }
  cpToU16[cp] = len;
  u16ToCp[len] = cp;
  return { text, cpLength: cp, cpToU16: cpToU16.subarray(0, cp + 1), u16ToCp };
}

function clampIndex(n, max) {
  const v = Math.trunc(Number(n));
  if (!Number.isFinite(v) || v <= 0) {
    return 0;
  }
  return v > max ? max : v;
}

function asText(text) {
  return typeof text === "string" ? text : text == null ? "" : String(text);
}

/** Number of Python code points in `text` (`len(text)` in Python). */
export function codePointLength(text) {
  return tablesFor(asText(text)).cpLength;
}

/** Python code-point offset `cp` into `text` -> JavaScript UTF-16 offset. */
export function pyToJs(text, cp) {
  const t = tablesFor(asText(text));
  const i = clampIndex(cp, t.cpLength);
  return t.cpToU16 ? t.cpToU16[i] : i;
}

/** JavaScript UTF-16 offset `u16` into `text` -> Python code-point offset. */
export function jsToPy(text, u16) {
  const t = tablesFor(asText(text));
  const i = clampIndex(u16, t.text.length);
  return t.u16ToCp ? t.u16ToCp[i] : i;
}

/**
 * `{start, end, ...}` in Python code points -> a copy with `start`/`end` in UTF-16 units, ready for
 * `text.slice(start, end)`. Returns null when `span` has no numeric start/end.
 */
export function spanToJs(text, span) {
  if (!span || typeof span !== "object" || Array.isArray(span)) {
    return null;
  }
  const start = Number(span.start);
  const end = Number(span.end);
  if (!Number.isFinite(start) || !Number.isFinite(end)) {
    return null;
  }
  return { ...span, start: pyToJs(text, start), end: pyToJs(text, end) };
}
