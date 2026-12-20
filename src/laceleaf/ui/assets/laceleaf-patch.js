/**
 * Client-side `laceleaf-patch@1` helpers: patch validation/normalization, gzip+base64url
 * `#patch=` share links, peer patch comparison, file/URL reading, and IndexedDB draft storage.
 *
 * Pure browser + Node 22 ES module with zero external dependencies.
 */

export const PATCH_FORMAT = "laceleaf-patch@1";
export const REVIEW_VERDICTS = Object.freeze(["correct", "incorrect", "uncertain", "cleared"]);

const VERDICT_SET = new Set(REVIEW_VERDICTS);
const KNOWN_TOP_KEYS = new Set(["format", "base_edition", "reviewer", "created_at", "reviews"]);
const DRAFT_STORE_NAME = "drafts";
const BASE64_CHUNK = 0x8000;

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Validate and normalize a single review entry for `laceleaf-patch@1`. */
export function normalizeReviewEntry(raw, defaultReviewer = "", fallbackTimestamp = null) {
  if (!isPlainObject(raw)) {
    throw new Error("review entry must be an object");
  }
  const { layer, target, verdict } = raw;
  if (typeof layer !== "string" || !layer.trim()) {
    throw new Error("review entry layer must be a non-empty string");
  }
  if (typeof target !== "string" || !target.trim()) {
    throw new Error("review entry target must be a non-empty string");
  }
  if (typeof verdict !== "string" || !VERDICT_SET.has(verdict)) {
    throw new Error(
      `invalid review verdict ${JSON.stringify(verdict)}; expected one of ${REVIEW_VERDICTS.join(", ")}`,
    );
  }
  const aspect = raw.aspect == null ? "" : raw.aspect;
  if (typeof aspect !== "string") {
    throw new Error("review entry aspect must be a string");
  }
  const note = raw.note == null ? "" : raw.note;
  if (typeof note !== "string") {
    throw new Error("review entry note must be a string");
  }
  let reviewer;
  if (raw.reviewer === undefined || raw.reviewer === null || raw.reviewer === "") {
    reviewer = defaultReviewer;
  } else if (typeof raw.reviewer === "string") {
    reviewer = raw.reviewer;
  } else {
    throw new Error("review entry reviewer must be a string");
  }
  const sample = raw.sample === undefined || raw.sample === null ? null : raw.sample;
  if (sample !== null && typeof sample !== "string") {
    throw new Error("review entry sample must be a string or null");
  }
  let reviewedAt;
  if (raw.reviewed_at === undefined || raw.reviewed_at === null || raw.reviewed_at === "") {
    reviewedAt = fallbackTimestamp || new Date().toISOString();
  } else if (typeof raw.reviewed_at === "string") {
    reviewedAt = raw.reviewed_at;
  } else {
    throw new Error("review entry reviewed_at must be an ISO-8601 string");
  }
  return {
    layer,
    target,
    verdict,
    aspect,
    note,
    reviewer,
    sample,
    reviewed_at: reviewedAt,
  };
}

/** Validate and normalize a `laceleaf-patch@1` payload, preserving unknown future top-level keys. */
export function normalizePatch(raw) {
  if (!isPlainObject(raw)) {
    throw new Error("patch must be a JSON object");
  }
  if (raw.format !== PATCH_FORMAT) {
    throw new Error(`unsupported patch format: expected ${JSON.stringify(PATCH_FORMAT)}, got ${JSON.stringify(raw.format)}`);
  }
  const baseEdition = raw.base_edition === undefined || raw.base_edition === null ? null : raw.base_edition;
  if (baseEdition !== null && typeof baseEdition !== "string") {
    throw new Error("patch base_edition must be a string or null");
  }
  const reviewer = raw.reviewer === undefined || raw.reviewer === null ? "" : raw.reviewer;
  if (typeof reviewer !== "string") {
    throw new Error("patch reviewer must be a string");
  }
  let createdAt;
  if (raw.created_at === undefined || raw.created_at === null || raw.created_at === "") {
    createdAt = new Date().toISOString();
  } else if (typeof raw.created_at === "string") {
    createdAt = raw.created_at;
  } else {
    throw new Error("patch created_at must be an ISO-8601 string");
  }
  if (raw.reviews !== undefined && !Array.isArray(raw.reviews)) {
    throw new Error("patch reviews must be an array");
  }
  const reviews = (raw.reviews || []).map((entry) => normalizeReviewEntry(entry, reviewer, createdAt));
  const normalized = {
    format: PATCH_FORMAT,
    base_edition: baseEdition,
    reviewer,
    created_at: createdAt,
    reviews,
  };
  for (const [key, value] of Object.entries(raw)) {
    if (!KNOWN_TOP_KEYS.has(key)) {
      normalized[key] = value;
    }
  }
  return normalized;
}

function bytesToBase64Url(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += BASE64_CHUNK) {
    const slice = bytes.subarray(i, i + BASE64_CHUNK);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlToBytes(text) {
  const cleaned = String(text).trim();
  if (!cleaned || !/^[A-Za-z0-9_-]+$/.test(cleaned) || cleaned.length % 4 === 1) {
    throw new Error("invalid base64url patch payload");
  }
  const padded = cleaned.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (cleaned.length % 4)) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

async function transformBytes(bytes, stream) {
  const writer = stream.writable.getWriter();
  const reader = stream.readable.getReader();
  const readAll = (async () => {
    const chunks = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      total += value.byteLength;
    }
    const out = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  })();
  const writeAll = (async () => {
    await writer.write(bytes);
    await writer.close();
  })();
  const [result] = await Promise.all([readAll, writeAll]);
  return result;
}

async function gzipCompress(bytes) {
  if (typeof CompressionStream === "undefined") {
    throw new Error("CompressionStream is not available in this runtime");
  }
  return transformBytes(bytes, new CompressionStream("gzip"));
}

async function gzipDecompress(bytes) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream is not available in this runtime");
  }
  return transformBytes(bytes, new DecompressionStream("gzip"));
}

function extractPatchPayload(input) {
  if (typeof input !== "string" || !input.trim()) {
    throw new Error("patch URL or payload must be a non-empty string");
  }
  const text = input.trim();
  const hashIndex = text.indexOf("#");
  if (hashIndex >= 0) {
    const fragment = text.slice(hashIndex + 1);
    const params = new URLSearchParams(fragment);
    const payload = params.get("patch");
    if (!payload) {
      throw new Error("URL fragment does not contain a patch= parameter");
    }
    return payload;
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(text)) {
    throw new Error("URL does not contain a #patch= fragment");
  }
  if (text.startsWith("patch=") || text.includes("&patch=")) {
    const params = new URLSearchParams(text);
    const payload = params.get("patch");
    if (!payload) {
      throw new Error("patch parameter is empty");
    }
    return payload;
  }
  return text;
}

/** Gzip-compress a `laceleaf-patch@1` object into `#patch=<b64url>` (or `${baseUrl}#patch=<b64url>`). */
export async function encodePatchUrl(patch, { baseUrl = null } = {}) {
  const normalized = normalizePatch(patch);
  const bytes = new TextEncoder().encode(JSON.stringify(normalized));
  const compressed = await gzipCompress(bytes);
  const encoded = bytesToBase64Url(compressed);
  if (baseUrl != null && String(baseUrl) !== "") {
    const cleanBase = String(baseUrl).split("#")[0];
    return `${cleanBase}#patch=${encoded}`;
  }
  return `#patch=${encoded}`;
}

/** Decode a `#patch=...` URL, hash, `patch=...` string, or bare base64url payload into a normalized patch. */
export async function decodePatchUrl(hashOrUrl) {
  const payload = extractPatchPayload(hashOrUrl);
  const compressed = base64UrlToBytes(payload);
  let rawBytes;
  try {
    rawBytes = await gzipDecompress(compressed);
  } catch (err) {
    throw new Error(`failed to decompress patch payload: ${err?.message || err}`);
  }
  let parsed;
  try {
    parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(rawBytes));
  } catch (err) {
    throw new Error(`failed to parse patch JSON: ${err?.message || err}`);
  }
  return normalizePatch(parsed);
}

/**
 * Collapse review entries to the latest entry per `(layer, target, aspect, reviewer)`,
 * preserving `"cleared"` entries so cleared verdicts propagate cleanly on export/apply.
 */
export function collapseLatestReviews(entries) {
  if (!Array.isArray(entries)) {
    throw new Error("review entries must be an array");
  }
  const latest = new Map();
  for (const entry of entries) {
    const key = JSON.stringify([entry.layer, entry.target, entry.aspect ?? "", entry.reviewer ?? ""]);
    if (latest.has(key)) latest.delete(key);
    latest.set(key, { ...entry });
  }
  return [...latest.values()];
}

function collapseActiveByTarget(patch) {
  const map = new Map();
  for (const entry of patch.reviews) {
    const key = JSON.stringify([entry.layer, entry.target, entry.aspect]);
    map.set(key, entry);
  }
  for (const [key, entry] of map.entries()) {
    if (entry.verdict === "cleared") {
      map.delete(key);
    }
  }
  return map;
}

function compareKeyTuples(a, b) {
  for (let i = 0; i < 3; i++) {
    if (a[i] < b[i]) return -1;
    if (a[i] > b[i]) return 1;
  }
  return 0;
}

/**
 * Compare two `laceleaf-patch@1` patches after collapsing each to the latest active verdict per
 * `(layer, target, aspect)` key.
 */
export function comparePatches(mine, theirs) {
  const normMine = normalizePatch(mine);
  const normTheirs = normalizePatch(theirs);
  const mineMap = collapseActiveByTarget(normMine);
  const theirsMap = collapseActiveByTarget(normTheirs);
  const keys = [...new Set([...mineMap.keys(), ...theirsMap.keys()])]
    .map((k) => ({ key: k, tuple: JSON.parse(k) }))
    .sort((a, b) => compareKeyTuples(a.tuple, b.tuple));

  const agree = [];
  const disagree = [];
  const only_mine = [];
  const only_theirs = [];

  for (const { key, tuple } of keys) {
    const [layer, target, aspect] = tuple;
    const m = mineMap.get(key) ?? null;
    const t = theirsMap.get(key) ?? null;
    if (m && t) {
      if (m.verdict === t.verdict) {
        agree.push({ layer, target, aspect, mine: m, theirs: t });
      } else {
        disagree.push({ layer, target, aspect, mine: m, theirs: t });
      }
    } else if (m) {
      only_mine.push({ layer, target, aspect, mine: m, theirs: null });
    } else if (t) {
      only_theirs.push({ layer, target, aspect, mine: null, theirs: t });
    }
  }

  return {
    agree,
    disagree,
    only_mine,
    only_theirs,
    summary: {
      agree: agree.length,
      disagree: disagree.length,
      only_mine: only_mine.length,
      only_theirs: only_theirs.length,
      total: agree.length + disagree.length + only_mine.length + only_theirs.length,
    },
  };
}

/** Read a normalized `laceleaf-patch@1` object from a browser File/Blob, JSON string, `#patch=` URL/hash, or object. */
export async function readPatchFromFile(fileOrText) {
  if (fileOrText == null) {
    throw new Error("patch source is required");
  }
  if (typeof fileOrText === "object") {
    if (typeof fileOrText.text === "function") {
      return readPatchFromFile(await fileOrText.text());
    }
    return normalizePatch(fileOrText);
  }
  if (typeof fileOrText !== "string") {
    throw new Error("patch source must be a patch object, File/Blob, JSON string, or #patch= URL");
  }
  const trimmed = fileOrText.trim();
  if (!trimmed) {
    throw new Error("patch text is empty");
  }
  if (trimmed.startsWith("{")) {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(`failed to parse patch JSON: ${err?.message || err}`);
    }
    return normalizePatch(parsed);
  }
  return decodePatchUrl(trimmed);
}

function cloneReviews(list) {
  return Array.isArray(list) ? list.map((entry) => ({ ...entry })) : [];
}

function createAdapterStore(adapter) {
  let queue = Promise.resolve();
  const serialize = (fn) => {
    const job = queue.then(fn);
    queue = job.catch(() => {});
    return job;
  };
  return {
    load(editionId) {
      const key = String(editionId);
      return serialize(async () => cloneReviews(await adapter.get(key)));
    },
    append(editionId, entry) {
      const key = String(editionId);
      const copy = { ...entry };
      return serialize(async () => {
        const current = cloneReviews(await adapter.get(key));
        current.push(copy);
        await adapter.set(key, current);
        return cloneReviews(current);
      });
    },
    clear(editionId) {
      const key = String(editionId);
      return serialize(async () => {
        await adapter.delete(key);
      });
    },
  };
}

function createIndexedDbStore(dbName) {
  let dbPromise = null;
  function openDb() {
    if (!dbPromise) {
      dbPromise = new Promise((resolve, reject) => {
        const req = indexedDB.open(dbName, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(DRAFT_STORE_NAME)) {
            db.createObjectStore(DRAFT_STORE_NAME);
          }
        };
        req.onsuccess = () => {
          const db = req.result;
          db.onversionchange = () => {
            db.close();
            dbPromise = null;
          };
          resolve(db);
        };
        req.onerror = () => reject(req.error || new Error(`failed to open IndexedDB ${dbName}`));
      });
      dbPromise.catch(() => {
        dbPromise = null;
      });
    }
    return dbPromise;
  }

  return {
    async load(editionId) {
      const db = await openDb();
      const key = String(editionId);
      return new Promise((resolve, reject) => {
        const tx = db.transaction(DRAFT_STORE_NAME, "readonly");
        const req = tx.objectStore(DRAFT_STORE_NAME).get(key);
        req.onsuccess = () => resolve(cloneReviews(req.result));
        req.onerror = () => reject(req.error || new Error("failed to read draft reviews"));
      });
    },
    async append(editionId, entry) {
      const db = await openDb();
      const key = String(editionId);
      const copy = { ...entry };
      return new Promise((resolve, reject) => {
        const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
        const store = tx.objectStore(DRAFT_STORE_NAME);
        const getReq = store.get(key);
        let next = null;
        getReq.onsuccess = () => {
          next = cloneReviews(getReq.result);
          next.push(copy);
          store.put(next, key);
        };
        getReq.onerror = () => reject(getReq.error || new Error("failed to read draft reviews"));
        tx.oncomplete = () => resolve(cloneReviews(next));
        tx.onerror = () => reject(tx.error || new Error("failed to save draft review"));
        tx.onabort = () => reject(tx.error || new Error("draft review transaction aborted"));
      });
    },
    async clear(editionId) {
      const db = await openDb();
      const key = String(editionId);
      return new Promise((resolve, reject) => {
        const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
        tx.objectStore(DRAFT_STORE_NAME).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error || new Error("failed to clear draft reviews"));
        tx.onabort = () => reject(tx.error || new Error("clear draft transaction aborted"));
      });
    },
  };
}

/**
 * Create a draft review store keyed by `base_edition`.
 * Uses IndexedDB in browsers unless `storage: "memory"` or a custom `{ get, set, delete }` adapter is passed.
 */
export function createDraftStore({ dbName = "laceleaf-drafts", storage = null } = {}) {
  if (storage === "memory" || (storage == null && typeof indexedDB === "undefined")) {
    return createAdapterStore(new Map());
  }
  if (storage != null) {
    if (
      typeof storage.get !== "function"
      || typeof storage.set !== "function"
      || typeof storage.delete !== "function"
    ) {
      throw new Error("custom draft storage must implement get(key), set(key, value), and delete(key)");
    }
    return createAdapterStore(storage);
  }
  return createIndexedDbStore(dbName);
}
