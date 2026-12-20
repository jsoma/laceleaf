/**
 * Client-side `laceleaf-patch@2` helpers: patch validation/normalization, table edit collapsing,
 * gzip+base64url `#patch=` share links, peer patch comparison, file/URL reading, and IndexedDB draft storage.
 *
 * Pure browser + Node 22 ES module with zero external dependencies.
 */

export const PATCH_FORMAT = "laceleaf-patch@2";
export const REVIEW_VERDICTS = Object.freeze(["correct", "incorrect", "uncertain", "cleared"]);

const VERDICT_SET = new Set(REVIEW_VERDICTS);
const KNOWN_TOP_KEYS = new Set(["format", "base_edition", "reviewer", "created_at", "edits", "reviews"]);
const KNOWN_REVIEW_KEYS = new Set([
  "layer",
  "target",
  "verdict",
  "aspect",
  "note",
  "reviewer",
  "sample",
  "reviewed_at",
  "expected_results_sig",
]);
const KNOWN_EDIT_KEYS = new Set([
  "table",
  "key",
  "rows",
  "partial",
  "delete_keys",
  "expected_unit_refs",
  "reviewer",
  "edited_at",
]);
const DRAFT_STORE_NAME = "drafts";
const BASE64_CHUNK = 0x8000;
const EDITS_PREFIX = "edits:";
const LOCATION_PREFIX = "meta:url:";
const EDITIONS_META_KEY = "meta:editions";

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isKeyScalar(value) {
  return (
    typeof value === "string"
    || typeof value === "boolean"
    || (typeof value === "number" && Number.isFinite(value))
  );
}

function cloneValue(value) {
  if (typeof structuredClone === "function") {
    return structuredClone(value);
  }
  return JSON.parse(JSON.stringify(value));
}

function normalizeKeyColumns(rawKey, context = "edit entry") {
  let cols;
  if (typeof rawKey === "string") {
    cols = [rawKey];
  } else if (Array.isArray(rawKey)) {
    cols = [...rawKey];
  } else {
    throw new Error(`${context} key must be a non-empty string or array of non-empty strings`);
  }
  if (cols.length === 0) {
    throw new Error(`${context} key must be non-empty`);
  }
  const seen = new Set();
  for (const col of cols) {
    if (typeof col !== "string" || !col.trim()) {
      throw new Error(`${context} key columns must be non-empty strings`);
    }
    if (seen.has(col)) {
      throw new Error(`${context} key contains duplicate column ${JSON.stringify(col)}`);
    }
    seen.add(col);
  }
  return cols;
}

function normalizeKeyValue(rawKeyValue, keyCols, context = "key") {
  if (keyCols.length === 1) {
    if (!isKeyScalar(rawKeyValue)) {
      throw new Error(`${context} for single key ${JSON.stringify(keyCols[0])} must be a non-null scalar`);
    }
    return rawKeyValue;
  }
  if (!Array.isArray(rawKeyValue) || rawKeyValue.length !== keyCols.length) {
    throw new Error(`${context} for composite key ${JSON.stringify(keyCols)} must be a ${keyCols.length}-element array`);
  }
  for (const part of rawKeyValue) {
    if (!isKeyScalar(part)) {
      throw new Error(`${context} elements for composite key ${JSON.stringify(keyCols)} must be non-null scalars`);
    }
  }
  return [...rawKeyValue];
}

function extractRowKeyValue(row, keyCols) {
  if (keyCols.length === 1) {
    const val = row[keyCols[0]];
    if (!isKeyScalar(val)) {
      throw new Error(`edit row is missing valid scalar key column ${JSON.stringify(keyCols[0])}`);
    }
    return val;
  }
  const out = [];
  for (const col of keyCols) {
    const val = row[col];
    if (!isKeyScalar(val)) {
      throw new Error(`edit row is missing valid scalar key column ${JSON.stringify(col)}`);
    }
    out.push(val);
  }
  return out;
}

function canonicalKey(keyValue) {
  return JSON.stringify(keyValue);
}

function normalizeExpectedUnitRefs(rawExpected, keyCols) {
  if (rawExpected === undefined || rawExpected === null) {
    return null;
  }
  const pairs = [];
  if (Array.isArray(rawExpected)) {
    for (const item of rawExpected) {
      if (!Array.isArray(item) || item.length !== 2) {
        throw new Error("edit entry expected_unit_refs entries must be [key, unit_ref] pairs");
      }
      const [rawK, ref] = item;
      if (ref !== null && typeof ref !== "string") {
        throw new Error("edit entry expected_unit_refs values must be a string or null");
      }
      const normK = normalizeKeyValue(rawK, keyCols, "expected_unit_refs key");
      pairs.push([normK, ref]);
    }
  } else if (isPlainObject(rawExpected)) {
    for (const [kStr, ref] of Object.entries(rawExpected)) {
      if (ref !== null && typeof ref !== "string") {
        throw new Error("edit entry expected_unit_refs values must be a string or null");
      }
      let rawK = kStr;
      if (keyCols.length > 1) {
        try {
          rawK = JSON.parse(kStr);
        } catch {
          throw new Error(
            `composite key ${JSON.stringify(kStr)} in expected_unit_refs object must be a JSON-encoded ${keyCols.length}-element array`,
          );
        }
      }
      const normK = normalizeKeyValue(rawK, keyCols, "expected_unit_refs key");
      pairs.push([normK, ref]);
    }
  } else {
    throw new Error("edit entry expected_unit_refs must be null, an array of [key, unit_ref] pairs, or an object");
  }

  const seen = new Set();
  for (const [k] of pairs) {
    const sig = canonicalKey(k);
    if (seen.has(sig)) {
      throw new Error(`duplicate key in expected_unit_refs: ${sig}`);
    }
    seen.add(sig);
  }
  return pairs;
}

/** Validate and normalize a single review entry for `laceleaf-patch@2`, preserving unknown keys. */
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
  const aspect = raw.aspect === undefined || raw.aspect === null ? "" : raw.aspect;
  if (typeof aspect !== "string") {
    throw new Error("review entry aspect must be a string");
  }
  const note = raw.note === undefined || raw.note === null ? "" : raw.note;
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
  let expectedResultsSig;
  if (raw.expected_results_sig === undefined || raw.expected_results_sig === null) {
    expectedResultsSig = null;
  } else if (typeof raw.expected_results_sig === "string") {
    expectedResultsSig = raw.expected_results_sig;
  } else {
    throw new Error("review entry expected_results_sig must be a string or null");
  }

  const normalized = {
    layer,
    target,
    verdict,
    aspect,
    note,
    reviewer,
    sample,
    reviewed_at: reviewedAt,
    expected_results_sig: expectedResultsSig,
  };
  for (const [key, value] of Object.entries(raw)) {
    if (!KNOWN_REVIEW_KEYS.has(key)) {
      normalized[key] = cloneValue(value);
    }
  }
  return normalized;
}

/** Validate and normalize a single table edit entry for `laceleaf-patch@2`, preserving unknown keys. */
export function normalizeEditEntry(raw, defaultReviewer = "", fallbackTimestamp = null) {
  if (!isPlainObject(raw)) {
    throw new Error("edit entry must be an object");
  }
  const { table } = raw;
  if (typeof table !== "string" || !table.trim()) {
    throw new Error("edit entry table must be a non-empty string");
  }
  const key = normalizeKeyColumns(raw.key, "edit entry");

  if (raw.rows !== undefined && !Array.isArray(raw.rows)) {
    throw new Error("edit entry rows must be an array of objects");
  }
  const rows = [];
  for (const row of raw.rows || []) {
    if (!isPlainObject(row)) {
      throw new Error("edit entry rows must contain plain objects");
    }
    extractRowKeyValue(row, key);
    rows.push(cloneValue(row));
  }

  const partial = raw.partial === undefined ? false : raw.partial;
  if (typeof partial !== "boolean") {
    throw new Error("edit entry partial must be a boolean");
  }

  if (raw.delete_keys !== undefined && !Array.isArray(raw.delete_keys)) {
    throw new Error("edit entry delete_keys must be an array");
  }
  const deleteKeys = (raw.delete_keys || []).map((dk) => normalizeKeyValue(dk, key, "delete_keys entry"));

  if (rows.length === 0 && deleteKeys.length === 0) {
    throw new Error("edit entry must have non-empty rows or non-empty delete_keys");
  }

  const expectedUnitRefs = normalizeExpectedUnitRefs(raw.expected_unit_refs, key);

  let reviewer;
  if (raw.reviewer === undefined || raw.reviewer === null || raw.reviewer === "") {
    reviewer = defaultReviewer;
  } else if (typeof raw.reviewer === "string") {
    reviewer = raw.reviewer;
  } else {
    throw new Error("edit entry reviewer must be a string");
  }

  let editedAt;
  if (raw.edited_at === undefined || raw.edited_at === null || raw.edited_at === "") {
    editedAt = fallbackTimestamp || new Date().toISOString();
  } else if (typeof raw.edited_at === "string") {
    editedAt = raw.edited_at;
  } else {
    throw new Error("edit entry edited_at must be an ISO-8601 string");
  }

  const normalized = {
    table,
    key,
    rows,
    partial,
    delete_keys: deleteKeys,
    expected_unit_refs: expectedUnitRefs,
    reviewer,
    edited_at: editedAt,
  };
  for (const [extraKey, value] of Object.entries(raw)) {
    if (!KNOWN_EDIT_KEYS.has(extraKey)) {
      normalized[extraKey] = cloneValue(value);
    }
  }
  return normalized;
}

/** Validate and normalize a `laceleaf-patch@2` payload, preserving unknown top-level and per-entry keys. */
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
  if (raw.edits !== undefined && !Array.isArray(raw.edits)) {
    throw new Error("patch edits must be an array");
  }
  if (raw.reviews !== undefined && !Array.isArray(raw.reviews)) {
    throw new Error("patch reviews must be an array");
  }
  const edits = (raw.edits || []).map((entry) => normalizeEditEntry(entry, reviewer, createdAt));
  const reviews = (raw.reviews || []).map((entry) => normalizeReviewEntry(entry, reviewer, createdAt));
  const normalized = {
    format: PATCH_FORMAT,
    base_edition: baseEdition,
    reviewer,
    created_at: createdAt,
    edits,
    reviews,
  };
  for (const [key, value] of Object.entries(raw)) {
    if (!KNOWN_TOP_KEYS.has(key)) {
      normalized[key] = cloneValue(value);
    }
  }
  return normalized;
}

/**
 * Collapse an ordered log of local edit operations into minimal net edit entries per table
 * (ordered by latest `edited_at`), preserving the first-captured published `base_unit_refs` / `expected_unit_refs`.
 */
export function collapseTableEdits(editEntries) {
  if (!Array.isArray(editEntries)) {
    throw new Error("edit entries must be an array");
  }
  const tables = new Map();
  let seq = 0;

  for (const rawOp of editEntries) {
    if (!isPlainObject(rawOp)) {
      throw new Error("edit entry must be an object");
    }
    const table = rawOp.table;
    if (typeof table !== "string" || !table.trim()) {
      throw new Error("edit entry table must be a non-empty string");
    }
    const keyCols = normalizeKeyColumns(rawOp.key, "edit entry");
    const partial = rawOp.partial === undefined ? false : rawOp.partial;
    if (typeof partial !== "boolean") {
      throw new Error("edit entry partial must be a boolean");
    }
    const rows = Array.isArray(rawOp.rows) ? rawOp.rows : [];
    const deleteKeys = Array.isArray(rawOp.delete_keys) ? rawOp.delete_keys : [];
    const rawRefs = rawOp.base_unit_refs !== undefined ? rawOp.base_unit_refs : rawOp.expected_unit_refs;
    const normRefs = normalizeExpectedUnitRefs(rawRefs, keyCols);
    const opRefs = new Map();
    if (normRefs) {
      for (const [k, ref] of normRefs) {
        opRefs.set(canonicalKey(k), ref);
      }
    }

    let state = tables.get(table);
    if (!state) {
      state = {
        table,
        keyCols,
        byKey: new Map(),
        reviewer: "",
        editedAt: "",
        lastOrder: 0,
      };
      tables.set(table, state);
    } else if (
      state.keyCols.length !== keyCols.length
      || state.keyCols.some((c, i) => c !== keyCols[i])
    ) {
      throw new Error(
        `conflicting key columns for table ${JSON.stringify(table)}: ${JSON.stringify(state.keyCols)} vs ${JSON.stringify(keyCols)}`,
      );
    }

    if (typeof rawOp.reviewer === "string" && rawOp.reviewer !== "") {
      state.reviewer = rawOp.reviewer;
    } else if (state.reviewer === "" && typeof rawOp.reviewer === "string") {
      state.reviewer = rawOp.reviewer;
    }
    if (typeof rawOp.edited_at === "string" && rawOp.edited_at !== "") {
      if (!state.editedAt || rawOp.edited_at >= state.editedAt) {
        state.editedAt = rawOp.edited_at;
      }
    }
    state.lastOrder = ++seq;

    for (const rawRow of rows) {
      if (!isPlainObject(rawRow)) {
        throw new Error("edit entry rows must contain plain objects");
      }
      const keyValue = extractRowKeyValue(rawRow, keyCols);
      const ck = canonicalKey(keyValue);
      const prev = state.byKey.get(ck);
      const rowCopy = cloneValue(rawRow);
      if (!prev) {
        const hasBase = opRefs.has(ck);
        state.byKey.set(ck, {
          keyValue,
          hasBaseUnitRef: hasBase,
          baseUnitRef: hasBase ? opRefs.get(ck) : null,
          kind: "upsert",
          partial,
          row: rowCopy,
        });
      } else {
        if (!prev.hasBaseUnitRef && opRefs.has(ck)) {
          prev.hasBaseUnitRef = true;
          prev.baseUnitRef = opRefs.get(ck);
        }
        if (prev.kind === "delete") {
          // Existing published key deleted then re-inserted -> net full upsert
          prev.kind = "upsert";
          prev.partial = false;
          prev.row = rowCopy;
        } else if (partial && prev.partial) {
          prev.row = { ...prev.row, ...rowCopy };
          prev.partial = true;
        } else if (partial && !prev.partial) {
          prev.row = { ...prev.row, ...rowCopy };
          prev.partial = false;
        } else {
          prev.row = rowCopy;
          prev.partial = false;
        }
      }
    }

    for (const rawDk of deleteKeys) {
      const keyValue = normalizeKeyValue(rawDk, keyCols, "delete_keys entry");
      const ck = canonicalKey(keyValue);
      const prev = state.byKey.get(ck);
      if (prev) {
        if (!prev.hasBaseUnitRef && opRefs.has(ck)) {
          prev.hasBaseUnitRef = true;
          prev.baseUnitRef = opRefs.get(ck);
        }
        if (prev.hasBaseUnitRef && prev.baseUnitRef === null) {
          // Newly inserted key later deleted -> net no-op
          state.byKey.delete(ck);
        } else {
          prev.kind = "delete";
          prev.partial = false;
          prev.row = null;
        }
      } else {
        const hasBase = opRefs.has(ck);
        const baseRef = hasBase ? opRefs.get(ck) : null;
        if (hasBase && baseRef === null) {
          // Deleting a key known not to exist in base is a net no-op
          continue;
        }
        state.byKey.set(ck, {
          keyValue,
          hasBaseUnitRef: hasBase,
          baseUnitRef: baseRef,
          kind: "delete",
          partial: false,
          row: null,
        });
      }
    }
  }

  const orderedTables = [...tables.values()]
    .filter((t) => t.byKey.size > 0)
    .sort((a, b) => {
      if (a.editedAt && b.editedAt && a.editedAt !== b.editedAt) {
        return a.editedAt < b.editedAt ? -1 : 1;
      }
      return a.lastOrder - b.lastOrder;
    });

  const result = [];
  for (const t of orderedTables) {
    const fullUpserts = [];
    const partialUpserts = [];
    const deletes = [];
    for (const item of t.byKey.values()) {
      if (item.kind === "delete") {
        deletes.push(item);
      } else if (item.partial) {
        partialUpserts.push(item);
      } else {
        fullUpserts.push(item);
      }
    }

    const buildExpected = (items) => {
      const pairs = [];
      for (const item of items) {
        if (item.hasBaseUnitRef) {
          pairs.push([cloneValue(item.keyValue), item.baseUnitRef]);
        }
      }
      return pairs.length > 0 ? pairs : null;
    };

    const editedAt = t.editedAt || new Date().toISOString();
    if (partialUpserts.length === 0) {
      result.push({
        table: t.table,
        key: [...t.keyCols],
        rows: fullUpserts.map((item) => cloneValue(item.row)),
        partial: false,
        delete_keys: deletes.map((item) => cloneValue(item.keyValue)),
        expected_unit_refs: buildExpected([...fullUpserts, ...deletes]),
        reviewer: t.reviewer,
        edited_at: editedAt,
      });
    } else if (fullUpserts.length === 0) {
      result.push({
        table: t.table,
        key: [...t.keyCols],
        rows: partialUpserts.map((item) => cloneValue(item.row)),
        partial: true,
        delete_keys: deletes.map((item) => cloneValue(item.keyValue)),
        expected_unit_refs: buildExpected([...partialUpserts, ...deletes]),
        reviewer: t.reviewer,
        edited_at: editedAt,
      });
    } else {
      result.push({
        table: t.table,
        key: [...t.keyCols],
        rows: fullUpserts.map((item) => cloneValue(item.row)),
        partial: false,
        delete_keys: deletes.map((item) => cloneValue(item.keyValue)),
        expected_unit_refs: buildExpected([...fullUpserts, ...deletes]),
        reviewer: t.reviewer,
        edited_at: editedAt,
      });
      result.push({
        table: t.table,
        key: [...t.keyCols],
        rows: partialUpserts.map((item) => cloneValue(item.row)),
        partial: true,
        delete_keys: [],
        expected_unit_refs: buildExpected(partialUpserts),
        reviewer: t.reviewer,
        edited_at: editedAt,
      });
    }
  }
  return result;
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

/** Gzip-compress a `laceleaf-patch@2` object into `#patch=<b64url>` (or `${baseUrl}#patch=<b64url>`). */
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
    latest.set(key, cloneValue(entry));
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
 * Compare two `laceleaf-patch@2` patches after collapsing each to the latest active verdict per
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

/** Read a normalized `laceleaf-patch@2` object from a browser File/Blob, JSON string, `#patch=` URL/hash, or object. */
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

function cloneList(list) {
  return Array.isArray(list) ? list.map((entry) => cloneValue(entry)) : [];
}

function uniqueStrings(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  const seen = new Set();
  for (const item of list) {
    if (typeof item === "string" && item !== "" && !seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}

function createAdapterStore(adapter) {
  let queue = Promise.resolve();
  const serialize = (fn) => {
    const job = queue.then(fn);
    queue = job.catch(() => {});
    return job;
  };

  async function trackEdition(editionId) {
    const ed = String(editionId);
    const current = uniqueStrings(await adapter.get(EDITIONS_META_KEY));
    if (!current.includes(ed)) {
      current.push(ed);
      await adapter.set(EDITIONS_META_KEY, current);
    }
  }

  return {
    load(editionId) {
      const key = String(editionId);
      return serialize(async () => cloneList(await adapter.get(key)));
    },
    append(editionId, entry) {
      const key = String(editionId);
      const copy = cloneValue(entry);
      return serialize(async () => {
        const current = cloneList(await adapter.get(key));
        current.push(copy);
        await adapter.set(key, current);
        await trackEdition(key);
        return cloneList(current);
      });
    },
    clear(editionId) {
      const key = String(editionId);
      return serialize(async () => {
        await adapter.delete(key);
      });
    },
    loadEdits(editionId) {
      const key = `${EDITS_PREFIX}${String(editionId)}`;
      return serialize(async () => cloneList(await adapter.get(key)));
    },
    appendEdit(editionId, entry) {
      const ed = String(editionId);
      const key = `${EDITS_PREFIX}${ed}`;
      const copy = cloneValue(entry);
      return serialize(async () => {
        const current = cloneList(await adapter.get(key));
        current.push(copy);
        await adapter.set(key, current);
        await trackEdition(ed);
        return cloneList(current);
      });
    },
    clearEdits(editionId) {
      const key = `${EDITS_PREFIX}${String(editionId)}`;
      return serialize(async () => {
        await adapter.delete(key);
      });
    },
    recordLocation(locationKey, editionId) {
      const locKey = `${LOCATION_PREFIX}${String(locationKey)}`;
      const ed = String(editionId);
      return serialize(async () => {
        const current = uniqueStrings(await adapter.get(locKey));
        if (!current.includes(ed)) {
          current.push(ed);
          await adapter.set(locKey, current);
        }
        await trackEdition(ed);
        return [...current];
      });
    },
    listEditions(locationKey = null) {
      return serialize(async () => {
        if (locationKey != null && String(locationKey) !== "") {
          return uniqueStrings(await adapter.get(`${LOCATION_PREFIX}${String(locationKey)}`));
        }
        return uniqueStrings(await adapter.get(EDITIONS_META_KEY));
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

  async function idbGet(key) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(DRAFT_STORE_NAME, "readonly");
      const req = tx.objectStore(DRAFT_STORE_NAME).get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("failed to read draft store"));
    });
  }

  async function idbDelete(key) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
      tx.objectStore(DRAFT_STORE_NAME).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("failed to delete from draft store"));
      tx.onabort = () => reject(tx.error || new Error("delete draft transaction aborted"));
    });
  }

  async function idbAppendWithEdition(key, ed, copy) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
      const store = tx.objectStore(DRAFT_STORE_NAME);
      const getReq = store.get(key);
      const edReq = store.get(EDITIONS_META_KEY);
      let next = null;
      getReq.onsuccess = () => {
        next = cloneList(getReq.result);
        next.push(copy);
        store.put(next, key);
      };
      edReq.onsuccess = () => {
        const editions = uniqueStrings(edReq.result);
        if (!editions.includes(ed)) {
          editions.push(ed);
          store.put(editions, EDITIONS_META_KEY);
        }
      };
      getReq.onerror = () => reject(getReq.error || new Error("failed to read draft list"));
      edReq.onerror = () => reject(edReq.error || new Error("failed to read draft editions"));
      tx.oncomplete = () => resolve(cloneList(next));
      tx.onerror = () => reject(tx.error || new Error("failed to save draft entry"));
      tx.onabort = () => reject(tx.error || new Error("draft write transaction aborted"));
    });
  }

  return {
    async load(editionId) {
      return cloneList(await idbGet(String(editionId)));
    },
    async append(editionId, entry) {
      const ed = String(editionId);
      return idbAppendWithEdition(ed, ed, cloneValue(entry));
    },
    async clear(editionId) {
      return idbDelete(String(editionId));
    },
    async loadEdits(editionId) {
      return cloneList(await idbGet(`${EDITS_PREFIX}${String(editionId)}`));
    },
    async appendEdit(editionId, entry) {
      const ed = String(editionId);
      return idbAppendWithEdition(`${EDITS_PREFIX}${ed}`, ed, cloneValue(entry));
    },
    async clearEdits(editionId) {
      return idbDelete(`${EDITS_PREFIX}${String(editionId)}`);
    },
    async recordLocation(locationKey, editionId) {
      const db = await openDb();
      const locKey = `${LOCATION_PREFIX}${String(locationKey)}`;
      const ed = String(editionId);
      return new Promise((resolve, reject) => {
        const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
        const store = tx.objectStore(DRAFT_STORE_NAME);
        const locReq = store.get(locKey);
        const edReq = store.get(EDITIONS_META_KEY);
        let locEditions = [];
        locReq.onsuccess = () => {
          locEditions = uniqueStrings(locReq.result);
          if (!locEditions.includes(ed)) {
            locEditions.push(ed);
            store.put(locEditions, locKey);
          }
        };
        edReq.onsuccess = () => {
          const all = uniqueStrings(edReq.result);
          if (!all.includes(ed)) {
            all.push(ed);
            store.put(all, EDITIONS_META_KEY);
          }
        };
        locReq.onerror = () => reject(locReq.error || new Error("failed to read location editions"));
        edReq.onerror = () => reject(edReq.error || new Error("failed to read draft editions"));
        tx.oncomplete = () => resolve([...locEditions]);
        tx.onerror = () => reject(tx.error || new Error("failed to record draft location"));
        tx.onabort = () => reject(tx.error || new Error("record draft location aborted"));
      });
    },
    async listEditions(locationKey = null) {
      if (locationKey != null && String(locationKey) !== "") {
        return uniqueStrings(await idbGet(`${LOCATION_PREFIX}${String(locationKey)}`));
      }
      return uniqueStrings(await idbGet(EDITIONS_META_KEY));
    },
  };
}

/**
 * Create a draft review & edit store keyed by `base_edition`.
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
