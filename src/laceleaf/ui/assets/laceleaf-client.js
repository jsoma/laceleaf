/**
 * `connect(source, options)`: one client for a live bucket served by `ui.handle_http` or a read-only edition written
 * by `b.publish(...)`, so a page can run the same code against either.
 *
 *     import { connect } from "/laceleaf/ui/laceleaf-client.js";
 *     const client = await connect("/laceleaf");          // live route prefix
 *     const client = await connect("./edition/");      // published folder (has a `latest` file)
 *     const { columns, rows, truncated } = await client.query('SELECT * FROM "found" WHERE page = ?', [1]);
 *
 * `connect` reads `<source>/latest`; when it names a manifest the source is a published edition, otherwise a live
 * route prefix. `options.kind` ("live" or "published") skips that request.
 *
 * Methods (all return promises): `query(sql, params, {limit})` -> `{columns, rows, truncated}`;
 * `save(table, rows, {key, partial, deleteKeys, expectedUnitRefs})` -> the route's summary (a 409 conflict resolves
 * with the summary and its `error`); `review(layer, target, verdict, {aspect, note, reviewer, sample})` ->
 * `{review_id, revision}`; `citation(ref)` -> the `/citation` JSON; `pageImage(ref, page, {dpi})` -> an
 * image URL; `fileUrl(ref)` -> a URL for the original file; `text({relation, column, unitRef, start})` ->
 * `{start, total, text}`; `pageText(ref, page)` -> page words or null. `watch(onChange)` returns a stop function.
 *
 * Published editions answer `query` with DuckDB-WASM (`options.duckdb`: module URL, jsDelivr by default) over the
 * manifest's `web.relations` (read with HTTP range requests) and `web.status_relations`, each registered where the live
 * bucket's DuckDB has it (`alice.housing.words` is `"alice__housing"."words"`; see `relationRef`). `pageImage` renders PDF pages with PDF.js
 * (`options.pdfjs`: module URL, `options.pdfjsWorker`: worker URL) as data URLs, caching the last
 * `options.renderedPages` (24). `save` and `review` reject, and `watch` does nothing.
 */

import {
  PATCH_FORMAT,
  REVIEW_VERDICTS,
  collapseLatestReviews,
  comparePatches,
  createDraftStore,
  decodePatchUrl,
  encodePatchUrl,
  normalizePatch,
  normalizeReviewEntry,
  readPatchFromFile,
} from "./laceleaf-patch.js";

const DUCKDB_URL = "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.32.0/+esm";
const PDFJS_URL = "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.2.108/build/pdf.min.mjs";
const DEFAULT_LIMIT = 500;
const DEFAULT_EXPORT_LIMIT = 50000;
const WATCH_MS = 1500;
const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp|svg|avif|tiff?)$/i;
const SQL_START_RE = /^(select|with|values|table|from)\b/i;

function baseUrl(source) {
  const here = typeof document !== "undefined" ? document.baseURI : undefined;
  const text = String(source ?? "/laceleaf");
  return new URL(text === "" ? "/" : text, here);
}

async function failure(res) {
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  const err = new Error(body?.error?.message || `request failed (${res.status})`);
  err.status = res.status;
  err.code = body?.error?.code;
  err.body = body;
  return err;
}

function failureFrom(res, body) {
  const err = new Error(body?.error?.message || `request failed (${res.status})`);
  err.status = res.status;
  err.code = body?.error?.code;
  err.body = body;
  return err;
}

async function jsonOrThrow(res) {
  if (!res.ok) throw await failure(res);
  return res.json();
}

// A page unit_ref `<entity>p<n>.<version>` names page n of the file `<entity>.<version>`.
function splitPage(unitRef) {
  const m = /^(.+:.+?)p(\d+)\.(\w+)$/.exec(unitRef);
  return m ? { fileRef: `${m[1]}.${m[3]}`, page: Number(m[2]) } : { fileRef: unitRef, page: null };
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = typeof value === "object" ? JSON.stringify(value) : String(value);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** Format `{columns, rows}` (array rows or keyed object rows) as RFC-4180 CSV text. */
export function rowsToCsv(columns, rows) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(csvCell).join(",")];
  for (const row of rows || []) {
    const cells = Array.isArray(row)
      ? row.map(csvCell)
      : cols.map((col) => csvCell(row?.[col]));
    lines.push(cells.join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

function ensureCsvFilename(filename) {
  const base = String(filename || "export.csv").trim() || "export.csv";
  return /\.csv$/i.test(base) ? base : `${base}.csv`;
}

function parseCsvTarget(sqlOrTable, table) {
  if (typeof table === "string" && table.trim()) {
    return { tableName: table.trim(), sql: null };
  }
  const trimmed = typeof sqlOrTable === "string" ? sqlOrTable.trim() : "";
  if (!trimmed) {
    throw new Error("downloadCsv requires a SQL query or table name");
  }
  const isSql = /\s/.test(trimmed) || SQL_START_RE.test(trimmed) || trimmed.startsWith("(");
  return isSql ? { tableName: null, sql: trimmed } : { tableName: trimmed, sql: null };
}

function triggerCsvDownload(csv, filename) {
  if (typeof document === "undefined" || typeof Blob === "undefined" || typeof URL?.createObjectURL !== "function") {
    return;
  }
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const href = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = href;
  link.download = filename;
  link.style.display = "none";
  (document.body || document.documentElement)?.appendChild(link);
  try {
    link.click();
  } finally {
    link.remove();
    setTimeout(() => URL.revokeObjectURL(href), 0);
  }
}

function sleep(ms, signal) {
  return new Promise((resolve) => {
    if (signal?.aborted) { resolve(); return; }
    const onAbort = () => { clearTimeout(timer); resolve(); };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, Math.max(0, ms));
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function liveClient(base) {
  const prefix = base.href.replace(/\/+$/, "");
  const post = (path, payload) => fetch(`${prefix}/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: payload,
    credentials: "same-origin",
  });
  return {
    kind: "live",
    mode: "live",
    readonly: false,
    async query(sql, params = null, { limit = DEFAULT_LIMIT } = {}) {
      return jsonOrThrow(await post("query", JSON.stringify({ sql, params, limit })));
    },
    async downloadCsv(sqlOrTable, { params = null, limit = DEFAULT_EXPORT_LIMIT, filename = "export.csv", table = null } = {}) {
      const target = parseCsvTarget(sqlOrTable, table);
      const body = target.tableName
        ? { table: target.tableName, limit, filename }
        : { sql: target.sql, params, limit, filename };
      const res = await post("export", JSON.stringify(body));
      if (!res.ok) throw await failure(res);
      const csv = await res.text();
      const cd = res.headers.get("Content-Disposition") || "";
      const m = /filename="([^"]+)"/i.exec(cd);
      const outName = m ? m[1] : ensureCsvFilename(filename);
      triggerCsvDownload(csv, outName);
      return { csv, filename: outName };
    },
    async upload(relation, files, { replace = false } = {}) {
      const form = new FormData();
      if (relation != null && String(relation).trim() !== "") {
        form.append("relation", String(relation));
      }
      if (replace) {
        form.append("replace", "true");
      }
      const list = files && typeof files[Symbol.iterator] === "function" && !(files instanceof Blob)
        ? Array.from(files)
        : (files ? [files] : []);
      for (const item of list) {
        if (typeof File !== "undefined" && item instanceof File) {
          form.append("files", item, item.name);
        } else if (typeof Blob !== "undefined" && item instanceof Blob) {
          form.append("files", item, item.name || "upload.bin");
        } else if (item && typeof Blob !== "undefined" && item.blob instanceof Blob) {
          form.append("files", item.blob, item.name || "upload.bin");
        }
      }
      const res = await fetch(`${prefix}/upload`, {
        method: "POST",
        headers: { "X-Requested-With": "laceleaf-client" },
        body: form,
        credentials: "same-origin",
      });
      return jsonOrThrow(res);
    },
    async actions() {
      return jsonOrThrow(await fetch(`${prefix}/actions`, { cache: "no-store", credentials: "same-origin" }));
    },
    async startAction(name, params = {}) {
      return jsonOrThrow(await post(`actions/${encodeURIComponent(name)}`, JSON.stringify(params ?? {})));
    },
    async job(jobId) {
      return jsonOrThrow(await fetch(`${prefix}/jobs/${encodeURIComponent(jobId)}`, {
        cache: "no-store",
        credentials: "same-origin",
      }));
    },
    async cancelJob(jobId) {
      return jsonOrThrow(await post(`jobs/${encodeURIComponent(jobId)}/cancel`, "{}"));
    },
    async runAction(name, params = {}, { onProgress, pollMs = 150, signal } = {}) {
      if (signal?.aborted) {
        const err = new Error(`action ${name} was cancelled`);
        err.code = "cancelled";
        throw err;
      }
      let current = await this.startAction(name, params);
      const jobId = current.job_id;
      let lastKey = null;
      const emit = (jobState) => {
        if (typeof onProgress !== "function" || jobState.progress == null) return;
        const key = JSON.stringify(jobState.progress);
        if (key !== lastKey) {
          lastKey = key;
          onProgress(jobState.progress, jobState);
        }
      };
      let aborted = false;
      const onAbort = () => {
        aborted = true;
        this.cancelJob(jobId).catch(() => {});
      };
      if (signal) {
        if (signal.aborted) onAbort();
        else signal.addEventListener("abort", onAbort, { once: true });
      }
      try {
        emit(current);
        while (current.status === "queued" || current.status === "running") {
          await sleep(pollMs, aborted ? undefined : signal);
          current = await this.job(jobId);
          emit(current);
        }
      } finally {
        signal?.removeEventListener("abort", onAbort);
      }
      if (current.status === "done") return current.result;
      if (current.status === "cancelled") {
        const err = new Error(`action ${name} was cancelled`);
        err.code = "cancelled";
        err.job = current;
        throw err;
      }
      const msg = typeof current.error === "string"
        ? current.error
        : (current.error?.message || `action ${name} failed`);
      const err = new Error(msg);
      err.code = "action_error";
      err.job = current;
      throw err;
    },
    async save(table, rows, { key, partial, deleteKeys, expectedUnitRefs } = {}) {
      const payload = JSON.stringify({
        rows, key, partial, delete_keys: deleteKeys, expected_unit_refs: expectedUnitRefs,
      });
      const res = await post(`tables/${encodeURIComponent(table)}/rows`, payload);
      if (res.status === 409) return res.json();
      return jsonOrThrow(res);
    },
    async review(layer, target, verdict, { aspect, note, reviewer, sample } = {}) {
      const body = { layer, target, verdict };
      if (aspect !== undefined) body.aspect = aspect;
      if (note !== undefined) body.note = note;
      if (reviewer !== undefined) body.reviewer = reviewer;
      if (sample !== undefined) body.sample = sample;
      return jsonOrThrow(await post("reviews", JSON.stringify(body)));
    },
    watch(onChange) {
      let etag = null;
      let last;
      let timer = null;
      let stopped = false;
      const tick = async () => {
        timer = null;
        if (stopped) return;
        if (typeof document === "undefined" || !document.hidden) {
          try {
            const res = await fetch(`${prefix}/revision`, {
              cache: "no-store",
              headers: etag ? { "If-None-Match": etag } : {},
            });
            if (res.status === 200) {
              etag = res.headers.get("ETag");
              const { revision } = await res.json();
              if (last !== undefined && revision !== last && !stopped) onChange(revision);
              last = revision;
            }
          } catch { /* keep polling */ }
        }
        if (!stopped) timer = setTimeout(tick, WATCH_MS);
      };
      const wake = () => {
        if (!document.hidden && timer !== null) { clearTimeout(timer); tick(); }
      };
      if (typeof document !== "undefined") document.addEventListener("visibilitychange", wake);
      tick();
      return () => {
        stopped = true;
        if (timer !== null) clearTimeout(timer);
        if (typeof document !== "undefined") document.removeEventListener("visibilitychange", wake);
      };
    },
    async citation(ref) {
      const res = await fetch(`${prefix}/citation?ref=${encodeURIComponent(ref)}`);
      const body = await res.json().catch(() => null);
      if (res.ok || (body && body.ref !== undefined && body.status)) return body;
      throw failureFrom(res, body);
    },
    async pageImage(ref, page = null, { dpi = 150 } = {}) {
      const params = new URLSearchParams();
      if (page != null) params.set("page", String(page));
      params.set("dpi", String(dpi));
      return `${prefix}/page/${encodeURIComponent(ref)}?${params}`;
    },
    async fileUrl(ref) {
      return `${prefix}/file/${encodeURIComponent(ref)}`;
    },
    async text({ relation, column, unitRef, unit_ref, start = 0, signal } = {}) {
      const params = new URLSearchParams({ relation, column, unit_ref: unitRef ?? unit_ref, start });
      return jsonOrThrow(await fetch(`${prefix}/text?${params}`, { signal }));
    },
    async pageText(ref, page = null, { signal } = {}) {
      const query = page != null ? `?page=${encodeURIComponent(page)}` : "";
      const res = await fetch(`${prefix}/page-text/${encodeURIComponent(ref)}${query}`, { signal });
      return res.ok ? res.json() : null;
    },
  };
}

function quoteIdent(name) {
  return `"${String(name).replace(/"/g, '""')}"`;
}

/** The DuckDB reference for a Laceleaf relation name: `alice.housing.places` is `"alice__housing"."places"`. */
export function relationRef(name) {
  const text = String(name);
  const dot = text.lastIndexOf(".");
  const schema = dot > 0 ? text.slice(0, dot).replace(/\./g, "__") : "main";
  return `${quoteIdent(schema)}.${quoteIdent(dot > 0 ? text.slice(dot + 1) : text)}`;
}

// Arrow decimals arrive as unscaled integers; this writes them as Python's str(Decimal) does: "12.30", "-0.07",
// and "1E-8" once the adjusted exponent drops below -6.
function decimalText(v, scale) {
  const raw = String(v).replace(/[^0-9-]/g, "");
  const negative = raw.startsWith("-");
  const digits = (negative ? raw.slice(1) : raw).replace(/^0+(?=\d)/, "") || "0";
  const adjusted = digits.length - 1 - scale;
  let body;
  if (adjusted >= -6) {
    body = scale > 0 ? digits.padStart(scale + 1, "0") : digits;
    if (scale > 0) body = `${body.slice(0, -scale)}.${body.slice(-scale)}`;
  } else {
    body = `${digits[0]}${digits.length > 1 ? `.${digits.slice(1)}` : ""}E${adjusted}`;
  }
  return negative ? `-${body}` : body;
}

const typeName = (type) => String(type ?? "");

// Python's datetime.isoformat() for Arrow's epoch milliseconds: microseconds only when nonzero, "+00:00" when aware.
function isoTimestamp(ms, aware) {
  const micros = Math.round(ms * 1000);
  const seconds = Math.floor(micros / 1e6);
  const rest = micros - seconds * 1e6;
  const text = new Date(seconds * 1000).toISOString().slice(0, 19);
  return `${text}${rest ? `.${String(rest).padStart(6, "0")}` : ""}${aware ? "+00:00" : ""}`;
}

// One Arrow value as the live /query route writes it, carrying each struct field's and list element's type down.
function jsonValue(v, type) {
  if (v == null) return null;
  const name = typeName(type);
  if (type && typeof type.scale === "number" && name.startsWith("Decimal")) return decimalText(v, type.scale);
  if (v instanceof Uint8Array) return null;
  if (typeof v === "bigint") return Number.isSafeInteger(Number(v)) ? Number(v) : String(v);
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return null;
    if (name.startsWith("Timestamp")) return isoTimestamp(v, Boolean(type.timezone));
    if (name.startsWith("Date")) return new Date(v).toISOString().slice(0, 10);
    return v;
  }
  if (v instanceof Date) return v.toISOString();
  const children = type?.children ?? [];
  if (name.startsWith("Map") && children.length && typeof v[Symbol.iterator] === "function") {
    const [keyField, valueField] = children[0].type?.children ?? [];
    const out = {};
    for (const [k, x] of v) out[String(jsonValue(k, keyField?.type))] = jsonValue(x, valueField?.type);
    return out;
  }
  if ((name.startsWith("List") || name.startsWith("FixedSizeList")) && typeof v[Symbol.iterator] === "function") {
    return Array.from(v, (x) => jsonValue(x, children[0]?.type));
  }
  if (name.startsWith("Struct") && children.length) {
    return Object.fromEntries(children.map((f) => [f.name, jsonValue(v[f.name], f.type)]));
  }
  if (typeof v === "object" && typeof v.toJSON === "function") return jsonValue(v.toJSON());
  if (Array.isArray(v)) return v.map((x) => jsonValue(x));
  if (typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, jsonValue(x)]));
  return v;
}

// A Map that keeps the `size` most recently used entries, calling `evict(value)` on the ones it drops.
function lru(size, evict = () => {}) {
  const map = new Map();
  return {
    get(key) {
      if (!map.has(key)) return undefined;
      const value = map.get(key);
      map.delete(key);
      map.set(key, value);
      return value;
    },
    set(key, value) {
      map.delete(key);
      map.set(key, value);
      while (map.size > size) {
        const [oldest, dropped] = map.entries().next().value;
        map.delete(oldest);
        evict(dropped);
      }
    },
    delete(key) { map.delete(key); },
  };
}

function stripBlob(cite) {
  const { blob, ...rest } = cite;
  if (rest.surface && typeof rest.surface === "object") {
    const { blob: _b, ...surface } = rest.surface;
    rest.surface = surface;
  }
  return rest;
}

const REVIEW_TABLE_COLUMNS = "layer VARCHAR, target VARCHAR, verdict VARCHAR, aspect VARCHAR, note VARCHAR, reviewer VARCHAR, sample VARCHAR, reviewed_at VARCHAR";

async function replaceReviewTable(conn, tableName, rows) {
  const qName = quoteIdent(tableName);
  const tmpName = quoteIdent(`__laceleaf_tmp_${tableName}`);
  await conn.query(`CREATE OR REPLACE TEMP TABLE ${tmpName} (${REVIEW_TABLE_COLUMNS})`);
  try {
    if (rows.length) {
      const stmt = await conn.prepare(`INSERT INTO ${tmpName} VALUES (?, ?, ?, ?, ?, ?, ?, ?)`);
      try {
        for (const r of rows) {
          await stmt.query(
            r.layer,
            r.target,
            r.verdict,
            r.aspect ?? "",
            r.note ?? "",
            r.reviewer ?? "",
            r.sample ?? null,
            r.reviewed_at ?? "",
          );
        }
      } finally {
        await stmt.close();
      }
    }
    await conn.query(`CREATE OR REPLACE TABLE ${qName} AS SELECT * FROM ${tmpName}`);
  } finally {
    await conn.query(`DROP TABLE IF EXISTS ${tmpName}`).catch(() => {});
  }
}

function readOnlyError(method) {
  const err = new Error(`This edition is read-only: ${method}() needs a live bucket served by laceleaf.ui.`);
  err.code = "read_only";
  return err;
}

async function publishedClient(base, manifest, options, manifestId = null) {
  const web = manifest.web || {};
  const fileHref = (key) => new URL(key, base).href;
  const localDrafts = Boolean(options.localDrafts);
  const editionId = (typeof manifest?.edition === "string" && manifest.edition)
    || (typeof manifestId === "string" && manifestId)
    || base.href;
  const defaultReviewer = typeof options.reviewer === "string" ? options.reviewer : "";
  const draftStore = localDrafts
    ? createDraftStore({ dbName: options.draftDbName || "laceleaf-drafts", storage: options.storage ?? null })
    : null;
  const peerPatches = new Map();
  const watchListeners = new Set();
  let draftRevision = 0;
  let dbPromise = null;

  function notifyDraftChange() {
    draftRevision += 1;
    for (const listener of [...watchListeners]) {
      try { listener(draftRevision); } catch { /* ignore listener errors */ }
    }
  }

  async function writeReviewTables(conn) {
    const draftRows = collapseLatestReviews(draftStore ? await draftStore.load(editionId) : []);
    const peerRows = collapseLatestReviews([...peerPatches.values()].flatMap((p) => p.reviews));
    await replaceReviewTable(conn, "draft_reviews", draftRows);
    await replaceReviewTable(conn, "peer_reviews", peerRows);
  }
  // Each relation sits where the live bucket's DuckDB has it: `read.*.stored` is "<schema>.<local>", and schema
  // names never contain dots (a project `alice.housing` is schema `alice__housing`).
  const stored = { ...(manifest.read?.relations || {}), ...(manifest.read?.status_relations || {}) };
  function sqlRef(name) {
    const where = stored[name]?.stored;
    if (typeof where === "string" && where.includes(".")) {
      const dot = where.indexOf(".");
      return `${quoteIdent(where.slice(0, dot))}.${quoteIdent(where.slice(dot + 1))}`;
    }
    return relationRef(name);
  }

  async function open() {
    const duckdb = await import(options.duckdb || DUCKDB_URL);
    const bundle = await duckdb.selectBundle(options.duckdbBundles || duckdb.getJsDelivrBundles());
    const workerUrl = URL.createObjectURL(
      new Blob([`importScripts(${JSON.stringify(bundle.mainWorker)});`], { type: "text/javascript" }),
    );
    const db = new duckdb.AsyncDuckDB(new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING), new Worker(workerUrl));
    await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
    URL.revokeObjectURL(workerUrl);
    // Read Parquet over HTTP range requests; a server without Range support gets one whole-file read per file.
    await db.open({ filesystem: { reliableHeadRequests: true, allowFullHTTPReads: true, forceFullHTTPReads: false } });
    const conn = await db.connect();
    const tables = { ...(web.relations || {}), ...(web.status_relations || {}) };
    let i = 0;
    const register = async (name, key) => {
      const file = `laceleaf-${i++}.parquet`;
      await db.registerFileURL(file, fileHref(key), duckdb.DuckDBDataProtocol.HTTP, false);
      return `SELECT * FROM read_parquet('${file}')`;
    };
    for (const [name, key] of Object.entries(tables)) {
      const target = sqlRef(name);
      await conn.query(`CREATE SCHEMA IF NOT EXISTS ${target.slice(0, target.indexOf('"."') + 1)}`);
      await conn.query(`CREATE VIEW ${target} AS ${await register(name, key)}`);
    }
    if (web.citations) {
      await conn.query(`CREATE SCHEMA IF NOT EXISTS "_laceleaf_web"`);
      await conn.query(`CREATE VIEW "_laceleaf_web"."citations" AS ${await register("citations", web.citations)}`);
    }
    if (localDrafts || peerPatches.size > 0) {
      await writeReviewTables(conn);
    }
    return conn;
  }

  // One DuckDB connection serves every call, and interleaved streams on it mix results, so each whole
  // operation (prepare, stream, cancel, close) runs alone. A failed operation does not stall the queue.
  let queue = Promise.resolve();
  function run(sql, params, limit = Infinity) {
    const job = queue.then(() => runNow(sql, params, limit));
    queue = job.catch(() => {});
    return job;
  }

  function syncDraftTables() {
    if (!dbPromise || (!localDrafts && peerPatches.size === 0)) return Promise.resolve();
    const job = queue.then(async () => {
      if (!dbPromise) return;
      let conn;
      try { conn = await dbPromise; } catch { return; }
      await writeReviewTables(conn);
    });
    queue = job.catch(() => {});
    return job;
  }

  async function runNow(sql, params, limit) {
    if (!dbPromise) {
      dbPromise = open();
      dbPromise.catch(() => { dbPromise = null; });
    }
    const conn = await dbPromise;
    if (params != null && !Array.isArray(params)) {
      throw new Error("a published edition takes positional params (an array), not named ones");
    }
    // Stream record batches and stop once `limit` rows are in hand, so a large result is never materialised.
    const stmt = params && params.length ? await conn.prepare(sql) : null;
    const rows = [];
    let fields = null;
    try {
      const reader = stmt ? await stmt.send(...params) : await conn.send(sql);
      for await (const batch of reader) {
        fields ??= batch.schema.fields;
        for (let r = 0; r < batch.numRows && rows.length < limit; r++) {
          rows.push(fields.map((f, c) => jsonValue(batch.getChildAt(c).get(r), f.type)));
        }
        if (rows.length >= limit) { await reader.cancel?.(); break; }
      }
      fields ??= reader.schema?.fields ?? [];
    } finally {
      if (stmt) await stmt.close();
    }
    return { columns: fields.map((f) => f.name), rows };
  }

  // Relations that hold files: the ones with unit_ref and blob columns. Found once.
  let fileRelations = null;
  function fileTables() {
    fileRelations ??= (async () => {
      const found = [];
      for (const name of Object.keys(web.relations || {})) {
        const target = sqlRef(name);
        const { columns } = await run(`SELECT * FROM ${target} LIMIT 0`);
        if (columns.includes("unit_ref") && columns.includes("blob")) found.push(target);
      }
      return found;
    })();
    fileRelations.catch(() => { fileRelations = null; });
    return fileRelations;
  }

  // unit_ref -> published blob key, looked up one ref at a time; concurrent lookups of a ref share one query.
  const blobLookups = lru(512);
  function blobOf(unitRef) {
    let found = blobLookups.get(unitRef);
    if (!found) {
      found = (async () => {
        for (const target of await fileTables()) {
          const { rows } = await run(`SELECT blob FROM ${target} WHERE unit_ref = ? AND blob IS NOT NULL LIMIT 1`, [unitRef]);
          if (rows.length) return { blob: `files/${String(rows[0][0]).split("/").pop()}`, page: null };
        }
        if (!web.citations) return null;
        // A derived citation (`layer:2.0#text:22-28`) names its page through its surface.
        const { rows } = await run(
          `SELECT blob, coalesce(page, TRY_CAST(json_extract(surface_json, '$.page') AS INTEGER)) FROM "_laceleaf_web"."citations" `
          + `WHERE blob IS NOT NULL AND (json_extract_string(surface_json, '$.unit_ref') = ? OR split_part(cite, '#', 1) = ?) LIMIT 1`,
          [unitRef, unitRef],
        );
        return rows.length ? { blob: String(rows[0][0]), page: rows[0][1] ?? null } : null;
      })();
      found.catch(() => blobLookups.delete(unitRef));
      blobLookups.set(unitRef, found);
    }
    return found;
  }

  async function blobFor(ref) {
    const unitRef = String(ref).split("#")[0];
    const { fileRef, page } = splitPage(unitRef);
    // Like the live routes, `docs:1.0` also means the file collection's `_files__docs:1.0`.
    const tries = [unitRef, fileRef].flatMap((r) => (r.startsWith("_files__") ? [r] : [r, `_files__${r}`]));
    for (const candidate of [...new Set(tries)]) {
      const found = await blobOf(candidate);
      if (found) return { blob: found.blob, page: page ?? found.page };
    }
    throw new Error(`no published file for ${JSON.stringify(ref)}`);
  }

  // A few open PDFs, each destroyed when it is evicted and no render is using it.
  const docs = lru(4, (entry) => { entry.evicted = true; release(entry); });
  function release(entry) {
    if (entry.evicted && entry.active === 0) entry.doc.then((d) => d.loadingTask.destroy(), () => {});
  }
  function pdfDoc(url) {
    let entry = docs.get(url);
    if (!entry) {
      const doc = (async () => {
        const moduleUrl = options.pdfjs || PDFJS_URL;
        const pdfjs = await import(moduleUrl);
        if (!pdfjs.GlobalWorkerOptions.workerSrc) {
          pdfjs.GlobalWorkerOptions.workerSrc = options.pdfjsWorker || moduleUrl.replace(/pdf(\.min)?\.mjs$/, "pdf.worker$1.mjs");
        }
        return pdfjs.getDocument({ url }).promise;
      })();
      entry = { doc, active: 0, evicted: false };
      doc.catch(() => docs.delete(url));
      docs.set(url, entry);
    }
    return entry;
  }

  // Rendered pages are data URLs: a caller's copy stays valid after the cache drops it, so nothing is revoked.
  const pages = lru(options.renderedPages ?? 24);
  function renderPage(url, pageNumber, dpi) {
    const key = `${url}#${pageNumber}@${dpi}`;
    let png = pages.get(key);
    if (!png) {
      png = (async () => {
        const entry = pdfDoc(url);
        entry.active++;
        try {
          const pdfPage = await (await entry.doc).getPage(pageNumber);
          const viewport = pdfPage.getViewport({ scale: dpi / 72 });
          const canvas = document.createElement("canvas");
          canvas.width = Math.ceil(viewport.width);
          canvas.height = Math.ceil(viewport.height);
          await pdfPage.render({ canvas, canvasContext: canvas.getContext("2d"), viewport }).promise;
          pdfPage.cleanup();
          return canvas.toDataURL("image/png");
        } finally {
          entry.active--;
          release(entry);
        }
      })();
      png.catch(() => pages.delete(key));
      pages.set(key, png);
    }
    return png;
  }

  const client = {
    kind: "published",
    mode: "published",
    readonly: true,
    localDrafts,
    edition: manifest,
    editionId,
    manifest,
    async query(sql, params = null, { limit = DEFAULT_LIMIT } = {}) {
      const { columns, rows } = await run(sql, params, limit + 1);
      return { columns, rows: rows.slice(0, limit), truncated: rows.length > limit };
    },
    async downloadCsv(sqlOrTable, { params = null, limit = DEFAULT_EXPORT_LIMIT, filename = "export.csv", table = null } = {}) {
      const target = parseCsvTarget(sqlOrTable, table);
      const sql = target.tableName ? `SELECT * FROM ${sqlRef(target.tableName)}` : target.sql;
      const { columns, rows } = await this.query(sql, target.tableName ? null : params, { limit });
      const csv = rowsToCsv(columns, rows);
      const outName = ensureCsvFilename(filename);
      triggerCsvDownload(csv, outName);
      return { csv, filename: outName };
    },
    async save() {
      throw readOnlyError("save");
    },
    async review(layer, target, verdict, { aspect = "", note = "", reviewer, sample = null } = {}) {
      if (!localDrafts) {
        throw readOnlyError("review");
      }
      const entry = normalizeReviewEntry(
        {
          layer,
          target,
          verdict,
          aspect,
          note,
          reviewer: reviewer !== undefined ? reviewer : defaultReviewer,
          sample,
          reviewed_at: new Date().toISOString(),
        },
        defaultReviewer,
      );
      const updated = await draftStore.append(editionId, entry);
      await syncDraftTables();
      notifyDraftChange();
      return { review_id: updated.length, local: true, entry };
    },
    /** Return the full append-only local draft review log (`exportPatch` and `draft_reviews` collapse to latest). */
    async draftReviews() {
      return draftStore ? draftStore.load(editionId) : [];
    },
    async clearDrafts() {
      if (!localDrafts) {
        throw readOnlyError("clearDrafts");
      }
      await draftStore.clear(editionId);
      await syncDraftTables();
      notifyDraftChange();
      return { cleared: true };
    },
    async exportPatch({ reviewer } = {}) {
      const reviews = draftStore ? await draftStore.load(editionId) : [];
      const effectiveReviewer = reviewer !== undefined ? String(reviewer) : defaultReviewer;
      const normalized = normalizePatch({
        format: PATCH_FORMAT,
        base_edition: editionId,
        reviewer: effectiveReviewer,
        created_at: new Date().toISOString(),
        reviews,
      });
      return { ...normalized, reviews: collapseLatestReviews(normalized.reviews) };
    },
    async downloadPatch({ filename = "laceleaf-patch.json", reviewer } = {}) {
      const patch = await client.exportPatch({ reviewer });
      const json = JSON.stringify(patch, null, 2);
      if (typeof document !== "undefined" && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
        const blob = new Blob([json], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        link.style.display = "none";
        document.body?.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 0);
      }
      return { patch, json, filename };
    },
    async sharePatchUrl({ baseUrl: shareBase = null, reviewer } = {}) {
      const patch = await client.exportPatch({ reviewer });
      return encodePatchUrl(patch, { baseUrl: shareBase });
    },
    async loadPeerPatch(patchOrFileOrUrl, { name } = {}) {
      const patch = await readPatchFromFile(patchOrFileOrUrl);
      const peerKey = name != null && String(name) !== "" ? String(name) : (patch.reviewer || "peer");
      const hadPrev = peerPatches.has(peerKey);
      const prev = peerPatches.get(peerKey);
      peerPatches.set(peerKey, patch);
      try {
        await syncDraftTables();
      } catch (err) {
        if (hadPrev) peerPatches.set(peerKey, prev);
        else peerPatches.delete(peerKey);
        throw err;
      }
      if (localDrafts) notifyDraftChange();
      const mine = await client.exportPatch();
      return { patch, comparison: comparePatches(mine, patch) };
    },
    async compareWith(peerPatch) {
      const theirs = await readPatchFromFile(peerPatch);
      const mine = await client.exportPatch();
      return comparePatches(mine, theirs);
    },
    syncDraftTables,
    watch(onChange) {
      if (!localDrafts || typeof onChange !== "function") return () => {};
      watchListeners.add(onChange);
      return () => { watchListeners.delete(onChange); };
    },
    async citation(ref) {
      const found = web.citations
        ? (await run(`SELECT to_dict_json FROM "_laceleaf_web"."citations" WHERE cite = ?`, [ref])).rows
        : [];
      if (!found.length) {
        return { ref, status: "error", error: { code: "not_found", message: `citation ${ref} is not in this edition` } };
      }
      return stripBlob(JSON.parse(found[0][0]));
    },
    async pageImage(ref, page = null, { dpi = 150 } = {}) {
      const { blob, page: refPage } = await blobFor(ref);
      const url = fileHref(blob);
      if (IMAGE_EXT.test(blob)) return url;
      return renderPage(url, page ?? refPage ?? 1, dpi);
    },
    async fileUrl(ref) {
      return fileHref((await blobFor(ref)).blob);
    },
    async text({ relation, column, unitRef, unit_ref, start = 0 } = {}) {
      const target = sqlRef(relation);
      const field = quoteIdent(column);
      const { rows } = await run(
        `SELECT length(${field}), substring(${field}, ${Number(start) + 1}, 20000) FROM ${target} WHERE unit_ref = ? LIMIT 2`,
        [unitRef ?? unit_ref],
      );
      if (rows.length !== 1 || rows[0][0] == null) throw new Error("Missing or ambiguous text cell");
      return { start: Number(start), total: rows[0][0], text: rows[0][1] };
    },
    async pageText() {
      return null;
    },
  };
  return client;
}

/** Connect to a live route prefix (such as "/laceleaf") or a published edition folder. Resolves to a client. */
export async function connect(source = "/laceleaf", options = {}) {
  const base = baseUrl(source);
  const folder = new URL(base.href.endsWith("/") ? base.href : `${base.href}/`);
  if (options.kind === "live") return liveClient(base);
  let latest = null;
  try {
    const res = await fetch(new URL("latest", folder), { cache: "no-store" });
    if (res.ok) latest = await res.json();
  } catch { /* not an edition */ }
  if (!latest?.manifest) {
    if (options.kind === "published") throw new Error(`${folder.href} has no readable latest edition`);
    return liveClient(base);
  }
  const manifest = await jsonOrThrow(await fetch(new URL(`manifests/${latest.manifest}.json`, folder)));
  return publishedClient(folder, manifest, options, latest.manifest);
}

export {
  PATCH_FORMAT,
  REVIEW_VERDICTS,
  collapseLatestReviews,
  comparePatches,
  createDraftStore,
  decodePatchUrl,
  encodePatchUrl,
  normalizePatch,
  readPatchFromFile,
};
