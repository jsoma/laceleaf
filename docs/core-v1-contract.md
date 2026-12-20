# Laceleaf Core v1 Contract (Option B)

Short contract for the clean-room shared Rust core (`crates/laceleaf-core/`) backing Python, Swift (macOS without Python), and Node hosts.

## 1. Scope and Boundaries

**In core (Phase 1 MVP):**
- Content-addressed SHA-256 blob store (`blobs/`) and folder manifest sync.
- Option B storage: SQLite WAL (`project.sqlite`) for catalog, mutable tables, cell overrides, reviews, hand-made citations, and incremental unit ledger; immutable Parquet parts for bulk tool outputs (including bulk-minted citations) with a shared/exclusive `flock` GC lock and garbage collection.
- Single-revision DuckDB read-only SQL and saved-view execution, streaming Arrow IPC over an 8-symbol C-ABI.
- Extensible citations (`WholeUnit`, `WholeFile`, `TextSpan`, `Box`, `TimeRange`, `OpaqueLocation`) exposed as a normal `citations` relation keyed by `citation_ref`, plus normalized quote-to-span matching.
- `laceleaf-patch@2` apply with per-key conflict reporting and static Parquet + blob edition export.
- Explicit `tool_version` strings in the unit ledger (no bytecode disassembly or host code hashing).

**Deferred to Phase 2 (same workspace, after Phase 1 passes):**
- Tantivy BM25 search (exact offsets, CJK, fuzzy) and exact SIMD cosine top-k.
- Signed macOS `.xcframework` packaging and real workflow port (e.g. tape demo or PDF+OCR).
- Host-side attached remote published editions.

**Out of core (host packages or deleted):**
- Out of core: PDF/OCR/media/embedding tools (PDFium/PDFKit, Vision, PyAV/AVFoundation, CoreML), worker pools/retries, web server/HTTP routes, browser UI assets, LLM/API registries, S3 sync.
- Deleted (not ported): `core/spec.py` bytecode fingerprinting, projects/lazy-pinned recipes/scopes, warm DuckDB pool + `$mat` eviction + SQL AST rewriting, citation regex SQL macros, 16 redundant Python unit wrappers.

## 2. On-Disk Bucket Layout

```text
<bucket>/
  project.sqlite              # SQLite WAL, PRAGMA user_version = 3 (fail-closed if > 3 on RW and RO)
  blobs/<sha256[0:2]>/<sha>   # Immutable raw media/files (temp + fsync + atomic rename)
  tables/<rel>/<part>.parquet # Immutable bulk Parquet parts (staged outside SQLite writer lock)
  pins/gc.lock                # Permanent flock file coordinating readers and GC
```

### Crash-Safe Reader Pins and GC (`pins/gc.lock`)
1. `pins/gc.lock` is created on bucket init/open and never unlinked.
2. **Reader:** Opens `pins/gc.lock` and takes a shared `flock` (`LOCK_SH`) BEFORE starting a SQLite `BEGIN DEFERRED` read transaction. Inside that single SQLite snapshot, the reader reads `head_rev`, active `bulk_parts`, `bulk_tombstones`, and referenced mutable SQLite tables (`mutable_rows`, `overrides`, `mutable_citations`, `reviews`), then ends the SQLite transaction.
3. Reader executes DuckDB over those pinned Parquet paths plus in-memory Arrow batches of the snapshotted mutable rows (zero DuckDB `sqlite_scanner` extension, zero torn reads between Parquet and SQLite).
4. Reader holds `LOCK_SH` until the Arrow query stream closes, then closes the descriptor. Multiple readers run concurrently (`LOCK_SH`), writers commit freely without touching `gc.lock`, and `SIGKILL` releases `LOCK_SH` automatically in the kernel. Because GC skips busy passes while any stream is open, hosts MUST close query streams promptly instead of holding them open while idle.
5. **GC:** Opens `pins/gc.lock` and takes a non-blocking exclusive `flock` (`LOCK_EX | LOCK_NB`). If busy (any reader stream is open), GC skips deletion cleanly and returns `skipped_busy: true`. Otherwise GC holds `LOCK_EX` while deleting retired Parquet files listed in `pending_reclaim`, and runs unreferenced blob reference checks plus blob file unlinks serialized inside a short SQLite `BEGIN IMMEDIATE` transaction (checking `files.sha256` and `retained_blobs.sha256`) so a concurrent `put_blob` cannot race with deletion.

## 3. Minimal SQLite WAL Schema (`project.sqlite`)

SQLite pragmas on open: `journal_mode=WAL`, `synchronous=NORMAL`, `foreign_keys=ON`, `busy_timeout=5000`. Open fails closed if `PRAGMA user_version > 3` on both RW and RO handles.

```sql
CREATE TABLE meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
); -- keys: format_version='core-v1', bucket_id, head_rev (monotonic integer)

CREATE TABLE blobs (
  sha256     TEXT PRIMARY KEY,
  size_bytes INTEGER NOT NULL,
  mime       TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE files (
  path       TEXT PRIMARY KEY,
  sha256     TEXT NOT NULL REFERENCES blobs(sha256),
  size_bytes INTEGER NOT NULL,
  mtime_ns   INTEGER NOT NULL,
  unit_ref   TEXT NOT NULL
);

-- Explicit source-blob retention for unit outputs and citations (survives accept_changes).
CREATE TABLE retained_blobs (
  sha256  TEXT NOT NULL REFERENCES blobs(sha256),
  layer   TEXT NOT NULL,
  unit_id TEXT NOT NULL,
  PRIMARY KEY (sha256, layer, unit_id)
);

CREATE TABLE relations (
  name          TEXT PRIMARY KEY,
  kind          TEXT NOT NULL CHECK (kind IN ('mutable', 'bulk', 'view')),
  key_cols_json TEXT NOT NULL, -- JSON array of stable subject key column names
  schema_json   TEXT NOT NULL, -- Arrow-compatible column list [{name, type, nullable}]
  sql_def       TEXT,          -- DuckDB SELECT for kind='view'
  live_rows     INTEGER NOT NULL DEFAULT 0,  -- cheap O(1) count for auto-compaction trigger
  stale_rows    INTEGER NOT NULL DEFAULT 0,  -- tombstoned rows awaiting compaction
  updated_rev   INTEGER NOT NULL
);

-- Per-unit row counts for cheap O(1) live_rows / stale_rows bookkeeping on reruns (no Parquet scans).
CREATE TABLE bulk_unit_counts (
  relation  TEXT NOT NULL REFERENCES relations(name),
  unit_id   TEXT NOT NULL,
  row_count INTEGER NOT NULL,
  PRIMARY KEY (relation, unit_id)
);

-- Active bulk Parquet parts. Each part embeds RLE-compressed _ll_part_id and _ll_unit_id columns.
CREATE TABLE bulk_parts (
  relation    TEXT NOT NULL REFERENCES relations(name),
  part_id     TEXT NOT NULL,
  rel_path    TEXT NOT NULL,
  row_count   INTEGER NOT NULL,
  added_rev   INTEGER NOT NULL,
  retired_rev INTEGER,         -- NULL while active
  PRIMARY KEY (relation, part_id)
);

-- Per-unit rerun tombstones: hides rows for unit_id from older parts (added_rev < min_rev)
-- without rewriting untouched units in large multi-unit Parquet parts.
CREATE TABLE bulk_tombstones (
  relation TEXT NOT NULL REFERENCES relations(name),
  unit_id  TEXT NOT NULL,
  min_rev  INTEGER NOT NULL,
  PRIMARY KEY (relation, unit_id)
);

CREATE TABLE pending_reclaim (
  rel_path    TEXT PRIMARY KEY,
  retired_rev INTEGER NOT NULL
);

-- Small editable tables (e.g. people, labels): <1 ms atomic commits, zero tiny Parquet files.
CREATE TABLE mutable_rows (
  relation    TEXT NOT NULL REFERENCES relations(name),
  key_json    TEXT NOT NULL,   -- canonical JSON array matching relations.key_cols_json
  row_json    TEXT NOT NULL,
  unit_ref    TEXT NOT NULL,
  deleted     INTEGER NOT NULL DEFAULT 0,
  updated_rev INTEGER NOT NULL,
  reviewer    TEXT,
  updated_at  TEXT NOT NULL,
  PRIMARY KEY (relation, key_json)
);

-- Per-subject corrections over bulk Parquet tables; keyed by stable subject key, never row number.
CREATE TABLE overrides (
  target_relation  TEXT NOT NULL REFERENCES relations(name),
  subject_key_json TEXT NOT NULL, -- e.g. [source_id, item_key]
  field            TEXT NOT NULL,
  value_json       TEXT NOT NULL,
  unit_ref         TEXT NOT NULL,
  reviewer         TEXT,
  updated_rev      INTEGER NOT NULL,
  updated_at       TEXT NOT NULL,
  PRIMARY KEY (target_relation, subject_key_json, field)
);

-- Incremental unit ledger with explicit tool_version strings.
CREATE TABLE unit_ledger (
  layer               TEXT NOT NULL,
  unit_id             TEXT NOT NULL,
  produced_input_hash TEXT NOT NULL, -- input digest that produced current outputs & citations
  accepted_input_hash TEXT,          -- optional newer input digest accepted without rerunning
  tool_version        TEXT NOT NULL, -- explicit version string (never bytecode-inferred)
  settings_hash       TEXT NOT NULL,
  status              TEXT NOT NULL CHECK (status IN ('ok', 'error', 'skipped')),
  output_rev          INTEGER NOT NULL,
  updated_at          TEXT NOT NULL,
  PRIMARY KEY (layer, unit_id)
);

-- Small hand-authored or edited citations live in SQLite; bulk tool-minted citations live in
-- the bulk Parquet relation `_citations_bulk`. The `citations` view unions both (mutable wins).
CREATE TABLE mutable_citations (
  citation_ref TEXT PRIMARY KEY,
  unit_ref     TEXT NOT NULL,
  kind         TEXT NOT NULL,        -- WholeUnit, WholeFile, TextSpan, Box, TimeRange, or plugin kind
  version      INTEGER NOT NULL,
  payload_json TEXT NOT NULL,        -- canonical JSON fields; preserved verbatim for OpaqueLocation
  quote        TEXT,
  label        TEXT,
  updated_rev  INTEGER NOT NULL
);

-- Independent per-reviewer verdicts.
CREATE TABLE reviews (
  layer                TEXT NOT NULL,
  target               TEXT NOT NULL,
  reviewer             TEXT NOT NULL,
  aspect               TEXT NOT NULL DEFAULT '',
  verdict              TEXT NOT NULL,
  note                 TEXT,
  expected_results_sig TEXT NOT NULL DEFAULT '',
  reviewed_at          TEXT NOT NULL,
  updated_rev          INTEGER NOT NULL,
  PRIMARY KEY (layer, target, reviewer, aspect)
);
```

## 4. Key Behavioral Rules

1. **Identity & patch conformance:** `digest`, `row_hash`, `citation_ref`, `tool` version digest, and `laceleaf-patch@2` MUST match `tests/fixtures/identity_v2.json` and `tests/fixtures/patch_v2.json` byte-for-byte.
2. **Bulk unit replacement & automatic compaction:** Every bulk Parquet part (including `_citations_bulk`) embeds `_ll_part_id` (unique ID generated before staging) and `_ll_unit_id`. Callers pass `replaced_unit_ids` explicitly to `commit_bulk_parquet` so even a zero-row rerun hides the unit's prior rows (and prior bulk citations). Committing a single-unit or batch rerun writes only the new rows to a new Parquet part outside the SQLite lock, then inside one `BEGIN IMMEDIATE` SQLite transaction bumps `head_rev` and `relations.updated_rev`, inserts `bulk_parts(added_rev = head_rev)`, upserts `bulk_tombstones(relation, unit_id, min_rev = head_rev)` for each entry in `replaced_unit_ids`, updates `bulk_unit_counts` / `relations.live_rows` / `relations.stale_rows` (O(1) bookkeeping, never scanning Parquet), updates `unit_ledger` and `retained_blobs`, and optionally applies `overrides` (see rule 3). Full-table replacement (`replace_all: true`) retires all prior parts into `pending_reclaim` and clears `bulk_tombstones` and `bulk_unit_counts` for that relation. Readers filter out rows where `part.added_rev < tombstone.min_rev` using the snapshotted `bulk_parts` and `bulk_tombstones` Arrow batches. `compact_bulk` snapshots `rel_rev = relations.updated_rev` plus active parts and tombstones, stages one clean compacted Parquet part outside the lock, and commits inside `BEGIN IMMEDIATE` ONLY if `relations.updated_rev == rel_rev` (otherwise it discards the staged Parquet file and returns `compacted: false, raced: true` without touching parts or tombstones). On a clean commit it retires the snapshotted parts, clears only the snapshotted tombstones, and resets `stale_rows = 0`. Core triggers `compact_bulk` automatically after a commit whenever `relations.stale_rows > relations.live_rows`.
3. **Atomic bulk + override commits & optimistic concurrency:** Every write to `mutable_rows` or `overrides` (including optional `overrides` passed to `commit_bulk_parquet` and every `laceleaf-patch@2` edit) requires `expected_unit_refs` per touched key unless the caller explicitly passes `overwrite: true`. Stale keys abort the transaction (leaving both bulk parts and overrides unchanged) and return structured per-key conflicts (`key`, `expected`, `actual_unit_ref`, `actual_row`). Independent reviewer verdicts in `reviews` coexist by `(layer, target, reviewer, aspect)`.
4. **Overrides follow stable subject keys:** A bulk relation `R` exposes its active rows (after tombstone filtering) merged with active `overrides` on `R`'s declared `key_cols_json`. Any override whose `subject_key_json` does not match an active row in `R` is never applied to another row and remains queryable via `unmatched_overrides`.
5. **Extensible citations at scale without Rust-to-host callbacks:** Bulk tools emit citations into `_citations_bulk` Parquet parts (a standard bulk relation with `_ll_part_id`, `_ll_unit_id`, and `bulk_tombstones` filtering) in the same `commit_bulk_parquet` call, avoiding copying millions of citations out of SQLite on every query. To keep producers isolated, `_citations_bulk._ll_unit_id` is scoped by producing relation as canonical JSON `[producer_relation, unit_id]`, so rerunning `ocr` on page 7 (even with zero citations) hides only `ocr`'s prior citations and never `extract`'s citations on page 7. Hand-authored or edited citations live in SQLite `mutable_citations`. The `citations` DuckDB view unions active `_citations_bulk` rows and `mutable_citations` (`mutable_citations` wins by `citation_ref`). Core validates built-ins (`WholeUnit`, `WholeFile`, `TextSpan`, `Box`, `TimeRange`) and stores unknown kinds via `OpaqueLocation` (`kind`, `version`, `payload_json`, `unit_ref`, `citation_ref`), preserving them verbatim across unrelated edits without widening to `WholeFile`.
6. **Ledger `accept_changes` & blob retention:** Updating `accepted_input_hash` marks a unit clean for the new input digest without rerunning, leaves `produced_input_hash`, `tool_version`, and `retained_blobs` intact so citations to the original blob remain openable after GC, and marks the unit stale again when a third input digest arrives.

## 5. C-ABI Surface (8 Symbols, Hidden Engine Symbols)

The compiled shared/static library (`liblaceleaf_core`) exports only these 8 C symbols (internal SQLite and DuckDB symbols use hidden visibility to avoid colliding with Python or macOS system libraries):

```c
int32_t ll_open(const char *path, const char *opts_json, ll_handle_t **out_h, char **out_err);
void    ll_close(ll_handle_t *h);
int32_t ll_call(ll_handle_t *h, const char *op_json, const uint8_t *in_bytes, size_t in_len,
                char **out_json, char **out_err);
int32_t ll_query_open(ll_handle_t *h, const char *sql, const char *params_json,
                      ll_stream_t **out_s, char **out_err);
int32_t ll_query_next_ipc(ll_stream_t *s, uint8_t **out_bytes, size_t *out_len, char **out_err);
void    ll_query_close(ll_stream_t *s);
void    ll_free_str(char *ptr);
void    ll_free_bytes(uint8_t *ptr, size_t len);
```

- `ll_call` initial ops: `put_blob`, `sync_folder`, `define_relation`, `commit_bulk_parquet` (supports optional `citations_parquet` + atomic `overrides`/`expected_unit_refs`), `compact_bulk`, `write_mutable`, `write_override`, `ledger_pending`, `ledger_accept_changes`, `write_citations`, `write_reviews`, `apply_patch_v2`, `publish_edition`, `gc`.
- `ll_query_next_ipc` returns `1` with an Arrow IPC stream chunk (freed via `ll_free_bytes`), `0` on EOF, `<0` on error. All NUL-terminated `out_json` and `out_err` strings are freed via `ll_free_str`.

## 6. Stage 2 Proving Workflow Acceptance Tests

Stage 2 is done only when `crates/laceleaf-core` passes all 6 tests via both Rust and the C-ABI (Python ctypes/cffi + C smoke harness), and reports actual Rust LOC, release library size, and timings:

1. **Golden vectors:** 100% pass on `tests/fixtures/identity_v2.json` and `tests/fixtures/patch_v2.json`.
2. **Edit -> rerun -> subject stability:** Ingest files, commit bulk Parquet rows for Alice and Bob (plus bulk citations from two distinct producers on the same page), create two dependent DuckDB views (`labeled_items`, `labeled_summary`), override Alice by stable `(source_id, item_key)`, rerun that single unit with Alice and Bob swapped (verifying old rows and old bulk citations from that producer are hidden by `bulk_tombstones`, the second producer's citations remain visible, and the override stays on Alice), then rerun with Alice absent (passing `replaced_unit_ids` explicitly; override does not attach to Bob and surfaces in `unmatched_overrides`, and the producer's citations for that unit disappear while the second producer's remain). Also verify `ledger_accept_changes` + `gc` keeps original PDF A openable via `retained_blobs`, and verify a rerun committed between `compact_bulk`'s read and commit causes compaction to abort cleanly (`raced: true`) without resurrecting old rows.
3. **Single-revision concurrent read + GC race:** Pause Process A after acquiring `LOCK_SH` on `pins/gc.lock` and reading `rev N`; Process B atomically replaces bulk Parquet and updates an override in one `commit_bulk_parquet` call (also verify a stale `expected_unit_refs` rolls back both), then calls `gc` (returns `skipped_busy: true` while Process A holds `LOCK_SH`); Process A resumes and reads `old Parquet + old override` with zero `ENOENT` and zero torn state; after Process A closes, a fresh query reads `new + new` and `gc` reclaims retired parts. Separately `SIGKILL` a reader holding `LOCK_SH` and verify `gc` acquires `LOCK_EX | LOCK_NB` immediately and reclaims retired parts.
4. **Alice/Bob conflict parity:** Stale `expected_unit_refs` fails with per-key conflicts on both live `write_mutable` and `apply_patch_v2`; explicit `overwrite: true` succeeds; two reviewers' verdicts coexist.
5. **Extensible citation round-trip:** Python-side host writes an unknown `raster_region` (`version=2`, polygon + bands) citation; a second client without the plugin edits the row caption and saves; reopening preserves polygon, bands, parent `unit_ref`, and `citation_ref` verbatim (never widening to `WholeFile`).
6. **Static publish round-trip:** `publish_edition` exports Parquet tables, `citations` (unioned bulk + mutable), saved view SQL, and referenced blobs; standalone DuckDB executes the saved dependent views over the published directory with matching results.
