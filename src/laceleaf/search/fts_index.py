"""Tantivy index lifecycle, locking, caching, pruning, schema/build, and query execution.

Manages persistent content-addressed Tantivy indexes under `<bucket>/indexes/fts/`,
in-memory fallback indexes, per-core build locks, session handle caches, and
lenient query parsing with tie-boundary expansion.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import unicodedata
import uuid
import weakref
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
import tantivy

from ..core.engine import Core, _transitive_identity, duckdb_ref
from ..errors import LaceleafError
from ..schema import digest, lit, q
from ..storage.row_types import _ROW_DELETED

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..storage.catalog import Revision

_TANTIVY_ANALYZER: str = "laceleaf_fts"
_TANTIVY_SCHEMA_VER: int = 7
_TANTIVY_HEAP_BYTES: int = 50_000_000
# Regex tokenizer: splits CJK ideographs/kana into individual positional tokens (so
# multi-character queries like "李明" match exact adjacent substrings inside unspaced or
# mixed-script text like "上海市李明路", "CEO李明在上海", and "在2026年李明" via Tantivy's
# positional phrase parsing, without dictionary segmentation such as Jieba) while keeping
# non-CJK Unicode words (Latin/Cyrillic/Arabic/Greek/Devanagari) intact.
# Thai, Lao, Khmer, Myanmar and Tibetan are also written without spaces between words, so they are indexed one
# char at a time the same way: a word query matches as a phrase of adjacent chars, and a long run is never one
# token over Tantivy's length limit. Only their letters, marks and numbers are tokens (punctuation such as ། ။ ។ is
# skipped like 。), and the prolonged sound mark ー and the halfwidth voiced marks ﾞ ﾟ (Script=Common) belong to the
# kana words they modify.
_UNSPACED: str = (
    r"[\p{Han}\p{Hiragana}\p{Katakana}\x{30FC}\x{FF70}\x{FF9E}\x{FF9F}\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}\p{Tibetan}]"
    r"&&[\p{L}\p{M}\p{N}]"
)
_TANTIVY_TOKEN_RE: str = rf"[{_UNSPACED}]|[\p{{L}}\p{{M}}\p{{N}}--[{_UNSPACED}]]+"

# A column selector at the start of a query token, after an optional leading + or -.
_SELECTOR_RE: re.Pattern[str] = re.compile(r"([+-]?)([^\s\"'():\\+\-\[\]{}^~!]+):")


_UNSPACED_RUN_ANALYZER: Any = None


def unspaced_runs(text: str) -> list[str]:
    """The runs of chars in `text` that the index splits into single-char tokens, using the tokenizer's own
    script classes ("社長のジョン・スミス" -> ["社長", "ジョン", "スミス"])."""
    global _UNSPACED_RUN_ANALYZER
    if _UNSPACED_RUN_ANALYZER is None:
        _UNSPACED_RUN_ANALYZER = tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.regex(f"[{_UNSPACED}]+")).build()
    return list(_UNSPACED_RUN_ANALYZER.analyze(text))


def nfc(text: str) -> str:
    """`text` in NFC, so composed and decomposed accents (and Hangul syllables and jamo) index and match alike."""
    return text if unicodedata.is_normalized("NFC", text) else unicodedata.normalize("NFC", text)


def nfc_offsets(text: str) -> tuple[str, list[int] | None]:
    """`nfc(text)` and, for each of its char positions plus the end, the matching position in `text`; None when
    `text` is already NFC and every position maps to itself.

    A position inside a composed char maps to where that char's source run starts, so a span over NFC text maps
    to the span of `text` that the same chars came from.
    """
    if unicodedata.is_normalized("NFC", text):
        return text, None
    out: list[str] = []
    starts: list[int] = []
    i = 0
    while i < len(text):
        # Grow a run while the next char changes the run's NFC (it composes with it or reorders into it). A char
        # below U+0300 never does, which skips the normalize calls for most Latin text.
        j = i + 1
        while j < len(text) and text[j] >= "̀" and (
            unicodedata.combining(unicodedata.normalize("NFD", text[j])[0])
            or len(unicodedata.normalize("NFC", text[i : j + 1])) <= len(unicodedata.normalize("NFC", text[i:j]))
        ):
            j += 1
        piece = unicodedata.normalize("NFC", text[i:j])
        out.append(piece)
        starts.extend([i] * len(piece))
        i = j
    starts.append(len(text))
    return "".join(out), starts


@dataclass(frozen=True, slots=True)
class TantivyHandle:
    """Cached open Tantivy index handle bound to one manifest data fingerprint."""

    owners: tuple[str, ...]
    fingerprint: str
    index: Any
    analyzer: Any
    field_names: tuple[str, ...]
    path: Path | None


@dataclass(frozen=True, slots=True)
class _FtsOptions:
    """Normalized options for full-text search across single or multiple relations."""

    query: str
    column: str | None = None
    columns: str | Sequence[str] | None = None
    limit: int | None = None
    offset: int = 0
    stemmer: str = "porter"
    stopwords: str = "english"
    strip_accents: bool = True
    lower: bool = True
    conjunctive: bool = True
    fields: str | Sequence[str] | None = None
    score_column: str = "score"
    snippets: bool = False
    snippet_chars: int = 200
    highlights: bool = False
    surface: bool = False


_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: weakref.WeakKeyDictionary[Core, dict[tuple[Any, ...], TantivyHandle]] = weakref.WeakKeyDictionary()
_BUILD_LOCKS: weakref.WeakKeyDictionary[Core, threading.Lock] = weakref.WeakKeyDictionary()


def _resolve_core(bucket_or_core: Bucket | Core) -> Core:
    return bucket_or_core if isinstance(bucket_or_core, Core) else bucket_or_core.core


def _core_build_lock(core: Core) -> threading.Lock:
    with _INDEX_LOCK:
        lock = _BUILD_LOCKS.get(core)
        if lock is None:
            lock = threading.Lock()
            _BUILD_LOCKS[core] = lock
        return lock


def _rel_tag(rel_name: str) -> str:
    return digest(rel_name, size=4)


def prune_relation_indexes(bucket_or_core: Bucket | Core, rel_name: str) -> None:
    """Best-effort cleanup of persisted Tantivy index directories owned by a dropped relation."""
    core = _resolve_core(bucket_or_core)
    with _INDEX_LOCK:
        cache = _INDEX_CACHE.get(core)
        if cache:
            for k in [k for k, h in cache.items() if rel_name in h.owners]:
                cache.pop(k, None)
    idx_root = core.root / "indexes" / "fts"
    if not idx_root.is_dir():
        return
    prefix = f"{_rel_tag(rel_name)}-"
    for child in idx_root.iterdir():
        if not child.is_dir():
            continue
        if child.name.startswith(prefix):
            shutil.rmtree(child, ignore_errors=True)
        elif child.name.startswith("multi-"):
            owners_file = child / "_owners"
            try:
                if owners_file.is_file() and rel_name in owners_file.read_text(encoding="utf-8").splitlines():
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass


def relation_data_fingerprint(core: Core, rev: Revision, rel_name: str) -> str:
    """Catalog-only transitive content fingerprint for `rel_name` (zero Parquet reads)."""
    if rel_name not in rev.relations:
        return digest(("missing", rel_name), size=8)
    return _transitive_identity(rev.relations, rel_name)[:16]


def _targets_data_fingerprint(core: Core, rev: Revision, targets: tuple[str, ...]) -> str:
    if len(targets) == 1:
        return relation_data_fingerprint(core, rev, targets[0])
    state = tuple((name, relation_data_fingerprint(core, rev, name)) for name in targets)
    return digest(state, size=8)


def _handle_key(targets: tuple[str, ...], cols: tuple[str, ...], opts: _FtsOptions) -> tuple[Any, ...]:
    return (targets, cols, opts.stemmer, opts.stopwords.lower(), opts.strip_accents, opts.lower, len(targets) > 1)


def _tantivy_config_key(targets: tuple[str, ...], cols: tuple[str, ...], opts: _FtsOptions, *, multi: bool) -> str:
    cfg = (targets, cols, opts.stemmer, opts.stopwords.lower(), opts.strip_accents, opts.lower, _TANTIVY_SCHEMA_VER, multi)
    cfg_tag = digest(cfg, size=4)
    if multi:
        return f"multi-{cfg_tag}"
    return f"{_rel_tag(targets[0])}-{cfg_tag}"


def _build_tantivy_analyzer(opts: _FtsOptions) -> Any:
    builder = tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.regex(_TANTIVY_TOKEN_RE)).filter(
        tantivy.Filter.remove_long(256)
    )
    if opts.strip_accents:
        builder = builder.filter(tantivy.Filter.ascii_fold())
    if opts.lower:
        builder = builder.filter(tantivy.Filter.lowercase())
    try:
        stops = opts.stopwords.lower()
        if stops != "none":
            builder = builder.filter(tantivy.Filter.stopword(stops))
        stem = "english" if opts.stemmer == "porter" else opts.stemmer
        if stem != "none":
            builder = builder.filter(tantivy.Filter.stemmer(stem))
        return builder.build()
    except ValueError as exc:
        raise LaceleafError(
            "invalid_argument",
            f"Tantivy analyzer does not support stemmer={opts.stemmer!r} / stopwords={opts.stopwords!r}: {exc} "
            f"(pass stopwords='none')",
        ) from exc


def _new_index(field_names: tuple[str, ...], analyzer: Any, *, path: Path | None = None) -> Any:
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("_key", stored=True, tokenizer_name="raw")
    builder.add_text_field("_file", stored=False, tokenizer_name="raw")
    for fname in field_names:
        builder.add_text_field(fname, stored=False, tokenizer_name=_TANTIVY_ANALYZER)
    index = tantivy.Index(builder.build(), path=str(path) if path is not None else None)
    index.register_tokenizer(_TANTIVY_ANALYZER, analyzer)
    return index


def _write_batches_to_index(index: Any, batches: Iterator[pa.RecordBatch], field_names: tuple[str, ...]) -> None:
    """Populate a Tantivy index from a unified `(_key, text..., file)` Arrow RecordBatch stream."""
    writer = index.writer(heap_size=_TANTIVY_HEAP_BYTES)
    for batch in batches:
        keys = batch.column(0).to_pylist()
        val_cols = [batch.column(i + 1).to_pylist() for i in range(len(field_names))]
        files = batch.column(len(field_names) + 1).to_pylist()
        for row_idx, key in enumerate(keys):
            if key is None:
                continue
            doc = tantivy.Document()
            doc.add_text("_key", str(key))
            if files[row_idx] is not None:
                doc.add_text("_file", files[row_idx])
            for fname, vals in zip(field_names, val_cols, strict=True):
                if vals[row_idx] is not None:
                    doc.add_text(fname, nfc(str(vals[row_idx])))
            writer.add_document(doc)
    writer.commit()
    writer.wait_merging_threads()


def _named_index_batches(
    con: duckdb.DuckDBPyConnection, targets: tuple[str, ...], cols: tuple[str, ...], *, multi: bool,
    delta: dict[str, str] | None = None,
) -> Iterator[pa.RecordBatch]:
    col_exprs = ", ".join(f"CAST({q(c)} AS VARCHAR)" for c in cols)
    for rel_name in targets:
        key_expr = f"concat({lit(rel_name + chr(0))}, CAST(unit_ref AS VARCHAR))" if multi else "CAST(unit_ref AS VARCHAR)"
        if delta is not None and rel_name not in delta:
            continue
        src = delta[rel_name] if delta is not None else duckdb_ref(rel_name)
        names = con.sql(f"SELECT * FROM {src} LIMIT 0").columns
        file = 'CAST("file" AS VARCHAR)' if any(c.lower() == "file" for c in names) else "NULL"
        yield from con.sql(f"SELECT {key_expr}, {col_exprs}, {file} FROM {src}").to_arrow_reader(batch_size=4096)


def _table_index_batches(table: pa.Table, key_col: str, cols: tuple[str, ...]) -> Iterator[pa.RecordBatch]:
    file = next((c for c in table.column_names if c.lower() == "file"), None)
    files = table.column(file).cast(pa.string()) if file else pa.nulls(table.num_rows, pa.string())
    projected = pa.table(
        [table.column(key_col).cast(pa.string()), *(table.column(c).cast(pa.string()) for c in cols), files],
        names=["_key", *(f"f{i}" for i in range(len(cols))), "_file"],
    )
    yield from projected.to_batches(max_chunksize=4096)


def _append_sources(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, targets: tuple[str, ...], old: dict[str, Any],
) -> dict[str, str] | None:
    """Prove the visible rows are a strict append. Rebuild on compaction, edits or a changed live view."""
    delta = {}
    for name in targets:
        desc = rev.relations[name]
        previous = old[name]
        if previous["fp"] == relation_data_fingerprint(core, rev, name):
            continue
        parts = tuple(previous["parts"])
        if (desc.policy != "keyed" or desc.parts[:len(parts)] != parts or len(desc.parts) <= len(parts)
                or previous["schema"] != list(map(list, desc.schema)) or previous["keys"] != list(desc.keys)):
            return None
        paths = ", ".join(lit(core.data_dir / part) for part in desc.parts[len(parts):])
        src = f"read_parquet([{paths}], union_by_name=true)"
        # Keyless appends allocate fresh row IDs. A keyed append can also be
        # an update, so check just the key columns for overlap or repeats.
        if con.execute(f"SELECT 1 FROM {src} WHERE {_ROW_DELETED} LIMIT 1").fetchall():
            return None
        if desc.keys:
            keys = ", ".join(q(k) for k in desc.keys)
            if con.execute(f"SELECT 1 FROM {src} GROUP BY {keys} HAVING count(*) > 1 LIMIT 1").fetchall():
                return None
            if parts:
                prior = ", ".join(lit(core.data_dir / part) for part in parts)
                if con.execute(f"SELECT 1 FROM {src} SEMI JOIN read_parquet([{prior}]) USING ({keys}) LIMIT 1").fetchall():
                    return None
        delta[name] = src
    return delta or None


def _reuse_segments(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, targets: tuple[str, ...],
    config_key: str, tmp: Path, analyzer: Any,
) -> tuple[Any, dict[str, str]] | None:
    """Copy control files, hard-link immutable segments and give the new generation its own locks."""
    for old in tmp.parent.glob(f"{config_key}-*"):
        if not (old / "_ready").is_file() or not (old / "_parts").is_file():
            continue
        try:
            delta = _append_sources(core, con, rev, targets, json.loads((old / "_parts").read_text()))
            if not delta:
                continue
            for path in old.iterdir():
                if path.name in ("meta.json", ".managed.json"):
                    shutil.copyfile(path, tmp / path.name)
                elif re.fullmatch(r"[a-f0-9]{32}\..+", path.name):
                    os.link(path, tmp / path.name)
            index = tantivy.Index.open(str(tmp))
            index.register_tokenizer(_TANTIVY_ANALYZER, analyzer)
            return index, delta
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, duckdb.Error):
            # Indexes are disposable. Never modify the previous generation.
            shutil.rmtree(tmp)
            tmp.mkdir()
    return None


def _build_tantivy_on_disk(
    core: Core, con: duckdb.DuckDBPyConnection, targets: tuple[str, ...], cols: tuple[str, ...],
    field_names: tuple[str, ...], analyzer: Any, *, config_key: str, data_fp: str, rev: Revision, multi: bool = False,
) -> Any:
    """Build and atomically publish `<bucket>/indexes/fts/<config_key>-<data_fp>/`."""
    idx_root = core.root / "indexes" / "fts"
    idx_root.mkdir(parents=True, exist_ok=True)
    target_dir = idx_root / f"{config_key}-{data_fp}"
    tmp_dir = idx_root / f".tmp-{config_key}-{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        reuse = _reuse_segments(core, con, rev, targets, config_key, tmp_dir, analyzer)
        index, delta = reuse if reuse else (_new_index(field_names, analyzer, path=tmp_dir), None)
        _write_batches_to_index(index, _named_index_batches(con, targets, cols, multi=multi, delta=delta), field_names)
        manifest = {
            name: {"fp": relation_data_fingerprint(core, rev, name), "parts": rev.relations[name].parts,
                   "keys": rev.relations[name].keys, "schema": rev.relations[name].schema}
            for name in targets
        }
        (tmp_dir / "_parts").write_text(json.dumps(manifest))
        if multi:
            (tmp_dir / "_owners").write_text("\n".join(targets) + "\n", encoding="utf-8")
        (tmp_dir / "_ready").write_text(data_fp, encoding="utf-8")
        try:
            os.replace(tmp_dir, target_dir)
        except OSError:
            if (target_dir / "_ready").is_file() and tantivy.Index.exists(str(target_dir)):
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                shutil.rmtree(target_dir, ignore_errors=True)
                try:
                    os.replace(tmp_dir, target_dir)
                except OSError:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    for child in idx_root.iterdir():
        if child.is_dir() and child.name.startswith(f"{config_key}-") and child.name != target_dir.name:
            shutil.rmtree(child, ignore_errors=True)

    opened = tantivy.Index.open(str(target_dir))
    opened.register_tokenizer(_TANTIVY_ANALYZER, analyzer)
    opened.reload()
    return opened


def _build_tantivy_in_memory(
    con: duckdb.DuckDBPyConnection, targets: tuple[str, ...], cols: tuple[str, ...],
    field_names: tuple[str, ...], analyzer: Any, *, multi: bool = False,
) -> Any:
    index = _new_index(field_names, analyzer)
    _write_batches_to_index(index, _named_index_batches(con, targets, cols, multi=multi), field_names)
    index.reload()
    return index


def _try_open_tantivy_dir(target_dir: Path, opts: _FtsOptions) -> tuple[Any, Any] | None:
    if not target_dir.exists():
        return None
    try:
        if not (target_dir / "_ready").is_file() or not tantivy.Index.exists(str(target_dir)):
            shutil.rmtree(target_dir, ignore_errors=True)
            return None
        analyzer = _build_tantivy_analyzer(opts)
        opened = tantivy.Index.open(str(target_dir))
        opened.register_tokenizer(_TANTIVY_ANALYZER, analyzer)
        opened.reload()
        return opened, analyzer
    except (OSError, ValueError, RuntimeError):
        shutil.rmtree(target_dir, ignore_errors=True)
        return None


def _cached_handle(core: Core, cache_key: tuple[Any, ...], data_fp: str) -> TantivyHandle | None:
    with _INDEX_LOCK:
        existing = _INDEX_CACHE.get(core, {}).get(cache_key)
        return existing if existing is not None and existing.fingerprint == data_fp else None


def _ensure_tantivy_index(
    bucket: Bucket, targets: tuple[str, ...], cols: tuple[str, ...], opts: _FtsOptions, *, data_fp: str, rev_handle: Any,
) -> TantivyHandle:
    core = bucket.core
    multi = len(targets) > 1
    cache_key = _handle_key(targets, cols, opts)
    if (hit := _cached_handle(core, cache_key, data_fp)) is not None:
        return hit

    with _core_build_lock(core):
        if (hit := _cached_handle(core, cache_key, data_fp)) is not None:
            return hit
        field_names = tuple(f"f{i}" for i in range(len(cols)))
        config_key = _tantivy_config_key(targets, cols, opts, multi=multi)
        is_head = bucket._snapshot is not None or bucket.catalog.head_revision() == rev_handle.revision
        can_persist = bucket._snapshot is None and not bucket._read_only and is_head
        target_dir = core.root / "indexes" / "fts" / f"{config_key}-{data_fp}"
        opened_pair = _try_open_tantivy_dir(target_dir, opts) if can_persist else None
        path: Path | None = target_dir if can_persist else None
        if opened_pair is not None:
            opened, analyzer = opened_pair
        else:
            analyzer = _build_tantivy_analyzer(opts)
            con = rev_handle.con.cursor()
            try:
                if not can_persist:
                    opened = _build_tantivy_in_memory(con, targets, cols, field_names, analyzer, multi=multi)
                else:
                    try:
                        opened = _build_tantivy_on_disk(
                            core, con, targets, cols, field_names, analyzer,
                            config_key=config_key, data_fp=data_fp, rev=rev_handle.rev, multi=multi,
                        )
                    except OSError:
                        opened = _build_tantivy_in_memory(con, targets, cols, field_names, analyzer, multi=multi)
                        path = None
            finally:
                con.close()
        handle = TantivyHandle(targets, data_fp, opened, analyzer, field_names, path)
        if is_head:
            with _INDEX_LOCK:
                _INDEX_CACHE.setdefault(core, {})[cache_key] = handle
        return handle


def _opens_quote(q_str: str, i: int) -> bool:
    """A quote opens a phrase unless it follows a word char (`don't`, `dogs'`)."""
    return q_str[i] in "\"'" and not (i and (q_str[i - 1].isalnum() or q_str[i - 1] == "_"))


def _quote_end(q_str: str, i: int) -> int:
    """The index just past the phrase whose opening quote is at `i`, skipping backslash escapes."""
    j = i + 1
    while j < len(q_str) and q_str[j] != q_str[i]:
        j += 2 if q_str[j] == "\\" else 1
    return min(j + 1, len(q_str))


def _prepare_tantivy_query(q_str: str, col_to_field: dict[str, str]) -> str:
    """Rewrite column selectors at the start of a query token to their fields, and escape every other colon
    outside quoted phrases (`12:30`, `https://host:8080`, `my-text:123`) so it is literal."""
    by_lower = {c.lower(): fname for c, fname in col_to_field.items()}
    out: list[str] = []
    i, token_start = 0, True
    while i < len(q_str):
        ch = q_str[i]
        if token_start and (m := _SELECTOR_RE.match(q_str, i)) and (field := by_lower.get(m.group(2).lower())):
            out.append(f"{m.group(1)}{field}:")
            i, token_start = m.end(), False
            continue
        if ch == "\\":
            end = i + 2
        elif _opens_quote(q_str, i):
            end = _quote_end(q_str, i)
        else:
            end = i + 1
        out.append("\\:" if ch == ":" else q_str[i:end])
        i, token_start = end, ch.isspace() or ch == "("
    return "".join(out)


def without_negated(q_str: str) -> str:
    """`q_str` with its negated clauses (`-x`, `NOT x`, `-"x y"`, `-(x OR y)`, `-col:x`) blanked out."""
    out: list[str] = []
    i, token_start = 0, True
    while i < len(q_str):
        ch = q_str[i]
        after = q_str[i + 3 : i + 4]
        negated = token_start and (ch == "-" or (q_str.startswith("NOT", i) and (after.isspace() or after in ("(", '"'))))
        if negated:
            j = i + 1 if ch == "-" else i + 3
            while j < len(q_str) and q_str[j].isspace():
                j += 1
            depth = 0
            while j < len(q_str) and not (depth == 0 and (q_str[j].isspace() or q_str[j] == ")")):
                if q_str[j] == "\\":
                    j += 2
                    continue
                if _opens_quote(q_str, j):
                    j = _quote_end(q_str, j)
                    continue
                depth += {"(": 1, ")": -1}.get(q_str[j], 0)
                j += 1
            out.append(" ")
            i = j
            continue
        end = i + 2 if ch == "\\" else _quote_end(q_str, i) if _opens_quote(q_str, i) else i + 1
        out.append(q_str[i:end])
        i, token_start = end, ch.isspace() or ch == "("
    return "".join(out)


def _run_tantivy_query(
    index: Any,
    analyzer: Any,
    opts: _FtsOptions,
    col_to_field: dict[str, str],
    search_fields: tuple[str, ...],
    *,
    limit: int | None,
    offset: int,
    files: tuple[str, ...] | None = None,
    keys: list[str] | None = None,
) -> tuple[list[tuple[str, float]], Any, Any]:
    """Run Tantivy search with exact tie-boundary expansion, returning `(hits, searcher, parsed_query)`."""
    if limit == 0 or not analyzer.analyze(opts.query):
        return [], None, None
    searcher = index.searcher()
    num_docs = int(searcher.num_docs)
    if num_docs == 0:
        return [], searcher, None
    prepared = _prepare_tantivy_query(nfc(opts.query), col_to_field)
    parsed, errors = index.parse_query_lenient(
        prepared,
        list(search_fields),
        conjunction_by_default=opts.conjunctive,
    )
    if any("Only excluding terms given" in str(e) for e in errors):
        return [], searcher, parsed

    query = parsed
    for field, terms in (("_file", files), ("_key", keys)):
        if not terms:
            continue
        # Restrict candidates without affecting BM25 or snippet parsing.
        allowed = tantivy.Query.term_set_query(index.schema, field, list(terms))
        clause = tantivy.Query.const_score_query(allowed, 0.0)
        query = tantivy.Query.boolean_query([(tantivy.Occur.Must, query), (tantivy.Occur.Must, clause)])

    if limit is None:
        raw_hits = list(searcher.search(query, limit=num_docs).hits)
    else:
        needed = limit + offset
        fetch_limit = min(needed + 1, num_docs)
        while True:
            raw_hits = list(searcher.search(query, limit=fetch_limit).hits)
            if len(raw_hits) < fetch_limit or fetch_limit >= num_docs or len(raw_hits) <= needed:
                break
            boundary_score = float(raw_hits[needed - 1][0])
            if float(raw_hits[-1][0]) < boundary_score:
                break
            fetch_limit = min(fetch_limit * 2, num_docs)
        if len(raw_hits) > needed:
            boundary_score = float(raw_hits[needed - 1][0])
            raw_hits = [hit for hit in raw_hits if float(hit[0]) >= boundary_score]

    hits: list[tuple[str, float]] = []
    for score, addr in raw_hits:
        doc = searcher.doc(addr)
        key_val = doc.get_first("_key")
        if key_val is not None:
            hits.append((str(key_val), float(score)))
    return hits, searcher, parsed
