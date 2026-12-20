"""Persistent Tantivy full-text BM25 search over Laceleaf relations, tables, layers, and saved views.

Persists content-addressed Tantivy indexes under `<bucket>/indexes/fts/` so reopening a bucket
reuses saved indexes with zero rebuild when source data is unchanged, while falling back to
in-memory Tantivy on read-only buckets, saved views, or ad-hoc selections. `Bucket.search([...], query)`
searches multiple relations as one shared persisted corpus.

In an app, use the public calls, which also store and index the result in a bucket (one directory, three lines):

    b = laceleaf.open("project.bucket", create=True); b.sync_folder("files", "docs")
    laceleaf_tools.read_pages(b, "files")                             # PDF text, OCR for scans -> b["page_text"]
    hits = b.search(["page_text"], "harbor", snippets=True, highlights=True).rows()

This module is internal: its functions can change without notice.
"""
from __future__ import annotations

import re
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pyarrow as pa
import tantivy

from ..core.engine import (
    duckdb_evidence_ref,
    duckdb_ref,
    evidence_owner,
    project_search_chain,
    public_kind,
    split_relation_name,
)
from ..errors import LaceleafError
from ..schema import check_name, lit, q
from ..storage.handles import _meta, _relation, _set_meta
from ..units.citation_model import span_highlights
from . import fts_index as _fts_index
from .fts_index import TantivyHandle as TantivyHandle
from .fts_index import _FtsOptions as _FtsOptions
from .fts_index import prune_relation_indexes as prune_relation_indexes
from .fts_index import relation_data_fingerprint as relation_data_fingerprint

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..relation import Relation
    from ..storage.catalog import Revision

_SNIPPET_COLS: tuple[str, str, str] = ("snippet", "snippet_start", "match_spans")
_HIGHLIGHTS_COL = "highlights"
_HIGHLIGHTS_TYPE = pa.list_(
    pa.struct([(k, pa.float64()) for k in ("x0", "y0", "x1", "y1")] + [("page", pa.int64())])
)
_SURFACE_COL = "surface"
_SURFACE_TYPE = pa.struct([("unit_ref", pa.string()), ("page", pa.int64())])
# A Tantivy fragment budget, in UTF-8 bytes, that no stored text reaches: its one fragment is the whole text.
_WHOLE_TEXT_CHARS = 2**62
_SPAN_STRUCT_TYPE: pa.DataType = pa.struct([("start", pa.int64()), ("end", pa.int64())])
_SPANS_LIST_TYPE: pa.DataType = pa.list_(_SPAN_STRUCT_TYPE)

_STEMMERS: frozenset[str] = frozenset({
    "arabic", "danish", "dutch", "english", "finnish", "french", "german", "greek", "hungarian", "italian",
    "none", "norwegian", "porter", "portuguese", "romanian", "russian", "spanish", "swedish", "tamil", "turkish",
})


def _has_stopword_list(lang: str) -> bool:
    try:
        tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.simple()).filter(tantivy.Filter.stopword(lang))
    except ValueError:
        return False
    return True


# The languages Tantivy has a built-in stopword list for (no arabic, greek, romanian, tamil or turkish).
_STOPWORDS: frozenset[str] = frozenset(
    {"none", *(lang for lang in _STEMMERS - {"none", "porter"} if _has_stopword_list(lang))}
)
_WORD_CHAR_RE: re.Pattern[str] = re.compile(r"[^\W_]")


@dataclass(frozen=True, slots=True)
class _SearchPlan:
    """Validated search target specification pinned to one revision handle and snapshot."""

    bucket: Bucket
    opts: _FtsOptions
    cols: tuple[str, ...]
    search_cols: tuple[str, ...]
    rev_handle: Any
    rev: Revision | None = None
    data_fp: str | None = None
    rel: Relation | None = None
    multi_targets: tuple[tuple[str, Relation], ...] | None = None
    cite_layer: str | None = None
    hydrate_cols: tuple[str, ...] | None = None
    where: str | None = None
    params: tuple[Any, ...] | Mapping[str, Any] | None = None
    files: tuple[str, ...] | None = None
    file_col: str | None = None


@dataclass(frozen=True, slots=True)
class _PendingSearch:
    """Pending search relation state holding a `_SearchPlan` and pushed-down limit/offset."""

    plan: _SearchPlan
    limit: int | None
    offset: int = 0
    empty_arrow: pa.Table | None = None


@dataclass(frozen=True, slots=True)
class _SearchContext:
    """Open index, analyzer, field mapping, and DuckDB Arrow-join hydrator for one search execution."""

    index: Any
    analyzer: Any
    col_to_field: dict[str, str]
    search_fields: tuple[str, ...]
    snippet_fields: tuple[tuple[str, str], ...]
    hydrate: Callable[[list[tuple[str, float]], int | None, int, tuple[str, ...] | None], pa.Table]
    hydrate_live: (
        Callable[
            [duckdb.DuckDBPyConnection, list[tuple[str, float]], int | None, int, tuple[str, ...] | None],
            duckdb.DuckDBPyRelation | None,
        ]
        | None
    ) = None


_PENDING_SEARCHES: weakref.WeakKeyDictionary[Any, _PendingSearch] = weakref.WeakKeyDictionary()
_BIND_SNAPSHOTS: weakref.WeakKeyDictionary[Any, Relation] = weakref.WeakKeyDictionary()
_EMPTY_BASE_LOCK = threading.Lock()
_EMPTY_BASE_CACHE: weakref.WeakKeyDictionary[Any, dict[str, tuple[str, pa.Table]]] = weakref.WeakKeyDictionary()
_PENDING_RELATION_CLS: type[Relation] | None = None
_PENDING_PASSTHROUGH_ATTRS: frozenset[str] = frozenset({
    "columns", "types", "dtypes", "description", "type", "alias", "name", "summary",
    "limit", "fetchone", "show", "citations", "evidence", "plan", "run",
})


def _resolve_columns(
    rel_cols: Sequence[str], rel_types: Sequence[Any], *, column: str | None, columns: str | Sequence[str] | None,
) -> tuple[str, ...]:
    if column is not None and columns is not None:
        raise LaceleafError("invalid_argument", "pass either column= or columns=, not both")
    by_lower = {c.lower(): (c, str(t).upper()) for c, t in zip(rel_cols, rel_types, strict=True)}
    requested = _collect_requested_columns(by_lower, column=column, columns=columns)
    resolved: list[str] = []
    for name in requested:
        hit = by_lower.get(name.lower())
        if hit is None:
            raise LaceleafError("invalid_argument", f"column {name!r} does not exist on this relation")
        exact_name, dtype = hit
        if dtype not in ("VARCHAR", '"NULL"'):
            raise LaceleafError("invalid_argument", f"search column {exact_name!r} must be text (VARCHAR), not {dtype}")
        if exact_name not in resolved:
            resolved.append(exact_name)
    return tuple(resolved)


def _collect_requested_columns(
    by_lower: dict[str, tuple[str, str]], *, column: str | None, columns: str | Sequence[str] | None,
) -> list[str]:
    if column is not None:
        if not isinstance(column, str) or not column:
            raise LaceleafError("invalid_argument", f"column must be a non-empty string, not {column!r}")
        return [column]
    if columns is not None:
        if isinstance(columns, str):
            if not columns:
                raise LaceleafError("invalid_argument", "columns must not be empty")
            return [columns]
        if isinstance(columns, Sequence) and not isinstance(columns, (bytes, bytearray)) and len(columns) > 0:
            if not all(isinstance(c, str) and bool(c) for c in columns):
                raise LaceleafError("invalid_argument", "columns must be non-empty strings")
            return list(dict.fromkeys(columns))
        raise LaceleafError("invalid_argument", "columns must be a column name or non-empty sequence of column names")
    if "text" in by_lower:
        return [by_lower["text"][0]]
    raise LaceleafError("invalid_argument", "pass column= or columns= to specify which text column(s) to search")


def _resolve_fields(indexed_cols: tuple[str, ...], fields: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if fields is None:
        return None
    if isinstance(fields, str):
        raw = [fields]
    elif isinstance(fields, Sequence) and not isinstance(fields, (bytes, bytearray)) and len(fields) > 0:
        if not all(isinstance(f, str) and bool(f) for f in fields):
            raise LaceleafError("invalid_argument", "fields must be non-empty column names")
        raw = list(dict.fromkeys(fields))
    else:
        raise LaceleafError("invalid_argument", "fields must be a column name or non-empty sequence of column names")
    by_lower = {c.lower(): c for c in indexed_cols}
    out: list[str] = []
    for name in raw:
        exact = by_lower.get(name.lower())
        if exact is None:
            raise LaceleafError("invalid_argument", f"field {name!r} is not in indexed columns {list(indexed_cols)!r}")
        if exact not in out:
            out.append(exact)
    return tuple(out)


def _check_output_column_collisions(
    score_col: str, snippets: bool, rel_cols: Sequence[str], *, highlights: bool = False, surface: bool = False
) -> None:
    existing_lower = {c.lower() for c in rel_cols}
    if score_col.lower() in existing_lower:
        raise LaceleafError("invalid_argument", f"relation already has a column named {score_col!r}; pass score_column= with a different name")
    if snippets:
        for sc in _SNIPPET_COLS:
            if sc in existing_lower or sc == score_col.lower():
                raise LaceleafError("invalid_argument", f"snippets=True collides with existing column {sc!r}")
    if highlights and _HIGHLIGHTS_COL in (existing_lower | {score_col.lower()}):
        raise LaceleafError("invalid_argument", f"highlights=True collides with existing column {_HIGHLIGHTS_COL!r}")
    if surface and _SURFACE_COL in (existing_lower | {score_col.lower()}):
        raise LaceleafError("invalid_argument", f"surface=True collides with existing column {_SURFACE_COL!r}")


def _validate_options(opts: _FtsOptions, rel_cols: Sequence[str]) -> _FtsOptions:
    if not isinstance(opts.query, str):
        raise LaceleafError("invalid_argument", f"query must be a string, not {type(opts.query).__name__}")
    if opts.limit is not None and (type(opts.limit) is not int or opts.limit < 0):
        raise LaceleafError("invalid_argument", f"limit must be a non-negative integer or None, not {opts.limit!r}")
    if type(opts.offset) is not int or opts.offset < 0:
        raise LaceleafError("invalid_argument", f"offset must be a non-negative integer, not {opts.offset!r}")
    if not isinstance(opts.stemmer, str) or opts.stemmer.lower() not in _STEMMERS:
        raise LaceleafError("invalid_argument", f"unsupported stemmer {opts.stemmer!r}")
    if not isinstance(opts.stopwords, str) or opts.stopwords.lower() not in _STOPWORDS:
        raise LaceleafError(
            "invalid_argument",
            f"no built-in stopword list for stopwords={opts.stopwords!r}; use one of "
            f"{', '.join(sorted(_STOPWORDS - {'none'}))}, or pass stopwords='none'",
        )
    for opt_name, opt_val in (
        ("strip_accents", opts.strip_accents), ("lower", opts.lower),
        ("conjunctive", opts.conjunctive), ("snippets", opts.snippets),
        ("highlights", opts.highlights), ("surface", opts.surface),
    ):
        if type(opt_val) is not bool:
            raise LaceleafError("invalid_argument", f"{opt_name} must be a bool, not {opt_val!r}")
    if type(opts.snippet_chars) is not int or opts.snippet_chars < 1:
        raise LaceleafError("invalid_argument", f"snippet_chars must be a positive integer, not {opts.snippet_chars!r}")
    score_col = check_name(opts.score_column, "score_column")
    _check_output_column_collisions(score_col, opts.snippets, rel_cols, highlights=opts.highlights, surface=opts.surface)
    return replace(opts, stemmer=opts.stemmer.lower(), score_column=score_col)


def _duckdb_params(params: Sequence[Any] | Mapping[str, Any] | None) -> Any:
    if params is None:
        return None
    return list(params) if isinstance(params, Sequence) else dict(params)


def _resolve_files_filter(
    files: str | Sequence[str] | Relation | None,
    *,
    target_file_col: str | None,
) -> tuple[str, ...] | None:
    if files is None:
        return None
    if target_file_col is None:
        raise LaceleafError("invalid_argument", "files= requires the searched relation to have a 'file' column")
    if isinstance(files, str):
        return (files,)
    if isinstance(files, duckdb.DuckDBPyRelation):
        by_lower = {c.lower(): c for c in files.columns}
        if "file" not in by_lower:
            raise LaceleafError("invalid_argument", "files= Relation must have a 'file' column")
        fcol = by_lower["file"]
        rows = files.project(q(fcol)).distinct().fetchall()
        return tuple(dict.fromkeys(str(v) for (v,) in rows if v is not None))
    if isinstance(files, Sequence) and not isinstance(files, (bytes, bytearray)):
        if not all(isinstance(f, str) for f in files):
            raise LaceleafError(
                "invalid_argument",
                "files= must be a filename, sequence of filenames, or Relation with a 'file' column",
            )
        return tuple(dict.fromkeys(files))
    raise LaceleafError(
        "invalid_argument",
        "files= must be a filename, sequence of filenames, or Relation with a 'file' column",
    )


def _validate_where_and_files(
    rev_handle: Any,
    *,
    where: str | None,
    params: Sequence[Any] | Mapping[str, Any] | None,
    files: str | Sequence[str] | Relation | None,
    target_file_col: str | None,
    schema_table_fn: Callable[[], pa.Table],
    project: str | None = None,
) -> tuple[str | None, tuple[Any, ...] | Mapping[str, Any] | None, tuple[str, ...] | None]:
    from ..relation import _scrub_duckdb_error, _validate_filter_predicate

    if params is not None and where is None:
        raise LaceleafError("invalid_argument", "params= requires where=")
    norm_params: tuple[Any, ...] | Mapping[str, Any] | None = None
    if params is not None:
        if isinstance(params, (str, bytes, bytearray)) or not isinstance(params, (Sequence, Mapping)):
            raise LaceleafError("invalid_argument", "params must be a sequence or mapping, not a string or bytes")
        norm_params = tuple(params) if isinstance(params, Sequence) else dict(params)
    norm_where: str | None = None
    if where is not None:
        if not isinstance(where, str) or not where.strip():
            raise LaceleafError("invalid_argument", "where= must be a non-empty SQL predicate string")
        norm_where = where
        cur = rev_handle.con.cursor()
        try:
            if project is not None:
                cur.execute(f"SET search_path = {lit(','.join(project_search_chain(project)))}")
            _validate_filter_predicate(cur, norm_where)
            schema_tbl = schema_table_fn()
            cur.register("_laceleaf_filter_src", schema_tbl)
            try:
                sql = f"SELECT 1 FROM _laceleaf_filter_src WHERE ({norm_where}) LIMIT 0"
                if norm_params is not None:
                    cur.sql(sql, params=_duckdb_params(norm_params)).fetchall()
                else:
                    cur.sql(sql).fetchall()
            except duckdb.Error as exc:
                raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None
            finally:
                cur.unregister("_laceleaf_filter_src")
        finally:
            cur.close()
    norm_files = _resolve_files_filter(files, target_file_col=target_file_col)
    return norm_where, norm_params, norm_files


def _pin_handle_and_rev(bucket: Bucket, existing: Any = None) -> tuple[Any, Revision | None]:
    """Pin one `_RevisionHandle` (reusing `existing` when live) and capture its matching `Revision` if current."""
    if existing is not None and existing._state[0] is not None:
        with bucket.core._read_rev() as cur_rev:
            return existing, (cur_rev if cur_rev.revision == existing.revision else None)
    for _ in range(8):
        handle = bucket._acquire_handle()
        with bucket.core._read_rev() as cur_rev:
            if cur_rev.revision == handle.revision:
                return handle, cur_rev
    raise LaceleafError("conflict", "the bucket kept changing while pinning a search revision; try again")


def _open_target_in_handle(bucket: Bucket, name: str, rev_handle: Any, rev: Revision) -> Relation:
    """Open a named relation or `<rel>_evidence` view on an already-pinned `(rev_handle, rev)`."""
    if name in rev.relations and public_kind(rev.relations[name]) is not None:
        owner, sql_ref, ev = name, duckdb_ref(name), False
    elif (ev_owner := evidence_owner(name)) is not None and (d := rev.relations.get(ev_owner)) is not None and d.policy != "view" and public_kind(d) is not None and d.cite_columns:
        owner, sql_ref, ev = ev_owner, duckdb_evidence_ref(ev_owner, d), True
    else:
        raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket")
    cur = rev_handle.con.cursor()
    cur.execute(f"SET search_path = {lit(','.join(project_search_chain(split_relation_name(owner)[0])))}")
    return _relation(cur.sql(f"SELECT * FROM {sql_ref}"), bucket, collection=None if ev else name, evidence=ev, rev_handle=rev_handle)


def _unspaced_terms(query: str) -> tuple[str, ...]:
    """The runs of unspaced-script chars in the query's non-negated clauses, longest first ("กระทรวง", "李明")."""
    runs = _fts_index.unspaced_runs(_fts_index.nfc(_fts_index.without_negated(query)))
    return tuple(sorted(set(runs), key=len, reverse=True))


def _first_term(norm: str, terms: Sequence[str]) -> tuple[int, int] | None:
    """The span of the earliest query word in `norm`; at one position the longer word wins."""
    hit = min(((pos, -len(t)) for t in terms if (pos := norm.find(t)) >= 0), default=None)
    return None if hit is None else (hit[0], hit[0] - hit[1])


def _unspaced_spans(norm: str, spans: list[tuple[int, int]], terms: Sequence[str]) -> list[tuple[int, int]]:
    """Tantivy highlights each matched char of an unspaced script on its own, wherever it occurs. Keep the other
    spans as they are; merge touching unspaced chars into runs and keep only the query's own words inside them."""
    out: list[tuple[int, int]] = []
    runs: list[list[int]] = []
    for start, end in sorted(spans):
        if end - start != 1 or _fts_index.unspaced_runs(norm[start:end]) != [norm[start:end]]:
            out.append((start, end))
        elif runs and start <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end])
    for start, end in runs:
        pos = start
        while (hit := _first_term(norm[pos:end], terms)) is not None:
            out.append((pos + hit[0], pos + hit[1]))
            pos += hit[1]
    return sorted(out)


def _highlights(gen: Any, fname: str, text: str) -> tuple[int, int, list[tuple[int, int]]]:
    """Tantivy's best fragment of `text` and its highlighted spans, as char offsets into `text`."""
    doc = tantivy.Document()
    doc.add_text(fname, text)
    sn = gen.snippet_from_doc(doc)
    fr = sn.fragment_range()
    ranges = [(fr.start + r.start, fr.start + r.end) for r in sn.highlighted() if r.end > r.start]
    # Byte offsets to char offsets in one pass: decode each byte between consecutive offsets once.
    chars: dict[int, int] = {}
    data, prev_byte, prev_char = text.encode("utf-8"), 0, 0
    for off in sorted({fr.start, fr.end, *(o for r in ranges for o in r)}):
        prev_char += len(data[prev_byte:off].decode("utf-8"))
        chars[off], prev_byte = prev_char, off
    return chars[fr.start], chars[fr.end], [(chars[a], chars[z]) for a, z in ranges]


def _window(norm: str, start: int, end: int, budget: int) -> tuple[int, int]:
    """`[start, end)` widened on both sides to at most `budget` UTF-8 bytes, the unit of Tantivy's fragments."""
    room = budget - len(norm[start:end].encode("utf-8"))
    left = room // 2
    while start > 0 and (w := len(norm[start - 1].encode("utf-8"))) <= left:
        start, left, room = start - 1, left - w, room - w
    while end < len(norm) and (w := len(norm[end].encode("utf-8"))) <= room:
        end, room = end + 1, room - w
    while start > 0 and (w := len(norm[start - 1].encode("utf-8"))) <= room:
        start, room = start - 1, room - w
    return start, end


def _snippet_for_text(
    generators: Sequence[tuple[str, Any, Any]],
    row_texts: Sequence[str | None],
    snippet_chars: int,
    terms: Sequence[str] = (),
) -> tuple[str | None, int | None, list[dict[str, int]], int | None]:
    """The matched fragment of one row, where it starts, the span of every match in that field's whole text (all
    as 0-based Python char offsets), and the index of that field in `generators`.

    Each generator triple is (field, snippet generator, whole-text generator). Tantivy indexed the NFC form of the
    text; offsets and the fragment are mapped back to the stored text.
    """
    fallback_text: str | None = None
    for i, ((fname, gen, full_gen), text_val) in enumerate(zip(generators, row_texts, strict=True)):
        if text_val is None:
            continue
        if fallback_text is None:
            fallback_text = text_val
        norm = _fts_index.nfc(text_val)
        start, end, hl = _highlights(gen, fname, norm)
        spans = _unspaced_spans(norm, hl, terms)
        if not spans and terms and (word := _first_term(norm, terms)) is not None:
            # Tantivy scores fragments by single chars of an unspaced script, so in a long text it can pick one of
            # scattered common chars over the query word itself. Show the text around the first query word.
            start, end = _window(norm, *word, snippet_chars)
            _s, _e, hl = _highlights(gen, fname, norm[start:end])
        if not hl:
            continue
        if (start, end) != (0, len(norm)):
            # The whole-text generator's one fragment is the whole text, so it highlights every match in it.
            hl = _highlights(full_gen, fname, norm)[2]
        spans = _unspaced_spans(norm, hl, terms)
        orig = _fts_index.nfc_offsets(text_val)[1] if norm is not text_val else None
        at: Callable[[int], int] = (lambda i: i) if orig is None else orig.__getitem__
        return text_val[at(start) : at(end)], at(start), [{"start": at(a), "end": at(z)} for a, z in spans], i
    if fallback_text is None:
        return None, None, [], None
    return fallback_text[:snippet_chars], 0, [], None


def _append_empty_snippet_columns(table: pa.Table) -> pa.Table:
    return (
        table.append_column("snippet", pa.array([], type=pa.string()))
        .append_column("snippet_start", pa.array([], type=pa.int64()))
        .append_column("match_spans", pa.array([], type=_SPANS_LIST_TYPE))
    )


def _append_empty_output_columns(table: pa.Table, opts: _FtsOptions) -> pa.Table:
    if opts.snippets:
        table = _append_empty_snippet_columns(table)
    if opts.highlights:
        table = table.append_column(_HIGHLIGHTS_COL, pa.array([], type=_HIGHLIGHTS_TYPE))
    if opts.surface:
        table = table.append_column(_SURFACE_COL, pa.array([], type=_SURFACE_TYPE))
    return table


_PHRASE_QUERY_RE: re.Pattern[str] = re.compile(r'\s*"([^"]+)"\s*')


def _phrase_terms(analyzer: Any, phrase: str) -> int:
    """How many match spans one occurrence of `phrase` has: one per indexed word, and one per run of an unspaced
    script, which `_unspaced_spans` gives as a single span."""
    norm = _fts_index.nfc(phrase)
    runs = _fts_index.unspaced_runs(norm)
    for run in runs:
        norm = norm.replace(run, " ")
    return len(analyzer.analyze(norm)) + len(runs)


def _occurrences(
    text: str, spans: Sequence[Mapping[str, int]], analyzer: Any, phrase_terms: int = 1
) -> list[tuple[int, int]]:
    """The match spans merged into occurrences: spans with nothing the index would keep between them (space,
    punctuation, stopwords) are one occurrence, so a phrase is one. An occurrence of fewer than `phrase_terms`
    spans is dropped: Tantivy marks a phrase's words wherever they occur, also outside the phrase."""
    runs: list[list[int]] = []
    for span in spans:
        start, end = span["start"], span["end"]
        if runs and not analyzer.analyze(text[runs[-1][1] : start]):
            runs[-1][1:] = [max(runs[-1][1], end), runs[-1][2] + 1]
        else:
            runs.append([start, end, 1])
    return [(start, end) for start, end, n in runs if n >= phrase_terms]


def _cite_surface_dict(cite: Any) -> dict[str, Any] | None:
    try:
        surf = cite._surface()
        if surf is None or surf._path is None:
            return None
        surf.path  # noqa: B018 - matches Citation.to_dict() for gone copy=False files
        return {"unit_ref": surf.unit_ref, "page": surf.page}
    except LaceleafError as exc:
        if exc.code == "gone":
            return None
        raise


def _hit_surface(bucket: Bucket, unit_ref: str | None) -> dict[str, Any] | None:
    """Resolve `{"unit_ref", "page"}` for a hit row via `cite._surface()`, without leaving unsaved cites."""
    if unit_ref is None:
        return None
    unsaved = bucket.core._unsaved_cites
    known = len(unsaved)
    try:
        cite = bucket.cite(unit_ref)
    except LaceleafError as exc:
        if exc.code in ("unknown_ref", "gone"):
            return None
        raise
    if len(unsaved) > known:
        unsaved.pop(cite.ref, None)
    return _cite_surface_dict(cite)


def _hit_highlights_and_surface(  # noqa: PLR0913
    bucket: Bucket, unit_ref: str | None, field: str | None, text: str | None, spans: Sequence[Mapping[str, int]],
    analyzer: Any, phrase_terms: int, *, need_surface: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The page boxes of every match occurrence in one hit row, sharing the cite lookup with `surface` when needed."""
    if unit_ref is None or field is None or text is None or not spans:
        return [], (_hit_surface(bucket, unit_ref) if need_surface else None)
    occurrences = _occurrences(text, spans, analyzer, phrase_terms)
    if not occurrences:
        return [], (_hit_surface(bucket, unit_ref) if need_surface else None)
    unsaved = bucket.core._unsaved_cites
    known = len(unsaved)
    cite = bucket.cite(unit_ref, field=field, start=occurrences[0][0], end=occurrences[0][1])
    if len(unsaved) > known:
        # Placing boxes is not minting a citation: forget the one cite() registered for reading back.
        unsaved.pop(cite.ref, None)
    boxes = span_highlights(cite, occurrences)
    hl = [
        {"x0": b.x0, "y0": b.y0, "x1": b.x1, "y1": b.y1, "page": b.page} for per in boxes for b in per
    ]
    surf = _cite_surface_dict(cite) if need_surface else None
    return hl, surf


def _build_snippet_generators(
    searcher: Any, parsed: Any, index: Any, snippet_fields: tuple[tuple[str, str], ...], snippet_chars: int,
) -> list[tuple[str, Any, Any]]:
    generators: list[tuple[str, Any, Any]] = []
    for _col_name, fname in snippet_fields:
        gen = tantivy.SnippetGenerator.create(searcher, parsed, index.schema, fname)
        gen.set_max_num_chars(snippet_chars)
        full_gen = tantivy.SnippetGenerator.create(searcher, parsed, index.schema, fname)
        full_gen.set_max_num_chars(_WHOLE_TEXT_CHARS)
        generators.append((fname, gen, full_gen))
    return generators


def _append_hit_columns(
    table: pa.Table,
    *,
    bucket: Bucket,
    index: Any,
    analyzer: Any,
    searcher: Any,
    parsed: Any,
    snippet_fields: tuple[tuple[str, str], ...],
    opts: _FtsOptions,
    cite_fields: Sequence[str | None] | None = None,
) -> pa.Table:
    """Append snippet (`snippets=True`), `highlights` (`highlights=True`), and `surface` (`surface=True`) columns."""
    if not (opts.snippets or opts.highlights or opts.surface):
        return table
    n = table.num_rows
    if n == 0:
        return _append_empty_output_columns(table, opts)
    unit_refs = table.column("unit_ref").to_pylist() if "unit_ref" in table.column_names else [None] * n
    if not (opts.snippets or opts.highlights):
        return table.append_column(_SURFACE_COL, pa.array([_hit_surface(bucket, u) for u in unit_refs], type=_SURFACE_TYPE))
    if searcher is None or parsed is None:
        return _append_empty_output_columns(table, opts)
    generators = _build_snippet_generators(searcher, parsed, index, snippet_fields, opts.snippet_chars)
    col_lists = [
        [None if v is None else str(v) for v in table.column(col_name).to_pylist()]
        for col_name, _fname in snippet_fields
    ]
    terms = _unspaced_terms(opts.query)
    phrase = _PHRASE_QUERY_RE.fullmatch(opts.query)
    phrase_terms = _phrase_terms(analyzer, phrase.group(1)) if phrase else 1
    snippets_out: list[str | None] = []
    starts_out: list[int | None] = []
    spans_out: list[list[dict[str, int]]] = []
    highlights_out: list[list[dict[str, Any]]] = []
    surfaces_out: list[dict[str, Any] | None] = []
    for i in range(n):
        row_vals = tuple(col_lists[j][i] for j in range(len(snippet_fields)))
        frag, start_pos, spans, field_idx = _snippet_for_text(generators, row_vals, opts.snippet_chars, terms)
        snippets_out.append(frag)
        starts_out.append(start_pos)
        spans_out.append(spans)
        if opts.highlights:
            field, text = (None, None) if field_idx is None else (snippet_fields[field_idx][0], row_vals[field_idx])
            if field is not None and cite_fields is not None:
                field = cite_fields[i]
            hl, surf = _hit_highlights_and_surface(
                bucket, unit_refs[i], field, text, spans, analyzer, phrase_terms, need_surface=opts.surface,
            )
            highlights_out.append(hl)
            surfaces_out.append(surf)
        elif opts.surface:
            surfaces_out.append(_hit_surface(bucket, unit_refs[i]))
    if opts.snippets:
        table = (
            table.append_column("snippet", pa.array(snippets_out, type=pa.string()))
            .append_column("snippet_start", pa.array(starts_out, type=pa.int64()))
            .append_column("match_spans", pa.array(spans_out, type=_SPANS_LIST_TYPE))
        )
    if opts.highlights:
        table = table.append_column(_HIGHLIGHTS_COL, pa.array(highlights_out, type=_HIGHLIGHTS_TYPE))
    if opts.surface:
        table = table.append_column(_SURFACE_COL, pa.array(surfaces_out, type=_SURFACE_TYPE))
    return table


_CITE_LIST_TYPE = pa.list_(pa.string())


def _cite_list_array(arr: Any, n: int) -> Any:
    """A searched relation's `cite` as a list of refs; a declared single-citation column becomes a one-element list."""
    if arr is None:
        return pa.nulls(n, _CITE_LIST_TYPE)
    arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        return arr.cast(_CITE_LIST_TYPE)
    refs = arr.cast(pa.string()).to_pylist()
    return pa.array([None if r is None else [r] for r in refs], type=_CITE_LIST_TYPE)


_MULTI_COLUMNS = ("found_in", "unit_ref", "file", "page", "t0", "t1", "text", "cite")


def _multi_table(
    found_in: Any, unit_ref: Any, file: Any, page: Any, t0: Any, t1: Any, text: Any, cite: Any,
) -> pa.Table:
    return pa.table(dict(zip(_MULTI_COLUMNS, (found_in, unit_ref, file, page, t0, t1, text, cite), strict=True)))


def _empty_multi_base_arrow() -> pa.Table:
    empty = pa.array([], type=pa.string())
    empty_f64 = pa.array([], type=pa.float64())
    return _multi_table(
        empty, empty, empty, pa.array([], type=pa.int64()), empty_f64, empty_f64, empty,
        pa.array([], type=_CITE_LIST_TYPE),
    )


def _empty_multi_arrow(opts: _FtsOptions) -> pa.Table:
    tbl = _empty_multi_base_arrow().append_column(opts.score_column, pa.array([], type=pa.float64()))
    return _append_empty_output_columns(tbl, opts)


def _empty_base_arrow(plan: _SearchPlan) -> pa.Table:
    assert plan.rel is not None
    rel_name = plan.rel.name
    if plan.data_fp is not None and rel_name is not None:
        core = plan.bucket.core
        with _EMPTY_BASE_LOCK:
            cached = _EMPTY_BASE_CACHE.get(core, {}).get(rel_name)
        if cached is not None and cached[0] == plan.data_fp:
            return cached[1]
        base_arrow = plan.rel.limit(0).to_arrow_table()
        with _EMPTY_BASE_LOCK:
            _EMPTY_BASE_CACHE.setdefault(core, {})[rel_name] = (plan.data_fp, base_arrow)
        return base_arrow
    return plan.rel.limit(0).to_arrow_table()


def _empty_arrow_for_plan(plan: _SearchPlan) -> pa.Table:
    if plan.multi_targets is not None:
        empty_arrow = _empty_multi_arrow(plan.opts)
    else:
        base_arrow = _empty_base_arrow(plan)
        empty_arrow = _append_empty_output_columns(
            base_arrow.append_column(plan.opts.score_column, pa.array([], type=pa.float64())), plan.opts
        )
    if plan.hydrate_cols is not None:
        return empty_arrow.select(list(plan.hydrate_cols))
    return empty_arrow


def _plan_cursor_with_handle(plan: _SearchPlan) -> tuple[duckdb.DuckDBPyConnection, Any]:
    if plan.bucket._closed:
        raise LaceleafError("closed", "bucket is closed")
    h = plan.rev_handle
    if h is not None and h._state[0] is not None:
        if plan.rel is not None:
            con = getattr(plan.rel, "_con", None)
            if con is not None:
                return con, h
        return h.con.cursor(), h
    return plan.bucket._cursor_with_handle()


def _fresh_plan_cursor(plan: _SearchPlan) -> duckdb.DuckDBPyConnection:
    if plan.bucket._closed:
        raise LaceleafError("closed", "bucket is closed")
    h = plan.rev_handle
    if h is not None and h._state[0] is not None and h.con is not None:
        return h.con.cursor()
    cur, handle = plan.bucket._cursor_with_handle()
    return handle.con.cursor() if handle.con is not None else cur.cursor()


def _empty_bound_relation(plan: _SearchPlan) -> Relation:
    cur, handle = _plan_cursor_with_handle(plan)
    cite_layer = plan.cite_layer if plan.hydrate_cols is None else None
    return _relation(cur.from_arrow(_empty_arrow_for_plan(plan)), plan.bucket, cite_layer=cite_layer, rev_handle=handle)


def _limit_clause(limit: int | None, offset: int) -> str:
    if limit is None and offset == 0:
        return ""
    if limit is None:
        return f" OFFSET {offset}"
    if offset == 0:
        return f" LIMIT {limit}"
    return f" LIMIT {limit} OFFSET {offset}"


def _unique_col(base: str, used: set[str]) -> str:
    cand = base
    idx = 0
    while cand.lower() in used:
        idx += 1
        cand = f"{base}_{idx}"
    used.add(cand.lower())
    return cand


def _load_ephemeral_table(plan: _SearchPlan) -> tuple[pa.Table, tuple[str, ...], tuple[str, ...]]:
    if plan.multi_targets is None:
        assert plan.rel is not None
        return plan.rel.to_arrow_table(), plan.cols, plan.search_cols
    col_lower = plan.cols[0].lower()
    parts: list[pa.Table] = []
    for rel_name, rel_obj in plan.multi_targets:
        arrow_in = rel_obj.to_arrow_table()
        if arrow_in.num_rows == 0:
            continue
        n = arrow_in.num_rows
        by_lower = {c.lower(): c for c in arrow_in.column_names}
        parts.append(_multi_table(
            pa.array([rel_name] * n, type=pa.string()),
            arrow_in.column(by_lower["unit_ref"]).cast(pa.string()) if "unit_ref" in by_lower else pa.nulls(n, pa.string()),
            arrow_in.column(by_lower["file"]).cast(pa.string()) if "file" in by_lower else pa.nulls(n, pa.string()),
            _page_numbers(arrow_in.column(by_lower["page"])) if "page" in by_lower else pa.nulls(n, pa.int64()),
            _float_numbers(arrow_in.column(by_lower["t0"])) if "t0" in by_lower else pa.nulls(n, pa.float64()),
            _float_numbers(arrow_in.column(by_lower["t1"])) if "t1" in by_lower else pa.nulls(n, pa.float64()),
            arrow_in.column(by_lower[col_lower]).cast(pa.string()),
            _cite_list_array(arrow_in.column(by_lower["cite"]) if "cite" in by_lower else None, n),
        ))
    if not parts:
        empty = pa.array([], type=pa.string())
        empty_f64 = pa.array([], type=pa.float64())
        return (
            _multi_table(
                empty, empty, empty, pa.array([], type=pa.int64()), empty_f64, empty_f64, empty,
                pa.array([], type=_CITE_LIST_TYPE),
            ),
            ("text",), ("text",),
        )
    return pa.concat_tables(parts), ("text",), ("text",)


def _page_numbers(arr: Any) -> pa.Array:
    """A relation's `page` column as whole numbers, NULL where a value is not one."""
    out: list[int | None] = []
    for v in arr.to_pylist():
        try:
            out.append(None if v is None or isinstance(v, bool) else int(v))
        except (TypeError, ValueError):
            out.append(None)
    return pa.array(out, type=pa.int64())


def _float_numbers(arr: Any) -> pa.Array:
    """A relation's `t0`/`t1` column as floats, NULL where a value is not one."""
    out: list[float | None] = []
    for v in arr.to_pylist():
        try:
            out.append(None if v is None or isinstance(v, bool) else float(v))
        except (TypeError, ValueError):
            out.append(None)
    return pa.array(out, type=pa.float64())


def _hydrate_select_sql(cols: tuple[str, ...], score_col: str) -> str:
    score_lower = score_col.lower()
    parts: list[str] = []
    for col in cols:
        if col.lower() == score_lower:
            parts.append(f"m.{q(score_col)} AS {q(col)}")
        else:
            parts.append(f"src.{q(col)} AS {q(col)}")
    return ", ".join(parts)


def _hits_key_col(score_col: str) -> str:
    return "_laceleaf_fts_key" if score_col.lower() != "_laceleaf_fts_key" else "_laceleaf_fts_key_1"


def _hydrate_hits_join(  # noqa: PLR0913
    con: duckdb.DuckDBPyConnection,
    *,
    src_sql: str,
    default_select: str,
    join_key_sql: str,
    tie_col_sql: str,
    score_col: str,
    hits: list[tuple[str, float]],
    lim: int | None,
    off: int,
    cols: tuple[str, ...] | None,
    src_table: pa.Table | None = None,
    where: str | None = None,
    params: Sequence[Any] | Mapping[str, Any] | None = None,
    file_filter: tuple[str, ...] | None = None,
    file_col: str | None = None,
) -> pa.Table:
    from ..relation import _scrub_duckdb_error

    key_col = _hits_key_col(score_col)
    hits_tbl = pa.table({
        key_col: pa.array([k for k, _ in hits], type=pa.string()),
        score_col: pa.array([s for _, s in hits], type=pa.float64()),
    })
    select_sql = default_select if cols is None else _hydrate_select_sql(cols, score_col)
    where_clauses: list[str] = []
    if where is not None:
        where_clauses.append(f"({where})")
    if file_filter is not None:
        assert file_col is not None
        where_clauses.append(f"{q(file_col)} IN (SELECT file FROM _laceleaf_fts_files)")
    filtered_src = f"(SELECT * FROM {src_sql} WHERE {' AND '.join(where_clauses)})" if where_clauses else src_sql
    sql = (
        f"SELECT {select_sql} FROM {filtered_src} src "
        f"JOIN _laceleaf_fts_hits m ON src.{join_key_sql} = m.{q(key_col)} "
        f"ORDER BY m.{q(score_col)} DESC, src.{tie_col_sql} ASC{_limit_clause(lim, off)}"
    )
    con.register("_laceleaf_fts_hits", hits_tbl)
    if src_table is not None:
        con.register("_laceleaf_fts_src", src_table)
    if file_filter is not None:
        con.register("_laceleaf_fts_files", pa.table({"file": pa.array(list(file_filter), type=pa.string())}))
    try:
        bound_params = _duckdb_params(params)
        rel = con.sql(sql, params=bound_params) if bound_params is not None else con.sql(sql)
        return rel.to_arrow_table()
    except duckdb.Error as exc:
        raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None
    finally:
        con.unregister("_laceleaf_fts_hits")
        if src_table is not None:
            con.unregister("_laceleaf_fts_src")
        if file_filter is not None:
            con.unregister("_laceleaf_fts_files")


def _hydrate_hits_live(  # noqa: PLR0913
    con: duckdb.DuckDBPyConnection,
    *,
    src_sql: str,
    default_select: str,
    join_key_sql: str,
    tie_col_sql: str,
    score_col: str,
    hits: list[tuple[str, float]],
    lim: int | None,
    off: int,
    cols: tuple[str, ...] | None,
) -> duckdb.DuckDBPyRelation:
    key_col = _hits_key_col(score_col)
    hits_rel = con.from_arrow(pa.table({
        key_col: pa.array([k for k, _ in hits], type=pa.string()),
        score_col: pa.array([s for _, s in hits], type=pa.float64()),
    }))
    select_sql = default_select if cols is None else _hydrate_select_sql(cols, score_col)
    sql = (
        f"SELECT {select_sql} FROM {src_sql} src "
        f"JOIN _laceleaf_fts_hits m ON src.{join_key_sql} = m.{q(key_col)} "
        f"ORDER BY m.{q(score_col)} DESC, src.{tie_col_sql} ASC{_limit_clause(lim, off)}"
    )
    out = hits_rel.query("_laceleaf_fts_hits", sql)
    assert out is not None
    return out


def _build_multi_hits_payload(  # noqa: PLR0913
    hits: list[tuple[str, float]],
    *,
    targets: tuple[str, ...],
    col: str,
    cite_types: dict[str, str],
    rel_cols: dict[str, dict[str, str]],
    score_col: str,
    lim: int | None,
    off: int,
    where: str | None = None,
    file_filter: tuple[str, ...] | None = None,
) -> tuple[pa.Table, str] | None:
    if len(targets) > 1:
        rels_out: list[str] = []
        keys_out: list[str] = []
        scores_out: list[float] = []
        for raw_key, score in hits:
            r_name, sep, u_ref = raw_key.partition("\x00")
            if sep:
                rels_out.append(r_name)
                keys_out.append(u_ref)
                scores_out.append(score)
    else:
        rels_out = [targets[0]] * len(hits)
        keys_out = [k for k, _ in hits]
        scores_out = [s for _, s in hits]
    if not keys_out:
        return None
    matched_rels = tuple(dict.fromkeys(rels_out))
    used = {score_col.lower()}
    rel_col = _unique_col("_laceleaf_fts_rel", used)
    key_col = _unique_col("_laceleaf_fts_key", used)
    hits_tbl = pa.table({
        rel_col: pa.array(rels_out, type=pa.string()),
        key_col: pa.array(keys_out, type=pa.string()),
        score_col: pa.array(scores_out, type=pa.float64()),
    })
    col_expr = f"CAST(src.{q(col)} AS VARCHAR)"
    rel_col_q, key_col_q = q(rel_col), q(key_col)
    branches: list[str] = []
    for r_name in matched_rels:
        c_type = cite_types.get(r_name)
        cite_expr = (
            "NULL::VARCHAR[]" if c_type is None
            else "CAST(src.cite AS VARCHAR[])" if c_type.endswith("[]")
            else "CASE WHEN src.cite IS NULL THEN NULL ELSE [CAST(src.cite AS VARCHAR)] END"
        )
        present = rel_cols.get(r_name, {})
        file_expr = f"CAST(src.{q(present['file'])} AS VARCHAR)" if "file" in present else "NULL::VARCHAR"
        page_expr = f"TRY_CAST(src.{q(present['page'])} AS BIGINT)" if "page" in present else "NULL::BIGINT"
        t0_expr = f"TRY_CAST(src.{q(present['t0'])} AS DOUBLE)" if "t0" in present else "CAST(NULL AS DOUBLE)"
        t1_expr = f"TRY_CAST(src.{q(present['t1'])} AS DOUBLE)" if "t1" in present else "CAST(NULL AS DOUBLE)"
        branches.append(
            f"SELECT {lit(r_name)} AS found_in, CAST(src.unit_ref AS VARCHAR) AS unit_ref, "
            f"{file_expr} AS file, {page_expr} AS page, {t0_expr} AS t0, {t1_expr} AS t1, "
            f"{col_expr} AS text, {cite_expr} AS cite, m.{q(score_col)} "
            f"FROM {duckdb_ref(r_name)} src "
            f"JOIN _laceleaf_fts_hits m ON m.{rel_col_q} = {lit(r_name)} AND src.unit_ref = m.{key_col_q}"
        )
    where_clauses: list[str] = []
    if where is not None:
        where_clauses.append(f"({where})")
    if file_filter is not None:
        where_clauses.append('_multi."file" IN (SELECT file FROM _laceleaf_fts_files)')
    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    sql = (
        f"SELECT * FROM ({' UNION ALL '.join(branches)}) _multi"
        f"{where_sql} "
        f"ORDER BY {q(score_col)} DESC, unit_ref ASC, found_in ASC{_limit_clause(lim, off)}"
    )
    return hits_tbl, sql


@contextmanager
def _open_multi_context(plan: _SearchPlan) -> Iterator[_SearchContext]:
    from ..relation import _scrub_duckdb_error

    assert plan.multi_targets is not None
    assert plan.data_fp is not None
    opts = plan.opts
    score_col = opts.score_column
    targets = tuple(sorted(name for name, _ in plan.multi_targets))
    col = plan.cols[0]
    handle = _fts_index._ensure_tantivy_index(
        plan.bucket, targets, plan.cols, plan.opts, data_fp=plan.data_fp, rev_handle=plan.rev_handle
    )
    cite_types: dict[str, str] = {}
    rel_cols: dict[str, dict[str, str]] = {}
    for name, rel_obj in plan.multi_targets:
        rel_cols[name] = {c.lower(): c for c in rel_obj.columns}
        for c, t in zip(rel_obj.columns, rel_obj.types, strict=True):
            if c.lower() == "cite":
                cite_types[name] = str(t).upper()

    def hydrate_multi(
        hits: list[tuple[str, float]],
        lim: int | None,
        off: int,
        _cols: tuple[str, ...] | None = None,
    ) -> pa.Table:
        payload = _build_multi_hits_payload(
            hits, targets=targets, col=col, cite_types=cite_types, rel_cols=rel_cols, score_col=score_col,
            lim=lim, off=off, where=plan.where, file_filter=plan.files,
        )
        if payload is None:
            return _empty_multi_arrow(opts)
        hits_tbl, sql = payload
        cur = plan.rev_handle.con.cursor()
        try:
            cur.register("_laceleaf_fts_hits", hits_tbl)
            if plan.files is not None:
                cur.register("_laceleaf_fts_files", pa.table({"file": pa.array(list(plan.files), type=pa.string())}))
            try:
                bound_params = _duckdb_params(plan.params)
                rel = cur.sql(sql, params=bound_params) if bound_params is not None else cur.sql(sql)
                return rel.to_arrow_table()
            except duckdb.Error as exc:
                raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None
            finally:
                cur.unregister("_laceleaf_fts_hits")
                if plan.files is not None:
                    cur.unregister("_laceleaf_fts_files")
        finally:
            cur.close()

    def hydrate_multi_live(
        con: duckdb.DuckDBPyConnection,
        hits: list[tuple[str, float]],
        lim: int | None,
        off: int,
        _cols: tuple[str, ...] | None = None,
    ) -> duckdb.DuckDBPyRelation | None:
        payload = _build_multi_hits_payload(
            hits, targets=targets, col=col, cite_types=cite_types, rel_cols=rel_cols, score_col=score_col,
            lim=lim, off=off,
        )
        if payload is None:
            return None
        hits_tbl, sql = payload
        out = con.from_arrow(hits_tbl).query("_laceleaf_fts_hits", sql)
        assert out is not None
        return out

    yield _SearchContext(
        index=handle.index,
        analyzer=handle.analyzer,
        col_to_field={col: "f0"},
        search_fields=("f0",),
        snippet_fields=(("text", "f0"),),
        hydrate=hydrate_multi,
        hydrate_live=hydrate_multi_live,
    )


@contextmanager
def _open_ephemeral_context(plan: _SearchPlan) -> Iterator[_SearchContext | None]:
    opts = plan.opts
    score_col = opts.score_column
    ephem_con = plan.rev_handle.con.cursor()
    try:
        if plan.where is not None and plan.rel is not None and plan.rel.name is not None:
            proj = split_relation_name(plan.rel.name)[0]
            if proj is not None:
                ephem_con.execute(f"SET search_path = {lit(','.join(project_search_chain(proj)))}")
        source_table, eff_cols, eff_search_cols = _load_ephemeral_table(plan)
        if source_table.num_rows == 0:
            yield None
            return
        orig_names = list(source_table.column_names)
        used = {c.lower() for c in orig_names}
        used.add(score_col.lower())
        key_col = _unique_col("_laceleaf_fts_key", used)
        ord_col = _unique_col("_laceleaf_fts_ord", used)
        n = source_table.num_rows
        indexed_table = source_table.append_column(
            key_col, pa.array([str(i) for i in range(n)], type=pa.string())
        ).append_column(ord_col, pa.array(range(n), type=pa.int64()))

        analyzer = _fts_index._build_tantivy_analyzer(opts)
        field_names = tuple(f"f{i}" for i in range(len(eff_cols)))
        index = _fts_index._new_index(field_names, analyzer)
        _fts_index._write_batches_to_index(
            index, _fts_index._table_index_batches(indexed_table, key_col, eff_cols), field_names
        )
        index.reload()

        query_col_to_field = {c: f"f{i}" for i, c in enumerate(plan.cols)}
        eff_col_to_field = {c: f"f{i}" for i, c in enumerate(eff_cols)}
        select_cols = ", ".join(f"src.{q(c)}" for c in orig_names)
        default_select = f"{select_cols}, m.{q(score_col)}"
        key_q, ord_q = q(key_col), q(ord_col)

        def hydrate_ephemeral(
            hits: list[tuple[str, float]],
            lim: int | None,
            off: int,
            cols: tuple[str, ...] | None = None,
        ) -> pa.Table:
            return _hydrate_hits_join(
                ephem_con,
                src_sql="_laceleaf_fts_src",
                default_select=default_select,
                join_key_sql=key_q,
                tie_col_sql=ord_q,
                score_col=score_col,
                hits=hits,
                lim=lim,
                off=off,
                cols=cols,
                src_table=indexed_table,
                where=plan.where,
                params=plan.params,
                file_filter=plan.files,
                file_col=plan.file_col,
            )

        yield _SearchContext(
            index=index,
            analyzer=analyzer,
            col_to_field=query_col_to_field,
            search_fields=tuple(query_col_to_field[c] for c in plan.search_cols),
            snippet_fields=tuple((c, eff_col_to_field[c]) for c in eff_search_cols),
            hydrate=hydrate_ephemeral,
        )
    finally:
        ephem_con.close()


@contextmanager
def _open_search_context(plan: _SearchPlan) -> Iterator[_SearchContext | None]:
    """Open the appropriate Tantivy index (persisted or ephemeral) and pinned DuckDB Arrow-join hydrator."""
    score_col = plan.opts.score_column
    if plan.multi_targets is None:
        assert plan.rel is not None
        rel_name = plan.rel.name
        if plan.data_fp is not None and rel_name is not None:
            handle = _fts_index._ensure_tantivy_index(
                plan.bucket, (rel_name,), plan.cols, plan.opts, data_fp=plan.data_fp, rev_handle=plan.rev_handle
            )
            col_to_field = {c: f"f{i}" for i, c in enumerate(plan.cols)}
            rel_sql = duckdb_ref(rel_name)
            default_select = f"src.*, m.{q(score_col)}"

            def hydrate_single(
                hits: list[tuple[str, float]],
                lim: int | None,
                off: int,
                cols: tuple[str, ...] | None = None,
            ) -> pa.Table:
                cur = plan.rev_handle.con.cursor()
                try:
                    if plan.where is not None:
                        proj = split_relation_name(rel_name)[0]
                        if proj is not None:
                            cur.execute(f"SET search_path = {lit(','.join(project_search_chain(proj)))}")
                    return _hydrate_hits_join(
                        cur,
                        src_sql=rel_sql,
                        default_select=default_select,
                        join_key_sql="unit_ref",
                        tie_col_sql="unit_ref",
                        score_col=score_col,
                        hits=hits,
                        lim=lim,
                        off=off,
                        cols=cols,
                        where=plan.where,
                        params=plan.params,
                        file_filter=plan.files,
                        file_col=plan.file_col,
                    )
                finally:
                    cur.close()

            def hydrate_single_live(
                con: duckdb.DuckDBPyConnection,
                hits: list[tuple[str, float]],
                lim: int | None,
                off: int,
                cols: tuple[str, ...] | None = None,
            ) -> duckdb.DuckDBPyRelation:
                return _hydrate_hits_live(
                    con,
                    src_sql=rel_sql,
                    default_select=default_select,
                    join_key_sql="unit_ref",
                    tie_col_sql="unit_ref",
                    score_col=score_col,
                    hits=hits,
                    lim=lim,
                    off=off,
                    cols=cols,
                )

            yield _SearchContext(
                index=handle.index,
                analyzer=handle.analyzer,
                col_to_field=col_to_field,
                search_fields=tuple(col_to_field[c] for c in plan.search_cols),
                snippet_fields=tuple((c, col_to_field[c]) for c in plan.search_cols),
                hydrate=hydrate_single,
                hydrate_live=hydrate_single_live,
            )
            return
    elif plan.data_fp is not None:
        with _open_multi_context(plan) as multi_ctx:
            yield multi_ctx
        return

    with _open_ephemeral_context(plan) as ephem_ctx:
        yield ephem_ctx


def _matching_keys(plan: _SearchPlan) -> list[str] | None:
    """Push narrow SQL filters into a named index. Broad filters use ranked overfetch instead."""
    if not plan.where or not plan.data_fp or plan.rel is None or plan.rel.name is None:
        return None
    name = plan.rel.name
    cur = plan.rev_handle.con.cursor()
    try:
        proj = split_relation_name(name)[0]
        if proj is not None:
            cur.execute(f"SET search_path = {lit(','.join(project_search_chain(proj)))}")
        batch = 4096
        sql = f"SELECT unit_ref FROM {duckdb_ref(name)} WHERE ({plan.where}) LIMIT {batch + 1}"
        rows = cur.sql(sql, params=_duckdb_params(plan.params)).fetchall()
        return [str(k) for k, in rows] if len(rows) <= batch else None
    except duckdb.Error:
        return None  # The normal hydration query reports predicate errors.
    finally:
        cur.close()


def _execute_search(
    pending: _PendingSearch,
    *,
    query_con: duckdb.DuckDBPyConnection | None = None,
) -> Relation:
    """Execute a pinned Tantivy search, hydrate via DuckDB Arrow join, and compute snippets for final rows."""
    plan = pending.plan
    opts = plan.opts
    cite_layer = plan.cite_layer if plan.hydrate_cols is None else None
    con, rev_handle = (query_con, plan.rev_handle) if query_con is not None else _plan_cursor_with_handle(plan)

    def _empty(*, keep_cite: bool = False) -> Relation:
        return _relation(
            con.from_arrow(_empty_arrow_for_plan(plan)),
            plan.bucket,
            cite_layer=cite_layer if keep_cite else None,
            rev_handle=rev_handle,
        )

    if pending.limit == 0 or plan.files == () or not opts.query.strip() or not _WORD_CHAR_RE.search(opts.query):
        return _empty(keep_cite=True)

    need_hit_cols = (opts.snippets or opts.highlights or opts.surface) and (
        plan.hydrate_cols is None
        or any(c.lower() in (*_SNIPPET_COLS, _HIGHLIGHTS_COL, _SURFACE_COL) for c in plan.hydrate_cols)
    )
    has_filter = plan.where is not None or plan.files is not None

    with _open_search_context(plan) as ctx:
        if ctx is None:
            return _empty()
        # DuckDB applies arbitrary predicates before pagination. Grow the candidate
        # prefix only when it fails to fill the page, including all boundary ties.
        size = pending.limit
        keys = _matching_keys(plan) if size is not None else None
        if keys == []:
            return _empty()
        while True:
            hits, searcher, parsed = _fts_index._run_tantivy_query(
                ctx.index, ctx.analyzer, opts, ctx.col_to_field, ctx.search_fields,
                limit=size, offset=pending.offset, files=plan.files, keys=keys,
            )
            if not hits:
                return _empty()
            if not need_hit_cols and not has_filter and plan.hydrate_cols is None and ctx.hydrate_live is not None:
                live_rel = ctx.hydrate_live(con, hits, pending.limit, pending.offset, plan.hydrate_cols)
                return _empty() if live_rel is None else _relation(
                    live_rel, plan.bucket, cite_layer=cite_layer, rev_handle=rev_handle,
                )
            out_arrow = ctx.hydrate(hits, pending.limit, pending.offset, plan.hydrate_cols)
            if (not has_filter or size is None or out_arrow.num_rows == pending.limit
                    or len(hits) < size + pending.offset or len(hits) >= searcher.num_docs):
                break
            size = max(2 * size, len(hits) + 1)
        if out_arrow.num_rows == 0:
            return _empty()
        if need_hit_cols:
            out_arrow = _append_hit_columns(
                out_arrow, bucket=plan.bucket, index=ctx.index, analyzer=ctx.analyzer, searcher=searcher, parsed=parsed,
                snippet_fields=ctx.snippet_fields, opts=opts, cite_fields=_multi_cite_fields(plan, out_arrow),
            )

    return _relation(con.from_arrow(out_arrow), plan.bucket, cite_layer=cite_layer, rev_handle=rev_handle)


def _multi_cite_fields(plan: _SearchPlan, hits: pa.Table) -> list[str | None] | None:
    """Per hit of a several-relation search, the name its relation gives the searched column (for citing a match)."""
    if plan.multi_targets is None or "found_in" not in hits.column_names:
        return None
    want = plan.cols[0].lower()
    by_rel = {name: next((c for c in rel.columns if c.lower() == want), None) for name, rel in plan.multi_targets}
    return [by_rel.get(name) for name in hits.column("found_in").to_pylist()]


def materialize_if_lazy(obj: Any) -> Any:
    """Materialize a pending search relation before DuckDB consumes it (e.g. right-hand join/set-op or SQL tables=)."""
    if _PENDING_RELATION_CLS is not None and isinstance(obj, _PENDING_RELATION_CLS):
        pending = _PENDING_SEARCHES.get(obj)
        if pending is not None:
            return _execute_search(pending)
    return obj


def _apply_pending_limit(pending: _PendingSearch, n: int, offset: int) -> Relation:
    if type(n) is not int or type(offset) is not int or n < 0 or offset < 0:
        return _execute_search(pending).limit(n, offset)
    new_offset = pending.offset + offset
    new_limit = n if pending.limit is None else min(max(0, pending.limit - offset), n)
    if new_limit == 0:
        return _empty_bound_relation(pending.plan)
    return _make_pending_relation(
        pending.plan, limit=new_limit, offset=new_offset, empty_arrow=pending.empty_arrow,
    )


def _pending_bind_snapshot(obj: Any, *, pop: bool) -> Relation:
    if pop:
        mat = _BIND_SNAPSHOTS.pop(obj, None)
        if mat is not None:
            return mat
    p = _PENDING_SEARCHES[obj]
    mat = _execute_search(p, query_con=_fresh_plan_cursor(p.plan))
    if not pop:
        _BIND_SNAPSHOTS[obj] = mat
    return mat


def _pending_relation_cls() -> type[Relation]:
    global _PENDING_RELATION_CLS
    if _PENDING_RELATION_CLS is not None:
        return _PENDING_RELATION_CLS

    from ..relation import Relation

    class _PendingSearchRelation(Relation):
        """Lightweight `.limit()`-pushdown Relation executing its pinned Tantivy search on first non-limit access."""

        __slots__ = ()

        def _materialize(self) -> Relation:
            return _execute_search(_PENDING_SEARCHES[self])

        def limit(self, n: int, offset: int = 0) -> Relation:
            return _apply_pending_limit(_PENDING_SEARCHES[self], n, offset)

        def _registry_text(self) -> str:
            return str(_pending_bind_snapshot(self, pop=False)._registry_text())

        def _sources(self) -> list[Any]:
            return list(_pending_bind_snapshot(self, pop=True)._sources())

        def __getitem__(self, name: Any) -> Relation:
            return self._materialize()[name]

        def __repr__(self) -> str:
            return repr(self._materialize())

        def __str__(self) -> str:
            return str(self._materialize())

        def __getattribute__(self, name: str) -> Any:
            if name in ("__arrow_c_stream__", "_repr_mimebundle_"):
                return getattr(object.__getattribute__(self, "_materialize")(), name)
            if name.startswith("_") or name in _PENDING_PASSTHROUGH_ATTRS:
                return object.__getattribute__(self, name)
            return getattr(object.__getattribute__(self, "_materialize")(), name)

    _PENDING_RELATION_CLS = _PendingSearchRelation
    return _PendingSearchRelation


def _make_pending_relation(
    plan: _SearchPlan,
    *,
    limit: int | None,
    offset: int = 0,
    empty_arrow: pa.Table | None = None,
) -> Relation:
    cur, handle = _plan_cursor_with_handle(plan)
    shell_arrow = empty_arrow if empty_arrow is not None else _empty_arrow_for_plan(plan)
    shell = cur.from_arrow(shell_arrow)
    shell.__class__ = _pending_relation_cls()
    typed = cast("Relation", shell)
    meta = _set_meta(typed)
    meta.bucket = weakref.ref(plan.bucket)
    meta.rev_handle = handle
    if plan.hydrate_cols is None and plan.cite_layer is not None:
        meta.cite_layer = plan.cite_layer
    _PENDING_SEARCHES[typed] = _PendingSearch(plan=plan, limit=limit, offset=offset, empty_arrow=shell_arrow)
    return typed


def _build_search_plan(  # noqa: PLR0913
    bucket: Bucket, relation: str | Relation, query: str, *, column: str | None = None,
    columns: str | Sequence[str] | None = None, limit: int | None = None, stemmer: str = "porter",
    stopwords: str = "english", strip_accents: bool = True, lower: bool = True, conjunctive: bool = True,
    fields: str | Sequence[str] | None = None, score_column: str = "score", snippets: bool = False,
    snippet_chars: int = 200, highlights: bool = False, surface: bool = False,
    where: str | None = None, params: Sequence[Any] | Mapping[str, Any] | None = None,
    files: str | Sequence[str] | Relation | None = None, hydrate_cols: tuple[str, ...] | None = None,
) -> _SearchPlan:
    from ..relation import Relation

    if bucket._closed:
        raise LaceleafError("closed", "bucket is closed")
    if isinstance(relation, str):
        rev_handle, rev = _pin_handle_and_rev(bucket)
        assert rev is not None
        rel = _open_target_in_handle(bucket, relation, rev_handle, rev)
    elif isinstance(relation, Relation):
        rel = relation
        rev_handle, rev = _pin_handle_and_rev(bucket, _meta(rel).rev_handle)
    else:
        raise LaceleafError("invalid_argument", f"relation must be a relation name or Relation, not {type(relation).__name__}")
    opts = _FtsOptions(
        query=query, column=column, columns=columns, limit=limit, stemmer=stemmer, stopwords=stopwords,
        strip_accents=strip_accents, lower=lower, conjunctive=conjunctive, fields=fields,
        score_column=score_column, snippets=snippets, snippet_chars=snippet_chars,
        highlights=highlights, surface=surface,
    )
    rel_cols, rel_types = list(rel.columns), list(rel.types)
    norm_opts = _validate_options(opts, rel_cols)
    cols = _resolve_columns(rel_cols, rel_types, column=norm_opts.column, columns=norm_opts.columns)
    resolved_fields = _resolve_fields(cols, norm_opts.fields)
    search_cols = resolved_fields if resolved_fields is not None else cols
    target_file_col = next((c for c in rel_cols if c.lower() == "file"), None)
    rel_proj = split_relation_name(rel.name)[0] if rel.name is not None else None
    norm_where, norm_params, norm_files = _validate_where_and_files(
        rev_handle,
        where=where,
        params=params,
        files=files,
        target_file_col=target_file_col,
        schema_table_fn=lambda: rel.limit(0).to_arrow_table(),
        project=rel_proj,
    )
    cite_layer = None if norm_opts.score_column.lower() in {c.lower() for c in rel_cols} else _meta(rel).cite_layer
    data_fp: str | None = None
    if rev is not None and rel.name is not None:
        desc = rev.relations.get(rel.name)
        if desc is not None and public_kind(desc) in ("table", "collection", "layer"):
            data_fp = _fts_index.relation_data_fingerprint(bucket.core, rev, rel.name)
    return _SearchPlan(
        bucket=bucket, opts=norm_opts, cols=cols, search_cols=search_cols,
        rev_handle=rev_handle, rev=rev, data_fp=data_fp, rel=rel, cite_layer=cite_layer,
        hydrate_cols=hydrate_cols, where=norm_where, params=norm_params, files=norm_files,
        file_col=target_file_col if norm_files is not None else None,
    )


def _search_hydrate_arrow(  # noqa: PLR0913
    bucket: Bucket,
    relation: Relation,
    query: str,
    *,
    column: str,
    score_column: str,
    hydrate_cols: tuple[str, ...],
) -> pa.Table:
    """Execute a narrow-projected FTS query directly to Arrow without constructing a pending shell. Words are
    ORed: this is the keyword leg of hybrid search, where the query is often a natural-language sentence."""
    plan = _build_search_plan(
        bucket, relation, query, column=column, limit=None, conjunctive=False, score_column=score_column,
        hydrate_cols=hydrate_cols,
    )
    opts = plan.opts
    if not opts.query.strip() or not _WORD_CHAR_RE.search(opts.query):
        return _empty_arrow_for_plan(plan)
    with _open_search_context(plan) as ctx:
        if ctx is None:
            return _empty_arrow_for_plan(plan)
        hits, _searcher, _parsed = _fts_index._run_tantivy_query(
            ctx.index, ctx.analyzer, opts, ctx.col_to_field, ctx.search_fields, limit=None, offset=0,
        )
        if not hits:
            return _empty_arrow_for_plan(plan)
        return ctx.hydrate(hits, None, 0, plan.hydrate_cols)


def search_relation(  # noqa: PLR0913
    bucket: Bucket, relation: str | Relation, query: str, *, column: str | None = None,
    columns: str | Sequence[str] | None = None, limit: int | None = None, stemmer: str = "porter",
    stopwords: str = "english", strip_accents: bool = True, lower: bool = True, conjunctive: bool = True,
    fields: str | Sequence[str] | None = None, score_column: str = "score", snippets: bool = False,
    snippet_chars: int = 200, highlights: bool = False, surface: bool = False,
    where: str | None = None, params: Sequence[Any] | Mapping[str, Any] | None = None,
    files: str | Sequence[str] | Relation | None = None, hydrate_cols: tuple[str, ...] | None = None,
) -> Relation:
    """Return a lazy Tantivy BM25 search Relation over `relation`, pinned to its bound revision."""
    plan = _build_search_plan(
        bucket, relation, query, column=column, columns=columns, limit=limit, stemmer=stemmer,
        stopwords=stopwords, strip_accents=strip_accents, lower=lower, conjunctive=conjunctive,
        fields=fields, score_column=score_column, snippets=snippets, snippet_chars=snippet_chars,
        highlights=highlights, surface=surface, where=where, params=params, files=files,
        hydrate_cols=hydrate_cols,
    )
    norm_opts = plan.opts
    if norm_opts.limit == 0 or plan.files == () or not norm_opts.query.strip() or not _WORD_CHAR_RE.search(norm_opts.query):
        return _empty_bound_relation(plan)
    return _make_pending_relation(plan, limit=norm_opts.limit, offset=norm_opts.offset)


def _resolve_multi_targets(
    bucket: Bucket, relations: Sequence[str | Relation],
) -> tuple[list[tuple[str, Relation]], Any, Revision | None]:
    from ..relation import Relation

    if isinstance(relations, (str, bytes, bytearray)) or not isinstance(relations, Sequence) or len(relations) == 0:
        raise LaceleafError("invalid_argument", "relations must be a non-empty sequence of relation names or Relations")
    shared_handle: Any = None
    shared_rev: Revision | None = None
    target_rels: list[tuple[str, Relation]] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(relations):
        if isinstance(item, str):
            if shared_handle is None:
                shared_handle, shared_rev = _pin_handle_and_rev(bucket)
            assert shared_rev is not None
            rel_name, rel_obj = item, _open_target_in_handle(bucket, item, shared_handle, shared_rev)
        elif isinstance(item, Relation):
            rel_obj, rel_name = item, (item.name if item.name is not None else f"rel_{idx}")
        else:
            raise LaceleafError("invalid_argument", f"relations[{idx}] must be a relation name or Relation, not {type(item).__name__}")
        if rel_name in seen_names:
            raise LaceleafError("invalid_argument", f"duplicate target relation {rel_name!r}")
        seen_names.add(rel_name)
        target_rels.append((rel_name, rel_obj))
    return target_rels, shared_handle, shared_rev


def search_relations(  # noqa: PLR0913
    bucket: Bucket, relations: Sequence[str | Relation], query: str, *, column: str | None = None,
    columns: str | Sequence[str] | None = None, limit: int | None = None, stemmer: str = "porter",
    stopwords: str = "english", strip_accents: bool = True, lower: bool = True, conjunctive: bool = True,
    fields: str | Sequence[str] | None = None, score_column: str = "score", snippets: bool = False,
    snippet_chars: int = 200, highlights: bool = False, surface: bool = False,
    where: str | None = None, params: Sequence[Any] | Mapping[str, Any] | None = None,
    files: str | Sequence[str] | Relation | None = None,
) -> Relation:
    """Return a lazy Tantivy BM25 search Relation across multiple relations as one shared pinned corpus."""
    if bucket._closed:
        raise LaceleafError("closed", "bucket is closed")
    target_rels, shared_handle, shared_rev = _resolve_multi_targets(bucket, relations)

    opts = _FtsOptions(
        query=query, column=column, columns=columns, limit=limit, stemmer=stemmer, stopwords=stopwords,
        strip_accents=strip_accents, lower=lower, conjunctive=conjunctive, fields=fields,
        score_column=score_column, snippets=snippets, snippet_chars=snippet_chars,
        highlights=highlights, surface=surface,
    )
    norm_opts = _validate_options(opts, _MULTI_COLUMNS)
    resolved_col: str | None = None
    any_has_file = False
    for rel_name, rel in target_rels:
        cols = _resolve_columns(list(rel.columns), list(rel.types), column=norm_opts.column, columns=norm_opts.columns)
        if len(cols) != 1:
            raise LaceleafError("invalid_argument", "cross-layer search takes a single shared text column (column=)")
        if resolved_col is None:
            resolved_col = cols[0]
        elif cols[0].lower() != resolved_col.lower():
            raise LaceleafError("invalid_argument", f"target relation {rel_name!r} has mismatched search column")
        if any(c.lower() == "file" for c in rel.columns):
            any_has_file = True
    assert resolved_col is not None
    _resolve_fields((resolved_col,), norm_opts.fields)

    live_handles = [h for _, r in target_rels if (h := _meta(r).rev_handle) is not None and h._state[0] is not None]
    if len(live_handles) == len(target_rels) and len({h.revision for h in live_handles}) == 1:
        rev_handle, rev = (
            (shared_handle, shared_rev)
            if shared_handle is not None and live_handles[0].revision == shared_handle.revision
            else _pin_handle_and_rev(bucket, live_handles[0])
        )
    else:
        rev_handle, rev = (live_handles[0] if live_handles else _pin_handle_and_rev(bucket)[0]), None

    norm_where, norm_params, norm_files = _validate_where_and_files(
        rev_handle,
        where=where,
        params=params,
        files=files,
        target_file_col="file" if any_has_file else None,
        schema_table_fn=_empty_multi_base_arrow,
    )

    data_fp: str | None = None
    if rev is not None and all(
        rel_obj.name is not None
        and (d := rev.relations.get(name)) is not None
        and public_kind(d) in ("table", "collection", "layer")
        for name, rel_obj in target_rels
    ):
        data_fp = _fts_index._targets_data_fingerprint(bucket.core, rev, tuple(sorted(name for name, _ in target_rels)))

    plan = _SearchPlan(
        bucket=bucket, opts=norm_opts, cols=(resolved_col,), search_cols=(resolved_col,),
        rev_handle=rev_handle, rev=rev, data_fp=data_fp, multi_targets=tuple(target_rels),
        where=norm_where, params=norm_params, files=norm_files,
        file_col="file" if norm_files is not None else None,
    )
    if norm_opts.limit == 0 or plan.files == () or not norm_opts.query.strip() or not _WORD_CHAR_RE.search(norm_opts.query):
        return _empty_bound_relation(plan)
    return _make_pending_relation(plan, limit=norm_opts.limit, offset=norm_opts.offset)
