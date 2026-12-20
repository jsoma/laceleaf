"""Embedder registry and vector similarity / hybrid RRF search over Laceleaf relations.

An embedder is registered under a lowercase name and version. Layers produced by `laceleaf_tools.embed` store,
on every row, the canonical JSON embedder configuration (`embedder`: engine, model, dim, api_base) and its
fingerprint (`embedding_model`). `similar()` and `similar_each()` embed query items with that stored
configuration (or an explicit `embedder=`), accept direct 1-D NumPy vectors, 1-D numeric sequences
(`list`/`tuple`), or `Row` units carrying a vector without calling an embedder, support `positive=`/`negative=`
steering, and fuse with Tantivy BM25 via Reciprocal Rank Fusion (RRF) when `keywords=` is set. Zero-norm and
NaN/Inf cosine similarities become NULL and sort strictly below finite scores (`NULLS LAST`).
"""
from __future__ import annotations

import json
import re
import threading
import weakref
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Never

import duckdb
import numpy as np
import pyarrow as pa

from ..core.engine import duckdb_ref, public_kind
from ..errors import LaceleafError
from ..schema import check_name, q
from ..storage.handles import _meta, _relation
from . import fts
from . import vectors as vec_mod
from .embedders import _REGISTRY as _REGISTRY
from .embedders import EmbedderRef as EmbedderRef
from .embedders import Encode as Encode
from .embedders import _call_explicit_embedder, _combine_steering, _extract_direct_vector, _is_numeric_vector_seq
from .embedders import _hash_encode as _hash_encode
from .embedders import _tokens as _tokens
from .embedders import canonical_config_json as canonical_config_json
from .embedders import config as config
from .embedders import encode as encode
from .embedders import register_embedder as register_embedder
from .embedders import tag as tag
from .embedders import unregister_embedder as unregister_embedder

if TYPE_CHECKING:
    from ..relation import Relation

_FLOAT_LIST_TYPE_RE: re.Pattern[str] = re.compile(r"(?:FLOAT|DOUBLE|REAL)\[\d*\]")
_FIXED_FLOAT_ARRAY_TYPE_RE: re.Pattern[str] = re.compile(r"(?:FLOAT|DOUBLE|REAL)\[(\d+)\]")


def _is_float_list_type(dtype: Any) -> bool:
    return bool(_FLOAT_LIST_TYPE_RE.fullmatch(str(dtype).upper()))


def _resolve_vector_column(
    rel: duckdb.DuckDBPyRelation,
    vector_column: str | None,
    *,
    label: str = "relation",
    param_name: str = "vector_column",
) -> str:
    cols = list(rel.columns)
    types = list(rel.types)
    col_types = dict(zip(cols, types, strict=True))
    float_cols = [c for c, t in zip(cols, types, strict=True) if _is_float_list_type(t)]
    if vector_column is not None:
        if not isinstance(vector_column, str) or not vector_column:
            raise LaceleafError("invalid_argument", f"{param_name} must be a non-empty string, not {vector_column!r}")
        if vector_column not in col_types:
            raise LaceleafError("invalid_argument", f"vector column {vector_column!r} does not exist on this {label}")
        if not _is_float_list_type(col_types[vector_column]):
            raise LaceleafError(
                "invalid_argument",
                f"vector column {vector_column!r} must be a list of floats, not {col_types[vector_column]}",
            )
        return vector_column
    if "vector" in float_cols:
        return "vector"
    if len(float_cols) == 1:
        return float_cols[0]
    if not float_cols:
        raise LaceleafError(
            "invalid_argument",
            f"{label} has no float vector column (DOUBLE[]/FLOAT[]); pass {param_name}= or embed the relation first",
        )
    raise LaceleafError(
        "invalid_argument",
        f"{label} has multiple float vector columns ({', '.join(float_cols)}); pass {param_name}=",
    )


def _resolve_stored_embedder(
    rel: Relation,
    *,
    core: Any = None,
    persisted_name: str | None = None,
    data_fp: str | None = None,
) -> tuple[dict[str, Any], str] | None:
    configs: tuple[tuple[Any, Any], ...] | list[tuple[Any, Any]] | None = None
    if core is not None and persisted_name is not None and data_fp is not None:
        with _DIM_STATS_LOCK:
            cached = _EMBEDDER_META_CACHE.get(core, {}).get(persisted_name)
        if cached is not None and cached[0] == data_fp:
            configs = cached[1]
    if configs is None:
        configs = tuple(rel.project("embedder, embedding_model").distinct().fetchall())
        if core is not None and persisted_name is not None and data_fp is not None:
            with _DIM_STATS_LOCK:
                _EMBEDDER_META_CACHE.setdefault(core, {})[persisted_name] = (data_fp, configs)
    if len(configs) > 1:
        raise LaceleafError("invalid_argument", "the rows were embedded with different embedders; select one")
    if not configs:
        return None
    raw_cfg, stored_tag = configs[0]
    try:
        cfg = json.loads(raw_cfg) if isinstance(raw_cfg, str) else None
    except ValueError as exc:
        raise LaceleafError("invalid_argument", f"corrupt embedder config JSON: {exc}") from None
    if not isinstance(cfg, dict) or not isinstance(stored_tag, str):
        raise LaceleafError("invalid_argument", "invalid embedder metadata on embedding rows")
    current_tag = tag(cfg)
    if current_tag != stored_tag:
        raise LaceleafError(
            "stale_embeddings",
            f"the rows were embedded as {stored_tag}, now {current_tag}; refresh the embedding layer",
        )
    return cfg, stored_tag


def _embed_items(  # noqa: PLR0913
    rel: Relation,
    items: Sequence[Any],
    *,
    embedder: Any,
    has_stored_meta: bool,
    allow_empty_rel: bool,
    core: Any = None,
    persisted_name: str | None = None,
    data_fp: str | None = None,
) -> list[Any] | None:
    if has_stored_meta:
        stored = _resolve_stored_embedder(
            rel, core=core, persisted_name=persisted_name, data_fp=data_fp,
        )
        if stored is None:
            if allow_empty_rel:
                return None
            raise LaceleafError("invalid_argument", "cannot resolve embedder on an empty relation")
        cfg, stored_tag = stored
        if embedder is not None:
            emb_tag = getattr(embedder, "tag", None)
            emb_cfg = getattr(embedder, "config", None)
            if not isinstance(emb_tag, str) or emb_tag != stored_tag or emb_cfg != cfg:
                raise LaceleafError(
                    "invalid_argument",
                    f"query embedder ({emb_tag!r}) differs from stored embedding_model ({stored_tag!r})",
                )
            return _call_explicit_embedder(embedder, items)
        return [np.asarray(v, dtype=np.float64) for v in encode(cfg, items, query=True)]
    if embedder is None:
        raise LaceleafError(
            "invalid_argument",
            "embedding a query requires an embed layer (embedder, embedding_model columns) or an explicit embedder=",
        )
    if not callable(embedder):
        raise LaceleafError("invalid_argument", "embedder must be callable")
    if allow_empty_rel and not rel.project("1").limit(1).fetchall():
        return None
    return _call_explicit_embedder(embedder, items)


def _resolve_item_vectors(  # noqa: PLR0913
    rel: Relation,
    items: Sequence[Any],
    *,
    vector_column: str,
    embedder: Any,
    allow_empty_rel: bool,
    core: Any = None,
    persisted_name: str | None = None,
    data_fp: str | None = None,
) -> list[Any] | None:
    """Resolve every query item into a validated 1-D float64 ndarray of consistent dimension, batching embeds."""
    resolved: list[Any] = [None] * len(items)
    embed_slots: list[int] = []
    embed_inputs: list[Any] = []
    for idx, item in enumerate(items):
        direct = _extract_direct_vector(item, vector_column)
        if direct is not None:
            resolved[idx] = direct
        else:
            embed_slots.append(idx)
            embed_inputs.append(item)

    if embed_inputs:
        col_set = set(rel.columns)
        has_stored = "embedder" in col_set and "embedding_model" in col_set
        embedded = _embed_items(
            rel,
            embed_inputs,
            embedder=embedder,
            has_stored_meta=has_stored,
            allow_empty_rel=allow_empty_rel,
            core=core,
            persisted_name=persisted_name,
            data_fp=data_fp,
        )
        if embedded is None:
            return None
        for slot, vec in zip(embed_slots, embedded, strict=True):
            resolved[slot] = vec

    dim = int(resolved[0].shape[0])
    for vec in resolved[1:]:
        if int(vec.shape[0]) != dim:
            raise LaceleafError(
                "invalid_argument",
                f"query vectors have inconsistent dimensions ({dim} vs {int(vec.shape[0])})",
            )
    return resolved


def _check_sequence_arg(value: Any, name: str, *, allow_empty: bool) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, np.ndarray, Mapping)) or not isinstance(value, Sequence):
        raise LaceleafError("invalid_argument", f"{name}= must be a sequence of query items, not {type(value).__name__}")
    items = list(value)
    if not allow_empty and not items:
        raise LaceleafError("invalid_argument", f"{name}= must not be empty")
    return items


def _resolve_keywords_arg(keywords: str | bool | None, query: Any) -> str | None:
    if keywords is None or keywords is False:
        return None
    if keywords is True:
        if not isinstance(query, str) or not query.strip():
            raise LaceleafError(
                "invalid_argument",
                "keywords=True is only allowed with a string query; pass an explicit keywords='...' string instead",
            )
        return query
    if isinstance(keywords, str):
        if not keywords.strip():
            raise LaceleafError("invalid_argument", "keywords must be a non-empty string, True, False, or None")
        return keywords
    raise LaceleafError("invalid_argument", f"keywords must be a str, bool, or None, not {keywords!r}")


def _validate_similar_inputs(  # noqa: PLR0913
    rel: Relation,
    query: Any,
    *,
    positive: Sequence[Any] | None,
    negative: Sequence[Any] | None,
    keywords: str | bool | None,
    limit: int | None,
    column: str,
    vector_column: str | None,
    score_column: str,
    k: int,
) -> tuple[list[Any], list[Any], bool, str | None, str, set[str]]:
    if isinstance(query, (list, tuple)) and not _is_numeric_vector_seq(query):
        raise LaceleafError(
            "invalid_argument",
            "similar() takes a single query item, not a list/tuple; pass similar(positive=[...]) for one "
            "combined ranking or similar_each([...], limit=...) for a separate ranking per item",
        )
    if query is not None and (positive is not None or negative is not None):
        raise LaceleafError("invalid_argument", "pass either a positional query or positive=/negative=, not both")
    if query is None and positive is None:
        if negative is not None:
            raise LaceleafError("invalid_argument", "negative= requires positive=")
        raise LaceleafError("invalid_argument", "similar() requires a query or positive=[...]")

    is_steering = query is None
    if is_steering:
        pos_items = _check_sequence_arg(positive, "positive", allow_empty=False)
        neg_items = _check_sequence_arg(negative, "negative", allow_empty=True) if negative is not None else []
    else:
        pos_items = [query]
        neg_items = []

    kw_query = _resolve_keywords_arg(keywords, query)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise LaceleafError("invalid_argument", f"limit must be a positive integer or None, not {limit!r}")
    if type(k) is not int or k < 1:
        raise LaceleafError("invalid_argument", f"k must be a positive integer, not {k!r}")
    check_name(score_column, "score_column")

    cols = list(rel.columns)
    col_set = set(cols)
    col_lower = {c.lower() for c in cols}
    vec_col = _resolve_vector_column(rel, vector_column)
    if score_column.lower() in col_lower:
        raise LaceleafError(
            "invalid_argument",
            f"the relation already has a {score_column!r} column (case-insensitive); pass score_column=",
        )
    if kw_query is not None and column not in col_set:
        raise LaceleafError(
            "invalid_argument",
            f"hybrid search requires text column {column!r} in the relation; pass column=",
        )
    return pos_items, neg_items, is_steering, kw_query, vec_col, col_lower


_DIM_STATS_LOCK = threading.Lock()
_DIM_STATS_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[str, str], tuple[str, int, int, int | None, int | None]]
] = weakref.WeakKeyDictionary()
_EMBEDDER_META_CACHE: weakref.WeakKeyDictionary[
    Any, dict[str, tuple[str, tuple[tuple[Any, Any], ...]]]
] = weakref.WeakKeyDictionary()


def _raise_bad_dim(expected_dim: int) -> Never:
    raise LaceleafError(
        "invalid_argument",
        f"stored vectors do not match query dimension {expected_dim}; refresh the embedding layer",
    )


def _vector_type_info(rel: Relation, vec_col: str) -> tuple[str, int | None]:
    col_types = dict(zip(rel.columns, rel.types, strict=True))
    dtype_str = str(col_types[vec_col]).upper()
    vec_q = q(vec_col)
    vec_expr = vec_q if dtype_str == "DOUBLE[]" else f"{vec_q}::DOUBLE[]"
    match = _FIXED_FLOAT_ARRAY_TYPE_RE.fullmatch(dtype_str)
    fixed_dim = int(match.group(1)) if match is not None else None
    return vec_expr, fixed_dim


def _persisted_vec_stats(
    rel: Relation,
    vec_col: str,
    *,
    fixed_dim: int | None,
    core: Any,
    persisted_name: str,
    data_fp: str,
) -> tuple[int, int, int | None, int | None]:
    cache_key = (persisted_name, vec_col)
    with _DIM_STATS_LOCK:
        cached = _DIM_STATS_CACHE.get(core, {}).get(cache_key)
    if cached is not None and cached[0] == data_fp:
        return cached[1], cached[2], cached[3], cached[4]

    vec_q = q(vec_col)
    sql = (
        f"SELECT count(*), count({vec_q}) FROM _laceleaf_chk"
        if fixed_dim is not None
        else f"SELECT count(*), count({vec_q}), min(len({vec_q})), max(len({vec_q})) FROM _laceleaf_chk"
    )
    stats_rel = rel.project(vec_q).query("_laceleaf_chk", sql)
    rows = stats_rel.fetchall() if stats_rel is not None else []
    row = rows[0] if rows else None
    n_rows = int(row[0]) if row is not None else 0
    n_non_null = int(row[1]) if row is not None else 0
    if fixed_dim is not None:
        min_len: int | None = fixed_dim if n_non_null > 0 else None
        max_len: int | None = min_len
    else:
        min_len = int(row[2]) if row is not None and row[2] is not None else None
        max_len = int(row[3]) if row is not None and row[3] is not None else None

    with _DIM_STATS_LOCK:
        _DIM_STATS_CACHE.setdefault(core, {})[cache_key] = (data_fp, n_rows, n_non_null, min_len, max_len)
    return n_rows, n_non_null, min_len, max_len


def _check_stored_dim(
    rel: Relation,
    vec_col: str,
    expected_dim: int,
    *,
    fixed_dim: int | None,
    core: Any = None,
    persisted_name: str | None = None,
    data_fp: str | None = None,
) -> bool:
    """Validate stored vector lengths/non-nullness eagerly; return True when known empty."""
    if fixed_dim is not None and fixed_dim != expected_dim:
        if not rel.project("1").limit(1).fetchall():
            return True
        _raise_bad_dim(expected_dim)

    if core is not None and persisted_name is not None and data_fp is not None:
        n_rows, n_non_null, min_len, max_len = _persisted_vec_stats(
            rel,
            vec_col,
            fixed_dim=fixed_dim,
            core=core,
            persisted_name=persisted_name,
            data_fp=data_fp,
        )
        if n_rows == 0:
            return True
        if n_non_null != n_rows or min_len != expected_dim or max_len != expected_dim:
            _raise_bad_dim(expected_dim)
        return False

    vec_q = q(vec_col)
    cond = f"{vec_q} IS NULL" if fixed_dim is not None else f"{vec_q} IS NULL OR len({vec_q}) != {expected_dim}"
    bad_dim = rel.project(vec_q).query("_laceleaf_chk", f"SELECT 1 FROM _laceleaf_chk WHERE {cond} LIMIT 1")
    if bad_dim is not None and bad_dim.fetchall():
        _raise_bad_dim(expected_dim)
    return False


def _dense_similar_relation(  # noqa: PLR0913
    rel: Relation,
    rel_con: Any,
    qvec: list[float],
    *,
    vec_expr: str,
    score_column: str,
    limit: int | None,
    used_lower: set[str],
    unit_ref_col: str | None,
    unique_unit_ref: bool,
    persisted_ref: str | None = None,
) -> Any:
    cos_col = fts._unique_col("_laceleaf_cos", used_lower)
    qvec_col = fts._unique_col("_laceleaf_qvec", used_lower)
    sc_q, cos_q, qvec_q = q(score_column), q(cos_col), q(qvec_col)
    limit_clause = f" LIMIT {limit}" if limit is not None else ""

    qvec_rel = rel_con.from_arrow(pa.table({qvec_col: pa.array([qvec], type=pa.list_(pa.float64()))}))
    if unique_unit_ref and persisted_ref is not None and limit is not None:
        assert unit_ref_col is not None
        uref_q = q(unit_ref_col)
        key_col = fts._unique_col("_laceleaf_k", used_lower)
        key_q = q(key_col)
        narrow_sql = (
            f"WITH _laceleaf_raw AS ("
            f"SELECT s.{uref_q} AS {key_q}, "
            f"list_cosine_similarity(s.{vec_expr}, q.{qvec_q}) AS {cos_q} "
            f"FROM {persisted_ref} s CROSS JOIN _laceleaf_q q"
            f"), _laceleaf_top AS ("
            f"SELECT {key_q}, "
            f"CASE WHEN isnan({cos_q}) OR isinf({cos_q}) THEN NULL ELSE {cos_q} END AS {sc_q} "
            f"FROM _laceleaf_raw "
            f"ORDER BY {sc_q} DESC NULLS LAST, {key_q}{limit_clause}"
            f") "
            f"SELECT s.*, r.{sc_q} FROM {persisted_ref} s "
            f"JOIN _laceleaf_top r ON s.{uref_q} = r.{key_q} "
            f"ORDER BY r.{sc_q} DESC NULLS LAST, s.{uref_q}"
        )
        ranked = qvec_rel.query("_laceleaf_q", narrow_sql)
        assert ranked is not None
        return ranked

    if unique_unit_ref:
        assert unit_ref_col is not None
        src: Any = rel
        tie_expr = q(unit_ref_col)
        extra_exclude = ""
    else:
        pos_col = fts._unique_col("_laceleaf_pos", used_lower)
        pos_q = q(pos_col)
        src = rel.project(f"*, row_number() OVER () AS {pos_q}")
        tie_expr = f"{q(unit_ref_col)}, {pos_q}" if unit_ref_col is not None else pos_q
        extra_exclude = f", {pos_q}"

    with_qvec = src.set_alias("_laceleaf_s").cross(qvec_rel.set_alias("_laceleaf_q"))
    dense_sql = (
        f"WITH _laceleaf_raw AS ("
        f"SELECT * EXCLUDE ({qvec_q}), "
        f"list_cosine_similarity({vec_expr}, {qvec_q}) AS {cos_q} "
        f"FROM _laceleaf_src"
        f") "
        f"SELECT * EXCLUDE ({cos_q}{extra_exclude}), "
        f"CASE WHEN isnan({cos_q}) OR isinf({cos_q}) THEN NULL ELSE {cos_q} END AS {sc_q} "
        f"FROM _laceleaf_raw "
        f"ORDER BY {sc_q} DESC NULLS LAST, {tie_expr}{limit_clause}"
    )
    ranked = with_qvec.query("_laceleaf_src", dense_sql)
    assert ranked is not None
    return ranked


def _rel_cursor(rel: Relation, bucket: Any) -> tuple[Any, Any]:
    handle = _meta(rel).rev_handle
    con = getattr(rel, "_con", None)
    if con is not None and (handle is None or handle._state[0] is not None):
        return con, handle
    if handle is not None and handle._state[0] is not None:
        return handle.con.cursor(), handle
    return bucket._cursor_with_handle()


def _persisted_target_info(
    rel: Relation, bucket: Any, unit_ref_col: str | None,
) -> tuple[Any, Any, bool, str | None, str | None, str | None]:
    rel_con, rel_handle = _rel_cursor(rel, bucket)
    rel_name = getattr(rel, "name", None)
    if unit_ref_col is not None and isinstance(rel_name, str) and rel_handle is not None:
        with bucket.core._read_rev() as rev:
            if rev.revision == rel_handle.revision:
                desc = rev.relations.get(rel_name)
                if desc is not None and public_kind(desc) in ("table", "collection", "layer"):
                    data_fp = fts.relation_data_fingerprint(bucket.core, rev, rel_name)
                    return rel_con, rel_handle, True, rel_name, duckdb_ref(rel_name, desc), data_fp
    return rel_con, rel_handle, False, None, None, None


def _persisted_hybrid_similar_relation(  # noqa: PLR0913
    rel_con: Any,
    persisted_ref: str,
    qvec: list[float],
    words_tbl: pa.Table,
    *,
    vec_expr: str,
    score_column: str,
    limit: int | None,
    k: int,
    used_lower: set[str],
    unit_ref_col: str,
) -> Any:
    cos_col = fts._unique_col("_laceleaf_cos", used_lower)
    qvec_col = fts._unique_col("_laceleaf_qvec", used_lower)
    vr_col = fts._unique_col("_laceleaf_vr", used_lower)
    tr_col = fts._unique_col("_laceleaf_tr", used_lower)
    tref_col = fts._unique_col("_laceleaf_tref", used_lower)
    key_col = fts._unique_col("_laceleaf_k", used_lower)
    cn_col = fts._unique_col("_laceleaf_cn", used_lower)
    sc_q, cos_q, qvec_q = q(score_column), q(cos_col), q(qvec_col)
    vr_q, tr_q, tref_q = q(vr_col), q(tr_col), q(tref_col)
    key_q, cn_q, uref_q = q(key_col), q(cn_col), q(unit_ref_col)

    n_hits = words_tbl.num_rows
    if n_hits > 0:
        tref_arr = pa.concat_arrays([pa.nulls(1, pa.string()), words_tbl.column(0).combine_chunks().cast(pa.string())])
        tr_arr = pa.concat_arrays([pa.nulls(1, pa.int64()), pa.array(range(1, n_hits + 1), type=pa.int64())])
        qvec_arr = pa.concat_arrays(
            [pa.array([qvec], type=pa.list_(pa.float64())), pa.nulls(n_hits, pa.list_(pa.float64()))]
        )
    else:
        tref_arr = pa.nulls(1, pa.string())
        tr_arr = pa.nulls(1, pa.int64())
        qvec_arr = pa.array([qvec], type=pa.list_(pa.float64()))

    params_rel = rel_con.from_arrow(pa.table({tref_col: tref_arr, tr_col: tr_arr, qvec_col: qvec_arr}))
    top_order = (
        f" ORDER BY {cn_q} ASC, {sc_q} DESC NULLS LAST, v.{key_q} LIMIT {limit}" if limit is not None else ""
    )
    hybrid_sql = (
        f"WITH _laceleaf_q AS ("
        f"SELECT {qvec_q} FROM _laceleaf_p WHERE {qvec_q} IS NOT NULL LIMIT 1"
        f"), _laceleaf_t AS ("
        f"SELECT {tref_q}, {tr_q} FROM _laceleaf_p WHERE {tref_q} IS NOT NULL"
        f"), _laceleaf_raw AS ("
        f"SELECT s.{uref_q} AS {key_q}, "
        f"list_cosine_similarity(s.{vec_expr}, q.{qvec_q}) AS {cos_q} "
        f"FROM {persisted_ref} s CROSS JOIN _laceleaf_q q"
        f"), _laceleaf_scored AS ("
        f"SELECT {key_q}, "
        f"CASE WHEN isnan({cos_q}) OR isinf({cos_q}) THEN NULL ELSE {cos_q} END AS {cos_q} "
        f"FROM _laceleaf_raw"
        f"), _laceleaf_v AS ("
        f"SELECT {key_q}, {cos_q}, "
        f"row_number() OVER (ORDER BY {cos_q} DESC NULLS LAST, {key_q}) AS {vr_q} "
        f"FROM _laceleaf_scored"
        f"), _laceleaf_top AS ("
        f"SELECT v.{key_q}, (v.{cos_q} IS NULL) AS {cn_q}, "
        f"coalesce(CASE WHEN v.{cos_q} IS NOT NULL THEN 1.0 / ({k} + v.{vr_q}) END, 0.0) "
        f"+ coalesce(1.0 / ({k} + t.{tr_q}), 0.0) AS {sc_q} "
        f"FROM _laceleaf_v v LEFT JOIN _laceleaf_t t ON v.{key_q} = t.{tref_q}{top_order}"
        f") "
        f"SELECT s.*, r.{sc_q} FROM {persisted_ref} s "
        f"JOIN _laceleaf_top r ON s.{uref_q} = r.{key_q} "
        f"ORDER BY r.{cn_q} ASC, r.{sc_q} DESC NULLS LAST, s.{uref_q}"
    )
    fused = params_rel.query("_laceleaf_p", hybrid_sql)
    assert fused is not None
    return fused


def _hybrid_similar_relation(  # noqa: PLR0913
    rel: Relation,
    bucket: Any,
    rel_con: Any,
    rel_handle: Any,
    qvec: list[float],
    *,
    kw_query: str,
    column: str,
    vec_expr: str,
    score_column: str,
    limit: int | None,
    k: int,
    used_lower: set[str],
    unit_ref_col: str | None,
    use_persisted: bool,
    persisted_ref: str | None = None,
) -> Any | None:
    bm25_col = fts._unique_col("bm25_score", used_lower)
    if use_persisted and persisted_ref is not None:
        assert unit_ref_col is not None
        words_tbl = fts._search_hydrate_arrow(
            bucket,
            rel,
            kw_query,
            column=column,
            score_column=bm25_col,
            hydrate_cols=(unit_ref_col,),
        )
        return _persisted_hybrid_similar_relation(
            rel_con,
            persisted_ref,
            qvec,
            words_tbl,
            vec_expr=vec_expr,
            score_column=score_column,
            limit=limit,
            k=k,
            used_lower=used_lower,
            unit_ref_col=unit_ref_col,
        )

    cos_col = fts._unique_col("_laceleaf_cos", used_lower)
    qvec_col = fts._unique_col("_laceleaf_qvec", used_lower)
    vr_col = fts._unique_col("_laceleaf_vr", used_lower)
    tr_col = fts._unique_col("_laceleaf_tr", used_lower)
    tref_col = fts._unique_col("_laceleaf_tref", used_lower)
    sc_q, cos_q, qvec_q = q(score_column), q(cos_col), q(qvec_col)
    vr_q, tr_q, tref_q = q(vr_col), q(tr_col), q(tref_col)
    limit_clause = f" LIMIT {limit}" if limit is not None else ""

    if use_persisted:
        assert unit_ref_col is not None
        src: Any = rel
        search_src: Relation = rel
        join_key_col = unit_ref_col
        join_key_q = q(unit_ref_col)
        tie_expr = join_key_q
        extra_exclude = ""
    else:
        row_id_col = fts._unique_col("_laceleaf_row_id", used_lower)
        join_key_col = row_id_col
        join_key_q = q(row_id_col)
        snap = rel.project(f"*, row_number() OVER () AS {join_key_q}").to_arrow_table()
        if snap.num_rows == 0:
            return None
        src = rel_con.from_arrow(snap)
        search_src = _relation(rel_con.from_arrow(snap.select([row_id_col, column])), bucket, rev_handle=rel_handle)
        tie_expr = f"{q(unit_ref_col)}, {join_key_q}" if unit_ref_col is not None else join_key_q
        extra_exclude = f", {join_key_q}"

    words_tbl = fts._search_hydrate_arrow(
        bucket,
        search_src,
        kw_query,
        column=column,
        score_column=bm25_col,
        hydrate_cols=(join_key_col,),
    )
    bm25_ranked = rel_con.from_arrow(
        pa.table(
            {
                tref_col: words_tbl.column(0),
                tr_col: pa.array(range(1, words_tbl.num_rows + 1), type=pa.int64()),
            }
        )
    )
    qvec_rel = rel_con.from_arrow(pa.table({qvec_col: pa.array([qvec], type=pa.list_(pa.float64()))}))
    with_qvec = src.set_alias("_laceleaf_s").cross(qvec_rel.set_alias("_laceleaf_q"))
    joined = with_qvec.join(
        bm25_ranked.set_alias("_laceleaf_t"),
        f"_laceleaf_s.{join_key_q} = _laceleaf_t.{tref_q}",
        how="left",
    )

    hybrid_sql = (
        f"WITH _laceleaf_raw AS ("
        f"SELECT * EXCLUDE ({qvec_q}, {tref_q}), "
        f"list_cosine_similarity({vec_expr}, {qvec_q}) AS {cos_q} "
        f"FROM _laceleaf_src"
        f"), _laceleaf_scored AS ("
        f"SELECT * EXCLUDE ({cos_q}), "
        f"CASE WHEN isnan({cos_q}) OR isinf({cos_q}) THEN NULL ELSE {cos_q} END AS {cos_q} "
        f"FROM _laceleaf_raw"
        f"), _laceleaf_v AS ("
        f"SELECT *, row_number() OVER (ORDER BY {cos_q} DESC NULLS LAST, {tie_expr}) AS {vr_q} "
        f"FROM _laceleaf_scored"
        f") "
        f"SELECT * EXCLUDE ({vr_q}, {cos_q}, {tr_q}{extra_exclude}), "
        f"coalesce(CASE WHEN {cos_q} IS NOT NULL THEN 1.0 / ({k} + {vr_q}) END, 0.0) "
        f"+ coalesce(1.0 / ({k} + {tr_q}), 0.0) AS {sc_q} "
        f"FROM _laceleaf_v "
        f"ORDER BY ({cos_q} IS NULL) ASC, {sc_q} DESC NULLS LAST, {tie_expr}{limit_clause}"
    )
    fused = joined.query("_laceleaf_src", hybrid_sql)
    assert fused is not None
    return fused


def similar(  # noqa: PLR0913
    rel: Relation,
    query: Any = None,
    *,
    positive: Sequence[Any] | None = None,
    negative: Sequence[Any] | None = None,
    keywords: str | bool | None = None,
    limit: int | None = None,
    column: str = "text",
    vector_column: str | None = None,
    score_column: str = "score",
    k: int = 60,
    embedder: Any = None,
) -> Relation:
    """Rank rows of a vector relation by cosine similarity, steering, or hybrid BM25 RRF."""
    bucket = rel._bucket()
    meta = _meta(rel)
    cite_layer = meta.cite_layer
    pos_items, neg_items, is_steering, kw_query, vec_col, col_lower = _validate_similar_inputs(
        rel,
        query,
        positive=positive,
        negative=negative,
        keywords=keywords,
        limit=limit,
        column=column,
        vector_column=vector_column,
        score_column=score_column,
        k=k,
    )

    by_lower = {c.lower(): c for c in rel.columns}
    unit_ref_col = by_lower.get("unit_ref")
    rel_con, rel_handle, use_persisted, persisted_name, persisted_ref, data_fp = _persisted_target_info(
        rel, bucket, unit_ref_col
    )

    all_items = [*pos_items, *neg_items]
    vecs = _resolve_item_vectors(
        rel,
        all_items,
        vector_column=vec_col,
        embedder=embedder,
        allow_empty_rel=True,
        core=bucket.core,
        persisted_name=persisted_name,
        data_fp=data_fp,
    )
    if vecs is None:
        empty = rel.project(f"*, NULL::DOUBLE AS {q(score_column)}").limit(0)
        return _relation(empty, bucket, cite_layer=cite_layer, rev_handle=meta.rev_handle)

    if is_steering:
        n_pos = len(pos_items)
        qvec = _combine_steering(vecs[:n_pos], vecs[n_pos:])
    else:
        qvec = [float(x) for x in vecs[0].tolist()]

    used_lower = set(col_lower)
    used_lower.add(score_column.lower())
    vec_expr, fixed_dim = _vector_type_info(rel, vec_col)

    is_empty = _check_stored_dim(
        rel,
        vec_col,
        len(qvec),
        fixed_dim=fixed_dim,
        core=bucket.core,
        persisted_name=persisted_name,
        data_fp=data_fp,
    )

    if kw_query is None:
        out: Any | None = _dense_similar_relation(
            rel,
            rel_con,
            qvec,
            vec_expr=vec_expr,
            score_column=score_column,
            limit=limit,
            used_lower=used_lower,
            unit_ref_col=unit_ref_col,
            unique_unit_ref=use_persisted,
            persisted_ref=persisted_ref,
        )
    elif is_empty:
        out = None
    else:
        out = _hybrid_similar_relation(
            rel,
            bucket,
            rel_con,
            rel_handle,
            qvec,
            kw_query=kw_query,
            column=column,
            vec_expr=vec_expr,
            score_column=score_column,
            limit=limit,
            k=k,
            used_lower=used_lower,
            unit_ref_col=unit_ref_col,
            use_persisted=use_persisted,
            persisted_ref=persisted_ref,
        )

    if out is None:
        empty = rel.project(f"*, NULL::DOUBLE AS {q(score_column)}").limit(0)
        return _relation(empty, bucket, cite_layer=cite_layer, rev_handle=rel_handle)
    return _relation(out, bucket, cite_layer=cite_layer, rev_handle=rel_handle)


def _parse_examples(examples: Sequence[Any] | Mapping[Any, Any]) -> tuple[list[Any], list[Any]]:
    if isinstance(examples, (str, bytes, bytearray, np.ndarray)):
        raise LaceleafError(
            "invalid_argument",
            f"examples must be a non-empty sequence or mapping of query items, not {type(examples).__name__}",
        )
    if isinstance(examples, Mapping):
        if not examples:
            raise LaceleafError("invalid_argument", "examples must not be empty")
        return list(examples.keys()), list(examples.values())
    if isinstance(examples, Sequence):
        if not examples:
            raise LaceleafError("invalid_argument", "examples must not be empty")
        return list(range(len(examples))), list(examples)
    raise LaceleafError("invalid_argument", f"examples must be a non-empty sequence or mapping, not {type(examples).__name__}")


def _arrow_qid_array(query_ids: Sequence[Any]) -> pa.Array[Any]:
    try:
        return pa.array(query_ids)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError) as exc:
        raise LaceleafError(
            "invalid_argument",
            f"mapping keys in examples must share a single Arrow-compatible type: {exc}",
        ) from None


def _empty_similar_each_table(
    src_arrow: pa.Table,
    qid_type: pa.DataType,
    query_id_column: str,
    score_column: str,
) -> pa.Table:
    cols: dict[str, pa.Array[Any]] = {query_id_column: pa.array([], type=qid_type)}
    for field in src_arrow.schema:
        cols[field.name] = pa.array([], type=field.type)
    cols[score_column] = pa.array([], type=pa.float64())
    return pa.table(cols)


def _resolve_examples_vector_column(
    examples: duckdb.DuckDBPyRelation,
    vector_column: str | None,
    examples_vector_column: str | None,
) -> str:
    if examples_vector_column is not None:
        return _resolve_vector_column(
            examples,
            examples_vector_column,
            label="examples relation",
            param_name="examples_vector_column",
        )
    if vector_column is not None:
        col_types = dict(zip(examples.columns, examples.types, strict=True))
        if vector_column in col_types and _is_float_list_type(col_types[vector_column]):
            return vector_column
    return _resolve_vector_column(
        examples,
        None,
        label="examples relation",
        param_name="examples_vector_column",
    )


def _resolve_examples_id_column(examples: duckdb.DuckDBPyRelation, query_id_column: str) -> str:
    by_lower = {c.lower(): c for c in examples.columns}
    if query_id_column.lower() in by_lower:
        return by_lower[query_id_column.lower()]
    if "unit_ref" in by_lower:
        return by_lower["unit_ref"]
    raise LaceleafError(
        "invalid_argument",
        f"examples relation must contain {query_id_column!r} or 'unit_ref' as a query ID column; "
        f"pass query_id_column= or include unit_ref",
    )


def _finalize_similar_each(  # noqa: PLR0913
    bucket: Any,
    rel_con: Any,
    rel_handle: Any,
    src_arrow: pa.Table,
    matched_qids: pa.Array[Any] | pa.ChunkedArray[Any],
    matched_rids: pa.Array[Any],
    matched_scores: pa.Array[Any],
    *,
    col_lower: set[str],
    unit_ref_col: str | None,
    query_id_column: str,
    score_column: str,
) -> Relation:
    taken = src_arrow.take(matched_rids)
    used_lower = set(col_lower) | {score_column.lower(), query_id_column.lower()}
    out_cols: dict[str, Any] = {query_id_column: matched_qids}
    for name in taken.column_names:
        out_cols[name] = taken.column(name)
    out_cols[score_column] = matched_scores

    qid_q, sc_q = q(query_id_column), q(score_column)
    pos_col = fts._unique_col("_laceleaf_pos", used_lower)
    pos_q = q(pos_col)
    out_cols[pos_col] = matched_rids
    out_rel = rel_con.from_arrow(pa.table(out_cols))
    tie_expr = f"{q(unit_ref_col)} ASC, {pos_q} ASC" if unit_ref_col is not None else f"{pos_q} ASC"
    ordered = out_rel.query(
        "_laceleaf_each",
        f"SELECT * EXCLUDE ({pos_q}) FROM _laceleaf_each ORDER BY {qid_q} ASC, {sc_q} DESC NULLS LAST, {tie_expr}",
    )
    assert ordered is not None
    return _relation(ordered, bucket, rev_handle=rel_handle)


def similar_each(
    rel: Relation,
    examples: Sequence[Any] | Mapping[Any, Any] | duckdb.DuckDBPyRelation,
    *,
    limit: int = 5,
    vector_column: str | None = None,
    examples_vector_column: str | None = None,
    score_column: str = "score",
    query_id_column: str = "query_id",
    embedder: Any = None,
) -> Relation:
    """Find top-`limit` nearest rows in `rel` for each example independently, returning one combined Relation.

    `examples` may be a sequence of query items, a `{query_id: item}` mapping, or a vector `Relation` /
    `DuckDBPyRelation`. For a relation input, vectors are read directly via Arrow/NumPy without Python dict
    materialization: the vector column uses `examples_vector_column` (or `vector_column` if present on
    `examples`, else auto-detected single/named `'vector'` float list column), and the example ID column uses
    `query_id_column` if present on `examples`, else `'unit_ref'`.
    """
    bucket = rel._bucket()
    if type(limit) is not int or limit < 1:
        raise LaceleafError("invalid_argument", f"limit must be a positive integer, not {limit!r}")
    check_name(score_column, "score_column")
    check_name(query_id_column, "query_id_column")
    if score_column.lower() == query_id_column.lower():
        raise LaceleafError("invalid_argument", "score_column and query_id_column must be different names")

    vec_col = _resolve_vector_column(rel, vector_column)
    col_lower = {c.lower() for c in rel.columns}
    if score_column.lower() in col_lower:
        raise LaceleafError(
            "invalid_argument",
            f"the relation already has a {score_column!r} column (case-insensitive); pass score_column=",
        )
    if query_id_column.lower() in col_lower:
        raise LaceleafError(
            "invalid_argument",
            f"the relation already has a {query_id_column!r} column (case-insensitive); pass query_id_column=",
        )

    rel_con, rel_handle = _rel_cursor(rel, bucket)
    qid_arr: pa.Array[Any] | pa.ChunkedArray[Any]
    qvec_arr: pa.Array[Any] | pa.ChunkedArray[Any] | None
    if isinstance(examples, duckdb.DuckDBPyRelation):
        ex_vec_col = _resolve_examples_vector_column(examples, vector_column, examples_vector_column)
        ex_id_col = _resolve_examples_id_column(examples, query_id_column)
        ex_arrow = examples.project(f"{q(ex_id_col)}, {q(ex_vec_col)}").to_arrow_table()
        qid_arr = ex_arrow.column(0)
        qvec_arr = ex_arrow.column(1) if ex_arrow.num_rows > 0 else None
    else:
        if examples_vector_column is not None and (not isinstance(examples_vector_column, str) or not examples_vector_column):
            raise LaceleafError(
                "invalid_argument",
                f"examples_vector_column must be a non-empty string, not {examples_vector_column!r}",
            )
        query_ids, items = _parse_examples(examples)
        qid_arr = _arrow_qid_array(query_ids)
        vecs = _resolve_item_vectors(rel, items, vector_column=vec_col, embedder=embedder, allow_empty_rel=True)
        qvec_arr = (
            pa.array([v.astype(np.float32).tolist() for v in vecs], type=pa.list_(pa.float32()))
            if vecs is not None
            else None
        )

    src_arrow = rel.to_arrow_table()
    if qvec_arr is None or src_arrow.num_rows == 0:
        empty_tbl = _empty_similar_each_table(src_arrow, qid_arr.type, query_id_column, score_column)
        return _relation(rel_con.from_arrow(empty_tbl), bucket, rev_handle=rel_handle)

    by_lower = {c.lower(): c for c in src_arrow.column_names}
    unit_ref_col = by_lower.get("unit_ref")
    if unit_ref_col is not None:
        src_arrow = src_arrow.sort_by([(unit_ref_col, "ascending")])

    left_tbl = pa.table({"_q": pa.array(range(len(qid_arr)), type=pa.int64()), "_v": qvec_arr})
    right_tbl = pa.table({"_r": pa.array(range(src_arrow.num_rows), type=pa.int64()), "_v": src_arrow.column(vec_col)})
    res = vec_mod.nearest(
        left_tbl, right_tbl, left_vec="_v", right_vec="_v", left_key="_q", right_key="_r", k=limit, metric="cosine"
    )
    if not res.matches:
        empty_tbl = _empty_similar_each_table(src_arrow, qid_arr.type, query_id_column, score_column)
        return _relation(rel_con.from_arrow(empty_tbl), bucket, rev_handle=rel_handle)

    matched_qidx = pa.array([int(m.left_key) for m in res.matches], type=pa.int64())
    matched_qids = qid_arr.take(matched_qidx)
    matched_rids = pa.array([int(m.right_key) for m in res.matches], type=pa.int64())
    matched_scores = pa.array([float(m.score) for m in res.matches], type=pa.float64())
    return _finalize_similar_each(
        bucket, rel_con, rel_handle, src_arrow, matched_qids, matched_rids, matched_scores,
        col_lower=col_lower, unit_ref_col=unit_ref_col, query_id_column=query_id_column, score_column=score_column,
    )
