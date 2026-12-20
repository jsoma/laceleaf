"""Exact blocked NumPy nearest-neighbor vector search."""
from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import duckdb
import numpy as np
import pyarrow as pa

from ..errors import LaceleafError
from ..schema import q

type VectorInput = duckdb.DuckDBPyRelation | pa.Table | Sequence[Mapping[str, Any]]
type VectorMetric = Literal["cosine", "dot"]

DEFAULT_BATCH_SIZE: int = 1024


@dataclass(frozen=True, slots=True)
class VectorMatch:
    """One ranked match from a left vector row to a right vector row."""

    left_key: Any
    right_key: Any
    score: float
    rank: int


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """Result of `nearest(...)`, with backend metadata and Arrow/dict projections."""

    matches: list[VectorMatch]
    backend: str
    left_count: int
    right_count: int
    pairs: int
    elapsed_ms: float
    approximate: bool = False

    def __len__(self) -> int:
        return len(self.matches)

    def to_arrow(self) -> pa.Table:
        return pa.table(
            {
                "left_key": [m.left_key for m in self.matches],
                "right_key": [m.right_key for m in self.matches],
                "score": pa.array([m.score for m in self.matches], type=pa.float64()),
                "rank": pa.array([m.rank for m in self.matches], type=pa.int64()),
            }
        )

    def best_by_left(self) -> dict[Any, VectorMatch]:
        best: dict[Any, VectorMatch] = {}
        for m in self.matches:
            if m.rank == 1 and m.left_key not in best:
                best[m.left_key] = m
        return best


def _empty_matrix() -> Any:
    return np.empty((0, 0), dtype=np.float32)


def _extract_py_vecs(
    raw_keys: list[Any],
    raw_vecs: list[Any],
    side_name: str,
) -> tuple[list[Any], Any]:
    keys: list[Any] = []
    vecs: list[list[float]] = []
    dim: int | None = None
    for k, v in zip(raw_keys, raw_vecs, strict=True):
        if v is None:
            continue
        vec: list[float] = []
        for x in v:
            if x is None:
                raise LaceleafError("invalid_argument", f"{side_name} vectors must not contain null values")
            try:
                vec.append(float(x))
            except (TypeError, ValueError) as exc:
                raise LaceleafError("invalid_argument", f"{side_name} vectors must contain numeric values") from exc
        if not vec:
            continue
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise LaceleafError(
                "invalid_argument",
                f"{side_name} vectors have inconsistent dimensions ({dim} vs {len(vec)})",
            )
        keys.append(k)
        vecs.append(vec)
    if not vecs:
        return [], _empty_matrix()
    mat = np.asarray(vecs, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise LaceleafError("invalid_argument", f"{side_name} vectors must contain only finite values")
    return keys, mat


def _finalize_arrow_values(vals: Any, n_rows: int, dim: int, side_name: str) -> Any:
    if vals.null_count > 0:
        raise LaceleafError("invalid_argument", f"{side_name} vectors must not contain null values")
    mat = vals.to_numpy(zero_copy_only=False).astype(np.float64, copy=False).reshape(n_rows, dim)
    if not np.all(np.isfinite(mat)):
        raise LaceleafError("invalid_argument", f"{side_name} vectors must contain only finite values")
    return mat


def _extract_fixed_size_list(key_arr: Any, arr: Any, side_name: str) -> tuple[list[Any], Any]:
    dim = int(arr.type.list_size)
    if dim == 0 or arr.null_count == len(arr):
        return [], _empty_matrix()
    if arr.null_count > 0:
        valid_mask = arr.is_valid()
        arr = arr.filter(valid_mask)
        key_arr = key_arr.filter(valid_mask)
    n_rows = len(arr)
    vals = arr.values.slice(int(arr.offset) * dim, n_rows * dim)
    return list(key_arr.to_pylist()), _finalize_arrow_values(vals, n_rows, dim, side_name)


def _extract_var_list(key_arr: Any, arr: Any, side_name: str) -> tuple[list[Any], Any]:
    offsets = arr.offsets.to_numpy(zero_copy_only=False)
    lengths = np.diff(offsets)
    keep = (arr.is_valid().to_numpy(zero_copy_only=False) & (lengths > 0)) if arr.null_count > 0 else (lengths > 0)
    n_kept = int(np.count_nonzero(keep))
    if n_kept == 0:
        return [], _empty_matrix()
    kept_lengths = lengths[keep]
    dim = int(kept_lengths[0])
    mismatch = kept_lengths != dim
    if np.any(mismatch):
        bad_dim = int(kept_lengths[int(np.argmax(mismatch))])
        raise LaceleafError(
            "invalid_argument",
            f"{side_name} vectors have inconsistent dimensions ({dim} vs {bad_dim})",
        )
    if n_kept < len(arr):
        mask_arr = pa.array(keep)
        key_arr = key_arr.filter(mask_arr)
        if arr.null_count > 0:
            arr = arr.filter(mask_arr)
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
    val_start = int(offsets[0])
    val_len = int(offsets[-1]) - val_start
    vals = arr.values.slice(val_start, val_len)
    return list(key_arr.to_pylist()), _finalize_arrow_values(vals, n_kept, dim, side_name)


def _extract_from_arrow(
    key_col_arr: pa.ChunkedArray[Any],
    vec_col_arr: pa.ChunkedArray[Any],
    side_name: str,
) -> tuple[list[Any], Any]:
    if len(vec_col_arr) == 0 or vec_col_arr.num_chunks == 0 or pa.types.is_null(vec_col_arr.type):
        return [], _empty_matrix()
    arr = vec_col_arr.chunk(0) if vec_col_arr.num_chunks == 1 else vec_col_arr.combine_chunks()
    key_arr = key_col_arr.chunk(0) if key_col_arr.num_chunks == 1 else key_col_arr.combine_chunks()
    vec_type = vec_col_arr.type
    is_fsl = pa.types.is_fixed_size_list(vec_type)
    is_var = pa.types.is_list(vec_type) or pa.types.is_large_list(vec_type)
    if (is_fsl or is_var) and (pa.types.is_floating(vec_type.value_type) or pa.types.is_integer(vec_type.value_type)):
        if is_fsl:
            return _extract_fixed_size_list(key_arr, arr, side_name)
        return _extract_var_list(key_arr, arr, side_name)
    return _extract_py_vecs(list(key_arr.to_pylist()), list(arr.to_pylist()), side_name)


def _extract_keys_and_matrix(
    data: VectorInput,
    key_col: str,
    vec_col: str,
    side_name: str,
) -> tuple[list[Any], Any]:
    if isinstance(data, duckdb.DuckDBPyRelation):
        cols = list(data.columns)
        if key_col not in cols or vec_col not in cols:
            raise LaceleafError("invalid_argument", f"{side_name} relation must contain {key_col!r} and {vec_col!r}")
        tbl = data.project(f"{q(key_col)}, {q(vec_col)}").to_arrow_table()
        return _extract_from_arrow(tbl.column(0), tbl.column(1), side_name)
    if isinstance(data, pa.Table):
        if key_col not in data.column_names or vec_col not in data.column_names:
            raise LaceleafError("invalid_argument", f"{side_name} table must contain {key_col!r} and {vec_col!r}")
        return _extract_from_arrow(data.column(key_col), data.column(vec_col), side_name)
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        raw_keys: list[Any] = []
        raw_vecs: list[Any] = []
        for row in data:
            if not isinstance(row, Mapping):
                raise LaceleafError("invalid_argument", f"{side_name} rows must be mappings")
            if key_col not in row or vec_col not in row:
                raise LaceleafError("invalid_argument", f"{side_name} row missing {key_col!r} or {vec_col!r}")
            raw_keys.append(row[key_col])
            raw_vecs.append(row[vec_col])
        return _extract_py_vecs(raw_keys, raw_vecs, side_name)
    raise LaceleafError("invalid_argument", f"{side_name} must be a Relation, pyarrow.Table, or sequence of dicts")


def unit_rows(x: Any, tol: Any = 0.0) -> Any:
    """Rows of the 2-D array `x` scaled to unit length, in `x`'s dtype. A row no longer than `tol` (a number, or one
    per row as an (n, 1) array) becomes 0; with the default 0 only an exactly zero row does.

    Each row is divided by its largest absolute component before its length is taken, so rows near the float limits
    (1e200, 1e-200) neither overflow nor underflow to a zero length.
    """
    scale = np.abs(x).max(axis=1, keepdims=True) if x.shape[0] else np.zeros((0, 1), dtype=x.dtype)
    scaled = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
    lengths = np.linalg.norm(scaled, axis=1, keepdims=True)
    with np.errstate(over="ignore"):
        true_lengths = lengths * scale
    keep = (scale > 0) & (true_lengths > tol)
    return np.divide(scaled, lengths, out=np.zeros_like(x), where=keep)


def _to_matrix(mat: Any, metric: VectorMetric, side_name: str) -> Any:
    """Float32 rows for search from float64 ones. Cosine rows are unit-normalized first, so a row of length 1e200 or
    1e-200 keeps its direction; dot rows keep their magnitude and must fit in float32."""
    if metric == "cosine":
        mat = unit_rows(mat)
    with np.errstate(over="ignore"):
        out = np.ascontiguousarray(mat, dtype=np.float32)
    if metric == "dot" and not np.all(np.isfinite(out)):
        raise LaceleafError("invalid_argument", f"{side_name} vectors are too large for metric='dot' (float32)")
    return out


def _tie_break_ranks(keys: list[Any]) -> Any:
    n = len(keys)
    try:
        order = sorted(range(n), key=lambda i: (keys[i], i))
    except TypeError:
        order = sorted(range(n), key=lambda i: (keys[i] is None, str(keys[i]), i))
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n, dtype=np.int64)
    return ranks


def _select_top_k_row(
    row_scores: Any,
    cand_idx: Any,
    tie_ranks: Any,
    top_k: int,
    n_right: int,
) -> Any:
    if top_k < n_right:
        threshold = row_scores[cand_idx[top_k - 1]]
        if int(np.count_nonzero(row_scores >= threshold)) > top_k:
            cand_idx = np.flatnonzero(row_scores >= threshold)
    order = np.lexsort((tie_ranks[cand_idx], -row_scores[cand_idx]))
    return cand_idx[order[:top_k]]


def _search_numpy(
    left_keys: list[Any],
    right_keys: list[Any],
    left_mat: Any,
    right_mat: Any,
    *,
    k: int,
    batch_size: int,
) -> list[VectorMatch]:
    n_left = len(left_keys)
    n_right = len(right_keys)
    top_k = min(k, n_right)
    rt = np.ascontiguousarray(right_mat.T)
    tie_ranks = _tie_break_ranks(right_keys)
    matches: list[VectorMatch] = []
    for start in range(0, n_left, batch_size):
        end = min(start + batch_size, n_left)
        scores = left_mat[start:end] @ rt
        if top_k == 1:
            best_idx = np.argmax(scores, axis=1)
            best_scores = scores[np.arange(end - start), best_idx]
            tied_rows = np.flatnonzero(np.sum(scores == best_scores[:, None], axis=1) > 1)
            for row_i in tied_rows.tolist():
                tied_cols = np.flatnonzero(scores[row_i] == best_scores[row_i])
                best_idx[row_i] = tied_cols[int(np.argmin(tie_ranks[tied_cols]))]
            for row_i, r_idx in enumerate(best_idx.tolist()):
                matches.append(
                    VectorMatch(
                        left_key=left_keys[start + row_i],
                        right_key=right_keys[r_idx],
                        score=float(scores[row_i, r_idx]),
                        rank=1,
                    )
                )
        else:
            if top_k < n_right:
                part = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
            else:
                part = np.broadcast_to(np.arange(n_right, dtype=np.int64), (end - start, n_right))
            for row_i in range(end - start):
                ordered = _select_top_k_row(scores[row_i], part[row_i], tie_ranks, top_k, n_right)
                lk = left_keys[start + row_i]
                for rank_i, r_idx in enumerate(ordered.tolist(), start=1):
                    matches.append(
                        VectorMatch(
                            left_key=lk,
                            right_key=right_keys[r_idx],
                            score=float(scores[row_i, r_idx]),
                            rank=rank_i,
                        )
                    )
    return matches


def nearest(  # noqa: PLR0913
    left: VectorInput,
    right: VectorInput,
    *,
    left_vec: str = "vec",
    right_vec: str = "vec",
    left_key: str = "unit_ref",
    right_key: str = "unit_ref",
    k: int = 1,
    metric: VectorMetric = "cosine",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> VectorSearchResult:
    """Find top-k nearest right vectors for each left vector using exact blocked NumPy float32 GEMM."""
    if type(k) is not int or k < 1:
        raise LaceleafError("invalid_argument", "k must be a positive whole number")
    if metric not in ("cosine", "dot"):
        raise LaceleafError("invalid_argument", f"metric must be 'cosine' or 'dot', not {metric!r}")
    if type(batch_size) is not int or batch_size < 1:
        raise LaceleafError("invalid_argument", "batch_size must be a positive whole number")

    t0 = time.perf_counter()
    left_keys, left_raw = _extract_keys_and_matrix(left, left_key, left_vec, "left")
    right_keys, right_raw = _extract_keys_and_matrix(right, right_key, right_vec, "right")
    pairs = len(left_keys) * len(right_keys)
    if left_raw.shape[0] == 0 or right_raw.shape[0] == 0:
        return VectorSearchResult(
            matches=[],
            backend="numpy",
            left_count=len(left_keys),
            right_count=len(right_keys),
            pairs=pairs,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            approximate=False,
        )
    if left_raw.shape[1] != right_raw.shape[1]:
        raise LaceleafError(
            "invalid_argument",
            f"left vectors have dimension {left_raw.shape[1]} but right vectors have dimension {right_raw.shape[1]}",
        )
    left_mat = _to_matrix(left_raw, metric, "left")
    right_mat = _to_matrix(right_raw, metric, "right")
    matches = _search_numpy(left_keys, right_keys, left_mat, right_mat, k=k, batch_size=batch_size)
    return VectorSearchResult(
        matches=matches,
        backend="numpy",
        left_count=len(left_keys),
        right_count=len(right_keys),
        pairs=pairs,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        approximate=False,
    )
