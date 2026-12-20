"""Optional two-tier nearest-neighbor vector search: exact blocked NumPy by default, optional usearch HNSW at scale."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from laceleaf.errors import LaceleafError, import_optional
from laceleaf.search.vectors import (
    DEFAULT_BATCH_SIZE,
    VectorInput,
    VectorMatch,
    VectorMetric,
    VectorSearchResult,
    _extract_keys_and_matrix,
    _search_numpy,
    _to_matrix,
)

__all__ = [
    "DEFAULT_EXACT_PAIR_LIMIT",
    "VectorBackend",
    "VectorMatch",
    "VectorSearchResult",
    "nearest",
]

type VectorBackend = Literal["auto", "numpy", "usearch"]

DEFAULT_EXACT_PAIR_LIMIT: int = 50_000_000


@dataclass(frozen=True, slots=True)
class _UsearchConfig:
    k: int
    metric: VectorMetric
    connectivity: int
    expansion_add: int
    expansion_search: int


def _search_usearch(
    left_keys: list[Any],
    right_keys: list[Any],
    left_mat: Any,
    right_mat: Any,
    cfg: _UsearchConfig,
) -> list[VectorMatch]:
    UsearchIndex = import_optional(
        "usearch.index",
        "usearch is required for ANN vector search above exact_pair_limit. "
        "Install it with python -m pip install 'laceleaf[ann]', or pass backend='numpy' to force exact scan.",
    ).Index
    dim = int(right_mat.shape[1])
    top_k = min(cfg.k, len(right_keys))
    usearch_metric = "cos" if cfg.metric == "cosine" else "ip"
    index = UsearchIndex(
        ndim=dim,
        metric=usearch_metric,
        dtype="f32",
        connectivity=cfg.connectivity,
        expansion_add=cfg.expansion_add,
        expansion_search=cfg.expansion_search,
    )
    index.add(np.arange(len(right_keys), dtype=np.uint64), right_mat)

    raw = index.search(left_mat, top_k)
    raw_keys = np.asarray(raw.keys)
    raw_dists = np.asarray(raw.distances)
    if raw_keys.ndim == 1:
        raw_keys = raw_keys.reshape(len(left_keys), -1)
        raw_dists = raw_dists.reshape(len(left_keys), -1)

    matches: list[VectorMatch] = []
    for i, lk in enumerate(left_keys):
        row_k = raw_keys[i].tolist()
        row_d = raw_dists[i].tolist()
        for rank_i, (rk_int, dist) in enumerate(zip(row_k, row_d, strict=True), start=1):
            r_idx = int(rk_int)
            if r_idx < 0 or r_idx >= len(right_keys):
                continue
            matches.append(
                VectorMatch(
                    left_key=lk,
                    right_key=right_keys[r_idx],
                    score=float(1.0 - float(dist)),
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
    backend: VectorBackend = "auto",
    exact_pair_limit: int = DEFAULT_EXACT_PAIR_LIMIT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    connectivity: int = 16,
    expansion_add: int = 128,
    expansion_search: int = 64,
) -> VectorSearchResult:
    """Find top-k nearest right vectors for each left vector.

    Uses exact blocked NumPy float32 GEMM by default (`pairs <= exact_pair_limit`), and switches
    to an in-memory `usearch` HNSW index when `backend='usearch'` or `pairs > exact_pair_limit`.
    """
    if type(k) is not int or k < 1:
        raise LaceleafError("invalid_argument", "k must be a positive whole number")
    if metric not in ("cosine", "dot"):
        raise LaceleafError("invalid_argument", f"metric must be 'cosine' or 'dot', not {metric!r}")
    if backend not in ("auto", "numpy", "usearch"):
        raise LaceleafError("invalid_argument", f"backend must be 'auto', 'numpy', or 'usearch', not {backend!r}")
    if type(exact_pair_limit) is not int or exact_pair_limit < 0:
        raise LaceleafError("invalid_argument", "exact_pair_limit must be a non-negative integer")
    if type(batch_size) is not int or batch_size < 1:
        raise LaceleafError("invalid_argument", "batch_size must be a positive whole number")

    t0 = time.perf_counter()
    left_keys, left_raw = _extract_keys_and_matrix(left, left_key, left_vec, "left")
    right_keys, right_raw = _extract_keys_and_matrix(right, right_key, right_vec, "right")
    pairs = len(left_keys) * len(right_keys)
    chosen: Literal["numpy", "usearch"] = (
        "usearch"
        if backend == "usearch" or (backend == "auto" and pairs > exact_pair_limit)
        else "numpy"
    )
    if left_raw.shape[0] == 0 or right_raw.shape[0] == 0:
        return VectorSearchResult(
            matches=[],
            backend=chosen,
            left_count=len(left_keys),
            right_count=len(right_keys),
            pairs=pairs,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            approximate=(chosen == "usearch"),
        )
    if left_raw.shape[1] != right_raw.shape[1]:
        raise LaceleafError(
            "invalid_argument",
            f"left vectors have dimension {left_raw.shape[1]} but right vectors have dimension {right_raw.shape[1]}",
        )
    left_mat = _to_matrix(left_raw, metric, "left")
    right_mat = _to_matrix(right_raw, metric, "right")

    if chosen == "numpy":
        matches = _search_numpy(left_keys, right_keys, left_mat, right_mat, k=k, batch_size=batch_size)
    else:
        cfg = _UsearchConfig(
            k=k,
            metric=metric,
            connectivity=connectivity,
            expansion_add=expansion_add,
            expansion_search=expansion_search,
        )
        matches = _search_usearch(left_keys, right_keys, left_mat, right_mat, cfg)
    return VectorSearchResult(
        matches=matches,
        backend=chosen,
        left_count=len(left_keys),
        right_count=len(right_keys),
        pairs=pairs,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        approximate=(chosen == "usearch"),
    )
