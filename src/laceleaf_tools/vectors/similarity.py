"""Page fingerprints, clusters of pages or files, and cluster labels.

- `page_fingerprint()` writes pdfsplitter's 256-bit DCT page hash as a +1/-1 `vec`, so `Relation.similar` ranks pages
  by layout. pdfsplitter's similarity percentage is `50 * (1 + score)`.
- `cluster()` is a selection tool over any vector layer. It writes one row per vector (or per file) with its cluster
  and `source_ref` to join back to the input layer.
- `label_clusters()` names each cluster from a few sample pages through a registered labeller (`litellm` or the
  offline `tfidf`); `register_labeller` adds others.
"""
from __future__ import annotations

import base64
import functools
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from PIL import Image

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf import offline as offline_mod
from laceleaf.errors import import_optional
from laceleaf.search.embedders import marks
from laceleaf.search.vectors import unit_rows
from laceleaf.storage.refs import parse_file_unit

from .._common._llm import completion_text, request
from .._common._registry import EngineRef, EngineRegistry, copy_tool_metadata

__all__ = [
    "AUTO_DBSCAN_THRESHOLD",
    "AUTO_KMEANS_THRESHOLD",
    "LabelSample",
    "LabellerRef",
    "cluster",
    "cluster_pages",
    "label_clusters",
    "page_fingerprint",
    "register_labeller",
    "unregister_labeller",
]

# ---------------------------------------------------------------------------------------------------------------
# page_fingerprint

type _Array = Any   # numpy arrays (numpy has no precise types here)

_HASH_SIZE = 64
_LOW_FREQ = 16
_BLANK_INK = 0.0005   # under 0.05% dark pixels: a blank page, or one with only a page number
_DARK = 160


def _dct_basis() -> _Array:
    k = np.arange(_LOW_FREQ)[:, None]
    n = np.arange(_HASH_SIZE)[None, :]
    scale = np.where(k == 0, np.sqrt(1 / _HASH_SIZE), np.sqrt(2 / _HASH_SIZE))
    return scale * np.cos(np.pi * (2 * n + 1) * k / (2 * _HASH_SIZE))


_BASIS = _dct_basis()


def dct_hash(image: Image.Image) -> _Array:
    """pdfsplitter's page signature: 64 x 64 luma, 16 x 16 lowest DCT-II coefficients, 1 where above their median."""
    small = np.asarray(image.convert("RGB").resize((_HASH_SIZE, _HASH_SIZE), Image.Resampling.BILINEAR), dtype=np.float64)
    gray = np.round(small[..., 0] * 0.299 + small[..., 1] * 0.587 + small[..., 2] * 0.114)
    coeffs = (_BASIS @ gray @ _BASIS.T).ravel()
    return (coeffs > np.median(coeffs)).astype(np.uint8)


@laceleaf.tool(columns={"vec": list[float], "blank": bool, "ink": float}, name="page_fingerprint")
def page_fingerprint(page: laceleaf.Page, *, dpi: int = 28) -> dict[str, Any]:
    """pdfsplitter's DCT layout hash of a PDF page as 256 values of +1 or -1.

    `similar()` scores are cosines; pdfsplitter's percentage is `50 * (1 + score)`, so identical layouts score 100
    and unrelated pages about 50. `ink` is the share of dark pixels. A page under 0.05% ink is `blank`; its `vec` is
    all +1, so blank pages match each other at 100 and every other page at about 50.
    """
    if not isinstance(page, laceleaf.Page):
        raise laceleaf.LaceleafError("invalid_argument", "page_fingerprint runs over PDF pages (use b.pages(collection))")
    image = page.image(dpi=dpi)
    ink = float((np.asarray(image.convert("L")) < _DARK).mean())
    blank = ink < _BLANK_INK
    vec = [1.0] * (_LOW_FREQ * _LOW_FREQ) if blank else (dct_hash(image).astype(np.float64) * 2 - 1).tolist()
    return {"vec": vec, "blank": blank, "ink": round(ink, 6), "cite": page.cite()}


# ---------------------------------------------------------------------------------------------------------------
# cluster

AUTO_DBSCAN_THRESHOLD = 20_000
AUTO_KMEANS_THRESHOLD = AUTO_DBSCAN_THRESHOLD

_PAGE_MODES = ("all", "first", "mean")
_METHODS = ("auto", "agglomerative", "dbscan", "kmeans")
_DEFAULT_AGGLOMERATIVE_THRESHOLD = 0.35
_DEFAULT_DBSCAN_THRESHOLD = 0.25


_CHUNK = 1024   # rows per block of pairwise distances: memory is _CHUNK x n, never n x n


def _cosine_distances(a: _Array, b: _Array) -> _Array:
    """1 - cosine between unit-or-zero rows. Two zero rows are identical (distance 0); a zero row is 1 from the rest."""
    dist = a @ b.T
    np.subtract(1.0, dist, out=dist)
    zero_a = ~a.any(axis=1)
    zero_b = ~b.any(axis=1)
    if zero_a.any() and zero_b.any():
        dist[np.ix_(zero_a, zero_b)] = 0.0
    return np.clip(dist, 0.0, 2.0, out=dist)


def _kmeans(x: _Array, k: int, seed: int, restarts: int = 8, iters: int = 100) -> _Array:
    """k-means++ with Lloyd iterations; the restart with the lowest within-cluster sum of squares wins."""
    rng = np.random.default_rng(seed)
    n = len(x)
    best: tuple[float, _Array] | None = None
    for _ in range(restarts):
        centers = [int(rng.integers(n))]
        d2 = ((x - x[centers[0]]) ** 2).sum(1)
        for _ in range(1, k):
            total = d2.sum()
            nxt = int(rng.choice(n, p=d2 / total)) if total > 0 else int(rng.integers(n))
            centers.append(nxt)
            d2 = np.minimum(d2, ((x - x[nxt]) ** 2).sum(1))
        c = x[centers].copy()
        labels = np.full(n, -1)
        for _ in range(iters):
            dist = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
            new = dist.argmin(1)
            if (new == labels).all():
                break
            labels = new
            for j in range(k):
                members = x[labels == j]
                c[j] = members.mean(0) if len(members) else x[int(rng.integers(n))]
        inertia = float(((x - c[labels]) ** 2).sum())
        if best is None or inertia < best[0] - 1e-12:
            best = (inertia, labels.copy())
    assert best is not None
    return best[1]


def _segments(labels: _Array) -> tuple[_Array, _Array, _Array, _Array]:
    """The grouped rows (label >= 0) sorted by label, keeping row order within a label: `(rows, ids, starts, counts)`."""
    grouped = np.flatnonzero(labels >= 0)
    rows = grouped[np.argsort(labels[grouped], kind="stable")]
    ids, starts, counts = np.unique(labels[rows], return_index=True, return_counts=True)
    return rows, ids, starts, counts


def _silhouettes(x: _Array, labels: _Array) -> _Array:
    """Per-row silhouette on cosine distance, in O(n * k * d) time and O(_CHUNK * k + k * d) memory; rows labelled -1
    and members of singleton clusters get 0."""
    out = np.zeros(len(labels))
    rows, ids, _starts, counts = _segments(labels)
    k = len(ids)
    if k < 2:
        return out
    cluster_sums = np.zeros((k, x.shape[1]), dtype=np.float64)
    zero_counts = np.zeros(k, dtype=np.float64)
    c_idx = np.repeat(np.arange(k), counts)
    for lo in range(0, len(rows), _CHUNK):
        hi = lo + _CHUNK
        xb = x[rows[lo:hi]]
        cc = c_idx[lo:hi]
        changes = np.empty(len(cc), dtype=bool)
        changes[0] = True
        changes[1:] = cc[1:] != cc[:-1]
        c_starts = np.flatnonzero(changes)
        uniq_c = cc[c_starts]
        cluster_sums[uniq_c] += np.add.reduceat(xb, c_starts, axis=0)
        zero_counts[uniq_c] += np.add.reduceat((~xb.any(axis=1)).astype(np.float64), c_starts, axis=0)
    counts_f = counts.astype(np.float64)
    for lo in range(0, len(rows), _CHUNK):
        hi = lo + _CHUNK
        block = rows[lo:hi]
        xb = x[block]
        mean_to = xb @ cluster_sums.T
        np.subtract(counts_f, mean_to, out=mean_to)
        zero_b = ~xb.any(axis=1)
        if zero_b.any():
            mean_to[zero_b] = counts_f - zero_counts
        mean_to /= counts_f
        np.clip(mean_to, 0.0, 2.0, out=mean_to)
        own = c_idx[lo:hi]
        r = np.arange(len(block))
        own_count = counts_f[own]
        a = np.where(own_count > 1, mean_to[r, own] * own_count / np.maximum(own_count - 1, 1), 0.0)
        mean_to[r, own] = np.inf
        b = mean_to.min(1)
        denom = np.maximum(a, b)
        s = np.divide(b - a, denom, out=np.zeros_like(a), where=denom > 0)
        out[block] = np.where(own_count > 1, s, 0.0)
    return out


def _identical_groups(x: _Array) -> tuple[_Array, _Array, _Array, _Array]:
    """One starting group per set of identical rows, in order of first row: `(sums, sizes, first rows, parent)`.

    Each sum has the group's zero-row count as an extra last coordinate; `parent` maps every row to the first row of
    its set."""
    unique, first, inverse, counts = np.unique(x, axis=0, return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(first)   # slots in row order, so ties break towards earlier rows
    size = counts[order].astype(np.float64)
    zero = ~unique[order].any(axis=1)
    sums = np.hstack([unique[order], zero[:, None].astype(np.float64)]) * size[:, None]
    return sums, size, first[order], first[inverse.reshape(-1)]


def _agglomerative(
    x: _Array, threshold: float, min_size: int, merges: list[tuple[int, int, float]] | None = None
) -> _Array:
    """Average-linkage merging of unit-or-zero rows until the closest pair of groups is farther apart than
    `threshold`; groups smaller than `min_size` are left ungrouped (-1). `merges`, when given, receives each merge
    as `(row naming one group, row naming the other, their distance)`.

    Exact, in O(n * d) memory, by the nearest-neighbour chain. Identical rows start as one group: they are at
    distance 0 by definition, which `1 - a.a` can miss by rounding (2e-16 for `[1, 1]` at unit length). At
    `threshold=0` those groups are the answer and the chain does not run: distinct rows such as `[1, 0]` and
    `[1, 1e-9]` can have a dot product that rounds to exactly 1.

    The mean pairwise cosine similarity of groups A and B is `(sum_A . sum_B + zA * zB) / (|A| * |B|)`, where zA
    counts A's zero rows (two zero rows are identical, a zero row is at distance 1 from the rest); the zero count rides
    along as an extra coordinate of each group's sum. Each chain step is one matrix-vector product over the live
    groups. Ties prefer the previous chain element, then the lowest slot, so the result is deterministic; exact ties
    can still merge in another order than a global-minimum loop would, which is an equally valid average linkage. A
    chain whose last group is farther than `threshold` from every other is retired: average linkage is reducible, so
    no later merge brings any group on the chain within `threshold` of another.
    """
    sums, size, slot_row, parent = _identical_groups(x)
    n = len(sums)
    dead = np.zeros(n, dtype=bool)   # merged away or retired
    live = n
    d = np.empty(n)   # one buffer for each step's distances: the loop allocates nothing per step
    chain: list[int] = []
    while threshold > 0:   # at 0 only identical rows group, and they already are
        if not chain:
            if live < 2:
                break
            if len(dead) > 256 and 2 * live < len(dead):   # drop dead slots
                sums, size, slot_row = sums[~dead], size[~dead], slot_row[~dead]
                dead, d = np.zeros(live, dtype=bool), np.empty(live)
            chain.append(int(np.argmin(dead)))   # the first live slot
        c = chain[-1]
        np.dot(sums, sums[c], out=d)
        d /= size
        d /= size[c]
        np.subtract(1.0, d, out=d)
        np.clip(d, 0.0, 2.0, out=d)
        np.copyto(d, np.inf, where=dead)
        d[c] = np.inf
        nb = int(np.argmin(d))
        if len(chain) > 1 and d[chain[-2]] <= d[nb]:
            nb = chain[-2]
        if d[nb] > threshold:
            dead[chain] = True
            live -= len(chain)
            chain.clear()
        elif len(chain) > 1 and nb == chain[-2]:
            del chain[-2:]
            keep, gone = min(c, nb), max(c, nb)   # the lower slot names the merged group
            if merges is not None:
                merges.append((int(slot_row[keep]), int(slot_row[gone]), float(d[nb])))
            sums[keep] += sums[gone]
            size[keep] += size[gone]
            dead[gone] = True
            live -= 1
            parent[slot_row[gone]] = slot_row[keep]
        else:
            chain.append(nb)
    while not np.array_equal(up := parent[parent], parent):
        parent = up
    _, group, counts = np.unique(parent, return_inverse=True, return_counts=True)
    kept = counts >= min_size
    return np.where(kept, np.cumsum(kept) - 1, -1)[group]


def _filter_min_size(labels: _Array, min_size: int) -> _Array:
    """Drop clusters smaller than `min_size` to -1 and renumber the rest 0..k-1."""
    n = len(labels)
    out = np.full(n, -1, dtype=int)
    grouped = labels >= 0
    if not grouped.any():
        return out
    _, inv, counts = np.unique(labels[grouped], return_inverse=True, return_counts=True)
    kept = counts >= min_size
    out[grouped] = np.where(kept, np.cumsum(kept) - 1, -1)[inv]
    return out


def _try_usearch_index() -> Any | None:
    try:
        from usearch.index import Index
    except ImportError:
        return None
    return Index


def _dbscan_exact(x: _Array, eps: float, min_samples: int) -> _Array:
    """Exact two-pass blocked cosine DBSCAN in O(_CHUNK * n) memory."""
    n = len(x)
    deg = np.zeros(n, dtype=np.int64)
    for lo in range(0, n, _CHUNK):
        hi = min(lo + _CHUNK, n)
        dist = _cosine_distances(x[lo:hi], x)
        dist[np.arange(hi - lo), np.arange(lo, hi)] = 0.0
        deg[lo:hi] = (dist <= eps).sum(axis=1)
    is_core = deg >= min_samples
    if not is_core.any():
        return np.full(n, -1, dtype=int)

    core_idx = np.flatnonzero(is_core)
    core_x = x[core_idx]
    m = len(core_idx)
    core_comp = np.full(m, -1, dtype=int)
    unvisited = np.ones(m, dtype=bool)
    comp_id = 0
    for start in range(m):
        if not unvisited[start]:
            continue
        unvisited[start] = False
        core_comp[start] = comp_id
        frontier = np.array([start], dtype=np.int64)
        while len(frontier):
            rem = np.flatnonzero(unvisited)
            if not len(rem):
                break
            reached = np.zeros(len(rem), dtype=bool)
            for lo in range(0, len(frontier), _CHUNK):
                dist = _cosine_distances(core_x[frontier[lo:lo + _CHUNK]], core_x[rem])
                reached |= (dist <= eps).any(axis=0)
            nxt = rem[reached]
            if not len(nxt):
                break
            unvisited[nxt] = False
            core_comp[nxt] = comp_id
            frontier = nxt
        comp_id += 1

    labels = np.full(n, -1, dtype=int)
    labels[core_idx] = core_comp

    non_core = np.flatnonzero(~is_core)
    if len(non_core):
        # Order core points by (cluster ID, row index) so argmin breaks exact distance ties deterministically.
        core_order = np.lexsort((core_idx, core_comp))
        ordered_core_x = core_x[core_order]
        ordered_core_comp = core_comp[core_order]
        for lo in range(0, len(non_core), _CHUNK):
            block = non_core[lo:lo + _CHUNK]
            dist = _cosine_distances(x[block], ordered_core_x)
            best_pos = np.argmin(dist, axis=1)
            best_dist = dist[np.arange(len(block)), best_pos]
            within = best_dist <= eps
            labels[block[within]] = ordered_core_comp[best_pos[within]]

    return _filter_min_size(labels, min_samples)


def _wire_zero_rows(adj: list[dict[int, float]], zero_idx: _Array, min_samples: int) -> None:
    """Connect zero-norm rows directly in `adj` (distance 0.0 among themselves; called when `eps < 1.0`)."""
    if len(zero_idx) < min_samples:
        return
    seeds = zero_idx[:min_samples].tolist()
    zeros = zero_idx.tolist()
    for pos, z in enumerate(zeros):
        for s in seeds:
            if s != z:
                adj[z].setdefault(s, 0.0)
                adj[s].setdefault(z, 0.0)
        if pos > 0:
            prev = zeros[pos - 1]
            adj[z].setdefault(prev, 0.0)
            adj[prev].setdefault(z, 0.0)


def _ann_neighbor_graph(
    x: _Array, nonzero_idx: _Array, eps: float, min_samples: int, index_cls: Any
) -> list[dict[int, float]]:
    """Build a symmetrized `<= eps` cosine neighbor map using an in-memory USearch HNSW index over non-zero rows."""
    n, dim = x.shape
    m = len(nonzero_idx)
    k_search = min(m, max(64, min_samples * 8))
    xf = np.ascontiguousarray(x[nonzero_idx], dtype=np.float32)
    index = index_cls(
        ndim=dim,
        metric="cos",
        dtype="f32",
        connectivity=16,
        expansion_add=128,
        expansion_search=max(64, k_search),
    )
    index.add(nonzero_idx.astype(np.uint64), xf)

    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    eps_prefilter = eps + 1e-4
    for lo in range(0, m, _CHUNK):
        hi = min(lo + _CHUNK, m)
        batch_idx = nonzero_idx[lo:hi]
        raw = index.search(xf[lo:hi], k_search)
        raw_keys = np.asarray(raw.keys)
        raw_dists = np.asarray(raw.distances)
        if raw_keys.ndim == 1:
            raw_keys = raw_keys.reshape(hi - lo, -1)
            raw_dists = raw_dists.reshape(hi - lo, -1)
            counts = np.array([int(getattr(raw, "count", raw_keys.shape[1]))], dtype=np.int64)
        else:
            counts = np.asarray(raw.counts, dtype=np.int64)
        for r in range(hi - lo):
            cnt = int(counts[r])
            if cnt <= 0:
                continue
            rk = raw_keys[r, :cnt]
            rd = raw_dists[r, :cnt]
            cands = rk[(rk < n) & (rd <= eps_prefilter)].astype(np.int64)
            if not len(cands):
                continue
            i = int(batch_idx[r])
            exact = _cosine_distances(x[i:i + 1], x[cands])[0]
            for j, dij in zip(cands.tolist(), exact.tolist(), strict=True):
                if j != i and dij <= eps:
                    adj[i].setdefault(j, float(dij))
                    adj[j].setdefault(i, float(dij))
    return adj


def _dbscan_from_graph(adj: list[dict[int, float]], min_samples: int) -> _Array:
    """Core connected components and deterministic nearest-core border assignment on a neighbor map."""
    n = len(adj)
    is_core = np.array([len(nb) >= min_samples for nb in adj], dtype=bool)
    if not is_core.any():
        return np.full(n, -1, dtype=int)

    core_comp = np.full(n, -1, dtype=int)
    comp_id = 0
    for i in range(n):
        if not is_core[i] or core_comp[i] >= 0:
            continue
        core_comp[i] = comp_id
        queue = [i]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in adj[u]:
                if is_core[v] and core_comp[v] < 0:
                    core_comp[v] = comp_id
                    queue.append(v)
        comp_id += 1

    labels = core_comp.copy()
    for i in range(n):
        if is_core[i]:
            continue
        candidates = [(dij, int(core_comp[j]), j) for j, dij in adj[i].items() if is_core[j]]
        if candidates:
            labels[i] = min(candidates)[1]
    return _filter_min_size(labels, min_samples)


def _dbscan_ann(x: _Array, eps: float, min_samples: int, index_cls: Any) -> _Array:
    """Cosine DBSCAN using an in-memory USearch HNSW index for batched neighbor lookup."""
    n = len(x)
    nonzero_mask = x.any(axis=1)
    zero_idx = np.flatnonzero(~nonzero_mask)
    if len(zero_idx) and eps >= 1.0:
        return np.zeros(n, dtype=int) if n >= min_samples else np.full(n, -1, dtype=int)
    nonzero_idx = np.flatnonzero(nonzero_mask)
    if not len(nonzero_idx):
        return np.zeros(n, dtype=int) if n >= min_samples else np.full(n, -1, dtype=int)
    adj = _ann_neighbor_graph(x, nonzero_idx, eps, min_samples, index_cls)
    if len(zero_idx):
        _wire_zero_rows(adj, zero_idx, min_samples)
    return _dbscan_from_graph(adj, min_samples)


def _dbscan(x: _Array, eps: float, min_samples: int, *, use_ann: bool = False) -> _Array:
    """Cosine DBSCAN on unit-or-zero rows.

    Core points have degree >= `min_samples` within cosine distance `<= eps` (counting self). Connected components of
    core points form clusters; non-core points within `eps` of a core point join the cluster of their nearest core
    point (tie-broken by lowest cluster ID, then row index). Remaining points and clusters smaller than `min_samples`
    are left ungrouped (-1). Uses exact blocked cosine distance by default and when `usearch` is absent; when
    `use_ann=True` and `usearch` is installed, queries an in-memory USearch cosine HNSW index in batches.
    """
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=int)
    if eps >= 2.0:
        return np.zeros(n, dtype=int) if n >= min_samples else np.full(n, -1, dtype=int)
    if eps == 0.0:
        _sums, _size, _first, parent = _identical_groups(x)
        _, group, counts = np.unique(parent, return_inverse=True, return_counts=True)
        kept = counts >= min_samples
        return np.where(kept, np.cumsum(kept) - 1, -1)[group]
    if use_ann:
        index_cls = _try_usearch_index()
        if index_cls is not None:
            return _dbscan_ann(x, eps, min_samples, index_cls)
    return _dbscan_exact(x, eps, min_samples)


def _page_ref(row: Any) -> str | None:
    """The PDF page a vector row came from: its input unit, or the unit its first citation is on."""
    candidates = [row.get("input_unit_ref"), getattr(row, "ref", None)]
    cites = row.get("cite")
    if isinstance(cites, str):
        cites = [cites]
    if isinstance(cites, list):
        candidates += [str(c) for c in cites]
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        ref = raw.partition("#")[0]
        parsed = parse_file_unit(ref.partition(":")[0], ref)
        if parsed is not None and parsed.page is not None:
            return ref
    return None


def _file_ref(row: Any, parsed_page: Any) -> str | None:
    """The owning file's `unit_ref` when a row came from a PDF page or a file-backed unit."""
    if parsed_page is not None:
        return str(parsed_page.file_ref)
    raw = row.get("input_unit_ref")
    if isinstance(raw, str):
        ref = raw.partition("#")[0]
        parsed = parse_file_unit(ref.partition(":")[0], ref)
        if parsed is not None:
            return str(parsed.file_ref)
    return None


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _vector_candidates(row: Any) -> list[str]:
    return [k for k, v in row.items()
            if k != "cite" and isinstance(v, (list, tuple)) and v and all(_is_number(x) for x in v[:4])]


def _vector_column(rows: Sequence[Any]) -> str:
    """The one numeric-list column of the first row that has one (rows with a null vector are skipped)."""
    for row in rows:
        names = _vector_candidates(row)
        if len(names) > 1:
            raise laceleaf.LaceleafError("invalid_argument", f"cluster needs column= to pick the vector column of {names}")
        if names:
            return str(names[0])
    raise laceleaf.LaceleafError("invalid_argument", "cluster found no vector column; pass column=")


def _checked_vector(raw: Any, row: Any, column: str) -> _Array:
    """A non-empty, 1-D, finite float vector, or `invalid_argument` naming the row."""
    if not isinstance(raw, (list, tuple)) or not raw or not all(_is_number(x) for x in raw):
        raise laceleaf.LaceleafError(
            "invalid_argument", f"row {row.ref!r}: {column!r} must be a non-empty list of numbers, not {raw!r:.80}"
        )
    vec = np.asarray(raw, dtype=np.float64)
    if vec.ndim != 1 or not np.all(np.isfinite(vec)):
        raise laceleaf.LaceleafError("invalid_argument", f"row {row.ref!r}: {column!r} holds a NaN or infinite value")
    return vec


@dataclass
class _Item:
    source_ref: str
    file: str | None
    file_ref: str | None
    page: int | None
    page_ref: str | None
    text: str | None
    cite: Any
    vec: _Array


def _validate_cluster_args(  # noqa: PLR0913 (mirrors cluster options)
    pages: str, method: str, k: int | None, max_k: int, threshold: float | None, min_size: int | None
) -> None:
    if pages not in _PAGE_MODES:
        raise laceleaf.LaceleafError("invalid_argument", f"pages must be one of {_PAGE_MODES}, not {pages!r}")
    if method not in _METHODS:
        raise laceleaf.LaceleafError("invalid_argument", f"method must be one of {_METHODS}, not {method!r}")
    for name, value, low in (("k", k, 1), ("max_k", max_k, 2), ("min_size", min_size, 1)):
        if value is not None and (type(value) is not int or value < low):
            raise laceleaf.LaceleafError("invalid_argument", f"{name} must be a whole number of at least {low}, not {value!r}")
    if threshold is not None and (
        isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 2
    ):
        raise laceleaf.LaceleafError("invalid_argument", f"threshold must be a cosine distance from 0 to 2, not {threshold!r}")
    if method == "auto" and k is not None and threshold is not None:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "cluster(method='auto') accepts either k= (for k-means) or threshold= (for agglomerative/dbscan), not both",
        )


@laceleaf.tool(
    columns={
        "source_ref": str, "file": str, "page": int, "page_ref": str, "cluster": int, "distance": float,
        "tightness": float, "size": int, "text": str,
    },
    name="cluster",
    input="selection",
)
def cluster(  # noqa: PLR0913 (one setting per option)
    sel: laceleaf.Selection,
    *,
    column: str | None = None,
    pages: str = "all",
    method: str = "auto",
    k: int | None = None,
    max_k: int = 20,
    threshold: float | None = None,
    min_size: int | None = None,
    center: bool = False,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Group the selected vectors. Writes one row per vector (or per file with `pages="first"` / `"mean"`) with
    `source_ref` to join back to the input table (`LEFT JOIN` on `source_ref = unit_ref`).

    - `pages="all"` clusters every row; `"first"` only each file's first selected row; `"mean"` averages each file's
      vectors and sets `source_ref` to the file ref when page-derived.
    - Rows are compared by cosine direction (each scaled to unit length). Pass `center=True` to subtract the mean
      direction first (useful for `page_fingerprint`).
    - `method="auto"` (default) runs `"agglomerative"` up to `AUTO_DBSCAN_THRESHOLD` (20,000) rows and `"dbscan"`
      above that, preserving `-1` for ungrouped rows. Pass `k=` (without `threshold=`) to run k-means instead.
    - `threshold` is a cosine distance from 0 to 2. When omitted, conservative defaults apply (`0.35` for
      `"agglomerative"`, `0.25` for `"dbscan"`), chosen to favor clean groups over recall and leave uncertain rows
      at `-1`. The right threshold depends on your embedding model, corpus, and method, so it will often differ from
      these defaults: expect to tune it on a sample of your data. Lowering it splits groups and leaves more rows at
      `-1`; raising it merges more rows and, for `"dbscan"`, can chain unrelated items into one large cluster.
    - `method="agglomerative"` (average linkage) and `method="dbscan"` (cosine DBSCAN, using `usearch` ANN above
      `AUTO_DBSCAN_THRESHOLD` when installed) leave rows in groups smaller than `min_size` (default 3, or 2 for
      `pages="first"` / `"mean"`) ungrouped (`cluster = -1`).
    - `method="kmeans"` puts every row in a cluster; `k=None` picks k from 2 to `max_k` by mean silhouette.
    - `distance` is the cosine distance to the cluster's centroid (or nearest centroid for `-1`). `tightness` is the
      cluster's mean silhouette (-1 to 1; higher is tighter); clusters are numbered tightest first.
    """
    _validate_cluster_args(pages, method, k, max_k, threshold, min_size)
    items = _collect(sel, column)
    if not items:
        return []
    reps, x = _reduce(items, pages, center)
    eff_min_size = min_size if min_size is not None else (3 if pages == "all" else 2)
    if method == "kmeans" or (method == "auto" and k is not None):
        labels = _kmeans(x, min(k, len(reps)), seed) if k is not None else _best_kmeans(x, max_k, seed)
    elif method == "dbscan" or (method == "auto" and len(reps) > AUTO_DBSCAN_THRESHOLD):
        eff_threshold = _DEFAULT_DBSCAN_THRESHOLD if threshold is None else float(threshold)
        labels = _dbscan(x, eff_threshold, eff_min_size, use_ann=len(reps) > AUTO_DBSCAN_THRESHOLD)
    else:
        eff_threshold = _DEFAULT_AGGLOMERATIVE_THRESHOLD if threshold is None else float(threshold)
        labels = _agglomerative(x, eff_threshold, eff_min_size)
    return _cluster_rows(reps, x, labels)


def _collect(sel: laceleaf.Selection, column: str | None) -> list[_Item]:
    if column is not None and column not in sel.relation.columns:
        raise laceleaf.LaceleafError(
            "invalid_argument", f"cluster: column {column!r} is not in the selection ({', '.join(sel.relation.columns)})"
        )
    rows: list[Any] = list(sel.rows)
    vec_col = column or (_vector_column(rows) if rows else "vec")
    items: list[_Item] = []
    for row in rows:
        raw = row.get(vec_col)
        if raw is None:   # no vector for this row, such as a page with no text or a short audio turn
            continue
        vec = _checked_vector(raw, row, vec_col)
        page_ref = _page_ref(row)
        parsed = parse_file_unit(page_ref.partition(":")[0], page_ref) if page_ref else None
        raw_file = row.get("file")
        if isinstance(raw_file, str):
            file: str | None = raw_file
        elif parsed is not None:
            file = parsed.file_ref
        else:
            file = None
        raw_page = row.get("page")
        if isinstance(raw_page, int) and not isinstance(raw_page, bool):
            page: int | None = raw_page
        elif parsed is not None:
            page = parsed.page
        else:
            page = None
        text = row.get("text")
        items.append(
            _Item(
                source_ref=str(row.ref),
                file=file,
                file_ref=_file_ref(row, parsed),
                page=page,
                page_ref=page_ref,
                text=text if isinstance(text, str) else None,
                cite=row.get("cite"),
                vec=vec,
            )
        )
    dims = {len(it.vec) for it in items}
    if len(dims) > 1:
        raise laceleaf.LaceleafError("invalid_argument", f"vectors have different lengths: {sorted(dims)}")
    items.sort(key=lambda it: (it.file if it.file is not None else "", it.page if it.page is not None else 0, it.source_ref))
    return items


_RESIDUAL_TOL = 1e-9


def _directions(raw: _Array, center: bool) -> _Array:
    """Each row at unit length, then, with `center`, minus the mean direction and back at unit length.

    Scaling a row never changes its direction, so it never changes the groups. Only an exactly zero input row is zero
    without centering. With centering, a residual counts as zero when it is within 1e-9 of the row's own length before
    centering (1 for every non-zero row), so rows that equal the mean direction are identical to each other.
    """
    unit = unit_rows(raw)   # only an exactly zero row stays zero
    if not center:
        return unit
    nonzero = np.abs(raw).max(axis=1, keepdims=True) > 0
    return unit_rows(unit - unit.mean(0), _RESIDUAL_TOL * nonzero)


def _reduce(items: list[_Item], pages: str, center: bool) -> tuple[list[_Item], _Array]:
    """Every page, each file's first selected page, or the mean of each file's pages, as unit-or-zero directions.

    `pages="first"` reads only the first pages, so the other pages of a file never change its row.
    """
    by_file: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        by_file[it.file if it.file is not None else it.source_ref].append(i)
    if pages == "first":
        firsts = [rows[0] for rows in by_file.values()]
        return [items[i] for i in firsts], _directions(np.stack([items[i].vec for i in firsts]), center)
    x = _directions(np.stack([it.vec for it in items]), center)
    if pages == "all":
        return items, x
    groups = list(by_file.values())
    means = np.stack([x[rows].mean(0) for rows in groups])
    # a file mean that cancels to rounding level, relative to its pages' own lengths, is zero
    tol = np.array([[_RESIDUAL_TOL * float(np.linalg.norm(x[rows], axis=1).mean()) if center else 0.0] for rows in groups])
    mean_reps = [
        replace(items[rows[0]], source_ref=items[rows[0]].file_ref or items[rows[0]].source_ref)
        for rows in groups
    ]
    return mean_reps, unit_rows(means, tol)


def _best_kmeans(x: _Array, max_k: int, seed: int) -> _Array:
    """k from 2 to `max_k` by mean silhouette; with fewer than 3 rows no k of 2 or more can be scored, so one group."""
    best: tuple[float, _Array] | None = None
    for kk in range(2, min(max_k, len(x) - 1) + 1):
        lab = _kmeans(x, kk, seed)
        score = float(_silhouettes(x, lab).mean())
        if best is None or score > best[0] + 1e-12:
            best = (score, lab)
    return best[1] if best is not None else np.zeros(len(x), dtype=int)


def _cluster_stats(x: _Array, labels: _Array) -> tuple[_Array, _Array, _Array, _Array]:
    """Clusters renumbered tightest first (then larger, then earlier), and per row: the cosine distance to its
    cluster's centroid (ungrouped rows: the nearest one), its cluster's tightness and size. Ungrouped rows get -1,
    NaN tightness and size 0; with no clusters every distance is NaN. Memory is O(_CHUNK * k + k * d)."""
    n = len(labels)
    rows, ids, starts, counts = _segments(labels)
    if not len(ids):
        return np.full(n, -1), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=int)
    sil = _silhouettes(x, labels)
    members = np.split(rows, starts[1:])
    tight = np.array([sil[m].mean() for m in members])
    order = sorted(range(len(ids)), key=lambda i: (-round(float(tight[i]), 12), -counts[i], int(members[i][0])))
    renum = np.empty(len(ids), dtype=int)
    renum[order] = np.arange(len(ids))
    grouped = labels >= 0
    own = np.searchsorted(ids, np.where(grouped, labels, ids[0]))
    centroids = unit_rows(np.stack([x[m].mean(0) for m in members]))
    distance = np.empty(n)
    for lo in range(0, n, _CHUNK):
        cd = _cosine_distances(x[lo:lo + _CHUNK], centroids)
        mine = cd[np.arange(len(cd)), own[lo:lo + _CHUNK]]
        distance[lo:lo + _CHUNK] = np.where(grouped[lo:lo + _CHUNK], mine, cd.min(1))
    return (np.where(grouped, renum[own], -1), distance, np.where(grouped, tight[own], np.nan),
            np.where(grouped, counts[own], 0))


def _cluster_rows(reps: list[_Item], x: _Array, labels: _Array) -> list[dict[str, Any]]:
    clusters, distance, tight, size = _cluster_stats(x, labels)
    out: list[dict[str, Any]] = []
    for i, it in enumerate(reps):
        grouped = bool(clusters[i] >= 0)
        out.append({
            "source_ref": it.source_ref,
            "file": it.file,
            "page": it.page,
            "page_ref": it.page_ref,
            "cluster": int(clusters[i]),
            "distance": None if np.isnan(distance[i]) else round(max(float(distance[i]), 0.0), 6),
            "tightness": round(float(tight[i]), 6) if grouped else None,
            "size": int(size[i]) if grouped else None,
            "text": it.text,
            "cite": it.cite,
        })
    return out


def cluster_pages(clusters: laceleaf.Relation) -> laceleaf.Groups:
    """The grouped rows of a `cluster()` layer as PDF pages, one group per cluster, for `label_clusters`:
    `cluster_pages(b["clusters"]).run(label_clusters(...), into="cluster_labels")`."""
    return clusters.filter("cluster >= 0 AND page_ref IS NOT NULL").project(
        "page_ref AS unit_ref, cluster, distance, tightness, size, file, text"
    ).per("cluster")


# ---------------------------------------------------------------------------------------------------------------
# label_clusters


@dataclass(frozen=True, slots=True)
class LabellerRef(EngineRef):
    """Registered labeller identity bound into `label_clusters` settings (`api_key` is not fingerprinted or saved)."""

    api_base: str | None = None
    api_key: str | None = field(default=None, repr=False, compare=False)

    def __laceleaf_fingerprint__(self) -> tuple[str | None, ...]:
        return (*self.identity, self.api_base)

    def __laceleaf_portable_kwargs__(self) -> dict[str, Any] | None:
        return None


@dataclass(frozen=True, slots=True)
class LabelSample:
    """One sample page of a cluster: its `file`, `page` number, `text`, and the `laceleaf.Page` (None for a row)."""

    file: str
    page: int | None
    text: str
    unit: Any


_LABELLER_OPTIONS = frozenset({"model", "api_base", "api_key", "input_mode", "max_tokens", "dpi", "cluster", "corpus"})
_LABELLERS: EngineRegistry[LabellerRef] = EngineRegistry(
    label="labeller", allowed_options=_LABELLER_OPTIONS, ref_type=LabellerRef, protected=frozenset({"litellm", "tfidf"})
)


def register_labeller(name: str, fn: Callable[..., Any], *, version: str | int = "1") -> None:
    """Register `fn(samples, *, model, api_base, api_key, input_mode, max_tokens, dpi, cluster, corpus)`.

    `samples` is a list of `LabelSample`; `fn` takes the options it declares and returns `{"label", "why", "mixed"}`
    or that object as JSON text. `corpus` maps cluster ids to their members' `(file, text)`: the labelled cluster,
    plus every cluster of a `reference=` cluster layer. Bump `version` when the same samples would get a different
    label.
    """
    _LABELLERS.register(name, fn, version=version)


def unregister_labeller(name: str) -> None:
    """Remove a registered labeller (the built-in `litellm` and `tfidf` stay)."""
    _LABELLERS.unregister(name)


_PROMPT = (
    "These are {n} sample pages from one group of pages in a pile of public-records PDFs. "
    "Name the kind of document they share in 1 to 4 words, as a plural noun phrase a records clerk would use "
    "(for example: purchase orders, cover letters, police incident reports). "
    "If the pages do not share one kind of document, answer with the label: mixed. "
    'Reply with JSON only: {{"label": "...", "why": "one short sentence"}}'
)


def _jpeg_uri(page: Any, dpi: int) -> str:
    image = page.image(dpi=dpi).convert("RGB")
    scale = 900 / max(image.size)
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_label(raw: Any) -> dict[str, Any]:
    """`{"label", "why", "mixed"}` from a mapping or a JSON object; anything else is `invalid_result`."""
    data: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise laceleaf.LaceleafError("invalid_result", f"labeller returned invalid JSON: {exc}: {raw[:200]!r}") from None
    if not isinstance(data, Mapping):
        raise laceleaf.LaceleafError("invalid_result", f"labeller returned {type(data).__name__}, not a JSON object")
    label = data.get("label")
    if not isinstance(label, str) or not label.strip():
        raise laceleaf.LaceleafError("invalid_result", f"labeller returned no label: {data!r}")
    why = data.get("why")
    mixed = data.get("mixed")
    return {
        "label": label.strip(),
        "why": why.strip() if isinstance(why, str) else "",
        "mixed": mixed if isinstance(mixed, bool) else label.strip().lower() == "mixed",
    }


def _litellm_label(
    samples: Sequence[LabelSample],
    *,
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    input_mode: str = "images",
    max_tokens: int = 1500,
    dpi: int = 100,
) -> str:
    if not model:
        raise laceleaf.LaceleafError("invalid_argument", "model= is required for the 'litellm' labeller")
    offline_mod.check_litellm_offline(model, api_base, op="label_clusters(engine='litellm')")
    litellm = import_optional(
        "litellm",
        "The 'litellm' labeller needs litellm. Install it with python -m pip install 'laceleaf[llm]'.",
    )
    prompt = _PROMPT.format(n=len(samples))
    content: str | list[dict[str, Any]]
    if input_mode == "images":
        content = [{"type": "text", "text": prompt}]
        for s in samples:
            if not isinstance(s.unit, laceleaf.Page):
                raise laceleaf.LaceleafError(
                    "invalid_argument",
                    "input_mode='images' needs PDF pages: run over laceleaf_tools.cluster_pages(b['<clusters>'])",
                )
            content.append({"type": "image_url", "image_url": {"url": _jpeg_uri(s.unit, dpi)}})
    else:
        body = "\n\n".join(f"--- page {i + 1} ---\n{s.text[:1500]}" for i, s in enumerate(samples))
        content = prompt.replace("These are", "Below is the text of") + "\n\n" + body
    kwargs: dict[str, Any] = {
        "model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
        "temperature": 0, "drop_params": True, "api_base": api_base, "api_key": api_key,
    }
    response = request(litellm, **kwargs)
    text = completion_text(response, f"labeller {model!r}", subject="cluster")
    if not text:
        raise laceleaf.LaceleafError("invalid_result", f"labeller {model!r} returned no text")
    return text


_STOP_WORDS = (
    "the and for from this that not with any shall page must are you will use have has was which all such each more "
    "these there they been than into their other its our but can may per out who new one also how had his her him "
    "she when what where would should could about after before only some them then very were your yes"
)
_STOP = frozenset(_STOP_WORDS.split(" "))


# Letters plus combining marks, no digits or underscores (so "case_2024" still yields "case").
@functools.cache
def _label_word_re() -> re.Pattern[str]:
    return re.compile(rf"(?:[^\W\d_]|[{marks()}])+")
# Scripts written without spaces: a run is not a word, so it is cut into overlapping character pairs.
_UNSPACED_RE = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_MIN_WORD_LEN = 3


def _words(text: str) -> list[str]:
    """Lowercased words of 3+ letters (marks included, so Hindi/Arabic words stay whole); Han, Kana and Thai runs,
    which have no spaces, become overlapping 2-character units, and a lone CJK character is kept as is."""
    out: list[str] = []
    for w in _label_word_re().findall(unicodedata.normalize("NFC", text).lower()):
        if _UNSPACED_RE.search(w):
            out.extend(_unspaced_units(w))
        elif len(w) >= _MIN_WORD_LEN and w not in _STOP:
            out.append(w)
    return out


def _unspaced_units(run: str) -> list[str]:
    """Cluster characters (a base plus its marks), then bigrams of those clusters; Hangul and Latin stay as words."""
    chars: list[str] = []
    for ch in run:
        if chars and unicodedata.category(ch).startswith("M"):
            chars[-1] += ch
        else:
            chars.append(ch)
    if len(chars) < 2:
        return chars
    return ["".join(chars[i : i + 2]) for i in range(len(chars) - 1)]


def _tfidf_label(
    samples: Sequence[LabelSample], *, cluster: int, corpus: Mapping[int, Sequence[tuple[str, str]]]
) -> dict[str, Any]:
    """Class-based TF-IDF of this cluster against the others in `corpus`; words seen in only one file of a
    multi-file cluster are dropped, which removes names and case numbers."""
    counts = {c: Counter(w for _, t in members for w in _words(t)) for c, members in corpus.items()}
    total: Counter[str] = Counter()
    for cnt in counts.values():
        total.update(cnt)
    avg = sum(total.values()) / max(len(counts), 1)
    members = corpus.get(cluster, [])
    files_by_word: dict[str, set[str]] = defaultdict(set)
    for file, text in members:
        for w in set(_words(text)):
            files_by_word[w].add(file)
    multi = len({f for f, _ in members}) > 1
    own = counts.get(cluster, Counter())
    n = sum(own.values()) or 1
    scored = {
        w: (c / n) * math.log(1 + avg / total[w])
        for w, c in own.items()
        if not multi or len(files_by_word[w]) >= 2
    }
    top = [w for w, _ in sorted(scored.items(), key=lambda t: (-t[1], t[0]))[:5]]
    return {"label": ", ".join(top[:3]) or "(no words)", "why": "top words: " + ", ".join(top), "mixed": False}


_LABELLERS.register("litellm", _litellm_label, version="1")
_LABELLERS.register("tfidf", _tfidf_label, version="1")

type _Member = tuple[float, str, Any, str]


def _samples_for(members: list[_Member], n: int) -> list[_Member]:
    """The `n` members nearest the centroid, at most one per file while other files remain."""
    ranked = sorted(members, key=lambda m: (m[0], m[1]))
    pick: list[_Member] = []
    seen: set[str] = set()
    for m in ranked:
        if m[1] not in seen:
            pick.append(m)
            seen.add(m[1])
        if len(pick) == n:
            return pick
    for m in ranked:
        if len(pick) == n:
            break
        if m not in pick:
            pick.append(m)
    return pick


def _member_cite(unit: Any, row: Mapping[str, Any]) -> Any:
    if isinstance(unit, laceleaf.Page):
        return unit.cite()
    cites = row.get("cite")
    return cites[0] if isinstance(cites, list) and cites else unit.cite()


def _reference_corpus(sel: laceleaf.Selection) -> dict[int, list[tuple[str, str]]]:
    """Every grouped cluster's `(file, text)` from `reference=` layers that have `cluster`, `file` and `text`."""
    corpus: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for rel in sel.reference.values():
        if not {"cluster", "file", "text"} <= set(getattr(rel, "columns", ())):
            continue
        for c, f, t in rel.project("cluster, file, text").fetchall():
            if isinstance(c, int) and c >= 0:
                corpus[c].append((str(f), t or ""))
    return corpus


def _members(sel: laceleaf.Selection, input_mode: str) -> tuple[list[_Member], dict[str, dict[str, Any]], Any]:
    rel = sel.relation
    cols = list(rel.columns)
    info = {str(rec[cols.index("unit_ref")]): dict(zip(cols, rec, strict=True)) for rec in rel.fetchall()}
    members: list[_Member] = []
    tightness = None
    for unit in sel.rows:
        row = info.get(unit.ref) or (dict(unit.items()) if isinstance(unit, laceleaf.Row) else {})
        raw_text = row.get("text")
        text: str = raw_text if isinstance(raw_text, str) else ""
        if not text and input_mode == "text" and isinstance(unit, laceleaf.Page):
            text = unit.text()   # only text mode reads a page's text layer
        file = row.get("file") or getattr(unit, "file", None) or unit.ref
        distance = row.get("distance")
        members.append((float(distance) if distance is not None else 0.0, str(file), unit, text))
        tightness = row.get("tightness") if tightness is None else tightness
        info[unit.ref] = row
    return members, info, tightness


@laceleaf.tool(
    columns={
        "label": str, "why": str, "mixed": bool, "size": int, "tightness": float, "files": int, "file_names": list[str],
    },
    name="label_clusters",
    input="selection",
    tag=_LABELLERS.version_tag_fn("1", default="litellm"),
    paid=True,
)
def _label_clusters_tool(  # noqa: PLR0913
    sel: laceleaf.Selection,
    *,
    model: str | None = None,
    samples: int = 3,
    input_mode: str = "images",
    engine: str | LabellerRef = "litellm",
    max_tokens: int = 1500,
    dpi: int = 100,
    retries: int = 1,
) -> list[dict[str, Any]]:
    cluster = sel.keys.get("cluster") if sel.keys else None
    if sel.group_key is None or cluster is None:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "label_clusters labels one cluster per call: laceleaf_tools.cluster_pages(b['<clusters>']).run(...), "
            "or run(..., group_by='cluster')",
        )
    if not isinstance(cluster, int) or cluster < 0:
        return []   # ungrouped rows get no label
    entry = _LABELLERS.get(engine)
    ref = engine if isinstance(engine, LabellerRef) else None
    members, info, tightness = _members(sel, input_mode)
    if not members:
        return []
    corpus = _reference_corpus(sel)
    corpus[cluster] = [(f, t) for _, f, _, t in members]
    picked = _samples_for(members, samples)
    sample_objs = [
        LabelSample(file=f, page=u.number if isinstance(u, laceleaf.Page) else None, text=t, unit=u) for _, f, u, t in picked
    ]
    options = {
        "model": model, "api_base": ref.api_base if ref else None, "api_key": ref.api_key if ref else None,
        "input_mode": input_mode, "max_tokens": max_tokens, "dpi": dpi, "cluster": cluster, "corpus": dict(corpus),
    }
    accepted = {k: v for k, v in options.items() if k in entry.options}
    for attempt in range(retries + 1):
        try:
            result = _parse_label(entry.fn(sample_objs, **accepted))
            break
        except laceleaf.LaceleafError as exc:   # a malformed or truncated reply is asked again, then fails this cluster
            if exc.code != "invalid_result" or attempt >= retries:
                raise
    file_names = list(dict.fromkeys(f for _, f, _, _ in sorted(members, key=lambda m: (m[0], m[1]))))
    return [{
        **result,
        "size": len(members),
        "tightness": tightness,
        "files": len(file_names),
        "file_names": file_names,
        "cite": [_member_cite(u, info.get(u.ref, {})) for _, _, u, _ in picked],
    }]


def label_clusters(  # noqa: PLR0913
    *,
    model: str | None = None,
    samples: int = 3,
    input_mode: str = "images",
    engine: str | LabellerRef = "litellm",
    api_base: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 1500,
    dpi: int = 100,
    retries: int = 1,
) -> ConfiguredTool:
    """Name each cluster from its sample pages. Run it once per cluster:
    `cluster_pages(b["clusters"]).run(label_clusters(model=...), into="cluster_labels")`.

    Writes `cluster` (the group), `label`, `why`, `mixed`, `size`, `tightness`, the number of distinct `files`, their
    `file_names` (nearest the centroid first) and `cite` on the sample pages. Samples are the `samples` pages nearest
    the centroid, at most one per file while other files remain. `input_mode="images"` sends page images, `"text"`
    the first 1,500 characters of each sample's text. A reply that is not a JSON object with a label is asked again
    `retries` times, then fails that cluster with `invalid_result`. `api_key` is a credential: it is never saved and
    changing it reruns nothing. `engine="tfidf"` compares with the other clusters of a `reference=` cluster layer.
    """
    if input_mode not in ("images", "text"):
        raise laceleaf.LaceleafError("invalid_argument", f"input_mode must be 'images' or 'text', not {input_mode!r}")
    for name, value, low in (("samples", samples, 1), ("max_tokens", max_tokens, 1), ("dpi", dpi, 1),
                             ("retries", retries, 0)):
        if type(value) is not int or value < low:
            raise laceleaf.LaceleafError("invalid_argument", f"{name} must be a whole number of at least {low}, not {value!r}")
    entry, ref = _LABELLERS.bind(engine)
    if api_base is not None or api_key is not None:
        ref = replace(ref, api_base=api_base if api_base is not None else ref.api_base,
                      api_key=api_key if api_key is not None else ref.api_key)
    if entry.name == "litellm" and (not isinstance(model, str) or not model.strip()):
        raise laceleaf.LaceleafError("invalid_argument", "model= is required for the 'litellm' labeller")
    return ConfiguredTool(
        fn=_label_clusters_tool.fn,
        settings={"model": model, "samples": samples, "input_mode": input_mode, "engine": ref,
                  "max_tokens": max_tokens, "dpi": dpi, "retries": retries},
    )


copy_tool_metadata(label_clusters, _label_clusters_tool, copy_signature=False)
