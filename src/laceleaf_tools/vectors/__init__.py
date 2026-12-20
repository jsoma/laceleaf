"""Embeddings, local E5 model registration, ANN search, page fingerprinting, and clustering."""
from . import e5 as _e5  # noqa: F401  # registers the "e5" model bundle with laceleaf.register_model
from .ann import (
    DEFAULT_EXACT_PAIR_LIMIT,
    VectorBackend,
    VectorMatch,
    VectorSearchResult,
    nearest,
)
from .embed import (
    Embedder,
    EmbedderRef,
    embed,
    register_embedder,
    unregister_embedder,
)
from .similarity import (
    AUTO_DBSCAN_THRESHOLD,
    AUTO_KMEANS_THRESHOLD,
    LabellerRef,
    LabelSample,
    cluster,
    cluster_pages,
    dct_hash,
    label_clusters,
    page_fingerprint,
    register_labeller,
    unregister_labeller,
)

__all__ = [
    "AUTO_DBSCAN_THRESHOLD",
    "AUTO_KMEANS_THRESHOLD",
    "DEFAULT_EXACT_PAIR_LIMIT",
    "Embedder",
    "EmbedderRef",
    "LabelSample",
    "LabellerRef",
    "VectorBackend",
    "VectorMatch",
    "VectorSearchResult",
    "cluster",
    "cluster_pages",
    "dct_hash",
    "embed",
    "label_clusters",
    "nearest",
    "page_fingerprint",
    "register_embedder",
    "register_labeller",
    "unregister_embedder",
    "unregister_labeller",
]
