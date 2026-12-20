"""Internal module. Do not import directly; use the public laceleaf.Bucket API instead (see help(laceleaf)).

One process-wide cache of facts derived from file bytes: PDF page text, char boxes, page sizes, decoded text.

A key starts with the physical file's identity, taken by `os.stat` on every lookup after the blob is on disk:
device, inode, size, mtime and ctime. A file that is deleted, replaced, rewritten or chmod'd misses and is read
again, so it fails as it would uncached. Two copies of the same bytes are two files and are each read once.
"""
from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from pathlib import Path

from . import blobs
from .formats import decode_text_bytes

_DEFAULT_CAP_MB = 256
_ENTRY_OVERHEAD = 200   # the LRU's own slot, the (value, weight) pair and the size int, roughly
_LEAF_TYPES = frozenset((str, bytes, int, float, bool, type(None)))
_WEIGHT_SAMPLE_LIMIT = 32
_WEIGHT_SAMPLE_COUNT = 8


def _weight(value: object) -> int:
    """Approximate bytes held by `value`, counting the items of tuples, lists and dicts and the fields of slots objects."""
    size = sys.getsizeof(value)
    if type(value) in _LEAF_TYPES:
        return size
    if isinstance(value, (tuple, list)):
        n = len(value)
        if n > _WEIGHT_SAMPLE_LIMIT:
            step = n // _WEIGHT_SAMPLE_COUNT
            sampled = sum(_weight(value[i * step]) for i in range(_WEIGHT_SAMPLE_COUNT))
            return size + (sampled * n) // _WEIGHT_SAMPLE_COUNT
        return size + sum(map(_weight, value))
    if isinstance(value, dict):
        return size + sum(_weight(k) + _weight(v) for k, v in value.items())
    slots = getattr(type(value), "__slots__", ())
    return size + sum(_weight(getattr(value, name, None)) for name in ((slots,) if isinstance(slots, str) else slots))


class ByteFacts:
    """A thread-safe LRU cache bounded by approximate bytes. Values must be immutable: callers share them."""

    def __init__(self, cap_bytes: int | None = None) -> None:
        self.cap_bytes = int(os.environ.get("LACELEAF_BYTE_CACHE_MB", _DEFAULT_CAP_MB)) << 20 if cap_bytes is None else cap_bytes
        self.size = 0
        self._entries: OrderedDict[Hashable, tuple[object, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_compute[T](self, key: Hashable, fn: Callable[[], T]) -> T:
        """The value cached under `key`, or `fn()` stored under it. Two threads missing at once both compute."""
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
                return hit[0]  # type: ignore[return-value]
        value = fn()
        weight = _weight(value) + _weight(key) + _ENTRY_OVERHEAD
        if weight <= self.cap_bytes:
            with self._lock:
                old = self._entries.pop(key, None)
                self.size += weight - (old[1] if old else 0)
                self._entries[key] = (value, weight)
                while self.size > self.cap_bytes:
                    self.size -= self._entries.popitem(last=False)[1][1]
        return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.size = 0


BYTE_FACTS = ByteFacts()


def blob_fact[T](path: str, page: int, kind: str, fn: Callable[[], T], settings: Hashable = ()) -> T:
    """`fn()` cached under the file at `path` as it is on disk now, with `(page, kind, settings)`."""
    try:
        st = os.stat(blobs.ensure(path))   # a pulled copy's original is fetched first
    except OSError:
        return fn()                        # missing: fail (or succeed) exactly as an uncached read
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, page, kind, settings)
    return BYTE_FACTS.get_or_compute(key, fn)


def page_text(path: str, number: int) -> str:
    """PDF page `number`'s text as PDFium extracts it, fetching a pulled copy's original on first read."""
    return blob_fact(path, number, "text", lambda: blobs.pdf_page_text(blobs.ensure(path), number))


def page_size(path: str, number: int) -> tuple[float, float]:
    """PDF page `number`'s visible size in points."""
    return blob_fact(path, number, "size", lambda: blobs.pdf_page_size(blobs.ensure(path), number))


def file_text(path: str) -> str:
    """A text file's decoded text (UTF-8, else cp1252); raises OSError or UnicodeDecodeError."""
    return blob_fact(path, 0, "file_text", lambda: decode_text_bytes(Path(blobs.ensure(path)).read_bytes()))
