"""ctypes binding to liblaceleaf_core: open a bucket, run JSON operations, stream query results as Arrow IPC."""

from __future__ import annotations

import ctypes as c
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_Ptr = c.c_void_p
_Out = c.POINTER(_Ptr)


class CoreError(Exception):
    """A failure reported by the core; `code` is the stable machine-readable part."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _default_path() -> Path:
    name = {"darwin": "liblaceleaf_core.dylib", "win32": "laceleaf_core.dll"}.get(sys.platform, "liblaceleaf_core.so")
    return Path(__file__).with_name(name)


def _load(path: str | os.PathLike[str] | None) -> c.CDLL:
    lib = c.CDLL(os.fspath(path or os.environ.get("LACELEAF_LIB") or _default_path()))
    sigs: dict[str, tuple[Any, tuple[Any, ...]]] = {
        "ll_open": (c.c_int32, (c.c_char_p, c.c_char_p, _Out, _Out)),
        "ll_close": (None, (_Ptr,)),
        "ll_call": (c.c_int32, (_Ptr, c.c_char_p, _Ptr, c.c_size_t, _Out, _Out)),
        "ll_query_open": (c.c_int32, (_Ptr, c.c_char_p, c.c_char_p, _Out, _Out)),
        "ll_query_next_ipc": (c.c_int32, (_Ptr, _Out, c.POINTER(c.c_size_t), _Out)),
        "ll_query_close": (None, (_Ptr,)),
        "ll_free_str": (None, (_Ptr,)),
        "ll_free_bytes": (None, (_Ptr, c.c_size_t)),
    }
    for name, (restype, argtypes) in sigs.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = restype, argtypes
    return lib


class Core:
    """One open bucket. Use as a context manager, or call `close()`."""

    def __init__(self, path: str | os.PathLike[str], *, read_only: bool = False, lib: str | None = None) -> None:
        self._lib = _load(lib)
        self._h = _Ptr()
        opts = json.dumps({"read_only": read_only}).encode()
        self._check(self._lib.ll_open(os.fsencode(path), opts, c.byref(self._h), c.byref(err := _Ptr())), err)

    def _take(self, p: _Ptr) -> str:
        try:
            return c.string_at(p).decode()
        finally:
            self._lib.ll_free_str(p)

    def _check(self, status: int, err: _Ptr) -> int:
        if err.value:
            detail = json.loads(self._take(err))
            raise CoreError(detail.get("code", "internal"), detail.get("message", ""))
        if status < 0:
            raise CoreError("internal", "call failed without an error message")
        return status

    def call(self, op: dict[str, Any], data: bytes | None = None) -> Any:
        """Run one operation, e.g. `{"op": "write_mutable", ...}`; `data` is passed as the call's raw bytes."""
        out, err = _Ptr(), _Ptr()
        buf = c.create_string_buffer(data, len(data)) if data else None
        self._check(
            self._lib.ll_call(self._h, json.dumps(op).encode(), buf, len(data or b""), c.byref(out), c.byref(err)),
            err,
        )
        return json.loads(self._take(out))

    def query_ipc(self, sql: str, params: list[Any] | None = None) -> Iterator[bytes]:
        """Yield the chunks of one Arrow IPC stream; together they form a complete stream, schema first."""
        stream, err = _Ptr(), _Ptr()
        params_json = json.dumps(params).encode() if params is not None else None
        self._check(self._lib.ll_query_open(self._h, sql.encode(), params_json, c.byref(stream), c.byref(err)), err)
        try:
            while True:
                data, size, err = _Ptr(), c.c_size_t(), _Ptr()
                status = self._check(
                    self._lib.ll_query_next_ipc(stream, c.byref(data), c.byref(size), c.byref(err)), err
                )
                if status == 0:
                    return
                try:
                    yield c.string_at(data, size.value)
                finally:
                    self._lib.ll_free_bytes(data, size)
        finally:
            self._lib.ll_query_close(stream)

    def query(self, sql: str, params: list[Any] | None = None) -> Any:
        """Run a query and return a `pyarrow.Table` (needs PyArrow)."""
        import pyarrow.ipc

        return pyarrow.ipc.open_stream(b"".join(self.query_ipc(sql, params))).read_all()

    def close(self) -> None:
        if self._h.value:
            self._lib.ll_close(self._h)
            self._h = _Ptr()

    def __enter__(self) -> Core:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
