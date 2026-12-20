"""Exercise the eight C symbols directly. One command per line, like the Rust probe."""

import ctypes as c
import json
import os
import sys
from pathlib import Path

Ptr = c.c_void_p
Out = c.POINTER(Ptr)
Size = c.c_size_t
String = c.c_char_p
lib = c.CDLL(os.environ["LACELEAF_LIB"])


def bind(name, result, *args):
    function = getattr(lib, name)
    function.argtypes, function.restype = args, result
    return function


ll_open = bind("ll_open", c.c_int32, String, String, Out, Out)
ll_call = bind("ll_call", c.c_int32, Ptr, String, Ptr, Size, Out, Out)
ll_query_open = bind("ll_query_open", c.c_int32, Ptr, String, String, Out, Out)
ll_next = bind("ll_query_next_ipc", c.c_int32, Ptr, Out, c.POINTER(Size), Out)
ll_query_close = bind("ll_query_close", None, Ptr)
ll_close = bind("ll_close", None, Ptr)
free_str = bind("ll_free_str", None, Ptr)
free_bytes = bind("ll_free_bytes", None, Ptr, Size)


def take(pointer):
    assert pointer.value
    try:
        return c.string_at(pointer).decode()
    finally:
        free_str(pointer)


def check(function, *args):
    error = Ptr()
    status = function(*args, c.byref(error))
    if error.value:
        raise RuntimeError(take(error))
    assert status == 0 or (function is ll_next and status == 1), f"{function.__name__} failed without an error message"
    return status


def drain(stream, path):
    with path.open("wb") as out:
        while True:
            data, size = Ptr(), Size()
            status = check(ll_next, stream, c.byref(data), c.byref(size))
            if status == 0:
                assert not data.value and not size.value
                return str(path)
            assert data.value
            try:
                assert status == 1 and size.value
                out.write(c.string_at(data, size.value))
            finally:
                free_bytes(data, size)


def main(root):
    handle, stream = Ptr(), Ptr()
    check(ll_open, os.fsencode(root), b'{"read_only":false}', c.byref(handle))
    try:
        for line in sys.stdin:
            request = json.loads(line)
            if request["op"] == "query":
                assert not stream.value
                check(ll_query_open, handle, request["sql"].encode(), b"[]", c.byref(stream))
                value = None
            elif request["op"] == "drain":
                assert stream.value
                value = drain(stream, root / f"{os.getpid()}.ipc")
                ll_query_close(stream)
                stream = Ptr()
            else:
                result = Ptr()
                check(ll_call, handle, line.encode(), None, 0, c.byref(result))
                value = json.loads(take(result))
            print(json.dumps({"ok": value}), flush=True)
    finally:
        if stream.value:
            ll_query_close(stream)
        ll_close(handle)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
