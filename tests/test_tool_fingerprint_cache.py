"""Parity, dynamic-mutation safety, weakref GC, and thread-safety tests for the CodeType bytecode-analysis cache."""
from __future__ import annotations

import dis
import gc
import threading
import types
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel

import laceleaf_tools
from laceleaf.core.spec import (
    _CODE_ANALYSIS_CACHE,
    _CODE_ANALYSIS_LOCK,
    Tool,
    _code_fingerprint_parts,
    _code_parts,
    _file_fingerprint,
    _global_names,
    _written_global_names,
    code_fingerprint,
    tracked_globals_snapshot,
    unwrap_tool_fn,
)
from laceleaf.schema import digest


def _uncached_code_parts(code: types.CodeType) -> list[Any]:
    def _const(value: Any) -> Any:
        if isinstance(value, types.CodeType):
            return _uncached_code_parts(value)
        if isinstance(value, tuple):
            return [_const(v) for v in value]
        if isinstance(value, frozenset):
            return sorted(repr(v) for v in value)
        return repr(value)

    consts = [_const(c) for c in code.co_consts]
    return [code.co_code.hex(), consts, list(code.co_names), code.co_argcount, code.co_kwonlyargcount]


def _uncached_global_names(code: types.CodeType) -> set[str]:
    names = {
        str(instr.argval)
        for instr in dis.get_instructions(code)
        if instr.opname in ("LOAD_GLOBAL", "LOAD_NAME")
    }
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _uncached_global_names(const)
    return names


def _uncached_written_global_names(code: types.CodeType) -> set[str]:
    names = {
        str(instr.argval)
        for instr in dis.get_instructions(code)
        if instr.opname in ("STORE_GLOBAL", "DELETE_GLOBAL")
    }
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _uncached_written_global_names(const)
    return names


def _bundled_tool_fns() -> list[tuple[str, Any]]:
    return [
        (name, unwrap_tool_fn(getattr(laceleaf_tools, name)))
        for name in sorted(dir(laceleaf_tools))
        if getattr(getattr(laceleaf_tools, name), "__laceleaf__", None)
    ]


def _make_dynamic_module(name: str, source: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    exec(compile(source, f"<{name}>", "exec"), mod.__dict__)
    return mod


def test_bundled_tools_cache_parity_and_warm_zero_disassembly(monkeypatch: Any) -> None:
    bundled = _bundled_tool_fns()
    assert bundled

    with _CODE_ANALYSIS_LOCK:
        _CODE_ANALYSIS_CACHE.clear()

    expected: dict[str, tuple[str, tuple[str, dict[str, Any]], tuple[str, dict[str, Any], dict[str, str]], dict[str, str]]] = {}
    for name, fn in bundled:
        code = fn.__code__
        assert _global_names(code) == _uncached_global_names(code)
        assert _written_global_names(code) == _uncached_written_global_names(code)
        assert digest(_code_parts(code)) == digest(_uncached_code_parts(code))
        assert code_fingerprint(fn) == digest(_uncached_code_parts(code))

        cf = code_fingerprint(fn)
        fp_parts = _code_fingerprint_parts(fn)
        ff = _file_fingerprint(fn, name=name, version=None, tag="eng")
        snap = tracked_globals_snapshot(fn)
        expected[name] = (cf, fp_parts, ff, snap)

    # Warm pass must not invoke dis.get_instructions at all while returning exact same results.
    dis_calls = 0
    real_get_instructions = dis.get_instructions

    def _counting_get_instructions(*args: Any, **kwargs: Any) -> Any:
        nonlocal dis_calls
        dis_calls += 1
        return real_get_instructions(*args, **kwargs)

    monkeypatch.setattr(dis, "get_instructions", _counting_get_instructions)

    for name, fn in bundled:
        cf, fp_parts, ff, snap = expected[name]
        assert code_fingerprint(fn) == cf
        assert _code_fingerprint_parts(fn) == fp_parts
        assert _file_fingerprint(fn, name=name, version=None, tag="eng") == ff
        assert tracked_globals_snapshot(fn) == snap

    assert dis_calls == 0


def test_dynamic_module_global_mutations_are_never_cached() -> None:
    src = """
import laceleaf

SCALE = 1
TAGS = ["a"]
CONFIG = {"mode": "fast"}
LAZY_STATE = None


def helper(x):
    return f"{x}:{SCALE}"


class Processor:
    FACTOR = 10

    def apply(self, x):
        return helper(x) + str(self.FACTOR)


@laceleaf.tool(columns={"out": str})
def run_tool(row):
    proc = Processor()
    return {"out": proc.apply(row["text"]) + TAGS[0] + CONFIG["mode"] + str(LAZY_STATE)}
"""
    mod = _make_dynamic_module("laceleaf_cache_mutation_test", src)
    fn = unwrap_tool_fn(mod.run_tool)

    tool_before = Tool(mod.run_tool)
    fp0, parts0 = _code_fingerprint_parts(fn)
    snap0 = tracked_globals_snapshot(fn)
    assert snap0 == parts0["globals"]

    # 1. Scalar global mutation
    mod.SCALE = 2
    fp1, _ = _code_fingerprint_parts(fn)
    snap1 = tracked_globals_snapshot(fn)
    assert fp1 != fp0
    assert snap1["SCALE"] != snap0["SCALE"]
    assert "SCALE" in tool_before.changed_tracked_globals()

    # 2. In-place mutable list and dict mutation
    mod.TAGS.append("b")
    fp2, _ = _code_fingerprint_parts(fn)
    snap2 = tracked_globals_snapshot(fn)
    assert fp2 != fp1
    assert snap2["TAGS"] != snap1["TAGS"]

    mod.CONFIG["mode"] = "slow"
    fp3, _ = _code_fingerprint_parts(fn)
    snap3 = tracked_globals_snapshot(fn)
    assert fp3 != fp2
    assert snap3["CONFIG"] != snap2["CONFIG"]

    # 3. Helper function reassigned to a new function in the same module
    exec("def helper(x):\n    return f'{x}::{SCALE}::v2'\n", mod.__dict__)
    fp4, _ = _code_fingerprint_parts(fn)
    snap4 = tracked_globals_snapshot(fn)
    assert fp4 != fp3
    assert snap4["helper"] != snap3["helper"]

    # 4. Helper reassigned to write a module global via STORE_GLOBAL -> excluded from tracked globals
    assert "LAZY_STATE" in snap4
    exec("def helper(x):\n    global LAZY_STATE\n    LAZY_STATE = 99\n    return str(x)\n", mod.__dict__)
    fp5, _ = _code_fingerprint_parts(fn)
    snap5 = tracked_globals_snapshot(fn)
    assert fp5 != fp4
    assert "LAZY_STATE" not in snap5

    # 5. Same-module class attribute & method mutation
    mod.Processor.FACTOR = 20
    fp6, _ = _code_fingerprint_parts(fn)
    snap6 = tracked_globals_snapshot(fn)
    assert fp6 != fp5
    assert snap6["Processor"] != snap5["Processor"]

    exec("def _new_apply(self, x):\n    return str(x) + '!'\n", mod.__dict__)
    mod.Processor.apply = mod._new_apply
    fp7, _ = _code_fingerprint_parts(fn)
    snap7 = tracked_globals_snapshot(fn)
    assert fp7 != fp6
    assert snap7["Processor"] != snap6["Processor"]


def test_code_object_replacement_reflected_immediately() -> None:
    ns: dict[str, Any] = {}
    exec("def fn(x):\n    return x + 1\ndef other(x):\n    return x + 2\n", ns)
    fn = ns["fn"]
    fp1 = code_fingerprint(fn)
    full1, _ = _code_fingerprint_parts(fn)

    fn.__code__ = ns["other"].__code__
    fp2 = code_fingerprint(fn)
    full2, _ = _code_fingerprint_parts(fn)

    assert fp2 != fp1
    assert full2 != full1


def test_dynamic_exec_code_objects_are_gc_collected_from_weak_cache() -> None:
    gc.collect()
    with _CODE_ANALYSIS_LOCK:
        before_count = len(_CODE_ANALYSIS_CACHE)

    weak_codes: list[weakref.ReferenceType[types.CodeType]] = []

    def _run_ephemeral_batch() -> None:
        for i in range(40):
            ns: dict[str, Any] = {"__name__": f"ephemeral_mod_{i}"}
            source = (
                f"CONST_{i} = {i}\n"
                f"def inner_{i}(v):\n"
                f"    return (lambda z: z + CONST_{i})(v)\n"
                f"def tool_{i}(row):\n"
                f"    return {{'v': inner_{i}(row['n']) + {i}}}\n"
            )
            exec(compile(source, f"<ephemeral_{i}>", "exec"), ns)
            tool_fn = ns[f"tool_{i}"]
            inner_fn = ns[f"inner_{i}"]
            _code_fingerprint_parts(tool_fn)
            weak_codes.append(weakref.ref(tool_fn.__code__))
            weak_codes.append(weakref.ref(inner_fn.__code__))
            with _CODE_ANALYSIS_LOCK:
                assert tool_fn.__code__ in _CODE_ANALYSIS_CACHE
                assert inner_fn.__code__ in _CODE_ANALYSIS_CACHE

    _run_ephemeral_batch()
    gc.collect()

    assert all(ref() is None for ref in weak_codes)
    with _CODE_ANALYSIS_LOCK:
        after_count = len(_CODE_ANALYSIS_CACHE)
    assert after_count <= before_count


def test_concurrent_fingerprinting_and_tool_construction() -> None:
    class Finding(BaseModel):
        vendor: str | None = None

    bundled = _bundled_tool_fns()
    with _CODE_ANALYSIS_LOCK:
        _CODE_ANALYSIS_CACHE.clear()

    barrier = threading.Barrier(8)

    def _worker(worker_id: int) -> list[tuple[str, str]]:
        barrier.wait()
        out: list[tuple[str, str]] = []
        for name, fn in bundled:
            fp, _ = _code_fingerprint_parts(fn)
            out.append((name, fp))
        t_ext = Tool(laceleaf_tools.extract, settings={"schema": Finding, "model": "fake"})
        t_men = Tool(laceleaf_tools.find_mentions, settings={"what": "Acme", "model": "fake"})
        out.append(("Tool.extract", t_ext.code))
        out.append(("Tool.find_mentions", t_men.code))

        # Also interleave ephemeral exec'd functions to stress concurrent cache writes + GC.
        ns: dict[str, Any] = {"__name__": f"concurrent_mod_{worker_id}"}
        exec(
            f"def f_{worker_id}(row):\n    return {{'x': row['a'] + {worker_id}}}\n",
            ns,
        )
        _code_fingerprint_parts(ns[f"f_{worker_id}"])
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    first = results[0]
    assert len(first) == len(bundled) + 2
    for res in results[1:]:
        assert res == first


def test_generated_code_with_mutable_constants_bypasses_cache() -> None:
    # 1. Exact #12100 repro: unhashable dict constant in co_consts
    def _stub(row: Any) -> Any:
        return None

    outputs = {"value": 1}
    row_tool = types.FunctionType(_stub.__code__.replace(co_consts=(outputs,)), globals(), "row_tool")
    assert row_tool({}) is outputs
    t1 = Tool(row_tool, columns={"value": int})
    fp1 = code_fingerprint(row_tool)
    outputs["value"] = 2
    t2 = Tool(row_tool, columns={"value": int})
    fp2 = code_fingerprint(row_tool)
    assert fp1 != fp2
    assert t1.code != t2.code

    # 2. Unhashable dict nested inside an inner CodeType's co_consts
    def _outer(row: Any) -> Any:
        def _inner() -> Any:
            return None

        return _inner()

    nested_out = {"value": 10}
    new_outer_consts = tuple(
        c.replace(co_consts=(nested_out,)) if isinstance(c, types.CodeType) else c
        for c in _outer.__code__.co_consts
    )
    outer_fn = types.FunctionType(_outer.__code__.replace(co_consts=new_outer_consts), globals(), "outer_tool")
    ofp1 = code_fingerprint(outer_fn)
    nested_out["value"] = 20
    ofp2 = code_fingerprint(outer_fn)
    assert ofp1 != ofp2

    # 3. Hashable custom object with mutable repr() in co_consts
    class _MutableRepr:
        def __init__(self, v: int) -> None:
            self.v = v

        def __repr__(self) -> str:
            return f"MutableRepr({self.v})"

    box = _MutableRepr(1)
    custom_fn = types.FunctionType(_stub.__code__.replace(co_consts=(box,)), globals(), "custom_tool")
    cfp1 = code_fingerprint(custom_fn)
    box.v = 2
    cfp2 = code_fingerprint(custom_fn)
    assert cfp1 != cfp2
    with _CODE_ANALYSIS_LOCK:
        assert custom_fn.__code__ not in _CODE_ANALYSIS_CACHE
