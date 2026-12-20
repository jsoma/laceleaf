"""Wave 3 D3a: `laceleaf_tools.embed` internal batching (`batch=64` default, overrides, split, portability, usage)."""
from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import semantic
from laceleaf_tools import Embedder, embed, register_embedder, unregister_embedder


def _hash_like_vec(text: str, dim: int = 4) -> list[float]:
    total = float(sum(ord(ch) for ch in text))
    return [float(len(text)), total % 97.0 + 1.0, float(len(text.split())), 1.0][:dim]


def test_default_batch_64_batches_100_rows_into_2_calls_matching_single_unit(b: laceleaf.Bucket) -> None:
    batch_calls: list[list[str]] = []

    def tracking_embed(items: Sequence[Any], *, dim: int | None = None) -> list[list[float]]:
        texts = [str(x) for x in items]
        batch_calls.append(texts)
        dim = int(dim or 4)
        return [_hash_like_vec(t, dim) for t in texts]

    cfg_tool = embed(engine="hash", dim=4)
    assert cfg_tool.batch == 64
    assert cfg_tool.settings is not None and "batch" not in cfg_tool.settings

    register_embedder("d3_track_100", tracking_embed, version="1")
    try:
        rows = [{"id": i, "text": f"contract item number {i}"} for i in range(100)]
        b.add_table("docs", rows, key="id")

        batched_summary = b["docs"].order("id").run(
            embed(engine="d3_track_100", dim=4),
            into="vecs_batched",
            strict=True,
        ).summary
        assert batched_summary.with_results == 100
        assert [len(c) for c in batch_calls] == [64, 36]

        batch_calls.clear()
        single_summary = b["docs"].order("id").run(
            embed(engine="d3_track_100", dim=4, batch=None),
            into="vecs_single",
            strict=True,
        ).summary
        assert single_summary.with_results == 100
        assert len(batch_calls) == 100
        assert all(len(c) == 1 for c in batch_calls)

        batched_rows = b.sql(
            "SELECT id, text, vec, embedder, embedding_model, cite FROM vecs_batched ORDER BY id"
        ).fetchall()
        single_rows = b.sql(
            "SELECT id, text, vec, embedder, embedding_model, cite FROM vecs_single ORDER BY id"
        ).fetchall()
        assert batched_rows == single_rows
    finally:
        unregister_embedder("d3_track_100")


def test_mixed_null_and_blank_rows_and_carried_cites_in_one_batch_call(b: laceleaf.Bucket) -> None:
    calls: list[list[str]] = []

    def tracking_embed(items: Sequence[Any]) -> list[list[float]]:
        texts = [str(x) for x in items]
        calls.append(texts)
        return [_hash_like_vec(t, 4) for t in texts]

    @laceleaf.tool(columns={"body": str})
    def emit_with_cite(row: laceleaf.Row) -> dict[str, Any]:
        return {"body": row["raw"], "cite": row.cite(field="raw")}

    register_embedder("d3_mixed", tracking_embed, version="1")
    try:
        b.add_table(
            "docs",
            pa.table(
                {
                    "id": [1, 2, 3, 4, 5],
                    "text": ["alpha", None, "   ", "\n\t", "beta"],
                }
            ),
            key="id",
        )
        s = b["docs"].order("id").run(embed(engine="d3_mixed", dim=4), into="vecs", strict=True).summary
        assert calls == [["alpha", "beta"]]
        assert (s.processed, s.with_results, s.nothing_found, s.failed) == (5, 2, 3, 0)
        assert b.sql("SELECT id, text FROM vecs ORDER BY id").fetchall() == [(1, "alpha"), (5, "beta")]
        assert b.sql("SELECT state, count(*) FROM vecs_status GROUP BY state ORDER BY state").fetchall() == [
            ("done", 2),
            ("nothing_found", 3),
        ]

        # Existing `cite` column on upstream layer rows is carried forward in batched mode.
        b.add_table("src_raw", [{"id": 1, "raw": "bridge repair"}, {"id": 2, "raw": "water main"}], key="id")
        b["src_raw"].order("id").run(emit_with_cite, into="prepared", strict=True)
        upstream_cites = dict(b.sql("SELECT id, cite FROM prepared").fetchall())

        calls.clear()
        b["prepared"].order("id").run(embed(field="body", engine="d3_mixed", dim=4), into="prep_vecs", strict=True)
        assert calls == [["bridge repair", "water main"]]
        carried = dict(b.sql("SELECT id, cite FROM prep_vecs").fetchall())
        assert carried == upstream_cites
    finally:
        unregister_embedder("d3_mixed")


def test_all_empty_batch_makes_zero_embedder_calls(b: laceleaf.Bucket) -> None:
    calls: list[list[str]] = []

    def tracking_embed(items: Sequence[Any]) -> list[list[float]]:
        calls.append([str(x) for x in items])
        return [[1.0, 0.0] for _ in items]

    register_embedder("d3_empty", tracking_embed, version="1")
    try:
        b.add_table(
            "empty_docs",
            pa.table({"id": [1, 2, 3, 4], "text": [None, "", "   ", "\n"]}),
            key="id",
        )
        s = b["empty_docs"].order("id").run(embed(engine="d3_empty", dim=2), into="vecs", strict=True).summary
        assert calls == []
        assert (s.processed, s.with_results, s.nothing_found, s.failed) == (4, 0, 4, 0)
        assert b.sql("SELECT count(*) FROM vecs").fetchone() == (0,)
    finally:
        unregister_embedder("d3_empty")


def test_pdf_pages_batch_embedding_skips_blank_pages_and_preserves_page_cites(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    def tracking_embed(items: Sequence[Any]) -> list[list[float]]:
        texts = [str(x) for x in items]
        calls.append(texts)
        return [_hash_like_vec(t, 4) for t in texts]

    pdf = make_pdf(
        tmp_path / "memo.pdf",
        ["Page one budget summary", "", "Page three bridge audit", "   "],
    )
    b.add_files("filings", [pdf])

    register_embedder("d3_pages", tracking_embed, version="1")
    try:
        s = b.pages("filings").run(embed(engine="d3_pages", dim=4), into="page_vecs", strict=True).summary
        assert len(calls) == 1
        assert len(calls[0]) == 2
        assert (s.processed, s.with_results, s.nothing_found, s.failed) == (4, 2, 2, 0)

        rows = b.sql("SELECT page, text, cite FROM page_vecs ORDER BY page").fetchall()
        assert [r[0] for r in rows] == [1, 3]
        assert "Page one budget summary" in rows[0][1]
        assert "Page three bridge audit" in rows[1][1]

        c1 = b.read(rows[0][2])
        c3 = b.read(rows[1][2])
        assert c1.page == 1 and c3.page == 3
    finally:
        unregister_embedder("d3_pages")


def test_poison_row_inside_batch_of_8_bisects_cleanly_via_batch_split(b: laceleaf.Bucket) -> None:
    call_sizes: list[int] = []

    def picky_embed(items: Sequence[Any]) -> list[list[float]]:
        texts = [str(x) for x in items]
        call_sizes.append(len(texts))
        if any("OVERSIZED" in t for t in texts):
            raise RuntimeError("input token limit exceeded on OVERSIZED")
        return [_hash_like_vec(t, 4) for t in texts]

    register_embedder("d3_poison", picky_embed, version="1")
    try:
        b.add_table(
            "docs",
            [{"id": i, "text": "OVERSIZED payload" if i == 5 else f"clean row {i}"} for i in range(8)],
            key="id",
        )
        refs = {int(rid): str(ref) for rid, ref in b.sql("SELECT id, unit_ref FROM docs").fetchall()}

        s1 = b["docs"].order("id").run(
            embed(engine="d3_poison", dim=4, batch=8),
            into="vecs",
        ).summary
        assert call_sizes == [8, 4, 4, 2, 1, 1, 2]
        assert (s1.processed, s1.with_results, s1.nothing_found, s1.failed) == (8, 7, 0, 1)
        assert len(s1.failures) == 1
        assert s1.failures[0][0] == refs[5]
        assert "OVERSIZED" in s1.failures[0][1]
        assert b.sql("SELECT id FROM vecs ORDER BY id").fetchall() == [(i,) for i in range(8) if i != 5]

        # Rerun reuses the 7 healthy units and retries only the poison row.
        call_sizes.clear()
        s2 = b["docs"].order("id").run(
            embed(engine="d3_poison", dim=4, batch=8),
            into="vecs",
        ).summary
        assert call_sizes == [1]
        assert (s2.reused, s2.processed, s2.with_results, s2.failed) == (7, 1, 0, 1)
    finally:
        unregister_embedder("d3_poison")


def test_non_string_field_and_invalid_unit_type_fail_in_batch_mode(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("nums", [{"id": i, "text": i * 10} for i in range(4)], key="id")
    s_nums = b["nums"].order("id").run(embed(dim=4, batch=4), into="bad_nums").summary
    assert s_nums.failed == 4 and s_nums.with_results == 0
    assert all("must contain text" in msg for _, msg in s_nums.failures)

    # Unsupported File unit type fails cleanly in batch mode too.
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.txt").write_text("world")
    b.add_files("files", [tmp_path / "a.txt", tmp_path / "b.txt"])
    s_files = b["files"].run(embed(dim=4, batch=2), into="bad_files").summary
    assert s_files.failed == 2
    assert all("rows with a text column, PDF pages, or regions" in msg for _, msg in s_files.failures)


def test_batch_overrides_embedder_tool_and_eager_validation(b: laceleaf.Bucket) -> None:
    call_sizes: list[int] = []

    def tracking_embed(items: Sequence[Any]) -> list[list[float]]:
        call_sizes.append(len(items))
        return [_hash_like_vec(str(t), 4) for t in items]

    # Invalid batch values rejected eagerly at configuration time.
    for bad in (0, -1, True, False, 1.5, "4"):
        with pytest.raises(LaceleafError) as exc1:
            embed(batch=bad)  # type: ignore[arg-type]
        assert exc1.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc2:
            Embedder("hash", dim=4).tool(batch=bad)  # type: ignore[arg-type]
        assert exc2.value.code == "invalid_argument"

    register_embedder("d3_override", tracking_embed, version="1")
    try:
        b.add_table("docs", [{"id": i, "text": f"doc {i}"} for i in range(40)], key="id")

        # embed(..., batch=16)
        call_sizes.clear()
        b["docs"].order("id").run(embed(engine="d3_override", dim=4, batch=16), into="v16", strict=True)
        assert call_sizes == [16, 16, 8]

        # Embedder(...).tool() default batch=64 and override batch=16
        emb = Embedder("d3_override", dim=4)
        assert emb.tool().batch == 64
        assert emb.tool(batch=16).batch == 16
        assert emb.tool(batch=None).batch is None

        call_sizes.clear()
        b["docs"].order("id").run(emb.tool(batch=16), into="v_emb16", strict=True)
        assert call_sizes == [16, 16, 8]

        # run(..., batch=8) overrides embed()'s default batch=64
        call_sizes.clear()
        b["docs"].order("id").run(embed(engine="d3_override", dim=4), into="v_run8", batch=8, strict=True)
        assert call_sizes == [8, 8, 8, 8, 8]

        # define(..., batch=10) overrides embed()'s default batch=64
        call_sizes.clear()
        b.define("def10", embed(engine="d3_override", dim=4), over="docs", batch=10)
        b.refresh("def10")
        assert call_sizes == [10, 10, 10, 10]

        # Direct single-unit call on embed(row) and embed.fn(row) still works
        b.add_table("one", [{"id": 1, "text": "direct check"}], key="id")
        call_sizes.clear()
        res_single = b["one"].run(embed(engine="d3_override", dim=4, batch=None))
        assert call_sizes == [1]
        assert len(res_single) == 1 and res_single[0]["text"] == "direct check"
    finally:
        unregister_embedder("d3_override")


def test_batched_litellm_records_prompt_tokens_and_warm_rerun_is_empty(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_embedding(**kwargs: Any) -> Any:
        inputs = list(kwargs["input"])
        calls.append(inputs)
        prompt_tokens = sum(len(t.split()) for t in inputs)
        return types.SimpleNamespace(
            data=[{"embedding": [0.1, 0.2, 0.3]} for _ in inputs],
            usage=types.SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens),
        )

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    b.add_table(
        "notes",
        pa.table({"id": list(range(10)), "text": [f"word_{i} extra" for i in range(10)]}),
        key="id",
    )

    s1 = b["notes"].order("id").run(
        embed(model="openai/text-embedding-3-small"),
        into="vecs",
        strict=True,
    ).summary
    assert len(calls) == 1 and len(calls[0]) == 10
    assert s1.with_results == 10
    assert s1.usage == {"openai/text-embedding-3-small": {"tokens_in": 20}}
    assert "tokens: 20 in (openai/text-embedding-3-small)" in str(s1).splitlines()

    # Warm rerun reuses all 10 units with 0 calls and empty usage.
    calls.clear()
    s2 = b["notes"].order("id").run(
        embed(model="openai/text-embedding-3-small"),
        into="vecs",
        strict=True,
    ).summary
    assert calls == []
    assert s2.reused == 10
    assert s2.usage == {}

    # Single-unit mode (`batch=None`) still attributes per-unit tokens to status rows and summary.
    calls.clear()
    s3 = b["notes"].order("id").limit(2).run(
        embed(model="openai/text-embedding-3-small", batch=None),
        into="vecs_single",
        strict=True,
    ).summary
    assert len(calls) == 2
    assert s3.usage == {"openai/text-embedding-3-small": {"tokens_in": 4}}
    status_tokens = b.sql("SELECT tokens_in, tokens_out, model FROM vecs_single_status").fetchall()
    assert status_tokens == [
        (2, None, "openai/text-embedding-3-small"),
        (2, None, "openai/text-embedding-3-small"),
    ]


@pytest.mark.parametrize("as_objects", [False, True])
def test_batched_litellm_aligns_reversed_indexed_responses_and_similar_matches(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch, as_objects: bool
) -> None:
    vec_by_text = {
        "bridge repair contract": [1.0, 0.0, 0.0],
        "library budget memo": [0.0, 1.0, 0.0],
        "parks trail map": [0.0, 0.0, 1.0],
    }

    def fake_embedding(**kwargs: Any) -> Any:
        inputs = list(kwargs["input"])
        # Return embeddings in strictly reversed order while carrying each item's original input index.
        items: list[Any] = []
        for idx in range(len(inputs) - 1, -1, -1):
            vec = vec_by_text[inputs[idx]]
            if as_objects:
                items.append(types.SimpleNamespace(index=idx, embedding=vec))
            else:
                items.append({"index": idx, "embedding": vec})
        return types.SimpleNamespace(data=items, usage=None)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    b.add_table(
        "docs",
        [
            {"id": 1, "text": "bridge repair contract"},
            {"id": 2, "text": "library budget memo"},
            {"id": 3, "text": "parks trail map"},
        ],
        key="id",
    )

    layer = f"vecs_{'obj' if as_objects else 'dict'}"
    summary = b["docs"].order("id").run(
        embed(model="openai/text-embedding-3-small", dim=3),
        into=layer,
        strict=True,
    ).summary
    assert summary.with_results == 3

    rows = b.sql(f"SELECT id, text, vec FROM {layer} ORDER BY id").fetchall()
    assert rows == [
        (1, "bridge repair contract", [1.0, 0.0, 0.0]),
        (2, "library budget memo", [0.0, 1.0, 0.0]),
        (3, "parks trail map", [0.0, 0.0, 1.0]),
    ]

    # Similarity queries must match each document to its own vector, never a swapped sibling.
    assert b[layer].similar("bridge repair contract", limit=1).project("text").fetchone() == (
        "bridge repair contract",
    )
    assert b[layer].similar("library budget memo", limit=1).project("text").fetchone() == (
        "library budget memo",
    )
    assert b[layer].similar("parks trail map", limit=1).project("text").fetchone() == (
        "parks trail map",
    )


def test_batched_litellm_positional_fallback_when_no_indices_returned(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    mode = {"style": "missing_key"}
    vec_by_text = {"alpha doc": [1.0, 0.0], "beta doc": [0.0, 1.0]}

    def fake_embedding(**kwargs: Any) -> Any:
        inputs = list(kwargs["input"])
        if mode["style"] == "missing_key":
            data: list[Any] = [{"embedding": vec_by_text[t]} for t in inputs]
        elif mode["style"] == "none_key":
            data = [{"index": None, "embedding": vec_by_text[t]} for t in inputs]
        else:
            data = [types.SimpleNamespace(embedding=vec_by_text[t]) for t in inputs]
        return types.SimpleNamespace(data=data, usage=None)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    b.add_table("docs", [{"id": 1, "text": "alpha doc"}, {"id": 2, "text": "beta doc"}], key="id")

    for style in ("missing_key", "none_key", "obj_no_attr"):
        mode["style"] = style
        layer = f"pos_{style}"
        b["docs"].order("id").run(
            embed(model="openai/text-embedding-3-small", dim=2),
            into=layer,
            strict=True,
        )
        assert b.sql(f"SELECT id, vec FROM {layer} ORDER BY id").fetchall() == [
            (1, [1.0, 0.0]),
            (2, [0.0, 1.0]),
        ]


@pytest.mark.parametrize(
    "bad_data",
    [
        # Duplicate indices
        [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}],
        # Out-of-range positive index
        [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 2, "embedding": [0.0, 1.0]}],
        # Negative index
        [{"index": -1, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}],
        # Partial indices (missing key on second item)
        [{"index": 0, "embedding": [1.0, 0.0]}, {"embedding": [0.0, 1.0]}],
        # Partial indices (None on first item, int on second)
        [{"index": None, "embedding": [1.0, 0.0]}, {"index": 1, "embedding": [0.0, 1.0]}],
        # Bool indices (bool is a subclass of int in Python; must be rejected)
        [{"index": False, "embedding": [1.0, 0.0]}, {"index": True, "embedding": [0.0, 1.0]}],
        # String indices
        [{"index": "0", "embedding": [1.0, 0.0]}, {"index": "1", "embedding": [0.0, 1.0]}],
        # Float indices
        [{"index": 0.0, "embedding": [1.0, 0.0]}, {"index": 1.0, "embedding": [0.0, 1.0]}],
        # Wrong count (too few)
        [{"index": 0, "embedding": [1.0, 0.0]}],
        # Wrong count (too many)
        [
            {"index": 0, "embedding": [1.0, 0.0]},
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 2, "embedding": [1.0, 1.0]},
        ],
    ],
)
def test_litellm_encode_rejects_malformed_or_mismatched_indices(
    monkeypatch: pytest.MonkeyPatch, bad_data: list[dict[str, Any]]
) -> None:
    def fake_embedding(**kwargs: Any) -> Any:
        return types.SimpleNamespace(data=bad_data, usage=None)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    cfg = semantic.config("litellm", "openai/text-embedding-3-small", 2, None)
    with pytest.raises(LaceleafError) as exc:
        semantic.encode(cfg, ["alpha", "beta"])
    assert exc.value.code == "tool_error"


def test_batched_litellm_invalid_indices_fail_cleanly_under_strict_run(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_embedding(**kwargs: Any) -> Any:
        inputs = list(kwargs["input"])
        if len(inputs) == 1:
            return types.SimpleNamespace(data=[{"index": 1, "embedding": [1.0, 0.0]}], usage=None)
        return types.SimpleNamespace(
            data=[{"index": 0, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}],
            usage=None,
        )

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    b.add_table("docs", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], key="id")

    with pytest.raises(LaceleafError) as exc:
        b["docs"].order("id").run(
            embed(model="openai/text-embedding-3-small", dim=2),
            into="bad_vecs",
            strict=True,
        )
    assert exc.value.code == "tool_error"
