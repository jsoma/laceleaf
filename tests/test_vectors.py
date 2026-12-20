"""Tests for exact blocked NumPy vector search (`laceleaf.search.vectors`) and optional usearch ANN (`laceleaf_tools.vectors.ann`)."""
from __future__ import annotations

import ast
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import vectors
from laceleaf_tools.vectors import ann


def _install_fake_usearch(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> None:
    """Install a lightweight exact in-process fake `usearch.index.Index` to test Tier-2 routing."""

    class _FakeMatches:
        def __init__(self, keys: Any, distances: Any) -> None:
            self.keys = keys
            self.distances = distances

    class _FakeIndex:
        def __init__(self, ndim: int, metric: str = "cos", dtype: str = "f32", **kwargs: Any) -> None:
            self.ndim = ndim
            self.metric = metric
            self.dtype = dtype
            self.kwargs = kwargs
            self._keys: np.ndarray | None = None
            self._vecs: np.ndarray | None = None

        def add(self, keys: Any, vecs: Any) -> None:
            events.append("add")
            self._keys = np.asarray(keys, dtype=np.uint64)
            self._vecs = np.asarray(vecs, dtype=np.float32)

        def search(self, queries: Any, count: int) -> _FakeMatches:
            events.append("search")
            assert self._keys is not None and self._vecs is not None
            q = np.asarray(queries, dtype=np.float32)
            sims = q @ self._vecs.T
            top_k = min(count, len(self._keys))
            out_keys = np.empty((len(q), top_k), dtype=np.uint64)
            out_dists = np.empty((len(q), top_k), dtype=np.float32)
            for i in range(len(q)):
                order = sorted(range(len(self._keys)), key=lambda j, ri=i: (-float(sims[ri, j]), j))[:top_k]
                out_keys[i] = [self._keys[j] for j in order]
                out_dists[i] = [1.0 - float(sims[i, j]) for j in order]
            return _FakeMatches(out_keys, out_dists)

    pkg = types.ModuleType("usearch")
    sub = types.ModuleType("usearch.index")
    sub.Index = _FakeIndex  # type: ignore[attr-defined]
    pkg.index = sub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "usearch", pkg)
    monkeypatch.setitem(sys.modules, "usearch.index", sub)


def test_nearest_exact_numpy_over_laceleaf_relations(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"vec": list[float]})
    def fake_embed(row: laceleaf.Row) -> dict[str, Any]:
        mapping: dict[str, list[float] | None] = {
            "Public Works Dept": [0.95, 0.31, 0.0],
            "Water Auth": [0.0, 0.99, 0.14],
            "Public Works": [1.0, 0.0, 0.0],
            "Water Authority": [0.0, 1.0, 0.0],
            "Parks": [0.0, 0.0, 1.0],
            "": None,
        }
        return {"vec": mapping[str(row["label"] or "")]}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "left_t",
            [
                {"id": "L1", "label": "Public Works Dept"},
                {"id": "L2", "label": "Water Auth"},
                {"id": "L3", "label": None},
            ],
            key="id",
        )
        b.add_table(
            "right_t",
            [
                {"id": "R1", "label": "Public Works"},
                {"id": "R2", "label": "Water Authority"},
                {"id": "R3", "label": "Parks"},
            ],
            key="id",
        )
        b["left_t"].run(fake_embed, into="left_emb")
        b["right_t"].run(fake_embed, into="right_emb")

        res = laceleaf.nearest(
            b["left_emb"],
            b["right_emb"],
            left_key="id",
            right_key="id",
            k=2,
            batch_size=1,
        )
        assert res.backend == "numpy"
        assert res.approximate is False
        assert res.left_count == 2  # NULL vector skipped cleanly
        assert res.right_count == 3
        assert res.pairs == 6

        best = res.best_by_left()
        assert best["L1"].right_key == "R1"
        assert best["L1"].score == pytest.approx(0.95 / (0.95**2 + 0.31**2) ** 0.5, abs=1e-4)
        assert best["L2"].right_key == "R2"
        assert len(res.matches) == 4  # 2 left x top-2

        tbl = res.to_arrow()
        assert tbl.num_rows == 4
        assert tbl.column_names == ["left_key", "right_key", "score", "rank"]


def test_nearest_auto_routes_to_usearch(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    _install_fake_usearch(monkeypatch, events)

    left = [
        {"id": "L1", "vec": [1.0, 0.0]},
        {"id": "L2", "vec": [0.0, 1.0]},
    ]
    right = [
        {"id": "R1", "vec": [0.9, 0.1]},
        {"id": "R2", "vec": [0.1, 0.9]},
    ]

    # Auto stays on NumPy when pairs (4) <= exact_pair_limit (10).
    res_np = ann.nearest(left, right, left_key="id", right_key="id", exact_pair_limit=10)
    assert res_np.backend == "numpy"
    assert events == []

    # Auto switches to usearch when pairs (4) > exact_pair_limit (2).
    res_u1 = ann.nearest(left, right, left_key="id", right_key="id", exact_pair_limit=2)
    assert res_u1.backend == "usearch"
    assert res_u1.approximate is True
    assert events == ["add", "search"]
    assert res_u1.best_by_left()["L1"].right_key == "R1"
    assert res_u1.best_by_left()["L2"].right_key == "R2"

    # Mutated right vectors return the updated nearest match.
    events.clear()
    right_changed = [
        {"id": "R1", "vec": [0.0, 1.0]},
        {"id": "R2", "vec": [1.0, 0.0]},
    ]
    res_u2 = ann.nearest(left, right_changed, left_key="id", right_key="id", exact_pair_limit=2)
    assert events == ["add", "search"]
    assert res_u2.best_by_left()["L1"].right_key == "R2"


def test_nearest_missing_usearch_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "usearch", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "usearch.index", None)  # type: ignore[arg-type]

    left = [{"id": "L1", "vec": [1.0, 0.0]}]
    right = [{"id": "R1", "vec": [1.0, 0.0]}]

    # Core laceleaf.search.vectors.nearest runs exact NumPy with zero usearch dependency.
    core_res = vectors.nearest(left, right, left_key="id", right_key="id")
    assert core_res.backend == "numpy"
    assert core_res.approximate is False
    assert core_res.best_by_left()["L1"].right_key == "R1"

    with pytest.raises(LaceleafError) as exc_dep:
        ann.nearest(left, right, left_key="id", right_key="id", backend="usearch")
    assert exc_dep.value.code == "missing_dependency"
    assert "usearch" in str(exc_dep.value)
    assert "laceleaf[ann]" in str(exc_dep.value)

    with pytest.raises(LaceleafError) as exc_dim:
        vectors.nearest(
            [{"id": "L1", "vec": [1.0, 0.0]}],
            [{"id": "R1", "vec": [1.0, 0.0, 0.0]}],
            left_key="id",
            right_key="id",
        )
    assert exc_dim.value.code == "invalid_argument"


_SCALES = (1e-200, 1.0, 1e20, 1e200)


@pytest.mark.parametrize("scale", _SCALES)
def test_steering_direction_survives_extreme_vector_lengths(tmp_path: Path, scale: float) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("pts", [{"id": i, "vec": v} for i, v in enumerate([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])], key="id")
    hits = b["pts"].similar(positive=[[scale, 0.0]], negative=[[0.0, scale]]).project("id, score").fetchall()
    assert hits[0][0] == 2 and hits[0][1] == pytest.approx(1.0)
    assert [h[0] for h in hits[1:]] == [0, 1]


@pytest.mark.parametrize("scale", _SCALES)
def test_exact_cosine_ranking_survives_extreme_vector_lengths(scale: float) -> None:
    left = [{"unit_ref": "q", "vec": [scale, 0.1 * scale]}]
    right = [{"unit_ref": r, "vec": [x * scale for x in v]}
             for r, v in (("far", [0.0, 1.0]), ("near", [1.0, 0.0]), ("mid", [1.0, 1.0]))]
    res = vectors.nearest(left, right, k=3)
    assert [m.right_key for m in res.matches] == ["near", "mid", "far"]
    assert res.matches[0].score == pytest.approx(1 / np.hypot(1.0, 0.1), rel=1e-6)


def test_core_has_no_litellm_or_usearch_imports_and_pyproject_optional_extras() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    core_dir = repo_root / "src" / "laceleaf"
    forbidden = {"litellm", "usearch"}

    for py_path in sorted(core_dir.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_path} imports from {node.module}"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "import_optional"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                mod = node.args[0].value.split(".")[0]
                assert mod not in forbidden, f"{py_path} lazily imports {node.args[0].value}"

    assert "usearch" not in (core_dir / "search" / "vectors.py").read_text(encoding="utf-8")
    assert not hasattr(laceleaf.pipeline.usage, "is_openrouter_model")
    assert not hasattr(laceleaf.pipeline.usage, "report_response")

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = {dep.split(">=")[0].split("<")[0].strip() for dep in pyproject["project"]["dependencies"]}
    assert core_deps == {
        "charset-normalizer", "duckdb", "filelock", "numpy", "pillow", "pyarrow", "pydantic", "pypdfium2", "tantivy"
    }
    extras = pyproject["project"]["optional-dependencies"]
    assert set(extras) == {"s3", "media", "audio", "ocr", "llm", "html", "e5", "ann", "geocode", "all"}
    assert set(extras["all"]) == {dep for name, deps in extras.items() if name != "all" for dep in deps}
