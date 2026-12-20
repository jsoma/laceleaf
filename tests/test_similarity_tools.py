"""page_fingerprint, cluster, label_clusters and the e5_small embedder (all offline)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import warnings
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import pdf_bytes

import laceleaf
import laceleaf_tools as tt
from laceleaf_tools.vectors import e5


def _form(top: bool, label: str) -> bytes:
    """A page with ruled boxes near the top (or the bottom) and a line of text."""
    y = 600 if top else 80
    boxes = " ".join(f"72 {y - 40 * i} 468 24 re S" for i in range(4))
    return f"2 w {boxes} 0 0 0 rg 72 {y - 200} 300 80 re f BT /F1 12 Tf 80 {y + 40} Td ({label}) Tj ET".encode()


def _letter(label: str) -> bytes:
    lines = " ".join(f"BT /F1 11 Tf 72 {700 - 14 * i} Td ({label} paragraph line {i} of the letter body) Tj ET" for i in range(30))
    return lines.encode()


@pytest.fixture
def forms(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "form_a.pdf").write_bytes(pdf_bytes([_form(True, "Purchase order 1001")]))
    (drop / "form_b.pdf").write_bytes(pdf_bytes([_form(True, "Purchase order 2002"), b""]))
    (drop / "letter.pdf").write_bytes(pdf_bytes([_letter("Dear clerk")]))
    (drop / "low_form.pdf").write_bytes(pdf_bytes([_form(False, "Receipt 3003")]))
    b.sync_folder("files", drop)
    b.run(tt.page_fingerprint(), over=b.pages("files"), into="vis")
    return b


def test_fingerprint_same_page_scores_100_and_blank_is_flagged(forms: laceleaf.Bucket) -> None:
    b = forms
    rows = {(r["file"], r["page"]): r for r in b["vis"].rows()}
    assert len(rows) == 5
    a = rows[("form_a.pdf", 1)]
    assert len(a["vec"]) == 256 and set(a["vec"]) == {1.0, -1.0}
    assert not a["blank"] and a["ink"] > 0.001
    blank = rows[("form_b.pdf", 2)]
    assert blank["blank"] is True and blank["ink"] == 0.0
    top = b["vis"].similar(a["vec"], limit=1).project("file, page, score").fetchone()
    assert top[:2] == ("form_a.pdf", 1)
    assert 50 * (1 + top[2]) == pytest.approx(100.0)
    # the blank page sits at the unrelated-page score, not near the top
    blank_score = dict(
        ((f, p), s) for f, p, s in b["vis"].similar(a["vec"]).project("file, page, score").fetchall()
    )[("form_b.pdf", 2)]
    assert 40 <= 50 * (1 + blank_score) <= 60


def test_similar_over_fingerprints_ranks_the_duplicate_form_first(forms: laceleaf.Bucket) -> None:
    b = forms
    seed = b["vis"].filter("file = 'form_a.pdf'").rows()[0]
    ranked = b["vis"].filter("file <> 'form_a.pdf'").similar(seed["vec"]).project("file, page, score").fetchall()
    assert ranked[0][:2] == ("form_b.pdf", 1)
    assert 50 * (1 + ranked[0][2]) >= 80
    assert all(50 * (1 + s) < 80 for _, _, s in ranked[1:])


def _vector_table(b: laceleaf.Bucket) -> None:
    rng = np.random.default_rng(3)
    centers = np.eye(8)[:3] * 3
    rows = []
    for g, center in enumerate(centers):
        for f in range(3):
            for p in range(1, 4):
                v = center + rng.normal(0, 0.3, 8)
                rows.append({"id": f"g{g}f{f}p{p}", "file": f"g{g}_{f}.pdf", "page": p, "vec": v.tolist()})
    rows.append({"id": "odd", "file": "odd.pdf", "page": 1, "vec": (np.eye(8)[7] * 3).tolist()})
    b.add_table("vecs", rows, key="id")


def test_cluster_pages_is_deterministic_with_a_seed(b: laceleaf.Bucket) -> None:
    _vector_table(b)
    b["vecs"].run(tt.cluster(method="kmeans", k=3, seed=7), into="c1")
    b["vecs"].run(tt.cluster(method="kmeans", k=3, seed=7, center=True), into="c2")
    first = b.sql("SELECT file, page, cluster, distance FROM c1 ORDER BY file, page").fetchall()
    assert len(first) == 28   # one row per page
    groups: dict[str, set[int]] = {}
    for file, _page, c, _d in first:
        groups.setdefault(file.split("_")[0], set()).add(c)
    assert all(len(v) == 1 for k, v in groups.items() if k.startswith("g"))
    assert len({next(iter(groups[g])) for g in ("g0", "g1", "g2")}) == 3
    b["vecs"].run(tt.cluster(method="kmeans", k=3, seed=7), into="c3")
    assert b.sql("SELECT file, page, cluster, distance FROM c3 ORDER BY file, page").fetchall() == first
    tight = b.sql("SELECT cluster, min(tightness), max(tightness), count(*), min(size) FROM c1 GROUP BY 1 ORDER BY 1").fetchall()
    assert [t[1] for t in tight] == sorted((t[1] for t in tight), reverse=True)   # numbered tightest first
    assert all(lo == hi and n == size for _, lo, hi, n, size in tight)


def test_cluster_files_and_the_density_method(b: laceleaf.Bucket) -> None:
    _vector_table(b)
    b["vecs"].run(tt.cluster(pages="first", method="kmeans", k=3), into="firsts")
    assert b.sql("SELECT count(*), count(DISTINCT file), max(page) FROM firsts").fetchone() == (10, 10, 1)
    b["vecs"].run(tt.cluster(pages="mean", threshold=0.5), into="means")
    rows = dict(b.sql("SELECT file, cluster FROM means").fetchall())
    assert len(rows) == 10 and rows["odd.pdf"] == -1
    assert len({rows[f"g{g}_{f}.pdf"] for g in range(3) for f in range(3)}) == 3
    assert b.sql("SELECT tightness, size FROM means WHERE file = 'odd.pdf'").fetchone() == (None, None)
    b["vecs"].run(tt.cluster(threshold=0.8), into="by_page")   # every page, agglomerative, groups of 3 or more
    by_page = b.sql("SELECT file, cluster FROM by_page").fetchall()
    assert len(by_page) == 28 and dict(by_page)["odd.pdf"] == -1
    assert len({c for f, c in by_page if f != "odd.pdf"}) == 3
    b["vecs"].run(tt.cluster(method="kmeans", max_k=6), into="auto")
    assert b.sql("SELECT count(DISTINCT cluster) FROM auto").fetchone()[0] in (3, 4)


def _fake_labeller(calls: list[Any]) -> Any:
    def label(samples: list[tt.LabelSample], *, model: str | None = None, cluster: int = -1) -> dict[str, Any]:
        calls.append((cluster, [(s.file, s.page) for s in samples]))
        laceleaf.report_usage(model or "fake/labeller", 100, 10, cost=0.001)
        files = {s.file.split("_")[0] for s in samples}
        return {"label": f"kind {sorted(files)[0]}", "why": "fake", "mixed": len(files) > 1}

    return label


@pytest.fixture
def clustered(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    drop = tmp_path / "pdfs"
    drop.mkdir()
    for name, page_text in [("inv_1.pdf", "Invoice total due"), ("inv_2.pdf", "Invoice total due"),
                            ("pol_1.pdf", "Use of force policy"), ("pol_2.pdf", "Use of force policy")]:
        (drop / name).write_bytes(pdf_bytes([f"BT /F1 12 Tf 72 720 Td ({page_text} {p}) Tj ET".encode() for p in (1, 2)]))
    b.sync_folder("files", drop)
    tt.read_pages(b, "files", ocr=None)
    b.run(tt.embed(), over="page_text", into="vecs")
    b["vecs"].run(tt.cluster(method="kmeans", k=2), into="clusters")
    return b


def test_label_clusters_one_row_per_cluster_citing_pages_and_reporting_cost(clustered: laceleaf.Bucket) -> None:
    b = clustered
    calls: list[Any] = []
    tt.register_labeller("fake", _fake_labeller(calls))
    try:
        run = tt.cluster_pages(b["clusters"]).run(tt.label_clusters(engine="fake", model="fake/labeller", samples=3),
                                                  into="labels")
    finally:
        tt.unregister_labeller("fake")
    assert run.summary.cost == pytest.approx(0.002) and run.summary.processed == 2   # one unit per cluster
    rows = b.sql("SELECT cluster, label, mixed, size, files, file_names, cite FROM labels ORDER BY cluster").fetchall()
    assert [r[0] for r in rows] == [0, 1] and len(calls) == 2
    for _c, label, mixed, size, files, names, cites in rows:
        assert label in ("kind inv", "kind pol") and mixed is False
        assert size == 4 and files == 2 and len(set(names)) == 2
        assert len(cites) == 3
        for ref in cites:
            cite = b.read(ref)
            assert cite.page in (1, 2) and cite.file in names
    # samples nearest the centroid, one per file before a second page of either file
    for _c, samples in calls:
        assert len({f for f, _ in samples[:2]}) == 2


@pytest.mark.parametrize("engine", ["fake", "tfidf"])
def test_label_clusters_group_by_cluster_runs_saves_and_previews(clustered: laceleaf.Bucket, engine: str) -> None:
    b = clustered
    tt.register_labeller("fake", _fake_labeller([]))
    try:
        tool = tt.label_clusters(engine=engine, model="fake/labeller", input_mode="text")
        over = b["clusters"].filter("cluster >= 0").project("page_ref AS unit_ref, cluster, distance, tightness, file, text")
        preview = b.run(tool, over=over, group_by="cluster")   # no into=: a preview
        assert sorted(r["cluster"] for r in preview.rows) == [0, 1]
        saved = b.run(tool, over=over, group_by="cluster", into="by_cluster", strict=True)
        assert saved.summary.processed + saved.summary.reused == 2
        assert sorted(r[0] for r in b.sql("SELECT cluster FROM by_cluster").fetchall()) == [0, 1]
        assert tt.cluster_pages(b["clusters"]).run(tool, into="by_cluster").summary.reused == 2
    finally:
        tt.unregister_labeller("fake")


def test_label_clusters_refuses_an_ungrouped_run(clustered: laceleaf.Bucket) -> None:
    b = clustered
    over = b["clusters"].project("page_ref AS unit_ref, cluster, distance, tightness, file, text")
    with pytest.raises(laceleaf.LaceleafError, match="one cluster per call"):
        b.run(tt.label_clusters(engine="tfidf"), over=over, into="flat", strict=True)


def test_label_clusters_stops_at_max_cost(clustered: laceleaf.Bucket) -> None:
    b = clustered
    tt.register_labeller("fake", _fake_labeller([]))
    try:
        summary = tt.cluster_pages(b["clusters"]).run(
            tt.label_clusters(engine="fake", model="fake/labeller"), into="capped", max_cost=0.001
        ).summary
    finally:
        tt.unregister_labeller("fake")
    assert (summary.processed, summary.cost, summary.cost_limit_reached) == (1, 0.001, True)


def _litellm_reply(monkeypatch: pytest.MonkeyPatch, replies: list[tuple[str, str]]) -> list[Any]:
    import litellm

    sent: list[Any] = []

    def completion(**kwargs: Any) -> Any:
        content, finish = replies[min(len(sent), len(replies) - 1)]
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
            usage={"prompt_tokens": 1200, "completion_tokens": 30, "cost": 0.0004},
        )

    monkeypatch.setattr(litellm, "completion", completion)
    return sent


def test_label_clusters_litellm_engine_reports_provider_cost(clustered: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _litellm_reply(monkeypatch, [('{"label": "invoices", "why": "all billing pages"}', "stop")])
    b = clustered
    run = tt.cluster_pages(b["clusters"]).run(tt.label_clusters(model="openrouter/anthropic/claude-haiku-5.5", samples=2),
                                              into="labels")
    assert run.summary.cost == pytest.approx(0.0008)
    assert len(sent) == 2
    images = [part for part in sent[0]["messages"][0]["content"] if part["type"] == "image_url"]
    assert len(images) == 2 and images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert sent[0]["extra_body"] == {"usage": {"include": True}}
    assert b.sql("SELECT DISTINCT label, mixed FROM labels").fetchall() == [("invoices", False)]


def test_malformed_label_is_asked_again_then_fails_the_cluster(
    clustered: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = clustered
    sent = _litellm_reply(monkeypatch, [('{"label": "invo', "length"), ('{"label": "invoices"}', "stop")])
    tt.cluster_pages(b["clusters"]).run(tt.label_clusters(model="openrouter/m", input_mode="text"), into="repaired",
                                        strict=True)
    assert len(sent) == 3   # cluster 0 needed a second ask
    assert b.sql("SELECT DISTINCT label FROM repaired").fetchall() == [("invoices",)]

    sent = _litellm_reply(monkeypatch, [("not json at all", "stop")])
    summary = tt.cluster_pages(b["clusters"]).run(
        tt.label_clusters(model="openrouter/m", input_mode="text", retries=1), into="broken"
    ).summary
    assert (summary.failed, len(sent)) == (2, 4)
    assert b.sql("SELECT count(*) FROM broken").fetchone() == (0,)


def test_label_clusters_never_saves_or_fingerprints_the_api_key(
    clustered: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from laceleaf.pipeline.recipe_tools import identity, portable

    b = clustered
    sent = _litellm_reply(monkeypatch, [('{"label": "invoices"}', "stop")])
    one = tt.label_clusters(model="openrouter/m", api_key="sk-secret-one", api_base="http://llm.local")
    two = tt.label_clusters(model="openrouter/m", api_key="sk-secret-two", api_base="http://llm.local")
    moved = tt.label_clusters(model="openrouter/m", api_key="sk-secret-one", api_base="http://other.local")
    assert identity(one, allow_selection=True) == identity(two, allow_selection=True)
    assert identity(one, allow_selection=True) != identity(moved, allow_selection=True)
    assert portable(one) is None and "sk-secret-one" not in repr(one.settings)
    tt.cluster_pages(b["clusters"]).run(one, into="keyed", strict=True)
    assert sent[0]["api_key"] == "sk-secret-one" and sent[0]["api_base"] == "http://llm.local"
    assert tt.cluster_pages(b["clusters"]).plan(two, into="keyed").reused == 2
    b.close()
    assert (tmp_path / "bucket" / "catalog.sqlite3").is_file()
    for path in (tmp_path / "bucket").rglob("*"):
        if path.is_file():
            assert b"sk-secret-one" not in path.read_bytes(), path


def test_images_mode_does_not_read_page_text(clustered: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    _litellm_reply(monkeypatch, [('{"label": "invoices"}', "stop")])

    import inspect

    real_text = laceleaf.Page.text

    def spy_text(self: Any) -> str:   # citing a page reads its text in core; the labeller itself must not
        stack = inspect.stack()
        if any(f.filename.endswith("similarity.py") for f in stack) and not any(f.function == "_member_cite" for f in stack):
            raise AssertionError("page text read in images mode")
        return real_text(self)

    b = clustered
    monkeypatch.setattr(laceleaf.Page, "text", spy_text)
    over = b["clusters"].filter("cluster >= 0").project("page_ref AS unit_ref, cluster, distance, tightness, file")
    b.run(tt.label_clusters(model="openrouter/m"), over=over, group_by="cluster", into="imgs", strict=True)
    assert b.sql("SELECT count(*) FROM imgs").fetchone() == (2,)


def test_tfidf_labeller_runs_offline(clustered: laceleaf.Bucket) -> None:
    b = clustered
    tt.cluster_pages(b["clusters"]).run(tt.label_clusters(engine="tfidf", input_mode="text"), into="words",
                                        reference="clusters")
    labels = sorted(r[0] for r in b.sql("SELECT label FROM words").fetchall())
    assert len(labels) == 2
    assert any("invoice" in lab for lab in labels) and any("force" in lab or "policy" in lab for lab in labels)


def test_cluster_checks_vectors_and_skips_null_ones(b: laceleaf.Bucket) -> None:
    for i, bad in enumerate(([1.0, float("nan")], [float("inf"), 0.0], [])):
        b.add_table(f"bad{i}", [{"id": 1, "file": "a.pdf", "page": 1, "vec": [1.0, 0.0]},
                                {"id": 2, "file": "b.pdf", "page": 1, "vec": bad}], key="id")
        with pytest.raises(laceleaf.LaceleafError, match="bad[0-9]:2"):
            b[f"bad{i}"].run(tt.cluster(column="vec", threshold=0.8), into=f"bad{i}_c", strict=True)
    b.add_table("gaps", [{"id": 0, "file": "z.pdf", "page": 1, "vec": None}]
                + [{"id": i, "file": f"f{i}.pdf", "page": 1, "vec": [1.0, 0.0]} for i in range(1, 4)], key="id")
    b["gaps"].run(tt.cluster(threshold=0.8), into="gaps_c", strict=True)
    assert b.sql("SELECT file, cluster, size FROM gaps_c ORDER BY file").fetchall() == [
        ("f1.pdf", 0, 3), ("f2.pdf", 0, 3), ("f3.pdf", 0, 3)]


def _e5_weights() -> Path | None:
    """Real E5-small weights: `LACELEAF_MODELS_DIR`, else the Hugging Face cache, else None."""
    staged = laceleaf.model_dir("e5")
    if staged is not None:
        return staged
    try:
        return e5.cached_dir()
    except laceleaf.LaceleafError:
        return None


@pytest.fixture
def e5_weights() -> Path:
    found = _e5_weights()
    if found is None:
        pytest.skip("E5-small weights are not staged (LACELEAF_MODELS_DIR) or in the Hugging Face cache")
    return found


def test_e5_small_is_registered_and_embeds(e5_weights: Path) -> None:
    from laceleaf.search import semantic

    assert "e5_small" in semantic._REGISTRY.names()
    cfg = semantic.config("e5_small")
    a, b2, c = (np.array(v) for v in semantic.encode(cfg, ["purchase order for body cameras",
                                                            "invoice for body-worn cameras",
                                                            "the river flooded the valley in spring"]))
    assert a.shape == (384,) and np.linalg.norm(a) == pytest.approx(1.0)
    assert a @ b2 > a @ c


# Three meanings, each written in English, Korean and Arabic.
_MULTILINGUAL = {
    "budget": ["The city council approved the new budget.",
               "시의회가 새 예산을 승인했다.",
               "وافق مجلس المدينة على الميزانية الجديدة."],
    "flood": ["Heavy rain flooded the roads this morning.",
              "오늘 아침 폭우로 도로가 침수되었다.",
              "أغرقت الأمطار الغزيرة الطرق هذا الصباح."],
    "hospital": ["The hospital needs more nurses.",
                 "병원에는 더 많은 간호사가 필요하다.",
                 "يحتاج المستشفى إلى المزيد من الممرضين."],
}


def test_e5_small_matches_the_same_meaning_across_english_korean_and_arabic(e5_weights: Path) -> None:
    from laceleaf.search import semantic

    texts = [t for group in _MULTILINGUAL.values() for t in group]
    meaning = [m for m, group in _MULTILINGUAL.items() for _ in group]
    cfg = semantic.config("e5_small")
    queries = np.array(semantic.encode(cfg, texts, query=True))
    passages = np.array(semantic.encode(cfg, texts))
    sims = queries @ passages.T
    np.fill_diagonal(sims, -np.inf)   # each sentence's two translations must outrank the other six sentences
    for i, text in enumerate(texts):
        ranked = np.argsort(-sims[i])
        assert {meaning[j] for j in ranked[:2]} == {meaning[i]}, (text, [texts[j] for j in ranked[:2]])


def test_e5_small_prefixes_queries_and_passages_differently(
    e5_weights: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from laceleaf.search import semantic

    tok, session, inputs = e5._active_session()
    seen: list[str] = []

    class RecordingTokenizer:
        def encode_batch(self, texts: list[str]) -> Any:
            seen.extend(texts)
            return tok.encode_batch(texts)

    monkeypatch.setattr(e5, "_active_session", lambda: (RecordingTokenizer(), session, inputs))
    cfg = semantic.config("e5_small")
    text = "body camera purchase"
    passage = np.array(semantic.encode(cfg, [text])[0])
    query = np.array(semantic.encode(cfg, [text], query=True)[0])
    assert np.array(tt.Embedder("e5_small")(text)) == pytest.approx(query)
    assert seen == ["passage: body camera purchase", "query: body camera purchase", "query: body camera purchase"]
    assert float(query @ passage) < 0.999   # the prefix changes the vector


def test_query_flag_reaches_only_embedders_that_name_it(tmp_path: Path) -> None:
    from laceleaf.search import semantic

    calls: list[tuple[str, bool]] = []

    def aware(items: list[Any], *, query: bool = False) -> list[list[float]]:
        calls.extend((str(t), query) for t in items)
        return [[1.0, 0.0] if "camera" in str(t) else [0.0, 1.0] for t in items]

    def kwargs_only(items: list[Any], **kwargs: Any) -> list[list[float]]:
        assert "query" not in kwargs
        return [[1.0, 0.0] for _ in items]

    tt.register_embedder("query_aware", aware)
    tt.register_embedder("kwargs_only", kwargs_only)
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_table("docs", [{"id": 1, "text": "body camera contract"}, {"id": 2, "text": "river flood"}], key="id")
            b["docs"].run(tt.embed(engine="query_aware"), into="vecs", strict=True)
            assert sorted(calls) == [("body camera contract", False), ("river flood", False)]
            calls.clear()
            assert b["vecs"].similar("camera", limit=1).project("text").fetchone()[0] == "body camera contract"
            assert calls == [("camera", True)]
            calls.clear()
            b["vecs"].similar_each(["camera", "flood"], limit=1).fetchall()
            assert sorted(calls) == [("camera", True), ("flood", True)]
            calls.clear()
            b["vecs"].similar("camera", keywords="camera", limit=1).fetchall()
            assert calls == [("camera", True)]
            calls.clear()
            tt.Embedder("query_aware")("camera")
            assert calls == [("camera", True)]
        semantic.encode(semantic.config("kwargs_only"), ["x"], query=True)
    finally:
        tt.unregister_embedder("query_aware")
        tt.unregister_embedder("kwargs_only")


def test_e5_layer_loads_offline_from_models_dir_and_rejects_another_engine(tmp_path: Path, e5_weights: Path) -> None:
    from laceleaf.search import semantic

    docs = [{"id": i, "text": group[0]} for i, group in enumerate(_MULTILINGUAL.values())]
    models_root = tmp_path / "models"
    models_root.mkdir()
    (models_root / "e5").symlink_to(e5_weights)
    with laceleaf.open(tmp_path / "b", create=True, offline=True, models_dir=models_root) as b:
        b.add_table("docs", docs, key="id")
        b["docs"].run(tt.embed(engine="e5_small"), into="vecs", strict=True)
        stored = b.sql("SELECT DISTINCT embedder, embedding_model FROM vecs").fetchall()
        assert len(stored) == 1
        assert json.loads(stored[0][0])["engine"] == "e5_small"
        assert stored[0][1].startswith("e5_small@1/")
        # A Korean query finds the English page about the same thing.
        hit = b["vecs"].similar("병원에 간호사가 부족하다", limit=1).project("text").fetchone()[0]
        assert hit == "The hospital needs more nurses."
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b["vecs"].similar("hospital", embedder=tt.Embedder("hash"), limit=1).fetchall()
        assert exc.value.code == "invalid_argument"
        assert "e5_small@1/" in str(exc.value) and "hash@" in str(exc.value)
    assert "e5_small" in semantic._REGISTRY.names()


_FAKE_ONNX = """
import numpy as np
from types import SimpleNamespace

class SessionOptions:
    intra_op_num_threads = 1
    inter_op_num_threads = 1

class InferenceSession:
    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def run(self, _outputs, feeds):
        ids = feeds["input_ids"].astype(np.float32)
        return [np.repeat(ids[:, None, :], ids.shape[1], axis=1)]
"""

_FAKE_TOKENIZERS = """
from types import SimpleNamespace

class Tokenizer:
    @classmethod
    def from_file(cls, _path):
        return cls()

    def enable_truncation(self, _n):
        pass

    def enable_padding(self, **_kwargs):
        pass

    def token_to_id(self, _token):
        return 1

    def id_to_token(self, _id):
        return "<pad>"

    def encode_batch(self, texts):
        return [SimpleNamespace(ids=[t.count("camera"), t.count("river"), 1], attention_mask=[1, 1, 1])
                for t in texts]
"""


def _run_python(code: str, tmp_path: Path) -> str:
    """Run `code` in a fresh interpreter that sees stand-in onnxruntime/tokenizers modules and dummy weights."""
    fakes = tmp_path / "fakes"
    models_root = tmp_path / "models"
    weights = models_root / "e5"
    for folder in (fakes, weights / "onnx"):
        folder.mkdir(parents=True, exist_ok=True)
    (fakes / "onnxruntime.py").write_text(_FAKE_ONNX)
    (fakes / "tokenizers.py").write_text(_FAKE_TOKENIZERS)
    for name in e5._FILES:
        (weights / name).write_text("")
    src_root = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(fakes), str(src_root)]), "LACELEAF_MODELS_DIR": str(models_root)}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_e5_small_layer_searches_from_a_process_that_only_imported_laceleaf(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    _run_python(
        "import laceleaf, laceleaf_tools as tt\n"
        f"b = laceleaf.open({str(bucket)!r}, create=True)\n"
        "b.add_table('docs', [{'id': 1, 'text': 'body camera contract'}, {'id': 2, 'text': 'river flood'}], key='id')\n"
        "b['docs'].run(tt.embed(engine='e5_small'), into='vecs', strict=True)\n"
        "b.close()\n",
        tmp_path,
    )
    out = _run_python(
        "import sys, laceleaf\n"
        f"b = laceleaf.open({str(bucket)!r})\n"
        "assert 'laceleaf_tools' not in sys.modules\n"
        "print(b['vecs'].similar('camera', limit=1).project('text').fetchone()[0])\n",
        tmp_path,
    )
    assert out.strip() == "body camera contract"


def _fake_snapshot(cache: Path, revision: str) -> Path:
    folder = cache / ("models--" + e5.E5_REPO.replace("/", "--")) / "snapshots" / revision
    (folder / "onnx").mkdir(parents=True)
    for name in e5._FILES:
        (folder / name).write_text(revision)
    return folder


def test_e5_cached_dir_loads_the_pinned_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub.constants

    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    other = "f" * 40   # sorts after the pinned revision, and refs/main names it
    _fake_snapshot(tmp_path, other)
    refs = tmp_path / ("models--" + e5.E5_REPO.replace("/", "--")) / "refs"
    refs.mkdir()
    (refs / "main").write_text(other)
    assert e5.cached_dir() is None
    pinned = _fake_snapshot(tmp_path, e5.E5_REVISION)
    assert e5.cached_dir() == pinned
    assert e5.model_dir() == pinned


def _rows(b: laceleaf.Bucket, name: str, vecs: list[list[float]], *, same_file: bool = False) -> laceleaf.Relation:
    b.add_table(name, [{"id": i, "file": "one.pdf" if same_file else f"f{i}.pdf", "page": i + 1 if same_file else 1,
                        "vec": v} for i, v in enumerate(vecs)], key="id")
    return b[name]


def _clusters(b: laceleaf.Bucket, rel: laceleaf.Relation, into: str, **settings: Any) -> list[tuple[Any, ...]]:
    rel.run(tt.cluster(**settings), into=into, strict=True)
    return b.sql(f"SELECT file, cluster, distance, size FROM {into} ORDER BY file, page").fetchall()


def test_identical_vectors_form_one_group_after_centering(b: laceleaf.Bucket) -> None:
    rel = _rows(b, "same", [[1.0, 0.0]] * 4)
    for method, extra in (("agglomerative", {"threshold": 0.8}), ("dbscan", {"threshold": 0.8}), ("kmeans", {})):
        rows = _clusters(b, rel, f"same_{method}", method=method, center=True, **extra)
        assert [(c, d, n) for _f, c, d, n in rows] == [(0, 0.0, 4)] * 4, method


def test_identical_rows_among_other_vectors(b: laceleaf.Bucket) -> None:
    # three copies of one direction (at three lengths) next to rows pointing elsewhere
    rel = _rows(b, "mixed", [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0],
                             [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    for center in (True, False):
        by_file = {f: (c, d, n) for f, c, d, n in _clusters(b, rel, f"mixed_{center}", center=center, threshold=0.8)}
        assert [by_file[f"f{i}.pdf"] for i in range(3)] == [(0, 0.0, 3)] * 3
        assert {by_file[f"f{i}.pdf"][0] for i in range(3, 6)} == {-1}


def test_zero_input_rows_are_identical(b: laceleaf.Bucket) -> None:
    rel = _rows(b, "zeros", [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    rows = _clusters(b, rel, "zeros_c", center=False, threshold=0.8, min_size=2)
    assert [(c, d) for _f, c, d, _n in rows] == [(0, 0.0), (0, 0.0), (-1, 1.0), (-1, 1.0)]


def test_uncentered_rows_keep_their_direction_at_any_length(b: laceleaf.Bucket) -> None:
    rel = _rows(b, "codex", [[1.0, 0.0], [-1.0, 0.0], [0.0, 1e10]])
    assert [r[1] for r in _clusters(b, rel, "codex_c", center=False, threshold=0.8, min_size=2)] == [-1, -1, -1]


def _partition(rows: list[tuple[Any, ...]]) -> set[frozenset[str]]:
    groups: dict[int, set[str]] = {}
    for file, c, _d, _n in rows:
        groups.setdefault(c if c >= 0 else -1_000 - len(groups), set()).add(file)
    return {frozenset(g) for g in groups.values()}


def test_scaling_one_row_does_not_change_the_groups(b: laceleaf.Bucket) -> None:
    base = [[3.0, 0.2, 0.1, 0.0], [2.9, -0.1, 0.3, 0.0], [3.1, 0.0, -0.2, 0.1],
            [0.1, 3.0, 0.2, 0.0], [-0.2, 2.8, 0.0, 0.3], [0.0, 3.2, -0.1, 0.0],
            [0.2, 0.1, 0.0, 3.0]]
    for center in (True, False):
        for method in ("agglomerative", "dbscan", "kmeans"):
            settings = {"center": center, "method": method, **({"k": 3} if method == "kmeans" else {"threshold": 0.8})}
            want = _partition(_clusters(b, _rows(b, f"base_{center}_{method}", base), f"bc_{center}_{method}", **settings))
            assert len(want) == 3
            for i in (0, 3, 6):
                for factor in (1e10, 1e-10):
                    vecs = [[x * factor for x in v] if j == i else v for j, v in enumerate(base)]
                    name = f"s_{center}_{method}_{i}_{factor:.0e}".replace("-", "m").replace("+", "")
                    got = _partition(_clusters(b, _rows(b, name, vecs), name + "_c", **settings))
                    assert got == want, (center, method, i, factor)


def test_first_pages_ignore_inner_pages(b: laceleaf.Bucket) -> None:
    firsts = {"a.pdf": [1.0, 0.0, 0.0], "b.pdf": [0.9, 0.1, 0.0], "c.pdf": [0.0, 1.0, 0.0], "d.pdf": [0.1, 0.9, 0.0]}

    def table(name: str, inner: list[float]) -> laceleaf.Relation:
        rows = []
        for f, v in firsts.items():
            rows.append({"id": f"{f}1", "file": f, "page": 1, "vec": v})
            rows.append({"id": f"{f}2", "file": f, "page": 2, "vec": inner if f == "a.pdf" else v})
        b.add_table(name, rows, key="id")
        return b[name]

    got = [_clusters(b, table(f"first_{i}", inner), f"first_{i}_c", pages="first", threshold=0.8, min_size=2, center=True)
           for i, inner in enumerate(([1.0, 0.0, 0.0], [0.0, 0.0, 1e10], [0.0, 0.0, -1.0]))]
    assert got[0] == got[1] == got[2]
    assert len({c for _f, c, _d, _n in got[0]}) == 2


def test_one_and_two_rows_follow_each_methods_rules(b: laceleaf.Bucket) -> None:
    one = _rows(b, "one", [[1.0, 0.0]])
    assert [r[1] for r in _clusters(b, one, "one_agg", threshold=0.8)] == [-1]                    # below min_size=3
    assert [r[1] for r in _clusters(b, one, "one_agg1", threshold=0.8, min_size=1)] == [0]
    assert [r[1] for r in _clusters(b, one, "one_db", method="dbscan", threshold=0.8)] == [-1]
    assert [r[1] for r in _clusters(b, one, "one_db1", method="dbscan", threshold=0.8, min_size=1)] == [0]
    assert [r[1] for r in _clusters(b, one, "one_km", method="kmeans", k=2)] == [0]
    assert [r[1] for r in _clusters(b, one, "one_auto", method="kmeans")] == [0]

    opposite = _rows(b, "opposite", [[1.0, 0.0], [-1.0, 0.0]])
    assert [r[1] for r in _clusters(b, opposite, "opp_agg", threshold=0.8)] == [-1, -1]
    assert [r[1] for r in _clusters(b, opposite, "opp_agg1", threshold=0.8, min_size=1)] == [0, 1]   # 2 apart, over threshold
    assert [r[1] for r in _clusters(b, opposite, "opp_loose", min_size=2, threshold=2.0)] == [0, 0]
    assert [r[1] for r in _clusters(b, opposite, "opp_db_loose", method="dbscan", min_size=2, threshold=2.0)] == [0, 0]
    assert sorted(r[1] for r in _clusters(b, opposite, "opp_km", method="kmeans", k=2)) == [0, 1]
    assert [r[1] for r in _clusters(b, opposite, "opp_auto", method="kmeans")] == [0, 0]

    twins = _rows(b, "twins", [[0.3, 0.4]] * 2)
    assert [r[1] for r in _clusters(b, twins, "twins_agg", threshold=0.8)] == [-1, -1]
    assert [(r[1], r[2]) for r in _clusters(b, twins, "twins_agg2", threshold=0.8, min_size=2)] == [(0, 0.0), (0, 0.0)]
    assert [(r[1], r[2]) for r in _clusters(b, twins, "twins_db2", method="dbscan", threshold=0.8, min_size=2)] == [
        (0, 0.0), (0, 0.0)
    ]


def test_cluster_settings_are_checked(b: laceleaf.Bucket) -> None:
    rel = _rows(b, "chk", [[1.0, 0.0]])
    for bad in (
        {"k": 0},
        {"min_size": 0, "threshold": 0.5},
        {"threshold": 3.0},
        {"max_k": 1, "method": "kmeans"},
        {"pages": "some", "threshold": 0.5},
    ):
        with pytest.raises(laceleaf.LaceleafError):
            rel.run(tt.cluster(**bad), into="chk_c", strict=True)


def test_an_explicit_column_must_exist(b: laceleaf.Bucket) -> None:
    rel = _rows(b, "named", [[1.0, 0.0]] * 3)
    with pytest.raises(laceleaf.LaceleafError, match="'vce' is not in the selection"):
        rel.run(tt.cluster(column="vce", threshold=0.8), into="named_c", strict=True)
    b.add_table("named_gap", [{"id": 0, "file": "z.pdf", "page": 1, "vec": None}]
                + [{"id": i, "file": f"f{i}.pdf", "page": 1, "vec": [1.0, 0.0]} for i in range(1, 4)], key="id")
    b["named_gap"].run(tt.cluster(column="vec", threshold=0.8), into="named_gap_c", strict=True)   # a NULL cell is still skipped
    assert b.sql("SELECT count(*), min(cluster) FROM named_gap_c").fetchone() == (3, 0)


@pytest.mark.parametrize("size", [1e200, 1e-200])
def test_rows_near_the_float_limits_keep_their_direction(b: laceleaf.Bucket, size: float) -> None:
    name = "huge" if size > 1 else "tiny"
    rel = _rows(b, name, [[size, 0.0], [0.0, size], [size, size * 1e-3]])
    rows = _clusters(b, rel, f"{name}_c", center=False, threshold=0.8, min_size=2)
    by_file = {f: (c, d) for f, c, d, _n in rows}
    assert by_file["f0.pdf"][0] == by_file["f2.pdf"][0] == 0 and by_file["f1.pdf"][0] == -1
    assert by_file["f0.pdf"][1] < 1e-5 and by_file["f1.pdf"][1] == pytest.approx(1.0, abs=1e-3)
    perpendicular = _rows(b, f"{name}_perp", [[size, 0.0], [0.0, size]])
    assert [r[1] for r in _clusters(b, perpendicular, f"{name}_perp_c", center=False, threshold=0.8, min_size=2)] == [-1, -1]


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e20, 1e200])
def test_cluster_groups_one_direction_at_extreme_lengths(b: laceleaf.Bucket, scale: float) -> None:
    rel = _rows(b, "scaled", [[x * scale for x in v] for v in ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0],
                                                             [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0])])
    by_file = {f: (c, d, n) for f, c, d, n in _clusters(b, rel, "scaled_c", center=False, threshold=0.8)}
    assert [by_file[f"f{i}.pdf"] for i in range(3)] == [(0, 0.0, 3)] * 3
    assert {by_file[f"f{i}.pdf"][0] for i in range(3, 6)} == {-1}


# ---------------------------------------------------------------------------------------------------------------
# cluster internals against a dense oracle: the n x n average linkage and silhouette that cluster() used before the
# nearest-neighbour chain, kept here as the reference.

def _dense_distances(a: Any, b: Any) -> Any:
    dist = 1.0 - a @ b.T
    dist[np.ix_(~a.any(axis=1), ~b.any(axis=1))] = 0.0
    return np.clip(dist, 0.0, 2.0)


def _dense_silhouettes(dist: Any, labels: Any) -> Any:
    out = np.zeros(len(labels))
    ids = np.array([c for c in np.unique(labels) if c >= 0])
    if len(ids) < 2:
        return out
    onehot = (labels[:, None] == ids[None, :]).astype(np.float64)
    counts = onehot.sum(0)
    mean_to = (dist @ onehot) / counts
    grouped = labels >= 0
    own = np.searchsorted(ids, np.where(grouped, labels, ids[0]))
    rows = np.arange(len(labels))
    own_count = counts[own]
    a = np.where(own_count > 1, (mean_to[rows, own] * own_count) / np.maximum(own_count - 1, 1), 0.0)
    others = mean_to.copy()
    others[rows, own] = np.inf
    b = others.min(1)
    denom = np.maximum(a, b)
    s = np.divide(b - a, denom, out=np.zeros_like(a), where=denom > 0)
    return np.where(grouped & (own_count > 1), s, 0.0)


def _dense_agglomerative(dist: Any, threshold: float, min_size: int) -> Any:
    n = len(dist)
    d = dist.astype(np.float64).copy()
    np.fill_diagonal(d, np.inf)
    size = np.ones(n)
    owner = np.arange(n)
    alive = np.ones(n, dtype=bool)
    nn = d.argmin(1)
    nd = d[np.arange(n), nn]
    while alive.sum() > 1:
        i = int(np.argmin(np.where(alive, nd, np.inf)))
        if nd[i] > threshold:
            break
        j = int(nn[i])
        merged = (size[i] * d[i] + size[j] * d[j]) / (size[i] + size[j])
        d[i], d[:, i] = merged, merged
        d[i, i] = np.inf
        d[j], d[:, j] = np.inf, np.inf
        alive[j] = False
        nd[j] = np.inf
        size[i] += size[j]
        owner[owner == j] = i
        stale = np.union1d(np.where(alive & ((nn == i) | (nn == j)))[0], [i])
        nn[stale] = d[stale].argmin(1)
        nd[stale] = d[stale, nn[stale]]
        closer = alive & (d[:, i] < nd)
        nn[closer], nd[closer] = i, d[closer, i]
    labels = np.full(n, -1)
    for next_id, root in enumerate(r for r in np.unique(owner) if (owner == r).sum() >= min_size):
        labels[owner == root] = next_id
    return labels


def _dense_stats(x: Any, labels: Any) -> tuple[Any, Any, Any]:
    """Renumbered clusters, centroid distances and per-row tightness, as cluster() computed them from n x n."""
    from laceleaf.search.vectors import unit_rows

    sil = _dense_silhouettes(_dense_distances(x, x), labels)
    ids = [int(c) for c in np.unique(labels) if c >= 0]
    tight = {c: float(sil[labels == c].mean()) for c in ids}
    sizes = {c: int((labels == c).sum()) for c in ids}
    order = sorted(ids, key=lambda c: (-round(tight[c], 12), -sizes[c], int(np.where(labels == c)[0][0])))
    renum = {c: i for i, c in enumerate(order)}
    cdist = _dense_distances(x, unit_rows(np.stack([x[labels == c].mean(0) for c in ids]))) if ids else None
    out = np.array([renum[int(c)] if c >= 0 else -1 for c in labels])
    distance = np.array([np.nan if cdist is None else cdist[i, ids.index(c)] if c >= 0 else cdist[i].min()
                         for i, c in enumerate(labels)])
    return out, distance, np.array([tight[int(c)] if c >= 0 else np.nan for c in labels])


def _dense_best_kmeans(x: Any, max_k: int, seed: int) -> Any:
    from laceleaf_tools.vectors.similarity import _kmeans

    dist = _dense_distances(x, x)
    best: tuple[float, Any] | None = None
    for kk in range(2, min(max_k, len(x) - 1) + 1):
        lab = _kmeans(x, kk, seed)
        score = float(_dense_silhouettes(dist, lab).mean())
        if best is None or score > best[0] + 1e-12:
            best = (score, lab)
    return best[1] if best is not None else np.zeros(len(x), dtype=int)


def _blobs(n: int, seed: int, dim: int = 16, groups: int = 12, noise: float = 0.6) -> Any:
    """`n` centered unit directions around `groups` random centres, in file order like cluster() sees them."""
    from laceleaf_tools.vectors.similarity import _directions

    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(groups, dim))
    raw = centres[rng.integers(groups, size=n)] + rng.normal(scale=noise, size=(n, dim))
    return _directions(raw, center=True)


def _assert_matches_oracle(x: Any, threshold: float, min_size: int = 3) -> None:
    from laceleaf_tools.vectors.similarity import _agglomerative, _cluster_stats

    got = _cluster_stats(x, _agglomerative(x, threshold, min_size))
    want = _dense_stats(x, _dense_agglomerative(_dense_distances(x, x), threshold, min_size))
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(got[2], want[2], rtol=0, atol=1e-9)


@pytest.mark.parametrize("threshold", [0.3, 0.8, 1.0])
@pytest.mark.parametrize(("n", "seed"), [(300, 0), (300, 1), (300, 2), (300, 3), (2000, 0), (2000, 1)])
def test_agglomerative_matches_the_dense_oracle(n: int, seed: int, threshold: float) -> None:
    _assert_matches_oracle(_blobs(n, seed), threshold)


@pytest.mark.parametrize("seed", [0, 1])
def test_auto_kmeans_matches_the_dense_oracle(seed: int) -> None:
    from laceleaf_tools.vectors.similarity import _best_kmeans, _cluster_stats

    x = _blobs(300, seed, groups=5)
    labels = _best_kmeans(x, 8, seed)
    np.testing.assert_array_equal(labels, _dense_best_kmeans(x, 8, seed))
    got, want = _cluster_stats(x, labels), _dense_stats(x, labels)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(got[2], want[2], rtol=0, atol=1e-9)


def test_an_isolated_pair_over_the_threshold_does_not_stop_merging() -> None:
    from laceleaf_tools.vectors.similarity import _agglomerative

    # rows 0 and 1 are each other's nearest neighbour at distance 1.2 > 0.8, and the chain starts at row 0;
    # rows 2-4 are near-duplicates far from both and must still form a group
    far = np.array([[1.0, 0.0, 0.0, 0.0], [-0.2, np.sqrt(1 - 0.04), 0.0, 0.0]])
    dup = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.999, 0.0447], [0.0, 0.0, 0.998, -0.0632]])
    x = np.vstack([far, dup / np.linalg.norm(dup, axis=1, keepdims=True)])
    assert _dense_distances(x[:1], x[1:2])[0, 0] == pytest.approx(1.2)
    labels = _agglomerative(x, 0.8, 3)
    assert labels.tolist() == [-1, -1, 0, 0, 0]
    _assert_matches_oracle(x, 0.8)


@pytest.mark.parametrize("threshold", [0.3, 0.8, 1.0])
def test_zero_rows_match_the_oracle(threshold: float) -> None:
    from laceleaf_tools.vectors.similarity import _agglomerative

    zeros = np.zeros((5, 4))
    assert _agglomerative(zeros, threshold, 3).tolist() == [0] * 5
    _assert_matches_oracle(zeros, threshold)
    # zero rows are 0 apart from each other and exactly 1 from every other row: at threshold 1.0 they can join a group
    rng = np.random.default_rng(5)
    x = _blobs(120, 5, dim=6, groups=4)
    x[rng.choice(120, size=15, replace=False)] = 0.0
    _assert_matches_oracle(x, threshold, min_size=2)
    small = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [-1.0, 0.0], [0.6, 0.8]])
    _assert_matches_oracle(small, threshold, min_size=1)


def test_duplicate_rows_match_the_oracle() -> None:
    x = _blobs(400, 7, dim=8, groups=6)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        dup = x[np.sort(rng.integers(len(x), size=600))]   # about half the rows repeated, duplicates adjacent
        for threshold in (0.3, 0.8, 1.0):
            _assert_matches_oracle(dup, threshold)


def test_threshold_zero_groups_exactly_the_identical_directions(b: laceleaf.Bucket) -> None:
    # 1 - a.a is 2e-16, not 0, for a = [1, 1] at unit length: identical rows must still group
    rel = _rows(b, "dups", [[1.0, 1.0]] * 3 + [[1.0, -1.0]] * 3)
    rel.run(tt.cluster(center=False, threshold=0.0), into="dups_c", strict=True)
    rows = b.sql("SELECT file, cluster, distance, tightness, size FROM dups_c ORDER BY file").fetchall()
    assert [r[1] for r in rows[:3]] == [rows[0][1]] * 3 and [r[1] for r in rows[3:]] == [rows[3][1]] * 3
    assert {r[1] for r in rows} == {0, 1}
    assert all((d, t, n) == (0.0, 1.0, 3) for _f, _c, d, t, n in rows)
    # distinct directions stay apart, even where the dot product of their unit rows rounds to exactly 1
    near = _rows(b, "near", [[1.0, 0.0], [1.0, 5e-7], [1.0, 1e-9], [1.0, 0.0]])
    got = [r[1] for r in _clusters(b, near, "near_c", center=False, threshold=0.0, min_size=1)]
    assert got[0] == got[3] and len({got[0], got[1], got[2]}) == 3
    assert [r[1] for r in _clusters(b, near, "near_c2", center=False, threshold=0.0, min_size=2)] == [0, -1, -1, 0]


def test_exact_ties_give_a_deterministic_valid_average_linkage() -> None:
    from laceleaf_tools.vectors.similarity import _agglomerative

    # Codex's case: the dense global-minimum loop gives [0,0,1,0,0,0,1,0]; the chain meets the tied pairs in another
    # order. Both are average linkage; this checks the chain's result is one, and the same on every run.
    signs = ["--+-", "--+-", "---+", "--+-", "--+-", "--++", "+--+", "----"]
    x = np.array([[1.0 if c == "+" else -1.0 for c in s] for s in signs]) / 2
    threshold = 0.6
    merges: list[tuple[int, int, float]] = []
    labels = _agglomerative(x, threshold, 1, merges)
    for _ in range(3):
        np.testing.assert_array_equal(_agglomerative(x, threshold, 1), labels)
    dist = _dense_distances(x, x)
    # replay the merge log from the starting groups (identical rows start together) and check each merge's distance
    group = {i: frozenset(np.flatnonzero((x == x[i]).all(axis=1)).tolist()) for i in range(len(x))}
    for i, j, d in merges:
        a, c = group[i], group[j]
        assert a != c and d <= threshold
        assert dist[np.ix_(sorted(a), sorted(c))].mean() == pytest.approx(d, abs=1e-12)
        for r in a | c:
            group[r] = a | c
    final = set(group.values())
    assert final == {frozenset(np.flatnonzero(labels == c).tolist()) for c in np.unique(labels)}
    for a in final:
        for c in final - {a}:
            assert dist[np.ix_(sorted(a), sorted(c))].mean() > threshold


@pytest.mark.slow
def test_clustering_10k_rows_never_holds_an_n_by_n_matrix() -> None:
    import time
    import tracemalloc

    from laceleaf_tools.vectors.similarity import _agglomerative, _cluster_stats

    x = _blobs(10_000, 11, dim=384, groups=40, noise=1.5)
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        start = time.perf_counter()
        labels = _agglomerative(x, 0.8, 3)
        clusters, distance, tight, _size = _cluster_stats(x, labels)
        elapsed = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert len(np.unique(clusters[clusters >= 0])) >= 10 and not np.isnan(tight[clusters >= 0]).any()
    assert peak < 300e6, f"peak {peak / 1e6:.0f} MB in {elapsed:.1f} s; an n x n float64 matrix is 800 MB"


def test_silhouettes_matches_dense_oracle_across_edge_cases() -> None:
    from laceleaf.search.vectors import unit_rows
    from laceleaf_tools.vectors.similarity import _silhouettes

    def check(x: Any, labels: Any, name: str) -> None:
        got = _silhouettes(x, labels)
        want = _dense_silhouettes(_dense_distances(x, x), labels)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12, err_msg=name)

    rng = np.random.default_rng(17)
    # multi-chunk (> _CHUNK=1024) random unit vectors with ungrouped (-1) and non-contiguous cluster ids
    x_rand = unit_rows(rng.normal(size=(2300, 32)))
    id_map = np.array([-1, 0, 3, 7, 12, 20, 42])
    check(x_rand, id_map[rng.integers(0, len(id_map), size=len(x_rand))], "random_multichunk")

    # duplicate unit vectors (both inside one cluster and split across clusters)
    base = unit_rows(rng.normal(size=(12, 16)))
    idx = rng.integers(0, len(base), size=300)
    check(base[idx], idx % 4, "duplicates_same_cluster")
    u = unit_rows(np.array([[1.0, 1.0, 1.0]]))[0]
    v = unit_rows(np.array([[1.0, -1.0, 0.0]]))[0]
    check(np.vstack([u, u, u, u, v, v]), np.array([0, 0, 1, 1, 1, 1]), "duplicates_across_clusters")

    # zero-norm vectors: own cluster, mixed with unit vectors, and across multiple clusters
    x_zero = unit_rows(rng.normal(size=(80, 8)))
    x_zero[:20] = 0.0
    l_zero = np.array([0] * 10 + [1] * 5 + [2] * 5 + rng.integers(-1, 4, size=60).tolist())
    check(x_zero, l_zero, "zeros_mixed_and_separate")
    check(np.zeros((6, 4)), np.array([0, 0, 0, 1, 1, 1]), "all_zeros_two_clusters")

    # singleton clusters, -1 ungrouped rows, and antipodal vectors (same cluster and separate clusters)
    a = unit_rows(np.array([[1.0, 2.0, -3.0, 0.5]]))[0]
    w = unit_rows(np.array([[0.0, 1.0, 0.0, 0.0]]))[0]
    x_edge = np.vstack([a, a, -a, -a, a, -a, w, np.zeros(4), np.zeros(4), w])
    l_edge = np.array([0, 0, 1, 1, 2, 2, 3, 4, 4, -1])
    check(x_edge, l_edge, "singletons_antipodal_ungrouped")
    check(np.vstack([a, -a, w]), np.array([0, 1, 2]), "all_singletons")

    # fewer than 2 clusters and empty inputs
    check(x_edge, np.full(len(x_edge), -1), "all_ungrouped")
    check(x_edge, np.zeros(len(x_edge), dtype=int), "single_cluster")
    check(np.empty((0, 4)), np.empty(0, dtype=int), "empty")


def _dense_dbscan(x: Any, eps: float, min_samples: int) -> Any:
    """Brute-force n x n reference cosine DBSCAN matching _dbscan's exact contract."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=int)
    if eps == 0.0:
        _, inv, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        first = np.array([int(np.flatnonzero(inv == g)[0]) for g in range(len(counts))])
        order = np.argsort(first)
        kept = counts[order] >= min_samples
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.where(kept, np.cumsum(kept) - 1, -1)
        return rank[inv]
    dist = _dense_distances(x, x)
    np.fill_diagonal(dist, 0.0)
    adj = dist <= eps
    is_core = adj.sum(axis=1) >= min_samples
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
            for v in np.flatnonzero(adj[u] & is_core):
                vi = int(v)
                if core_comp[vi] < 0:
                    core_comp[vi] = comp_id
                    queue.append(vi)
        comp_id += 1
    labels = core_comp.copy()
    for i in range(n):
        if is_core[i]:
            continue
        cores = np.flatnonzero(adj[i] & is_core)
        if len(cores):
            best = min(cores.tolist(), key=lambda c: (float(dist[i, c]), int(core_comp[c]), int(c)))
            labels[i] = core_comp[best]
    grouped = labels >= 0
    if not grouped.any():
        return labels
    _, inv, counts = np.unique(labels[grouped], return_inverse=True, return_counts=True)
    kept = counts >= min_samples
    out = np.full(n, -1, dtype=int)
    out[grouped] = np.where(kept, np.cumsum(kept) - 1, -1)[inv]
    return out


def test_cluster_uses_conservative_default_thresholds(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf_tools.vectors import similarity

    # Build 3 rings of 3 vectors each with pairwise cosine distances ~0.18, ~0.30, and ~0.45:
    # - 0.18 groups under both conservative defaults (dbscan 0.25 and agglomerative 0.35)
    # - 0.30 groups under agglomerative's 0.35 default, stays -1 under dbscan's 0.25 default
    # - 0.45 stays -1 under both conservative defaults
    def _ring(axis: int, dist: float) -> list[list[float]]:
        b_mag = math.sqrt(dist / 1.5)
        a_mag = math.sqrt(1.0 - b_mag * b_mag)
        u = ((1.0, 0.0), (-0.5, math.sqrt(3.0) / 2.0), (-0.5, -math.sqrt(3.0) / 2.0))
        vecs: list[list[float]] = []
        for ux, uy in u:
            v = [0.0] * 9
            v[axis * 3], v[axis * 3 + 1], v[axis * 3 + 2] = a_mag, b_mag * ux, b_mag * uy
            vecs.append(v)
        return vecs

    rows = [
        {"id": f"{ring_name}_{i}", "vec": v}
        for ring_name, axis, dist in (("tight", 0, 0.18), ("mid", 1, 0.30), ("wide", 2, 0.45))
        for i, v in enumerate(_ring(axis, dist))
    ]
    b.add_table("rings", rows, key="id")

    b["rings"].run(tt.cluster(), into="def_auto", strict=True)
    b["rings"].run(tt.cluster(method="agglomerative"), into="def_agg", strict=True)
    b["rings"].run(
        tt.cluster(method="agglomerative", threshold=similarity._DEFAULT_AGGLOMERATIVE_THRESHOLD),
        into="exp_agg",
        strict=True,
    )
    b["rings"].run(tt.cluster(method="dbscan"), into="def_db", strict=True)
    b["rings"].run(
        tt.cluster(method="dbscan", threshold=similarity._DEFAULT_DBSCAN_THRESHOLD),
        into="exp_db",
        strict=True,
    )

    def _clusters_for(layer: str) -> list[tuple[str, int]]:
        return b.sql(
            f"SELECT r.id, c.cluster FROM rings r JOIN {layer} c ON c.source_ref = r.unit_ref ORDER BY r.id"
        ).fetchall()

    auto_rows, agg_rows, exp_agg_rows = _clusters_for("def_auto"), _clusters_for("def_agg"), _clusters_for("exp_agg")
    assert auto_rows == agg_rows == exp_agg_rows
    by_id_agg = dict(auto_rows)
    assert len({by_id_agg[f"tight_{i}"] for i in range(3)}) == 1 and by_id_agg["tight_0"] >= 0
    assert len({by_id_agg[f"mid_{i}"] for i in range(3)}) == 1 and by_id_agg["mid_0"] >= 0
    assert by_id_agg["tight_0"] != by_id_agg["mid_0"]
    assert {by_id_agg[f"wide_{i}"] for i in range(3)} == {-1}

    db_rows, exp_db_rows = _clusters_for("def_db"), _clusters_for("exp_db")
    assert db_rows == exp_db_rows
    by_id_db = dict(db_rows)
    assert len({by_id_db[f"tight_{i}"] for i in range(3)}) == 1 and by_id_db["tight_0"] >= 0
    assert {by_id_db[f"mid_{i}"] for i in range(3)} == {-1}
    assert {by_id_db[f"wide_{i}"] for i in range(3)} == {-1}

    # Above AUTO_DBSCAN_THRESHOLD with threshold=None: auto uses DBSCAN's tighter conservative default (0.25)
    monkeypatch.setattr(similarity, "AUTO_DBSCAN_THRESHOLD", 5)
    b["rings"].run(tt.cluster(), into="def_auto_big", strict=True)
    assert _clusters_for("def_auto_big") == db_rows

    # Docstring documents both conservative defaults and warns that the right threshold depends on model/corpus
    doc = tt.cluster.__doc__ or ""
    assert "0.35" in doc and "0.25" in doc and "model" in doc and "corpus" in doc


def test_cluster_rejects_ambiguous_auto_args_and_runs_kmeans_without_threshold(b: laceleaf.Bucket) -> None:
    _vector_table(b)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["vecs"].run(tt.cluster(k=3, threshold=0.3), into="ambiguous", strict=True)
    assert exc.value.code == "invalid_argument"
    assert "k=" in str(exc.value) and "threshold=" in str(exc.value)

    # Explicit k= under method="auto" and explicit method="kmeans" still run without threshold=
    b["vecs"].run(tt.cluster(k=3, seed=7), into="auto_k", strict=True)
    b["vecs"].run(tt.cluster(method="kmeans", k=3, seed=7), into="explicit_k", strict=True)
    b["vecs"].run(tt.cluster(method="kmeans", max_k=6, seed=7), into="explicit_best_k", strict=True)
    assert (
        b.sql("SELECT source_ref, cluster, distance FROM auto_k ORDER BY source_ref").fetchall()
        == b.sql("SELECT source_ref, cluster, distance FROM explicit_k ORDER BY source_ref").fetchall()
    )
    assert b.sql("SELECT count(DISTINCT cluster) FROM explicit_best_k").fetchone()[0] in (3, 4)


def test_cluster_default_uncentered_groups_two_similar_clips(b: laceleaf.Bucket) -> None:
    sim = 0.95
    v1 = [1.0, 0.0]
    v2 = [sim, math.sqrt(1.0 - sim * sim)]
    b.add_table("clips", [{"id": "c1", "vec": v1}, {"id": "c2", "vec": v2}], key="id")

    for method in ("agglomerative", "dbscan"):
        b["clips"].run(tt.cluster(method=method, threshold=0.1, min_size=2), into=f"uncentered_{method}", strict=True)
        assert b.sql(f"SELECT cluster, size FROM uncentered_{method} ORDER BY source_ref").fetchall() == [(0, 2), (0, 2)]

        b["clips"].run(
            tt.cluster(method=method, threshold=0.1, min_size=2, center=True), into=f"centered_{method}", strict=True
        )
        assert b.sql(f"SELECT cluster, size FROM centered_{method} ORDER BY source_ref").fetchall() == [(-1, None), (-1, None)]


def test_cluster_generic_non_pdf_audio_turns_and_source_ref_join(b: laceleaf.Bucket, tmp_path: Path) -> None:
    drop = tmp_path / "audio"
    drop.mkdir()
    with wave.open(str(drop / "hearing.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000 * 12)
    b.sync_folder("files", drop)

    @laceleaf.tool(columns={"t0": float, "t1": float, "vec": list[float]})
    def fake_turns(f: laceleaf.File) -> list[dict[str, Any]]:
        return [
            {"t0": 0.0, "t1": 2.0, "vec": [1.0, 0.05, 0.0, 0.0], "cite": f.cite(t0=0.0, t1=2.0)},
            {"t0": 2.0, "t1": 4.0, "vec": [0.99, -0.04, 0.0, 0.0], "cite": f.cite(t0=2.0, t1=4.0)},
            {"t0": 4.0, "t1": 6.0, "vec": [0.98, 0.02, 0.01, 0.0], "cite": f.cite(t0=4.0, t1=6.0)},
            {"t0": 6.0, "t1": 8.0, "vec": [0.0, 1.0, 0.03, 0.0], "cite": f.cite(t0=6.0, t1=8.0)},
            {"t0": 8.0, "t1": 10.0, "vec": [-0.03, 0.99, -0.02, 0.0], "cite": f.cite(t0=8.0, t1=10.0)},
            {"t0": 10.0, "t1": 11.0, "vec": [0.0, 0.0, 0.0, 1.0], "cite": f.cite(t0=10.0, t1=11.0)},   # outlier
            {"t0": 11.0, "t1": 11.3, "vec": None, "cite": f.cite(t0=11.0, t1=11.3)},                    # short, no vec
        ]

    b.run(fake_turns, over="files", into="audio_turns", strict=True)
    b["audio_turns"].run(tt.cluster(threshold=0.3, min_size=2), into="turn_clusters", strict=True)

    joined = b.sql(
        "SELECT t.t0, t.t1, c.source_ref, t.unit_ref, c.file, c.page, c.page_ref, c.cluster, c.cite, t.cite "
        "FROM audio_turns t LEFT JOIN turn_clusters c ON c.source_ref = t.unit_ref ORDER BY t.t0"
    ).fetchall()
    assert len(joined) == 7
    # Speaker A (3 turns), Speaker B (2 turns), outlier (-1), short turn (NULL)
    spk_a = {r[7] for r in joined[:3]}
    spk_b = {r[7] for r in joined[3:5]}
    assert len(spk_a) == 1 and len(spk_b) == 1 and spk_a != spk_b and (spk_a | spk_b) == {0, 1}
    assert joined[5][7] == -1
    assert joined[6][7] is None and joined[6][2] is None
    for row in joined[:6]:
        assert row[2] == row[3]                           # source_ref matches input unit_ref
        assert row[4] == "hearing.wav" and row[5] is None and row[6] is None
        assert row[8] == row[9] and len(row[8]) == 1      # cite preserved
        cited = b.read(row[8][0])
        assert cited.file == "hearing.wav"

    # pages="mean" on file-backed audio turns also sets source_ref to the audio file's unit_ref
    audio_file_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'hearing.wav'").fetchone()[0]
    b["audio_turns"].run(tt.cluster(pages="mean", threshold=0.3, min_size=1), into="audio_mean", strict=True)
    assert b.sql("SELECT source_ref, file FROM audio_mean").fetchall() == [(audio_file_ref, "hearing.wav")]

    # Also verify a generic non-PDF table with no file column (e.g. face crops) leaves file/page/page_ref NULL
    b.add_table(
        "face_crops",
        [
            {"id": "f0", "t0": 0.0, "t1": 1.0, "vec": [1.0, 0.02, 0.0]},
            {"id": "f1", "t0": 1.0, "t1": 2.0, "vec": [0.99, -0.02, 0.0]},
            {"id": "f2", "t0": 2.0, "t1": 3.0, "vec": [0.0, 1.0, 0.01]},
            {"id": "f3", "t0": 3.0, "t1": 4.0, "vec": [0.01, 0.99, -0.02]},
            {"id": "f4", "t0": 4.0, "t1": 5.0, "vec": [0.0, 0.0, 1.0]},   # outlier
            {"id": "f5", "t0": 5.0, "t1": 5.2, "vec": None},               # no vector
        ],
        key="id",
    )
    b["face_crops"].run(tt.cluster(threshold=0.4, min_size=2), into="face_clusters", strict=True)
    faces = b.sql(
        "SELECT f.id, c.source_ref, f.unit_ref, c.file, c.page, c.page_ref, c.cluster "
        "FROM face_crops f LEFT JOIN face_clusters c ON c.source_ref = f.unit_ref ORDER BY f.id"
    ).fetchall()
    assert len(faces) == 6
    assert faces[0][6] == faces[1][6] and faces[2][6] == faces[3][6] and {faces[0][6], faces[2][6]} == {0, 1}
    assert faces[4][6] == -1 and faces[5][6] is None and faces[5][1] is None
    for row in faces[:5]:
        assert row[1] == row[2] and row[3] is None and row[4] is None and row[5] is None


def test_cluster_pages_mean_sets_source_ref_to_file_ref_and_label_clusters_works(clustered: laceleaf.Bucket) -> None:
    b = clustered
    file_refs = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())
    vec_refs = dict(b.sql("SELECT (file, page), unit_ref FROM vecs").fetchall())

    # pages="all": source_ref is each input row's unit_ref; cluster_pages + label_clusters work with threshold=0.8, center=True
    b["vecs"].run(tt.cluster(pages="all", threshold=0.8, center=True, min_size=2), into="page_clusters", strict=True)
    all_rows = b.sql("SELECT file, page, source_ref, page_ref, cluster FROM page_clusters").fetchall()
    assert len(all_rows) == 8
    for f, p, sref, pref, _c in all_rows:
        assert sref == vec_refs[(f, p)]
        assert pref is not None and f"p{p}." in pref
    tt.cluster_pages(b["page_clusters"]).run(
        tt.label_clusters(engine="tfidf", input_mode="text"), into="page_labels", reference="page_clusters", strict=True
    )
    assert b.sql("SELECT count(*) FROM page_labels").fetchone()[0] >= 1

    # pages="first": source_ref is page 1's input row unit_ref
    b["vecs"].run(tt.cluster(pages="first", threshold=0.8, center=True, min_size=2), into="first_clusters", strict=True)
    for f, p, sref in b.sql("SELECT file, page, source_ref FROM first_clusters").fetchall():
        assert p == 1 and sref == vec_refs[(f, 1)]

    # pages="mean": source_ref identifies the file (parsed.file_ref), NOT page 1's page_ref
    b["vecs"].run(tt.cluster(pages="mean", threshold=0.8, center=True, min_size=2), into="mean_clusters", strict=True)
    mean_rows = b.sql("SELECT file, source_ref, page_ref FROM mean_clusters").fetchall()
    assert len(mean_rows) == 4
    for f, sref, pref in mean_rows:
        assert sref == file_refs[f]
        assert sref != pref and "p1." not in sref


def test_dbscan_matches_brute_force_oracle() -> None:
    from laceleaf.search.vectors import unit_rows
    from laceleaf_tools.vectors.similarity import _cluster_stats, _dbscan

    def assert_parity(x: Any, eps: float, min_samples: int, *, check_ann: bool = False) -> None:
        want = _dense_dbscan(x, eps, min_samples)
        got = _dbscan(x, eps, min_samples, use_ann=False)
        np.testing.assert_array_equal(got, want)
        got_stats = _cluster_stats(x, got)
        want_stats = _dense_stats(x, want)
        np.testing.assert_array_equal(got_stats[0], want_stats[0])
        np.testing.assert_allclose(got_stats[1], want_stats[1], rtol=0, atol=1e-9)
        np.testing.assert_allclose(got_stats[2], want_stats[2], rtol=0, atol=1e-9)
        if check_ann:
            got_ann = _dbscan(x, eps, min_samples, use_ann=True)
            np.testing.assert_array_equal(got_ann, want)

    # Multi-cluster + noise blobs (including n=1300 > _CHUNK=1024 to exercise multi-block scanning)
    for n, seed, eps, min_samples in (
        (120, 0, 0.3, 3),
        (120, 1, 0.5, 4),
        (120, 2, 0.8, 3),
        (1300, 3, 0.45, 5),
    ):
        x = _blobs(n, seed, dim=12, groups=8, noise=0.5)
        assert_parity(x, eps, min_samples, check_ann=(n <= 120))

    # Explicit border points: one strictly closer to cluster 1, one equidistant to clusters 0 and 1 (tie -> cluster 0)
    c0 = np.array([[1.0, 0.0, 0.0]] * 3)
    c1 = np.array([[0.0, 1.0, 0.0]] * 3)
    border_tie = unit_rows(np.array([[1.0, 1.0, 0.0]]))          # distance ~0.2929 to both c0 and c1
    border_c1 = unit_rows(np.array([[0.3, 0.95, 0.0]]))          # closer to c1 (~0.046) than c0 (~0.699)
    outlier = np.array([[0.0, 0.0, 1.0]])
    x_border = np.vstack([c0, c1, border_tie, border_c1, outlier])
    assert_parity(x_border, eps=0.35, min_samples=3, check_ann=True)
    lab = _dbscan(x_border, eps=0.35, min_samples=3, use_ann=False)
    assert lab[6] == lab[0] and lab[7] == lab[3] and lab[8] == -1

    # eps == 0.0: exact identical groups (including [1, 1]/sqrt(2) rounding case and near-duplicates)
    x_eps0 = unit_rows(
        np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1e-9], [0.0, 0.0], [0.0, 0.0]])
    )
    assert_parity(x_eps0, eps=0.0, min_samples=2, check_ann=True)
    assert _dbscan(x_eps0, eps=0.0, min_samples=2).tolist() == [0, 0, 0, -1, -1, 1, 1]

    # Zero vectors: all-zero and mixed with unit vectors below and at eps=1.0
    assert_parity(np.zeros((5, 4)), eps=0.3, min_samples=3, check_ann=True)
    rng = np.random.default_rng(9)
    x_zero = _blobs(60, 4, dim=6, groups=3, noise=0.3)
    x_zero[rng.choice(60, size=6, replace=False)] = 0.0
    assert_parity(x_zero, eps=0.3, min_samples=3, check_ann=True)
    assert_parity(x_zero, eps=1.0, min_samples=3, check_ann=True)

    # Edge cases: min_samples=1 and all-noise
    assert_parity(x_border, eps=0.35, min_samples=1, check_ann=True)
    assert_parity(x_border, eps=0.1, min_samples=20, check_ann=True)


def test_dbscan_ann_handles_scattered_zeros_and_antipodal_eps_two() -> None:
    from laceleaf_tools.vectors.similarity import _dbscan

    # Regression: n > k_search with scattered zero rows in usearch ANN mode (eps=0.3 and eps=1.0)
    x_big = _blobs(256, 13, dim=8, groups=6, noise=0.25)
    zero_pos = np.array([3, 47, 99, 151, 203, 250])
    x_big[zero_pos] = 0.0
    got_ann_03 = _dbscan(x_big, eps=0.3, min_samples=3, use_ann=True)
    got_exact_03 = _dbscan(x_big, eps=0.3, min_samples=3, use_ann=False)
    # All 6 zero rows form one cluster (not dropped to -1) and match exact DBSCAN
    assert len(set(got_ann_03[zero_pos].tolist())) == 1 and got_ann_03[zero_pos[0]] >= 0
    np.testing.assert_array_equal(got_ann_03, got_exact_03)
    # At eps=1.0, zero rows are distance 1.0 from every unit row so all n rows collapse to cluster 0
    got_ann_10 = _dbscan(x_big, eps=1.0, min_samples=3, use_ann=True)
    np.testing.assert_array_equal(got_ann_10, np.zeros(len(x_big), dtype=int))
    np.testing.assert_array_equal(got_ann_10, _dbscan(x_big, eps=1.0, min_samples=3, use_ann=False))
    # Zero rows below min_samples at eps=0.3 stay -1 without corrupting non-zero clusters
    x_few_zero = _blobs(250, 14, dim=8, groups=5, noise=0.25)
    x_few_zero[[10, 180]] = 0.0
    assert _dbscan(x_few_zero, eps=0.3, min_samples=3, use_ann=True)[[10, 180]].tolist() == [-1, -1]

    # Regression: two antipodal clusters of 100 identical rows each (> k_search=64) collapse to one cluster at eps=2.0
    x_anti = np.vstack([np.tile([1.0, 0.0, 0.0, 0.0], (100, 1)), np.tile([-1.0, 0.0, 0.0, 0.0], (100, 1))])
    got_anti_ann = _dbscan(x_anti, eps=2.0, min_samples=3, use_ann=True)
    got_anti_exact = _dbscan(x_anti, eps=2.0, min_samples=3, use_ann=False)
    np.testing.assert_array_equal(got_anti_ann, np.zeros(200, dtype=int))
    np.testing.assert_array_equal(got_anti_ann, got_anti_exact)
    np.testing.assert_array_equal(_dbscan(x_anti, eps=2.0, min_samples=201, use_ann=True), np.full(200, -1, dtype=int))


def test_cluster_auto_switches_to_dbscan_above_threshold(b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    from laceleaf_tools.vectors import similarity

    _vector_table(b)   # 28 page rows across 10 files (3 groups of 9 + 1 outlier odd.pdf)

    # At or below threshold (28 <= 28): stays on agglomerative, preserves outlier (-1), no warning
    monkeypatch.setattr(similarity, "AUTO_DBSCAN_THRESHOLD", 28)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b["vecs"].run(tt.cluster(threshold=0.8, min_size=3), into="at_limit", strict=True)
    assert not caught
    assert dict(b.sql("SELECT file, cluster FROM at_limit").fetchall())["odd.pdf"] == -1

    # Above threshold (28 > 20): switches cleanly to dbscan (USearch ANN when installed), honoring threshold, min_size, -1
    monkeypatch.setattr(similarity, "AUTO_DBSCAN_THRESHOLD", 20)
    ann_calls: list[int] = []
    real_ann = similarity._dbscan_ann

    def spy_ann(x: Any, eps: float, min_samples: int, index_cls: Any) -> Any:
        ann_calls.append(len(x))
        return real_ann(x, eps, min_samples, index_cls)

    monkeypatch.setattr(similarity, "_dbscan_ann", spy_ann)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b["vecs"].run(tt.cluster(threshold=0.5, min_size=3), into="auto_dbscan", strict=True)
    assert not caught
    if similarity._try_usearch_index() is not None:
        assert ann_calls == [28]
    b["vecs"].run(tt.cluster(method="dbscan", threshold=0.5, min_size=3), into="explicit_dbscan", strict=True)
    assert (
        b.sql("SELECT source_ref, cluster, distance FROM auto_dbscan ORDER BY source_ref").fetchall()
        == b.sql("SELECT source_ref, cluster, distance FROM explicit_dbscan ORDER BY source_ref").fetchall()
    )
    by_file = dict(b.sql("SELECT file, cluster FROM auto_dbscan").fetchall())
    assert by_file["odd.pdf"] == -1
    assert len({c for f, c in by_file.items() if f != "odd.pdf"}) == 3

    # Fallback when usearch is absent: still uses exact blocked cosine DBSCAN, never drops -1
    exact_calls: list[int] = []
    real_exact = similarity._dbscan_exact

    def spy_exact(x: Any, eps: float, min_samples: int) -> Any:
        exact_calls.append(len(x))
        return real_exact(x, eps, min_samples)

    monkeypatch.setattr(similarity, "_try_usearch_index", lambda: None)
    monkeypatch.setattr(similarity, "_dbscan_exact", spy_exact)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b["vecs"].run(tt.cluster(threshold=0.5, min_size=3), into="auto_dbscan_fallback", strict=True)
    assert not caught
    assert exact_calls == [28]
    assert (
        b.sql("SELECT source_ref, cluster, distance FROM auto_dbscan_fallback ORDER BY source_ref").fetchall()
        == b.sql("SELECT source_ref, cluster, distance FROM auto_dbscan ORDER BY source_ref").fetchall()
    )

    # Explicit method="agglomerative" above threshold stays on agglomerative without warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b["vecs"].run(tt.cluster(method="agglomerative", threshold=0.8), into="forced_agg", strict=True)
    assert not caught
    assert dict(b.sql("SELECT file, cluster FROM forced_agg").fetchall())["odd.pdf"] == -1

    # pages="first" reduces 28 rows to 10 reps (<= 20): stays on agglomerative without warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b["vecs"].run(tt.cluster(pages="first", threshold=0.5), into="reduced_first", strict=True)
    assert not caught
    assert dict(b.sql("SELECT file, cluster FROM reduced_first").fetchall())["odd.pdf"] == -1

    # Invalid method error lists auto, agglomerative, dbscan, kmeans
    with pytest.raises(laceleaf.LaceleafError, match="auto.*agglomerative.*dbscan.*kmeans"):
        b["vecs"].run(tt.cluster(method="bogus", threshold=0.5), into="bad_method", strict=True)
