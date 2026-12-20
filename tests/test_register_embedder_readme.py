"""The README's local-embedder recipe: register an encoder, embed with it, query, and what a later process sees."""
import subprocess
import sys

import pyarrow as pa
import pytest

import laceleaf
from laceleaf_tools import embed, register_embedder, unregister_embedder


def letters(texts, *, model=None, dim=None):
    return [[t.lower().count(c) + 0.01 for c in "aeiourstn"] for t in texts]


@pytest.fixture
def letters_engine():
    calls = []

    def encode(texts, **options):
        calls.append((list(texts), options))
        return letters(texts, **options)

    register_embedder("letters", encode, version="1")
    yield calls
    unregister_embedder("letters")


def test_a_registered_local_embedder_builds_and_queries_a_layer(b, letters_engine):
    b.add_table("memos", pa.table({"id": [1, 2], "body": ["police contract", "street lights"]}), key="id")
    assert b.run(embed(engine="letters", model="toy", field="body"), over="memos", into="emb").summary.processed == 2
    assert letters_engine[0][1] == {"model": "toy"}
    assert all(isinstance(t, str) for texts, _ in letters_engine for t in texts)
    assert b["emb"].similar("contract for police", limit=1).rows()[0]["text"] == "police contract"


def test_bumping_the_version_re_embeds_every_row(b, letters_engine):
    b.add_table("memos", pa.table({"id": [1, 2], "body": ["police contract", "street lights"]}), key="id")
    b.run(embed(engine="letters", field="body"), over="memos", into="emb")
    unregister_embedder("letters")
    register_embedder("letters", letters, version="2")
    summary = b.run(embed(engine="letters", field="body"), over="memos", into="emb").summary
    assert (summary.processed, summary.rerun) == (2, {"tool changed": 2})


def test_a_later_process_must_register_the_embedder_before_querying(b, letters_engine, tmp_path):
    b.add_table("memos", pa.table({"id": [1], "body": ["police contract"]}), key="id")
    b.run(embed(engine="letters", field="body"), over="memos", into="emb")
    code = f"""
import laceleaf
b = laceleaf.open({str(tmp_path / "bucket")!r})
try:
    b["emb"].similar("police", limit=1).rows()
except laceleaf.LaceleafError as e:
    print(e.code, e)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.startswith("invalid_argument") and "no embedder is registered as 'letters'" in out


def test_options_arrive_as_keywords_the_encoder_declares(b):
    seen = []

    def sized(texts, *, dim=None):
        seen.append(dim)
        return [[float(len(t))] * dim for t in texts]

    register_embedder("sized", sized, version="1")
    try:
        b.add_table("memos", pa.table({"id": [1], "body": ["police contract"]}), key="id")
        b.run(embed(engine="sized", model="ignored", dim=3, field="body"), over="memos", into="emb")
    finally:
        unregister_embedder("sized")
    assert seen == [3]


def test_an_encoder_taking_a_positional_config_is_rejected_at_registration():
    def old_shape(texts, config):
        return [[1.0] for _ in texts]

    with pytest.raises(laceleaf.LaceleafError) as exc:
        register_embedder("old_shape", old_shape, version="1")
    assert exc.value.code == "invalid_argument"
    assert "(items, *, model=None, dim=None, api_base=None, query=False)" in str(exc.value)
