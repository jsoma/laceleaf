"""Recipes that use bundled or registered tools refresh in a new process without being defined again."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
from conftest import make_pdf
from pr3_fakes import in_new_process

import laceleaf
import laceleaf_tools
from laceleaf.pipeline import recipe_tools


def test_embed_recipe_is_portable_across_fresh_process_reopen(tmp_path: Path) -> None:
    assert recipe_tools.portable(laceleaf_tools.embed(field="agency")) is not None
    assert (
        recipe_tools.portable(laceleaf_tools.embed(field="agency", model="openai/text-embedding-3-small"))
        is not None
    )
    assert recipe_tools.portable(laceleaf_tools.Embedder("hash", dim=32).tool(field="agency")) is not None

    bucket_path = tmp_path / "b"
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_table(
            "agencies",
            pa.table({"id": [1, 2], "agency": ["Transit Authority", "Water Board"]}),
            key="id",
        )
        b.define("emb", laceleaf_tools.embed(field="agency"), over="agencies")
        b.define("emb_obj", laceleaf_tools.Embedder("hash", dim=32).tool(field="agency"), over="agencies")
        b.refresh()

    out = in_new_process(f"""
        import json, pyarrow as pa, laceleaf
        with laceleaf.open({str(bucket_path)!r}, create=False) as b:
            p1 = b.plan()
            states1 = {{k: (v.state, v.to_run, v.reused) for k, v in p1.items()}}
            b.refresh()
            b.add_table("agencies", pa.table({{"id": [3], "agency": ["Parks Department"]}}), key="id", mode="append")
            p2 = b.plan()
            states2 = {{k: (v.state, v.to_run, v.reused) for k, v in p2.items()}}
            b.refresh()
            top = b["emb"].similar("Parks Department", limit=1).project("text").fetchone()
            print(json.dumps({{
                "states1": states1,
                "states2": states2,
                "count_emb": b["emb"].count("*").fetchone()[0],
                "count_obj": b["emb_obj"].count("*").fetchone()[0],
                "top": top[0] if top else None,
            }}))
    """)
    assert out == {
        "states1": {"emb": ["planned", 0, 2], "emb_obj": ["planned", 0, 2]},
        "states2": {"emb": ["planned", 1, 2], "emb_obj": ["planned", 1, 2]},
        "count_emb": 3,
        "count_obj": 3,
        "top": "Parks Department",
    }


def test_ocr_pages_and_transcribe_audio_recipes_are_portable_across_reopen(tmp_path: Path) -> None:
    assert recipe_tools.portable(laceleaf_tools.ocr_pages(dpi=150)) is not None
    assert recipe_tools.portable(laceleaf_tools.transcribe_audio(model="tiny", cpu_threads=2)) is not None

    pdf = make_pdf(tmp_path / "memo.pdf", ["Embedded page text alpha"])
    bucket_path = tmp_path / "b"
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_files("docs", [pdf])
        b.define("ocr", laceleaf_tools.ocr_pages(dpi=150), over=b.pages("docs"))
        b.define("asr", laceleaf_tools.transcribe_audio(model="tiny", cpu_threads=2), over="docs", where="kind = 'audio'")
        b.refresh()

    out = in_new_process(f"""
        import json, laceleaf
        with laceleaf.open({str(bucket_path)!r}, create=False) as b:
            p = b.plan()
            states = {{k: (v.state, v.to_run, v.reused) for k, v in p.items()}}
            b.refresh()
            ocr_texts = [r[0] for r in b.sql("SELECT text FROM ocr").fetchall()]
            print(json.dumps({{"states": states, "ocr_texts": ocr_texts}}))
    """)
    assert out["states"] == {"ocr": ["planned", 0, 1], "asr": ["planned", 0, 0]}
    assert out["ocr_texts"] == ["Embedded page text alpha"]


def test_custom_embedder_recipe_portability_and_version_invalidation(tmp_path: Path) -> None:
    mods = tmp_path / "mods"
    mods.mkdir()
    (mods / "custom_emb.py").write_text(
        "def encode_v1(items, dim=None):\n"
        "    d = int(dim or 4)\n"
        "    return [[float(len(t) + i + 1) for i in range(d)] for t in items]\n"
        "\n"
        "def encode_v2(items, dim=None):\n"
        "    d = int(dim or 4)\n"
        "    return [[float(len(t) * 2 + i + 1) for i in range(d)] for t in items]\n"
    )
    bucket_path = tmp_path / "b"

    in_new_process(
        f"""
        import json, pyarrow as pa, laceleaf, laceleaf_tools, custom_emb
        laceleaf_tools.register_embedder("test_custom", custom_emb.encode_v1, version="1")
        with laceleaf.open({str(bucket_path)!r}, create=True) as b:
            b.add_table("docs", pa.table({{"id": [1, 2], "text": ["alpha", "beta"]}}), key="id")
            b.define("emb", laceleaf_tools.embed(field="text", engine="test_custom", dim=4), over="docs")
            b.refresh()
        print(json.dumps(True))
        """,
        mods,
    )

    # Fresh process WITHOUT registering test_custom -> needs_tool
    unregistered = in_new_process(f"""
        import json, laceleaf
        with laceleaf.open({str(bucket_path)!r}, create=False) as b:
            state = b.plan()["emb"].state
            err_code = None
            try:
                b.refresh()
            except laceleaf.LaceleafError as e:
                err_code = e.code
            print(json.dumps({{"state": state, "err_code": err_code}}))
    """)
    assert unregistered == {"state": "needs_tool", "err_code": "needs_tool"}

    # Fresh process WITH same engine + version -> reused
    matching = in_new_process(
        f"""
        import json, laceleaf, laceleaf_tools, custom_emb
        laceleaf_tools.register_embedder("test_custom", custom_emb.encode_v1, version="1")
        with laceleaf.open({str(bucket_path)!r}, create=False) as b:
            p = b.plan()["emb"]
            b.refresh()
            print(json.dumps({{"state": p.state, "to_run": p.to_run, "reused": p.reused}}))
        """,
        mods,
    )
    assert matching == {"state": "planned", "to_run": 0, "reused": 2}

    # Fresh process WITH bumped version -> needs_tool (code changed)
    bumped = in_new_process(
        f"""
        import json, laceleaf, laceleaf_tools, custom_emb
        laceleaf_tools.register_embedder("test_custom", custom_emb.encode_v2, version="2")
        with laceleaf.open({str(bucket_path)!r}, create=False) as b:
            print(json.dumps({{"state": b.plan()["emb"].state}}))
        """,
        mods,
    )
    assert bumped == {"state": "needs_tool"}
