"""src/laceleaf/AGENTS.md: every Python block runs in order on a small mixed folder."""
import dataclasses
import importlib
import json
import logging
import re
import wave
from pathlib import Path

import pytest
from conftest import pdf_bytes
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / "src" / "laceleaf" / "AGENTS.md"
LLMS = ROOT / "src" / "laceleaf" / "llms.txt"


def _blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)```", AGENTS.read_text(encoding="utf-8"), flags=re.S)


def _make_docs(folder: Path) -> Path:
    folder.mkdir(parents=True)
    line1 = b"BT /F1 12 Tf 72 720 Td (The council approved the water main repair for $1,250,000 and $2.4) Tj ET"
    line2 = b"BT /F1 12 Tf 72 704 Td (million more for the seawall.) Tj ET"
    page2 = b"BT /F1 12 Tf 72 720 Td (Page two mentions the harbor.) Tj ET"
    (folder / "minutes.pdf").write_bytes(pdf_bytes([line1 + b"\n" + line2, page2]))
    img = Image.new("RGB", (1200, 360), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    draw.text((60, 60), "CHANGE ORDER: dredging cost USD 40,000.00", fill="black", font=font)
    draw.text((60, 150), "Approved by the harbor master", fill="black", font=font)
    img.save(folder / "scan.pdf", "PDF", resolution=150.0)
    (folder / "press.html").write_text(
        "<html><head><title>Port</title><script>var hidden = 'Quillfeather';</script></head>"
        "<body><p>The harbor dredging starts Monday.</p></body></html>",
        encoding="utf-8",
    )
    (folder / "notes.txt").write_bytes("Café call with the harbor master\r\nDredging delayed.\r\n".encode("cp1252"))
    with wave.open(str(folder / "hearing.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000 * 5)
    return folder


@pytest.mark.slow
def test_every_block_runs_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_mod = importlib.import_module("laceleaf_tools.media.audio")
    extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")

    seen_extract_inputs: list[str] = []

    def _fake_extract(system_prompt: str, user_content: object, **_kw: object) -> str:
        text = str(user_content)
        seen_extract_inputs.append(text)
        if "water main repair" in text:
            return json.dumps(
                {
                    "found": [
                        {"field": "project", "value": "water main repair", "quote": "water main repair", "page": 1},
                        {"field": "amount", "value": "1250000", "quote": "$1,250,000", "page": 1},
                    ]
                }
            )
        return json.dumps({"found": []})

    def _fake_transcribe(path: str, **_kw: object) -> list[dict[str, object]]:
        return [{"t0": 0.0, "t1": 4.2, "text": "The council approved the harbor repair."}]

    monkeypatch.setitem(
        extract_mod._REGISTRY._entries,
        "litellm",
        dataclasses.replace(extract_mod._REGISTRY._entries["litellm"], fn=_fake_extract),
    )
    monkeypatch.setitem(
        audio_mod._REGISTRY._entries,
        "faster-whisper",
        dataclasses.replace(audio_mod._REGISTRY._entries["faster-whisper"], fn=_fake_transcribe),
    )

    _make_docs(tmp_path / "docs")
    monkeypatch.chdir(tmp_path)
    ns: dict = {"__name__": "agents_md"}
    blocks = _blocks()
    assert blocks
    try:
        for block in blocks:
            before = ns.get("b")
            exec(compile(block, str(AGENTS), "exec"), ns)  # noqa: S102
            if "reopened" in block:
                # Section 3 really closes the bucket and reads the saved citation back from a fresh handle.
                assert before is not None and ns["b"] is not before and before._closed
        b = ns["b"]
        assert ns["hits"] and ns["hits"][0]["highlights"] and ns["png"].is_file()
        files = {h["file"] for h in ns["all_hits"]}
        assert files == {"minutes.pdf", "scan.pdf", "press.html", "notes.txt"}
        assert "Quillfeather" not in ns["text"] and "harbor dredging" in ns["text"]
        assert ns["c"].quote == "water main" and ns["reopened"]["highlights"]
        assert "clips" in b.names() and b["clips"].rows()[0]["cite"].ref == ns["c"].ref
        assert ns["reopened"]["ref"] == ns["c"].ref and ns["reopened"]["quote"] == "water main"
        assert len(seen_extract_inputs) == 2
        assert any("water main repair" in text and "Page two mentions the harbor." in text for text in seen_extract_inputs)
        records_by_file = {r["file"]: r for r in ns["records"]}
        assert set(records_by_file) == {"minutes.pdf", "scan.pdf"}
        assert records_by_file["minutes.pdf"]["project"] == "water main repair"
        assert records_by_file["minutes.pdf"]["amount"] == 1250000.0
        assert records_by_file["minutes.pdf"]["cite"]
        assert ns["thits"] and ns["thits"][0]["file"] == "hearing.wav"
        assert ns["audio_url"].startswith("/laceleaf/file/") and len(ns["segs"]) == 1
    finally:
        logging.getLogger("RapidOCR").disabled = False
        if "b" in ns:
            ns["b"].close()


def test_result_shapes_match_the_documented_keys(tmp_path: Path) -> None:
    import laceleaf
    import laceleaf_tools

    with laceleaf.open(tmp_path / "story.bucket", create=True) as b:
        b.sync_folder("files", _make_docs(tmp_path / "docs"), suffixes="pdf")
        laceleaf_tools.read_pages(b, "files", ocr=None)
        hit = b["page_text"].search("harbor", snippets=True, highlights=True).rows()[0]
        assert list(hit) == ["file", "page", "text", "method", "lines", "words", "unit_ref", "input_unit_ref", "cite",
                             "garbled", "garbled_score", "score", "snippet", "snippet_start", "match_spans", "highlights"]
        assert (hit["garbled"], hit["garbled_score"]) == (False, None)   # under 50 letters: not scored
        assert (hit["file"], hit["page"], hit["text"]) == ("minutes.pdf", 2, "Page two mentions the harbor.")
        assert hit["unit_ref"] == "page_text_embedded:2.0" and hit["input_unit_ref"] == "_files__files:1p2.0"
        assert hit["match_spans"] == [{"start": 22, "end": 28}] and set(hit["highlights"][0]) == {"x0", "y0", "x1", "y1", "page"}
        d = b.cite(hit["unit_ref"], quote="harbor").to_dict()
        assert d["ref"] == "page_text_embedded:2.0#text:22-28" and d["surface"] == {"unit_ref": "_files__files:1p2.0", "page": 2}
        assert {"kind", "location", "quote", "status", "file", "page", "highlights"} <= set(d)


def test_packaged_and_pointed_to() -> None:
    import laceleaf

    pkg = Path(laceleaf.__file__).parent
    assert (pkg / "AGENTS.md").is_file() and (pkg / "llms.txt").is_file()
    assert "AGENTS.md next to this file" in (laceleaf.__doc__ or "")
    data = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"AGENTS.md", "llms.txt"' in data


def test_llms_txt_sections_exist_in_agents_md() -> None:
    agents_text = AGENTS.read_text(encoding="utf-8")
    llms_text = LLMS.read_text(encoding="utf-8")
    headings = set(re.findall(r"^#+ (\d+(?:\.\d+)?)\.? ", agents_text, flags=re.M))
    cited = set(re.findall(r"AGENTS\.md (\d+(?:\.\d+)?)", llms_text)) | set(
        re.findall(r"AGENTS\.md \d+(?:\.\d+)?, (\d+(?:\.\d+)?)", llms_text)
    )
    assert cited and cited <= headings, cited - headings
    assert len(agents_text.split("## 8. Rules")[1].strip().splitlines()) <= 8
