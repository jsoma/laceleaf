"""`<layer>_status.settings`: the readable settings of the run that made each unit's results."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from conftest import found_fields, make_pdf
from pydantic import BaseModel

import laceleaf


def _settings(b: laceleaf.Bucket, layer: str) -> dict[str, dict[str, Any]]:
    rows = b.sql(f"SELECT unit_ref, settings FROM {layer}_status").fetchall()
    return {str(ref): json.loads(raw) for ref, raw in rows}


def _fake_ocr(image: Any) -> list[dict[str, Any]]:
    text = f"read at {round(image.width * 72 / 612)} dpi"   # make_pdf pages are 612 pt wide
    return [{"text": text, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.2}]


def test_ocr_pages_at_two_dpis_record_their_own_dpi_and_engine(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    b.add_files("docs", [make_pdf(tmp_path / "a.pdf", ["first page", "second page"])])
    laceleaf_tools.register_ocr_engine("settings_fake_ocr", _fake_ocr, version="7")
    try:
        ocr = laceleaf_tools.ocr_pages
        b.pages("docs").filter("page = 1").run(ocr(engine="settings_fake_ocr", dpi=150, force=True), into="ocr")
        b.pages("docs").filter("page = 2").run(ocr(engine="settings_fake_ocr", dpi=300, force=True), into="ocr")

        by_page = {
            page: (text, json.loads(raw))
            for page, text, raw in b.sql(
                "SELECT o.page, o.text, s.settings FROM ocr o JOIN ocr_status s ON s.unit_ref = o.input_unit_ref"
            ).fetchall()
        }
        assert by_page[1][0] == "read at 150 dpi" and by_page[2][0] == "read at 300 dpi"
        for page, dpi in ((1, 150), (2, 300)):
            doc = by_page[page][1]
            assert doc["tool"] == "ocr_pages"
            assert doc["settings"]["dpi"] == dpi
            assert doc["settings"]["force"] is True
            assert doc["settings"]["engine"]["name"] == "settings_fake_ocr"
            assert doc["settings"]["engine"]["version"] == "7"
            assert "code_fp" not in doc["settings"]["engine"]

        below = b.sql(
            "SELECT o.page FROM ocr o JOIN ocr_status s ON s.unit_ref = o.input_unit_ref "
            "WHERE CAST(json_extract(s.settings, '$.settings.dpi') AS INTEGER) < 300"
        ).fetchall()
        assert below == [(1,)]
    finally:
        laceleaf_tools.unregister_ocr_engine("settings_fake_ocr")


class Party(BaseModel):
    name: str


def _fake_extractor(system_prompt: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
    return found_fields({"name": {"value": "Harbor Pumps Inc", "quote": None, "page": None}})


def test_extract_records_model_instruction_input_mode_and_never_the_api_key(b: laceleaf.Bucket) -> None:
    import laceleaf_tools

    b.add_table("memos", [{"id": 1, "text": "Harbor Pumps Inc signed."}], key="id")
    laceleaf_tools.register_extractor("settings_fake_ext", _fake_extractor, version="3")
    try:
        b["memos"].run(
            laceleaf_tools.extract(
                schema=Party, engine="settings_fake_ext", model="test/model-x",
                instruction="Name the contractor.", api_key="sk-not-to-be-stored", api_base="http://llm.local",
            ),
            into="parties",
        )
        (raw,) = b.sql("SELECT settings FROM parties_status").fetchone()
        assert "sk-not-to-be-stored" not in raw
        doc = json.loads(raw)
        s = doc["settings"]
        assert doc["tool"] == "extract"
        assert (s["model"], s["instruction"], s["input_mode"]) == ("test/model-x", "Name the contractor.", "text")
        assert s["engine"]["name"] == "settings_fake_ext" and s["engine"]["version"] == "3"
        assert s["engine"]["api_base"] == "http://llm.local"
        assert s["engine"]["api_key"] == "<redacted>"
        assert s["schema"].endswith("Party")
    finally:
        laceleaf_tools.unregister_extractor("settings_fake_ext")


@laceleaf.tool(columns={"out": str})
def tagger(row: laceleaf.Row, mode: str = "plain", fail_ids: tuple[int, ...] = ()) -> dict[str, Any]:
    if row["id"] in fail_ids:
        raise RuntimeError(f"cannot tag {row['id']}")
    return {"out": f"{mode}:{row['id']}"}


def test_kept_prior_row_keeps_the_settings_that_made_it(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
    b["items"].run(tagger(mode="loud"), into="tags")
    b["items"].run(tagger(mode="quiet", fail_ids=(1,)), into="tags", strict=False)

    rows = {
        r[0]: (r[1], r[2], json.loads(r[3]))
        for r in b.sql(
            "SELECT t.id, t.out, s.state, s.settings FROM tags t JOIN tags_status s ON s.unit_ref = t.input_unit_ref"
        ).fetchall()
    }
    # Unit 1 failed under the new settings: its results stay the ones `loud` made, and so does `settings`.
    assert rows[1][0] == "loud:1" and rows[1][2]["settings"] == {"mode": "loud", "fail_ids": []}
    assert rows[1][1] == "out_of_date"
    assert rows[2][0] == "quiet:2" and rows[2][2]["settings"] == {"mode": "quiet", "fail_ids": [1]}


def test_accept_changes_carries_the_old_settings(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")

    @laceleaf.tool(columns={"value": str})
    def quote(file: laceleaf.File, prefix: str = "") -> dict[str, Any]:
        text = file.text().strip()
        return {"value": prefix + text, "cite": file.cite(text)}

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b["docs"].run(quote(prefix=">"), into="quotes")
        (src / "a.txt").write_text("a edited", encoding="utf-8")
        b.sync_folder("docs", src)
        b.accept_changes("quotes", files=["a.txt"])
        assert [s["settings"] for s in _settings(b, "quotes").values()] == [{"prefix": ">"}]


class _Opaque:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    def __repr__(self) -> str:
        return "<opaque " + "x" * 500 + ">"

    def __laceleaf_fingerprint__(self) -> str:
        return "opaque-v1"


@laceleaf.tool(columns={"out": str})
def with_handle(row: laceleaf.Row, handle: Any = None, token: str = "", sort_key: str = "id") -> dict[str, Any]:
    return {"out": str(row["id"])}


def test_unserializable_and_secret_named_settings_do_not_break_the_run(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}], key="id")
    b["items"].run(with_handle(handle=_Opaque(), token="t-123"), into="handled")
    assert b.sql("SELECT out FROM handled").fetchall() == [("1",)]
    (raw,) = b.sql("SELECT settings FROM handled_status").fetchone()
    assert "t-123" not in raw
    assert json.loads(raw)["settings"] == {"handle": "<_Opaque>", "token": "<redacted>", "sort_key": "<redacted>"}


@pytest.mark.parametrize(
    ("name", "secret"),
    [
        ("private_key_pem", True), ("api_key_v2", True), ("sort_key", True), ("key", False), ("max_tokens", True),
        ("api_key", True), ("apiKey", True), ("access_token", True), ("password", True), ("aws_secret", True),
        ("credentials", True), ("model", False), ("instruction", False),
    ],
)
def test_secret_names(name: str, secret: bool) -> None:
    from laceleaf.core.spec import is_secret_name

    assert is_secret_name(name) is secret


def test_recipe_stage_status_shows_the_settings_of_its_refresh(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}], key="id")
    alice = b.project("alice")
    alice.define("tags", tagger(mode="loud"), over="items")
    alice["tags"].refresh()
    assert [json.loads(r[0])["settings"]["mode"] for r in alice["tags_status"].project("settings").fetchall()] == ["loud"]
    alice.define("tags", tagger(mode="quiet"), over="items")
    alice["tags"].refresh()
    assert [json.loads(r[0])["settings"]["mode"] for r in alice["tags_status"].project("settings").fetchall()] == ["quiet"]


class Endpoint(NamedTuple):
    host: str
    password: str


@laceleaf.tool(columns={"out": str})
def call_endpoint(row: laceleaf.Row, config: Any = None) -> dict[str, Any]:
    return {"out": str(row["id"])}


def test_namedtuple_settings_keep_field_names_and_redact_secrets(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}], key="id")
    b["items"].run(call_endpoint(config=Endpoint("db.local", "hunter2")), into="called")
    (raw,) = b.sql("SELECT settings FROM called_status").fetchone()
    assert "hunter2" not in raw
    assert json.loads(raw)["settings"] == {"config": {"host": "db.local", "password": "<redacted>"}}


class _ShortRepr:
    def __init__(self, secret: str) -> None:
        self.secret = secret

    def __repr__(self) -> str:
        return f"Client({self.secret})"

    def __laceleaf_fingerprint__(self) -> str:
        return "client-v1"


def test_opaque_object_is_stored_as_its_type_name_only(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}], key="id")
    b["items"].run(with_handle(handle=_ShortRepr("s3cr3t")), into="handled")
    (raw,) = b.sql("SELECT settings FROM handled_status").fetchone()
    assert "s3cr3t" not in raw
    assert json.loads(raw)["settings"]["handle"] == "<_ShortRepr>"


def test_lone_surrogate_setting_is_escaped_and_the_run_saves(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}], key="id")
    b["items"].run(with_handle(handle="odd" + chr(0xDCFF)), into="odd", strict=True)
    assert b.sql("SELECT count(*) FROM odd").fetchone() == (1,)
    (raw,) = b.sql("SELECT settings FROM odd_status").fetchone()
    assert "\\udcff" in raw
    assert json.loads(raw)["settings"]["handle"] == "odd" + chr(0xDCFF)
