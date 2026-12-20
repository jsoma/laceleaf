"""What a user reads about a bucket: a plan's input counts, `<layer>_status`, `b.status()`, `b.errors()`, `b.names()`, and
the error for a name a recipe already has."""
from __future__ import annotations

import datetime
import warnings
from pathlib import Path

import pr3_fakes as fakes
import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf


def test_plan_plain_words_grain_summary(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Plan reports plain-words input grain across files, pages, page-grained layers, waiting units, and tables."""
    # 6 filings, 13 pages in all; scan1 and scan2 have 4 blank pages
    make_pdf(tmp_path / "born1.pdf", ["b1 p1", "b1 p2"])
    make_pdf(tmp_path / "born2.pdf", ["b2 p1", "b2 p2"])
    make_pdf(tmp_path / "born3.pdf", ["b3 p1", "b3 p2"])
    make_pdf(tmp_path / "born4.pdf", ["b4 p1", "b4 p2", "b4 p3"])
    make_pdf(tmp_path / "scan1.pdf", ["", ""])
    make_pdf(tmp_path / "scan2.pdf", ["", ""])
    b.add_files("filings", tmp_path / "*.pdf")

    @laceleaf.tool(columns={"text": str})
    def read_page(page: laceleaf.Page) -> dict[str, str]:
        return {"text": page.text()}

    @laceleaf.tool(columns={"summary": str})
    def read_filing(file: laceleaf.File) -> dict[str, str]:
        return {"summary": file.file}

    @laceleaf.tool(columns={"out": str})
    def read_row(row: laceleaf.Row) -> dict[str, str]:
        return {"out": str(row.get("text") or row.get("body") or "")}

    # 1. File-grain selection: "6 filings"
    p_files = b["filings"].plan(read_filing, into="filing_summary")
    assert p_files.grain == "6 filings"
    assert "6 filings" in str(p_files)

    # 2. Page-grain selection over 2 scanned filings (4 pages): "4 pages from 2 filings"
    blank_pages = b.pages("filings").filter("file IN ('scan1.pdf', 'scan2.pdf')")
    p_pages = blank_pages.plan(read_page, into="ocr_text")
    assert p_pages.grain == "4 pages from 2 filings"
    assert "4 pages from 2 filings" in str(p_pages)

    # 3. Running by mistake over page-grained layer (13 rows across 6 filings): "13 pages from 6 filings"
    s_pages = b.pages("filings").run(read_page, into="page_text").summary
    assert s_pages.with_results == 13 and s_pages.failed == 0
    p_wrong = b["page_text"].plan(read_row, into="accidental_page_run")
    assert p_wrong.grain == "13 pages from 6 filings"
    assert "13 pages from 6 filings" in str(p_wrong)

    # 4. Waiting annotation on parent-anchored filing selection (5 of 6 ready, 1 waiting)
    s_five = b["filings"].filter("file <> 'scan2.pdf'").run(read_filing, into="filing_text").summary
    assert s_five.with_results == 5 and s_five.failed == 0
    p_wait = b["filings"].plan(read_filing, into="filing_fields", using=["filing_text"])
    assert p_wait.waiting == 1
    assert p_wait.grain == "6 filings (1 waiting: filing_text)"
    assert "6 filings (1 waiting: filing_text)" in str(p_wait)

    # 5. Table-grain selection
    b.add_table("stories", pa.table({"id": [1, 2, 3], "body": ["x", "y", "z"]}), key="id")
    p_rows = b["stories"].plan(read_row, into="story_out")
    assert p_rows.grain == "3 rows from stories"
    assert "3 rows from stories" in str(p_rows)

    # 6. Derived layer with multiple rows on one PDF page: uses row wording, not page wording
    @laceleaf.tool(columns={"text": str})
    def two_quotes(page: laceleaf.Page) -> list[dict[str, str]]:
        return [{"key": "q1", "text": f"{page.text()} A"}, {"key": "q2", "text": f"{page.text()} B"}]

    s_q = b.pages("filings").filter("file = 'born1.pdf' AND page = 1").run(two_quotes, into="quotes").summary
    assert s_q.with_results == 1 and s_q.failed == 0
    p_quotes = b["quotes"].plan(read_row, into="quote_tags")
    assert p_quotes.grain == "2 rows from quotes"
    assert "2 rows from quotes" in str(p_quotes)


@pytest.fixture
def pdfs(b, tmp_path):
    for name in ("a", "b"):
        make_pdf(tmp_path / f"{name}.pdf", 2)
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
    b.format_views()
    fakes.CALLS.clear()
    return b


def test_status_of_layers_over_files_and_pages_names_the_file(pdfs):
    b = pdfs
    b.run(fakes.count_pages, over="files", into="counts")
    b.run(fakes.ocr(engine="e"), over=b.pages("files"), into="ocrtext")
    assert b.sql("SELECT unit_ref, file FROM counts_status ORDER BY file").fetchall() == [
        (ref, name) for ref, name in b.sql("SELECT unit_ref, file FROM files ORDER BY file").fetchall()
    ]
    rows = b.sql("SELECT file, count(*) FROM ocrtext_status GROUP BY file ORDER BY file").fetchall()
    assert rows == [("a.pdf", 2), ("b.pdf", 2)]
    assert b.status() is not None


def test_status_file_is_null_when_units_do_not_come_from_files(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["x", "y"]}), key="id")

    @laceleaf.tool(columns={"out": str})
    def up(row):
        return {"out": row["txt"].upper()}

    b.run(up, over="items", into="ups")
    assert b.sql("SELECT file FROM ups_status").fetchall() == [(None,), (None,)]


def test_a_recipes_name_is_named_as_one_in_the_collision_error(pdfs):
    b = pdfs
    b.define("counts", fakes.count_pages, over="files")
    for _ in range(2):   # before and after the first refresh
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.plan(fakes.count_pages, over="files", into="counts")
        assert exc.value.code == "name_collision"
        assert "recipe" in str(exc.value) and 'b.plan("counts")' in str(exc.value)
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.run(fakes.count_pages, over="files", into="counts")
        assert 'b.refresh("counts")' in str(exc.value)
        b.refresh()
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.plan(fakes.count_pages, over="files", into="files")
    assert "recipe" not in str(exc.value) and "is taken" in str(exc.value)


def test_errors_names_the_file_for_failed_files_and_pages(tmp_path):
    mail = tmp_path / "mail"
    mail.mkdir()
    (mail / "ok.eml").write_text("Subject: harbor\n\nbody\n")
    (mail / "bad.eml").write_bytes(b"From: x\n\xff\xfe")
    docs = tmp_path / "docs"
    docs.mkdir()
    make_pdf(docs / "a.pdf", ["one", "two"])

    b = laceleaf.open(tmp_path / "p.bucket", create=True)
    assert b.errors().columns[-1] == "file"
    assert b.errors().rows() == []

    b.sync_folder("mail", mail)
    b.sync_folder("files", docs)

    @laceleaf.tool(columns={"subject": str})
    def read_email(f):
        return {"subject": f.text().split("Subject: ")[1].splitlines()[0]}

    @laceleaf.tool(columns={"n": int})
    def second_page_fails(page):
        if page.number == 2:
            raise ValueError("page two")
        return {"n": 1}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b.run(read_email, over="mail", into="emails")
        b.run(second_page_fails, over=b.pages("files"), into="pages")

    by_layer = {r["layer"]: r["file"] for r in b.errors().rows()}
    assert by_layer == {"emails": "bad.eml", "pages": "a.pdf"}
    assert [r["layer"] for r in b.errors().filter("file = 'bad.eml'").rows()] == ["emails"]


def test_errors_file_is_none_for_a_failed_table_row(tmp_path):
    b = laceleaf.open(tmp_path / "p.bucket", create=True)
    b.add_table("notes", [{"id": 1, "text": "harbor"}], key="id")

    @laceleaf.tool(columns={"n": int})
    def fails(row):
        raise ValueError("row")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b.run(fails, over="notes", into="counts")

    rows = b.errors().rows()
    assert len(rows) == 1 and rows[0]["file"] is None


STATUS_COLUMNS = ["layer", "unit_ref", "state", "message", "code", "ran_at", "group_keys"]


@laceleaf.tool(columns={"out": str})
def _outcome(row):
    return {"out": f"{row['val']}!"}


def _assert_utc_ts(value: object, low: datetime.datetime, high: datetime.datetime) -> None:
    assert isinstance(value, datetime.datetime) and value.tzinfo is not None, value
    slack = datetime.timedelta(seconds=2)
    assert low - slack <= value.astimezone(datetime.UTC) <= high + slack


def test_bucket_and_project_status_expose_ran_at_and_broken_stage_null(b, tmp_path):
    """Redefining an upstream view that breaks a stage predicate succeeds; status reports failed/invalid_sql
    with null ran_at while last published rows stay readable, and restoring the view returns to done."""
    for status in (b.status(), b.project("empty").status()):
        assert status.columns == STATUS_COLUMNS
        assert str(status.types[-2]) == "TIMESTAMP WITH TIME ZONE"

    t_files_0 = datetime.datetime.now(datetime.UTC)
    b.add_files("docs", [make_pdf(tmp_path / "doc.pdf", 1)])
    t_files_1 = datetime.datetime.now(datetime.UTC)

    b.add_table("t", pa.table({"id": [1, 2], "val": ["a", "b"], "flag": [1, 0]}), key="id")
    b.save_view("v", "SELECT * FROM t")

    t_run_0 = datetime.datetime.now(datetime.UTC)
    b["t"].filter("id = 1").run(_outcome, into="plain")
    desk = b.project("desk")
    desk.define("stage", _outcome, over="v", where="flag = 1")
    desk["stage"].refresh()
    t_run_1 = datetime.datetime.now(datetime.UTC)

    by_layer: dict[str, list[tuple]] = {}
    for layer, unit_ref, state, message, code, ran_at, group_keys in b.status().fetchall():
        assert group_keys is None
        by_layer.setdefault(layer, []).append((unit_ref, state, message, code, ran_at))
    assert set(by_layer) == {"docs", "plain", "desk.stage"}
    _assert_utc_ts(by_layer["docs"][0][4], t_files_0, t_files_1)
    _assert_utc_ts(by_layer["plain"][0][4], t_run_0, t_run_1)
    _assert_utc_ts(by_layer["desk.stage"][0][4], t_run_0, t_run_1)

    project_before = desk.status().fetchall()
    assert len(project_before) == 1
    assert project_before[0][0] == "stage" and project_before[0][2] == "done"
    assert project_before[0][5] == by_layer["desk.stage"][0][4]

    b.save_view("v", "SELECT id, val, unit_ref FROM t")
    assert desk["stage"].project("out").fetchall() == [("a!",)]

    broken_bucket = [r for r in b.status().fetchall() if r[0] == "desk.stage"]
    assert len(broken_bucket) == 1
    assert broken_bucket[0][2] == "failed"
    assert broken_bucket[0][4] == "invalid_sql"
    assert "flag" in (broken_bucket[0][3] or "")
    assert broken_bucket[0][5] is None

    broken_project = desk.status().fetchall()
    assert len(broken_project) == 1
    assert broken_project[0][0] == "stage" and broken_project[0][2] == "failed"
    assert broken_project[0][4] == "invalid_sql"
    assert "flag" in (broken_project[0][3] or "")
    assert broken_project[0][5] is None

    b.save_view("v", "SELECT * FROM t")
    assert desk.status().fetchall() == project_before


def test_bucket_names_public_catalog_inspection(b, tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["Hello"])
    b.add_table("items", [{"id": 1, "txt": "a"}], key="id")
    b.add_files("docs", [pdf])

    @laceleaf.tool(columns={"v": str})
    def tag(row):
        return {"v": row["txt"].upper()}

    b.run(tag, over="items", into="tagged")
    b.save_view("active", "SELECT input_unit_ref, v FROM tagged")

    names = b.names()
    assert names == {"items": "table", "docs": "collection", "tagged": "layer", "active": "view"}
    assert b.names("layer") == {"tagged": "layer"}
    assert b.names("view") == {"active": "view"}
    assert b.names("table") == {"items": "table"}
    assert b.names("collection") == {"docs": "collection"}

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.names("bogus")
    assert exc.value.code == "invalid_argument"
