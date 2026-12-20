"""Public behavioral tests for Lane B: b.cite(), table-carried Citations, and table chaining."""
from __future__ import annotations

from pathlib import Path

import pytest

import laceleaf
from laceleaf import Citation, LaceleafError, TextSpan
from laceleaf.units import WholeUnit


def _make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal valid multi-page PDF with plain-text pages (no external deps)."""
    # Build minimal PDF 1.4 with Helvetica font and literal Tj text streams
    objs: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_ids: list[int] = []
    content_ids: list[int] = []
    next_id = 4
    for _ in pages:
        page_ids.append(next_id)
        content_ids.append(next_id + 1)
        next_id += 2

    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
    objs.append(b"2 0 obj\n<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(pages)).encode("ascii") + b" >>\nendobj\n")
    objs.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for pid, cid, text in zip(page_ids, content_ids, pages, strict=True):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
        objs.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode("ascii")
        )
        objs.append(
            f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    path.write_bytes(out)
    return path


def test_table_citations_chain_decision_to_award_to_csv_and_survive_reopen(tmp_path: Path) -> None:
    bpath = tmp_path / "desk.bucket"
    csv_path = tmp_path / "awards.csv"
    csv_text = "award_id,vendor\nCB-2026-124,Euna Solutions\nCB-2026-128,Clark Dietz\n"
    csv_path.write_text(csv_text, encoding="utf-8")

    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [csv_path])
        file_row = b["files"].rows()[0]
        row_start = csv_text.index("CB-2026-124")
        row_end = csv_text.index("\n", row_start)

        csv_cite = b.cite(file_row["unit_ref"], start=row_start, end=row_end)
        assert isinstance(csv_cite, Citation)
        assert csv_cite.quote == "CB-2026-124,Euna Solutions"

        b.add_table(
            "records",
            [{"record_id": "CB-2026-124", "vendor": "Euna Solutions", "cite": csv_cite}],
            key="record_id",
            types={"cite": Citation},
        )
        rec_row = b["records"].rows()[0]
        assert isinstance(rec_row["cite"], Citation)
        assert rec_row["cite"].quote == "CB-2026-124,Euna Solutions"

        rec_cite = b.cite(rec_row["unit_ref"], field="vendor", start=0, end=14)
        b.add_table(
            "decisions",
            [{"decision_id": 1, "target": "record:CB-2026-124", "cite": rec_cite}],
            key="decision_id",
            types={"cite": Citation},
        )
        dec_row = b["decisions"].rows()[0]
        dec_cite_ref = dec_row["cite"].ref
        rec_unit_ref = rec_row["unit_ref"]
    finally:
        b.close()

    # Reopen from disk and verify full chain: decision cite -> record span -> CSV byte range
    b2 = laceleaf.open(bpath)
    try:
        ev = b2.read(dec_cite_ref)
        chain = ev.chain()
        assert len(chain) == 2
        assert chain[0].found_in == "records"
        assert chain[0].quote == "Euna Solutions"
        assert chain[1].found_in == "awards.csv"
        assert isinstance(chain[1].location, TextSpan)
        assert chain[1].quote == "CB-2026-124,Euna Solutions"

        # Synthetic whole-unit citation to the table row also chains to its declared Citation column
        ev_unit = b2.read(f"unit:{rec_unit_ref}")
        u_chain = ev_unit.chain()
        assert len(u_chain) == 2
        assert isinstance(u_chain[0].location, WholeUnit)
        assert u_chain[1].found_in == "awards.csv"
        assert u_chain[1].quote == "CB-2026-124,Euna Solutions"

        # Declared table citations appear in `SELECT * FROM citations`
        c_refs = {r["cite"] for r in b2.sql("SELECT cite FROM citations").rows(resolve_citations=False)}
        assert csv_cite.ref in c_refs
        assert dec_cite_ref in c_refs
    finally:
        b2.close()


def test_pdf_span_citation_via_bucket_cite_and_subsequent_append_without_types(tmp_path: Path) -> None:
    bpath = tmp_path / "pdf.bucket"
    pdf_path = _make_pdf(tmp_path / "bill.pdf", ["Clark Dietz Change Order", "Second page text"])
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [pdf_path])
        f_ref = b["files"].rows()[0]["unit_ref"]
        p1_cite = b.cite(f_ref, page=1, start=0, end=11)
        assert p1_cite.quote == "Clark Dietz"

        b.add_table(
            "notes",
            [{"id": 1, "evidence": p1_cite}],
            key="id",
            types={"evidence": Citation},
        )
        # Subsequent append omits types=, reusing TableEntry["cite_columns"]
        p2_cite = b.cite(f_ref, page=2, start=0, end=11)
        assert p2_cite.quote == "Second page"
        b.add_table("notes", [{"id": 2, "evidence": p2_cite}], key="id", mode="append")
    finally:
        b.close()

    b2 = laceleaf.open(bpath)
    try:
        rows = b2["notes"].order("id").rows()
        assert isinstance(rows[0]["evidence"], Citation)
        assert rows[0]["evidence"].quote == "Clark Dietz"
        assert rows[0]["evidence"].page == 1
        assert isinstance(rows[1]["evidence"], Citation)
        assert rows[1]["evidence"].quote == "Second page"
        assert rows[1]["evidence"].page == 2
        # Custom single declared citation column is followed by chain()
        u_chain = b2.read(f"unit:{rows[0]['unit_ref']}").chain()
        assert len(u_chain) == 2
        assert u_chain[1].found_in == "bill.pdf"
        assert u_chain[1].page == 1
    finally:
        b2.close()


def test_plain_string_ref_column_stays_plain_and_is_never_parent(tmp_path: Path) -> None:
    bpath = tmp_path / "plain.bucket"
    f = tmp_path / "memo.txt"
    f.write_text("Clark Dietz memo text", encoding="utf-8")
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [f])
        f_ref = b["files"].rows()[0]["unit_ref"]
        valid_cite = b.cite(f_ref, start=0, end=11)

        # A plain VARCHAR column named `cite` holding a string ref is NEVER followed by chain()
        # and does NOT carry citations.
        b.add_table("plain_notes", [{"id": 1, "cite": valid_cite.ref}], key="id")
        row = b["plain_notes"].rows()[0]
        assert isinstance(row["cite"], str)
        assert row["cite"] == valid_cite.ref

        u_chain = b.read(f"unit:{row['unit_ref']}").chain()
        assert len(u_chain) == 1
        assert u_chain[0].found_in == "plain_notes"

        # Plain VARCHAR column never registers or carries the citation in `main.citations`
        assert b.sql("SELECT cite FROM citations").rows(resolve_citations=False) == []
    finally:
        b.close()

    # After reopen (clearing in-session _unsaved_cites), the unsaved citation cannot be read
    b2 = laceleaf.open(bpath)
    try:
        with pytest.raises(LaceleafError) as exc2:
            b2.read(valid_cite.ref)
        assert exc2.value.code == "gone"
        assert b2.sql("SELECT cite FROM citations").rows(resolve_citations=False) == []
    finally:
        b2.close()


def test_multiple_carriers_and_last_carrier_deletion_marks_citation_gone(tmp_path: Path) -> None:
    bpath = tmp_path / "carriers.bucket"
    f = tmp_path / "memo.txt"
    f.write_text("Grunloh Construction bid", encoding="utf-8")
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [f])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c = b.cite(f_ref, start=0, end=20)
        assert c.quote == "Grunloh Construction"

        b.add_table(
            "t1",
            [{"id": 1, "cite": c}, {"id": 2, "cite": c}],
            key="id",
            types={"cite": Citation},
        )
        b.add_table(
            "t2",
            [{"id": 10, "cite": c}],
            key="id",
            types={"cite": Citation},
        )
        assert b.read(c.ref).quote == "Grunloh Construction"

        # Delete one row in t1 -> still carried by t1 row 2 and t2 row 10
        b.delete_rows("t1", 1)
        assert b.read(c.ref).quote == "Grunloh Construction"

        # Delete remaining row in t1 -> still carried by t2 row 10
        b.delete_rows("t1", 2)
        assert b.read(c.ref).quote == "Grunloh Construction"

        # Delete last carrier in t2 -> now uncarried and raises `gone`
        b.delete_rows("t2", 10)
        with pytest.raises(LaceleafError) as exc:
            b.read(c.ref)
        assert exc.value.code == "gone"
        assert b.sql("SELECT cite FROM citations").rows() == []
    finally:
        b.close()


def test_closed_and_gc_cross_bucket_table_row_citation_rejected(tmp_path: Path) -> None:
    """Codex #7591: dead weakref on a held table-row citation from closed/GC'd bucket A must fail closed in B."""
    import gc

    def make_foreign_row_cite() -> Citation:
        b_a = laceleaf.open(tmp_path / "bucket_a.bucket", create=True)
        try:
            b_a.add_table("awards", [{"id": 1, "vendor": "Acme", "text": "Awarded"}], key="id")
            ref = b_a["awards"].rows()[0]["unit_ref"]
            return b_a["awards"].row(ref).cite("Awarded", field="text")
        finally:
            b_a.close()

    foreign_cite = make_foreign_row_cite()
    gc.collect()
    assert foreign_cite._bucket is not None and foreign_cite._bucket() is None

    b_b = laceleaf.open(tmp_path / "bucket_b.bucket", create=True)
    try:
        b_b.add_table("awards", [{"id": 1, "vendor": "Park", "text": "Awarded"}], key="id")
        with pytest.raises(LaceleafError) as exc:
            b_b.add_table("decisions", [{"id": 1, "cite": foreign_cite}], key="id", types={"cite": Citation})
        assert exc.value.code == "citation_mismatch"
        assert "decisions" not in b_b.names()
    finally:
        b_b.close()

    # Reopening the SAME bucket A still recognizes its own origin identity and succeeds
    b_a2 = laceleaf.open(tmp_path / "bucket_a.bucket")
    try:
        b_a2.add_table("decisions", [{"id": 1, "cite": foreign_cite}], key="id", types={"cite": Citation})
        saved = b_a2["decisions"].rows()[0]["cite"]
        assert saved.quote == "Awarded"
    finally:
        b_a2.close()


def test_source_file_replacement_invalidates_table_citation(tmp_path: Path) -> None:
    bpath = tmp_path / "replace.bucket"
    f = tmp_path / "awards.csv"
    f.write_text("id,vendor\n1,Euna\n", encoding="utf-8")
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [f])
        c = b.cite(b["files"].rows()[0]["unit_ref"], start=10, end=16)
        assert c.quote == "1,Euna"
        b.add_table("records", [{"id": 1, "cite": c}], key="id", types={"cite": Citation})
        assert b.read(c.ref).quote == "1,Euna"

        # Replace awards.csv with new content -> old citation must raise `gone`
        f.write_text("id,vendor\n1,Questica\n", encoding="utf-8")
        b.add_files("files", [f])
        with pytest.raises(LaceleafError) as exc:
            b.read(c.ref)
        assert exc.value.code == "gone"
    finally:
        b.close()


def test_attached_edition_citation_from_aliased_edition_persisted_in_table(tmp_path: Path) -> None:
    """Codex #7589: attached citation from an alias named differently than its edition digest."""
    remote_dir = tmp_path / "published_remote"
    remote_url = remote_dir.as_uri()
    src_file = tmp_path / "source.txt"
    src_file.write_text("Upstream Contract Award: Euna Solutions", encoding="utf-8")

    # 1. Build and publish upstream bucket with a table-carried citation
    up = laceleaf.open(tmp_path / "upstream.bucket", create=True)
    try:
        up.add_files("files", [src_file])
        f_ref = up["files"].rows()[0]["unit_ref"]
        c = up.cite(f_ref, start=25, end=39)
        assert c.quote == "Euna Solutions"
        up.add_table("awards", [{"id": "CB-124", "cite": c}], key="id", types={"cite": Citation})
        pub = up.publish(remote_url)
        edition_id = pub["edition"]
    finally:
        up.close()

    # 2. Attach under alias "upstream_desk" (distinct from edition digest) and persist in local table
    down_path = tmp_path / "downstream.bucket"
    down = laceleaf.open(down_path, create=True)
    try:
        attached = down.attach("upstream_desk", remote_url)
        assert attached["edition"] == edition_id
        attached_row = down.sql("SELECT id, cite FROM upstream_desk.awards").rows()[0]
        attached_cite = attached_row["cite"]
        assert isinstance(attached_cite, Citation)
        assert attached_cite.ref.startswith(f"edition/{edition_id}/")
        assert attached_cite.quote == "Euna Solutions"

        down.add_table(
            "decisions",
            [{"decision_id": 1, "evidence": attached_cite}],
            key="decision_id",
            types={"evidence": Citation},
        )
        saved_ref = attached_cite.ref
    finally:
        down.close()

    # 3. Reopen downstream bucket and verify attached citation opens and chains with origin preserved
    down2 = laceleaf.open(down_path)
    try:
        ev = down2.read(saved_ref)
        assert ev.ref == saved_ref
        assert ev.found_in == "source.txt"
        assert ev.quote == "Euna Solutions"
        row = down2["decisions"].rows()[0]
        assert isinstance(row["evidence"], Citation)
        assert row["evidence"].quote == "Euna Solutions"

        # Removing the last local carrier makes the attached citation `gone`
        down2.delete_rows("decisions", 1)
        with pytest.raises(LaceleafError) as exc:
            down2.read(saved_ref)
        assert exc.value.code == "gone"
    finally:
        down2.close()


def test_direct_held_row_and_page_cite_persist_and_drop_on_replace_or_delete(tmp_path: Path) -> None:
    """Codex #7590: Relation.row(ref).cite(...) and b.pages(name).row(ref).cite(...) persist into tables."""
    pdf = tmp_path / "minutes.pdf"
    _make_pdf(pdf, ["Page 1: Resolution 2026-04 approved."])
    bpath = tmp_path / "held.bucket"
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [pdf])
        f_ref = b["files"].rows()[0]["unit_ref"]
        p_ref = b.pages("files").rows()[0]["unit_ref"]

        c_file = b["files"].row(f_ref).cite("Resolution 2026-04", page=1)
        c_page = b.pages("files").row(p_ref).cite("approved")
        assert c_file.quote == "Resolution 2026-04"
        assert c_page.quote == "approved"

        b.add_table(
            "items",
            [
                {"id": 1, "note": "Resolution 2026-04 approved", "evidence": c_file},
                {"id": 2, "note": "Secondary confirmation", "evidence": c_page},
            ],
            key="id",
            types={"evidence": Citation},
        )
        r_ref = b["items"].filter("id = 1").rows()[0]["unit_ref"]
        c_row = b["items"].row(r_ref).cite("Resolution 2026-04")
        assert c_row.quote == "Resolution 2026-04"
        b.add_table("reviews", [{"id": 10, "cite": c_row}], key="id", types={"cite": Citation})

        # Chain: review -> items row span -> PDF file span
        chain = b.read(c_row.ref).chain()
        assert len(chain) == 2
        assert chain[0].found_in == "items"
        assert chain[1].found_in == "minutes.pdf"
        assert chain[1].quote == "Resolution 2026-04"

        # Same-session mode="replace" dropping row 2 makes c_page immediately gone
        # (proving _unsaved_cites was cleaned when c_page was saved into `items`)
        b.add_table(
            "items",
            [{"id": 1, "note": "Resolution 2026-04 approved", "evidence": c_file}],
            key="id",
            mode="replace",
        )
        with pytest.raises(LaceleafError) as exc:
            b.read(c_page.ref)
        assert exc.value.code == "gone"
        assert b.read(c_file.ref).quote == "Resolution 2026-04"
    finally:
        b.close()


def test_declared_citation_column_rejects_bogus_refs_and_accepts_valid_refs_and_tool_passthrough(tmp_path: Path) -> None:
    import pyarrow as pa

    src = tmp_path / "memo.txt"
    src.write_text("Vendor: Clark Dietz Inc.", encoding="utf-8")
    bpath = tmp_path / "validate.bucket"
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c = b.cite(f_ref, "Clark Dietz")

        # Initial null Citation column is allowed, followed by appending a real Citation
        b.add_table("claims", [{"id": 1, "label": "placeholder", "evidence": None}], key="id", types={"evidence": Citation})
        b.add_table("claims", [{"id": 2, "label": "verified", "evidence": c}], key="id", mode="append")
        assert b["claims"].filter("id = 2").rows()[0]["evidence"].quote == "Clark Dietz"

        # Bogus raw string ref rejected in dict rows AND in Arrow table input
        with pytest.raises(LaceleafError) as exc1:
            b.add_table("claims", [{"id": 3, "label": "bad", "evidence": "files:99.0#0-5"}], key="id")
        assert exc1.value.code == "citation_mismatch"

        bad_arrow = pa.table({"id": [3], "label": ["bad"], "evidence": ["files:99.0#0-5"]})
        with pytest.raises(LaceleafError) as exc2:
            b.add_table("claims", bad_arrow, key="id")
        assert exc2.value.code == "citation_mismatch"

        # Valid carried citation ref string is accepted in another table
        b.add_table("mirror", [{"id": 1, "cite": c.ref}], key="id", types={"cite": Citation})
        assert b["mirror"].rows()[0]["cite"].quote == "Clark Dietz"

        # Tool running over a citing table sees `evidence` excluded from text fields and can pass it through
        @laceleaf.tool(columns={"label": str})
        def pass_through(row):
            if row["evidence"] is None:
                return []
            return [{"label": row["label"], "cite": row["evidence"]}]

        b.run(pass_through, over="claims", into="passed")
        passed_rows = b["passed"].rows()
        assert len(passed_rows) == 1
        assert isinstance(passed_rows[0]["cite"][0], Citation)
        assert passed_rows[0]["cite"][0].quote == "Clark Dietz"
    finally:
        b.close()


def test_duplicate_citation_across_multiple_appends_dedupes_in_citations_view(tmp_path: Path) -> None:
    """Codex #7603: four separate appends carrying the same Citation register one row in main.citations."""
    src = tmp_path / "memo.txt"
    src.write_text("Contract awarded to Euna Solutions.", encoding="utf-8")
    b = laceleaf.open(tmp_path / "dedupe.bucket", create=True)
    try:
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c = b.cite(f_ref, "Euna Solutions")
        for i in range(1, 5):
            b.add_table(
                "notes",
                [{"id": i, "text": f"note {i}", "cite": c}],
                key="id",
                mode="append",
                types={"cite": Citation} if i == 1 else None,
            )
        b.add_table("other", [{"id": 1, "evidence": c}], key="id", types={"evidence": Citation})
        assert b.sql("SELECT count(*) FROM citations").fetchone() == (1,)
        assert b.sql("SELECT cite FROM citations").rows(resolve_citations=False) == [{"cite": c.ref}]
    finally:
        b.close()


def test_attached_edition_rejects_unpinned_older_edition_and_uncited_unit_ref(tmp_path: Path) -> None:
    """Audit #1: only citations carried by pinned attachments (or local carriers) may be stored."""
    remote_dir = tmp_path / "remote"
    remote_url = remote_dir.as_uri()
    secret = tmp_path / "secret.txt"
    public = tmp_path / "public.txt"
    secret.write_text("Top Secret Contract", encoding="utf-8")
    public.write_text("Public Award Notice", encoding="utf-8")

    up = laceleaf.open(tmp_path / "up.bucket", create=True)
    try:
        up.add_files("files", [secret])
        s_ref = up["files"].rows()[0]["unit_ref"]
        c_secret = up.cite(s_ref, "Top Secret")
        up.add_table("awards", [{"id": 1, "cite": c_secret}], key="id", types={"cite": Citation})
        ed1 = up.publish(remote_url)["edition"]

        # Publish ed2 without secret.txt
        up.add_files("files", [public])
        p_ref = up["files"].filter("file = 'public.txt'").rows()[0]["unit_ref"]
        c_pub = up.cite(p_ref, "Public Award")
        up.add_table("awards", [{"id": 2, "cite": c_pub}], key="id", mode="replace")
        ed2 = up.publish(remote_url)["edition"]
        assert ed2 != ed1
    finally:
        up.close()

    down = laceleaf.open(tmp_path / "down.bucket", create=True)
    try:
        down.attach("up", remote_url)
        # Unpinned older edition ed1 must be refused
        with pytest.raises(LaceleafError) as exc1:
            down.add_table(
                "smuggled",
                [{"id": 1, "cite": f"edition/{ed1}/{c_secret.ref}"}],
                key="id",
                types={"cite": Citation},
            )
        assert exc1.value.code == "citation_mismatch"
        assert "smuggled" not in down.names()

        # Uncited synthetic unit ref inside pinned ed2 must also be refused
        with pytest.raises(LaceleafError) as exc2:
            down.add_table(
                "smuggled_unit",
                [{"id": 1, "cite": f"edition/{ed2}/unit:{p_ref}"}],
                key="id",
                types={"cite": Citation},
            )
        assert exc2.value.code == "citation_mismatch"

        # Pinned carried citation succeeds
        pinned_cite = down.sql("SELECT cite FROM up.awards").rows()[0]["cite"]
        down.add_table("legit", [{"id": 1, "cite": pinned_cite}], key="id", types={"cite": Citation})
        assert down["legit"].rows()[0]["cite"].quote == "Public Award"
    finally:
        down.close()


def test_sql_cite_page_follows_whole_unit_table_citations_and_unit_chain_works_immediately(tmp_path: Path) -> None:
    """Audit #2 & #4: SQL cite_page strips unit: prefix; b.cite(row_ref) populates parent immediately and rejects label/meta."""
    pdf = tmp_path / "agenda.pdf"
    _make_pdf(pdf, ["Page 1 cover", "Page 2 vendor Clark Dietz approved"])
    b = laceleaf.open(tmp_path / "pages.bucket", create=True)
    try:
        b.add_files("files", [pdf])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c_pdf = b.cite(f_ref, "Clark Dietz", page=2)
        b.add_table("awards", [{"id": 1, "vendor": "Clark Dietz", "evidence": c_pdf}], key="id", types={"evidence": Citation})
        a_ref = b["awards"].rows()[0]["unit_ref"]

        # Whole-unit row citation populates parent immediately before save
        c_whole = b.cite(a_ref)
        assert len(c_whole.chain()) == 2
        assert c_whole.page == 2

        # A labelled whole-unit row citation keeps its label under its own ref; the plain one keeps `unit:<ref>`
        assert c_whole.ref == f"unit:{a_ref}"
        c_labelled = b.cite(a_ref, label="primary")
        assert c_labelled.ref.startswith(f"{a_ref}#unit~") and c_labelled.label == "primary"
        assert c_labelled.quote is None and len(c_labelled.chain()) == 2

        b.add_table("decisions", [{"id": 1, "cite": c_whole}], key="id", types={"cite": Citation})
        assert b.sql("SELECT cite_page(cite), cite_page(unit_ref) FROM decisions").fetchone() == (2, 2)
        assert b.sql("SELECT cite_page('unit:files:1p2.0')").fetchone() == (2,)
    finally:
        b.close()


def test_sequence_append_combines_with_declared_citation_column(tmp_path: Path) -> None:
    """Lane A sequence= + Lane B types={col: Citation} compose cleanly on the desk decisions workflow."""
    src = tmp_path / "award.txt"
    src.write_text("Vendor: Euna Solutions $45,000", encoding="utf-8")
    bpath = tmp_path / "desk_seq_cite.bucket"
    b = laceleaf.open(bpath, create=True)
    try:
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c = b.cite(f_ref, "Euna Solutions")

        # Sequence column cannot itself be declared as Citation
        with pytest.raises(LaceleafError) as exc:
            b.add_table(
                "bad_seq",
                [{"note": "x"}],
                key="decision_id",
                sequence="decision_id",
                types={"decision_id": Citation},
            )
        assert exc.value.code == "type_mismatch"
        assert "bad_seq" not in b.names()

        # Sequenced decisions carrying validated Citation objects
        s1 = b.add_table(
            "decisions",
            [{"verdict": "approve", "cite": c}, {"verdict": "verify", "cite": c}],
            key="decision_id",
            mode="append",
            sequence="decision_id",
            types={"cite": Citation},
        ).summary
        assert list(s1.assigned_ids) == [1, 2]
        assert b.sql("SELECT count(*) FROM citations").fetchone() == (1,)

        s2 = b.add_table(
            "decisions",
            [{"verdict": "publish", "cite": c}],
            key="decision_id",
            mode="append",
            sequence="decision_id",
        ).summary
        assert list(s2.assigned_ids) == [3]
        assert b.sql("SELECT count(*) FROM citations").fetchone() == (1,)
    finally:
        b.close()

    b2 = laceleaf.open(bpath)
    try:
        rows = b2["decisions"].order("decision_id").rows()
        assert [r["decision_id"] for r in rows] == [1, 2, 3]
        assert all(isinstance(r["cite"], Citation) and r["cite"].quote == "Euna Solutions" for r in rows)
        chain = b2.read(f"unit:{rows[0]['unit_ref']}").chain()
        assert len(chain) == 2
        assert chain[1].found_in == "award.txt"
    finally:
        b2.close()


def test_table_citations_limit_skips_nulls_and_preserves_filter_order_and_sql(tmp_path: Path) -> None:
    """Codex #7613: citations(limit=1) skips leading NULLs; filter()/order()/sql() preserve declared cite columns."""
    src = tmp_path / "memo.txt"
    src.write_text("Contract awarded to Clark Dietz Inc.", encoding="utf-8")
    b = laceleaf.open(tmp_path / "limit.bucket", create=True)
    try:
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        target = b.cite(f_ref, "Clark Dietz")

        b.add_table(
            "notes",
            [
                {"id": 1, "text": "uncited note", "source": None},
                {"id": 2, "text": "cited note", "source": target},
            ],
            key="id",
            types={"source": Citation},
        )
        b.add_table("plain_notes", [{"id": 1, "cite": target.ref}], key="id")

        notes = b["notes"]
        assert [c.ref for c in notes.citations()] == [target.ref]
        assert [c.ref for c in notes.citations(limit=1)] == [target.ref]
        assert [c.ref for c in notes.filter("id >= 1").citations()] == [target.ref]
        assert [c.ref for c in notes.order("id").citations()] == [target.ref]
        assert [c.ref for c in notes.filter("id >= 1").order("id").citations(limit=1)] == [target.ref]
        assert [c.ref for c in notes.select("unit_ref, id").order("id").citations(limit=1)] == [target.ref]
        assert [c.ref for c in b.sql("SELECT * FROM notes ORDER BY id").citations(limit=1)] == [target.ref]
        assert list(b["plain_notes"].filter("id >= 1").citations()) == []
        assert list(b.sql("SELECT * FROM plain_notes").citations()) == []
    finally:
        b.close()


def test_mixed_table_and_layer_union_citations_preserve_order_and_limit(tmp_path: Path) -> None:
    """Codex #7616: mixed UNION ALL over citing table + layer emits both in input order and respects limit."""
    src = tmp_path / "doc.txt"
    src.write_text("alpha record and beta record", encoding="utf-8")
    b = laceleaf.open(tmp_path / "union.bucket", create=True)
    try:
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        beta = b.cite(f_ref, "beta")
        b.add_table("notes", [{"id": 1, "source": beta}], key="id", types={"source": Citation})

        @laceleaf.tool(columns={"tag": str})
        def find_alpha(file):
            return [{"tag": "a", "cite": file.cite("alpha")}]

        b.run(find_alpha, over="files", into="found")
        alpha_ref = b["found"].citations()[0].ref

        union_rel = b.sql("SELECT unit_ref FROM notes UNION ALL SELECT unit_ref FROM found")
        assert [c.quote for c in union_rel.citations()] == ["beta", "alpha"]
        assert [c.ref for c in union_rel.citations()] == [beta.ref, alpha_ref]
        assert [c.quote for c in union_rel.citations(limit=1)] == ["beta"]

        rev_rel = b.sql("SELECT unit_ref FROM found UNION ALL SELECT unit_ref FROM notes")
        assert [c.quote for c in rev_rel.citations()] == ["alpha", "beta"]
        assert [c.quote for c in rev_rel.citations(limit=1)] == ["alpha"]
    finally:
        b.close()


def test_row_cite_whole_unit_on_ocr_pages(tmp_path: Path) -> None:
    """Whole-row `row.cite()` succeeds on multi-text `ocr_pages` output, matching `b.cite(ref)` and chaining to pages."""
    import laceleaf_tools

    pdf = _make_pdf(
        tmp_path / "invoice.pdf",
        [
            "Invoice 2026-01 issued to Clark Dietz Consulting for bridge inspection.",
            "Page two approval signed by Northstar Water Authority finance office.",
        ],
    )
    b = laceleaf.open(tmp_path / "ocr_whole_row.bucket", create=True)
    try:
        b.add_files("inbox", [pdf])
        b.pages("inbox").run(laceleaf_tools.ocr_pages, into="page_text", strict=True)
        pt_rows = b["page_text"].order("page").rows()
        assert len(pt_rows) == 2 and "text" in pt_rows[0] and "method" in pt_rows[0]

        @laceleaf.tool(columns={"page_num": int})
        def cite_whole_page_row(row: laceleaf.Row) -> dict[str, object]:
            return {"page_num": int(row["page"]), "cite": row.cite()}

        res_row = b["page_text"].run(cite_whole_page_row, into="whole_row_out", strict=True)
        assert res_row.summary.failed == 0 and res_row.summary.with_results == 2
        for idx, (pt, got) in enumerate(zip(pt_rows, b["whole_row_out"].order("page_num").citations(), strict=True), start=1):
            expected = b.cite(pt["unit_ref"])
            assert got == expected and got.ref == f"unit:{pt['unit_ref']}" and got.location == WholeUnit()
            assert got.page == idx and len(got.chain()) == 2 and got.chain()[1].page == idx
        assert b.sql("SELECT page_num, cite_page(cite) FROM whole_row_out ORDER BY page_num").fetchall() == [(1, 1), (2, 2)]

        @laceleaf.tool(columns={"pages": int}, input="selection")
        def summarize_doc(sel: laceleaf.Selection) -> dict[str, object]:
            return {"pages": len(sel), "cite": [r.cite() for r in sel if isinstance(r, laceleaf.Row)]}

        res_sel = b["page_text"].per("file").run(summarize_doc, into="doc_summary", strict=True)
        assert res_sel.summary.failed == 0 and res_sel.summary.with_results == 1
        sel_cites = b["doc_summary"].citations()
        assert [c.ref for c in sel_cites] == [b.cite(pt["unit_ref"]).ref for pt in pt_rows]
        assert all(c.location == WholeUnit() for c in sel_cites) and [c.page for c in sel_cites] == [1, 2]
        assert b.sql("SELECT cite_page(c) FROM (SELECT unnest(cite) AS c FROM doc_summary)").fetchall() == [(1,), (2,)]

        @laceleaf.tool(columns={"page_num": int})
        def cite_decorated(row: laceleaf.Row) -> dict[str, object]:
            return {"page_num": int(row["page"]), "cite": row.cite(label="source", meta={"k": "v"})}

        res_dec = b["page_text"].run(cite_decorated, into="decorated_out", strict=True)
        assert res_dec.summary.failed == 0 and res_dec.summary.with_results == 2
        for idx, (pt, got) in enumerate(zip(pt_rows, b["decorated_out"].order("page_num").citations(), strict=True), start=1):
            expected = b.cite(pt["unit_ref"], label="source", meta={"k": "v"})
            assert got == expected and got.ref.startswith(f"{pt['unit_ref']}#unit~")
            assert got.location == WholeUnit() and got.label == "source" and got.meta == {"k": "v"} and got.page == idx
        assert b.sql("SELECT page_num, cite_page(cite) FROM decorated_out ORDER BY page_num").fetchall() == [(1, 1), (2, 2)]
    finally:
        b.close()


def test_row_cite_whole_unit_preserves_column_errors_and_numeric_tables(tmp_path: Path) -> None:
    """`Relation.row(ref).cite()` matches `b.cite(ref)`, `field=` returns `TextSpan`, and ambiguous quotes/numeric tables still validate."""
    import laceleaf_tools

    pdf = _make_pdf(
        tmp_path / "memo.pdf",
        ["Invoice 2026-01 issued to Clark Dietz Consulting for bridge inspection."],
    )
    b = laceleaf.open(tmp_path / "ocr_preserve.bucket", create=True)
    try:
        b.add_files("inbox", [pdf])
        b.pages("inbox").run(laceleaf_tools.ocr_pages, into="page_text", strict=True)
        pt_row = b["page_text"].rows()[0]
        p1_ref = pt_row["unit_ref"]

        p1_unit = b["page_text"].row(p1_ref)
        assert isinstance(p1_unit, laceleaf.Row)
        for label, meta in ((None, None), ("source", {"k": "v"})):
            held = p1_unit.cite(label=label, meta=meta)
            direct = b.cite(p1_ref, label=label, meta=meta)
            assert held.ref == direct.ref and held.location == WholeUnit()
            assert b.read(held.ref) == direct and b.read(held.ref).page == 1

        @laceleaf.tool(columns={"tag": str})
        def cite_full_text_col(row: laceleaf.Row) -> dict[str, object]:
            return {"tag": "col", "cite": row.cite(field="text")}

        b["page_text"].run(cite_full_text_col, into="col_span_out", strict=True)
        col_cite = b["col_span_out"].citations()[0]
        assert isinstance(col_cite.location, TextSpan)
        assert col_cite.field == "text" and col_cite.quote == pt_row["text"]

        @laceleaf.tool(columns={"tag": str})
        def cite_ambiguous_quote(row: laceleaf.Row) -> dict[str, object]:
            return {"tag": "bad", "cite": row.cite("Clark Dietz")}

        assert b["page_text"].run(cite_ambiguous_quote, into="ambiguous_fail").summary.failed == 1
        amb_status = b.sql("SELECT code, message FROM ambiguous_fail_status").fetchone()
        assert amb_status is not None
        amb_code, amb_msg = amb_status
        assert amb_code == "citation_mismatch" and "'text'" in amb_msg and "'method'" in amb_msg

        with pytest.raises(LaceleafError) as exc_page:
            p1_unit.cite(page=1)
        assert exc_page.value.code == "citation_mismatch"

        b.add_table("amounts", [{"id": 1, "amount": 42}], key="id")
        num_ref = b["amounts"].rows()[0]["unit_ref"]

        @laceleaf.tool(columns={"n": int})
        def cite_numeric_whole(row: laceleaf.Row) -> dict[str, object]:
            return {"n": int(row["amount"]), "cite": row.cite()}

        res_num = b["amounts"].run(cite_numeric_whole, into="num_whole_out", strict=True)
        assert res_num.summary.failed == 0 and res_num.summary.with_results == 1
        num_cite = b["num_whole_out"].citations()[0]
        assert num_cite == b.cite(num_ref) and num_cite.location == WholeUnit()
        num_unit = b["amounts"].row(num_ref)
        assert isinstance(num_unit, laceleaf.Row)
        assert num_unit.cite().ref == b.cite(num_ref).ref

        with pytest.raises(LaceleafError) as exc_num_quote:
            num_unit.cite("42")
        assert exc_num_quote.value.code == "citation_mismatch"

        explicit_num = num_unit.cite("42", field="amount")
        assert isinstance(explicit_num.location, TextSpan)
        assert (explicit_num.field, explicit_num.quote) == ("amount", "42")
    finally:
        b.close()



def test_saved_citation_reads_after_reopen_and_to_records_round_trips(tmp_path: Path) -> None:
    bpath = tmp_path / "reopen.bucket"
    f = tmp_path / "memo.txt"
    f.write_text("The water main broke on Harbor Street.", encoding="utf-8")
    with laceleaf.open(bpath, create=True) as b:
        b.add_files("files", [f])
        c = b.cite(b["files"].rows()[0]["unit_ref"], quote="water main")
        b.add_table("clips", [{"id": 1, "cite": c.ref}], key="id", types={"cite": Citation})
        b.add_table("multi", [{"id": 1, "cites": [c, c.ref]}], key="id", types={"cites": list[Citation]})

    with laceleaf.open(bpath) as b:
        row = b["clips"].rows()[0]
        assert b.read(row["cite"]).quote == "water main"
        assert b.read(c.ref).quote == "water main"   # carried by `clips.cite`, so the bare string reads too
        records = [{k: v for k, v in r.items() if k != "unit_ref"} for r in b["clips"].to_records()]
        assert isinstance(records[0]["cite"], dict) and records[0]["cite"]["ref"] == c.ref
        b.add_table("clips_copy", records, key="id", types={"cite": Citation})
        multi = [{k: v for k, v in r.items() if k != "unit_ref"} for r in b["multi"].to_records()]
        assert all(isinstance(x, dict) for x in multi[0]["cites"])
        b.add_table("multi_copy", multi, key="id", types={"cites": list[Citation]})
        b.delete_rows("clips", 1)
        b.delete_rows("multi", 1)

    with laceleaf.open(bpath) as b:
        assert b.read(b["clips_copy"].rows()[0]["cite"]).quote == "water main"
        assert [x.quote for x in b["multi_copy"].rows()[0]["cites"]] == ["water main", "water main"]
        b.delete_rows("clips_copy", 1)
        b.delete_rows("multi_copy", 1)
        # No citation column holds it any more: the error says how to keep one.
        with pytest.raises(LaceleafError) as exc:
            b.read(c.ref)
        assert exc.value.code == "gone" and "'cite': c}" in str(exc.value)


def _memo_bucket(tmp_path: Path) -> tuple[Path, laceleaf.Bucket, str]:
    bpath = tmp_path / "infer.bucket"
    f = tmp_path / "memo.txt"
    f.write_text("The water main broke on Harbor Street near the pump house.", encoding="utf-8")
    b = laceleaf.open(bpath, create=True)
    b.add_files("files", [f])
    return bpath, b, b["files"].rows()[0]["unit_ref"]


def test_new_table_infers_citation_columns_from_values_and_survives_reopen(tmp_path: Path) -> None:
    bpath, b, unit_ref = _memo_bucket(tmp_path)
    try:
        c = b.cite(unit_ref, quote="water main")
        c2 = b.cite(unit_ref, quote="pump house")
        b.add_table("clips", [{"id": 1, "cite": c}], key="id", mode="append")
        # Row 0 has None/empty values; later rows carry the citations.
        b.add_table(
            "later",
            [{"id": 1, "cite": None, "cites": []}, {"id": 2, "cite": c2, "cites": [c, c2]}],
            key="id",
        )
        b.add_table("refs", [{"id": 1, "cite": c.ref}], key="id")
        assert isinstance(b["refs"].rows()[0]["cite"], str)
    finally:
        b.close()

    b = laceleaf.open(bpath)
    try:
        assert b.read(b["clips"].rows()[0]["cite"]).quote == "water main"
        rows = {r["id"]: r for r in b["later"].rows()}
        assert rows[1]["cite"] is None
        assert rows[2]["cite"].quote == "pump house"
        assert [x.quote for x in rows[2]["cites"]] == ["water main", "pump house"]
        # Later appends without types= keep using the stored citation column.
        b.add_table("clips", [{"id": 2, "cite": b.cite(unit_ref, quote="Harbor Street")}], key="id")
        assert b.read(b["clips"].filter("id = 2").rows()[0]["cite"]).quote == "Harbor Street"
    finally:
        b.close()


def test_inferred_citation_column_rejects_mixed_values_and_existing_plain_columns(tmp_path: Path) -> None:
    _, b, unit_ref = _memo_bucket(tmp_path)
    try:
        c = b.cite(unit_ref, quote="water main")
        with pytest.raises(LaceleafError) as exc:
            b.add_table("mixed", [{"id": 1, "cite": c}, {"id": 2, "cite": "not a citation"}], key="id")
        assert exc.value.code == "type_mismatch"
        with pytest.raises(LaceleafError) as exc:
            b.add_table("mixed_list", [{"id": 1, "cites": [c]}, {"id": 2, "cites": [c, 3]}], key="id")
        assert exc.value.code == "type_mismatch"
        assert "mixed" not in b.names() and "mixed_list" not in b.names()

        # First batch all None: nothing to infer, so types= declares the column.
        b.add_table("empty_first", [{"id": 1, "cite": None}], key="id", types={"cite": Citation})
        b.add_table("empty_first", [{"id": 2, "cite": c}], key="id")
        assert b["empty_first"].filter("id = 2").rows()[0]["cite"].quote == "water main"

        # Existing table with a plain column: unchanged, a Citation object there is refused.
        b.add_table("plain", [{"id": 1, "cite": c.ref}], key="id")
        with pytest.raises(LaceleafError) as exc:
            b.add_table("plain", [{"id": 2, "cite": c}], key="id")
        assert exc.value.code == "invalid_argument"
    finally:
        b.close()


def test_inferred_citation_preserved_by_partial_update_without_key_across_reopen(tmp_path: Path) -> None:
    bpath, b, unit_ref = _memo_bucket(tmp_path)
    try:
        c = b.cite(unit_ref, quote="water main")
        b.add_table("clips", [{"id": 1, "cite": c, "note": "draft"}], key="id", mode="append")
        b.add_table("clips", [{"id": 1, "note": "ok"}], mode="append", partial=True)
    finally:
        b.close()

    with laceleaf.open(bpath) as b2:
        row = b2["clips"].rows()[0]
        assert isinstance(row["cite"], Citation)
        assert row["cite"].ref == c.ref
        assert b2.read(row["cite"]).quote == "water main"
        assert row["note"] == "ok"
