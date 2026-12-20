"""`add_files(copy=False)` and `sync_folder(copy=False)` keep originals where they are; a moved or changed original
is refused, never read in place of the bytes its results were made from."""
import os

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.storage.shards import objects


def _page(b, collection, file):
    pages = b.pages(collection)
    ref = next(r["unit_ref"] for r in pages.rows() if r["file"] == file)
    return pages.row(ref)


@laceleaf.tool(columns={"n": int})
def length(page):
    return {"n": len(page.text())}


def test_copy_false_links_originals_instead_of_copying(b, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    a = make_pdf(src / "a.pdf", ["Flock Safety contract 500"])
    b.add_files("docs", [a], root=src, copy=False)
    blob_dir = b.core.root / "blobs"
    links = [p for p in objects(blob_dir) if not p.name.startswith(".")]
    assert len(links) == 1 and links[0].is_symlink() and os.readlink(links[0]) == str(a.resolve())
    page = _page(b, "docs", "a.pdf")
    assert page.text() == "Flock Safety contract 500"
    assert b.read(page.cite("Flock Safety").ref).quote == "Flock Safety"
    assert b.run(length, over=b.pages("docs"), into="lens").summary.processed == 1


def test_the_default_still_copies(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["x"])
    b.add_files("docs", [a], root=tmp_path)
    assert not any(p.is_symlink() for p in objects(b.core.root / "blobs"))


def test_a_changed_original_is_refused_until_it_is_added_again(b, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    a = make_pdf(src / "a.pdf", ["Flock Safety contract 500"])
    other = make_pdf(src / "b.pdf", ["Other memo"])
    b.add_files("docs", [a, other], root=src, copy=False)
    cite = _page(b, "docs", "a.pdf").cite("Flock Safety")
    make_pdf(a, ["Flock Safety contract 900, amended"])

    with pytest.raises(laceleaf.LaceleafError, match="has changed since") as err:
        _page(laceleaf.open(b.core.root), "docs", "a.pdf").text()
    assert err.value.code == "gone"
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.read(cite.ref).page_image()
    assert err.value.code == "gone"
    summary = b.run(length, over=b.pages("docs"), into="lens").summary
    assert (summary.with_results, summary.failed) == (1, 1)
    assert "has changed since" in summary.failures[0][1]

    b.add_files("docs", [a, other], root=src, copy=False)
    assert _page(b, "docs", "a.pdf").text() == "Flock Safety contract 900, amended"


def test_a_moved_original_is_gone(b, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    a = make_pdf(src / "a.pdf", ["memo"])
    b.add_files("docs", [a], root=src, copy=False)
    a.rename(tmp_path / "elsewhere.pdf")
    with pytest.raises(laceleaf.LaceleafError, match="no longer there") as err:
        _page(laceleaf.open(b.core.root), "docs", "a.pdf").text()
    assert err.value.code == "gone"


def test_dropping_and_collecting_never_deletes_an_original(b, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    a = make_pdf(src / "a.pdf", ["first"])
    b.add_files("docs", [a], root=src, copy=False)
    make_pdf(a, ["second version"])
    b.add_files("docs", [a], root=src, copy=False)
    b.drop_files("docs", ["a.pdf"])
    b.gc()
    assert a.read_bytes().startswith(b"%PDF")
    assert not list(objects(b.core.root / "blobs"))


def test_sync_folder_can_keep_originals_in_place(b, tmp_path):
    folder = tmp_path / "drop"
    folder.mkdir()
    make_pdf(folder / "one.pdf", ["one"])
    make_pdf(folder / "two.pdf", ["two"])
    b.sync_folder("docs", folder, copy=False)
    links = [p for p in objects(b.core.root / "blobs") if not p.name.startswith(".")]
    assert len(links) == 2 and all(p.is_symlink() for p in links)
    assert sorted(_page(b, "docs", f).text() for f in ("one.pdf", "two.pdf")) == ["one", "two"]


def test_copy_must_be_a_bool(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["x"])
    with pytest.raises(laceleaf.LaceleafError, match="copy must be True or False"):
        b.add_files("docs", [a], root=tmp_path, copy="no")


def test_a_copied_file_never_depends_on_another_files_original(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["same bytes"])
    twin = tmp_path / "twin.pdf"
    twin.write_bytes(a.read_bytes())
    b.add_files("linked", [a], root=tmp_path, copy=False)
    b.add_files("copied", [twin], root=tmp_path)
    a.unlink()
    assert _page(laceleaf.open(b.core.root), "copied", "twin.pdf").text() == "same bytes"


def test_copy_true_on_an_unchanged_linked_file_makes_a_copy(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["memo"])
    b.add_files("docs", [a], root=tmp_path, copy=False)
    b.add_files("docs", [a], root=tmp_path)
    assert not any(p.is_symlink() for p in objects(b.core.root / "blobs"))
    a.unlink()
    assert _page(laceleaf.open(b.core.root), "docs", "a.pdf").text() == "memo"


def test_a_touched_original_added_again_is_readable(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["memo"])
    b.add_files("docs", [a], root=tmp_path, copy=False)
    st = a.stat()
    os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    with pytest.raises(laceleaf.LaceleafError):
        _page(laceleaf.open(b.core.root), "docs", "a.pdf").text()
    b.add_files("docs", [a], root=tmp_path, copy=False)
    assert _page(laceleaf.open(b.core.root), "docs", "a.pdf").text() == "memo"


def test_a_link_without_its_recorded_stat_is_refused(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["memo"])
    b.add_files("docs", [a], root=tmp_path, copy=False)
    for stat in (b.core.root / "blobs").rglob(".*.stat"):
        stat.unlink()
    with pytest.raises(laceleaf.LaceleafError) as err:
        _page(laceleaf.open(b.core.root), "docs", "a.pdf").text()
    assert err.value.code == "gone"


def test_a_file_renamed_inside_a_synced_folder_stays_readable(b, tmp_path):
    folder = tmp_path / "drop"
    folder.mkdir()
    make_pdf(folder / "a.pdf", ["memo"])
    b.sync_folder("docs", folder, copy=False)
    (folder / "a.pdf").rename(folder / "b.pdf")
    b.sync_folder("docs", folder, copy=False)
    assert _page(laceleaf.open(b.core.root), "docs", "b.pdf").text() == "memo"


@laceleaf.tool(columns={"vendor": "cite"})
def find_vendor(page):
    return {"vendor": page.cite("Flock Safety contract")}


@pytest.mark.parametrize("change", ["delete", "edit"])
def test_saved_results_and_quotes_outlive_the_original(b, tmp_path, change):
    a = make_pdf(tmp_path / "memo.pdf", ["Flock Safety contract 500"])
    b.add_files("docs", [a], root=tmp_path, copy=False)
    b.run(find_vendor, over=b.pages("docs"), into="found")
    if change == "delete":
        a.unlink()
    else:
        make_pdf(a, ["Something else entirely"])

    reopened = laceleaf.open(b.core.root)
    row = reopened["found"].rows()[0]
    cite = reopened.read(row["vendor"])
    assert (cite.quote, row["file"], row["page"]) == ("Flock Safety contract", "memo.pdf", 1)

    @laceleaf.tool(columns={"words": int})
    def words(r):
        return {"words": len(reopened.read(r["vendor"]).quote.split())}

    assert reopened.run(words, over=reopened["found"], into="counts").summary.processed == 1
    assert reopened["counts"].rows()[0]["words"] == 3
    with pytest.raises(laceleaf.LaceleafError) as err:
        cite.page_image()
    assert err.value.code == "gone"


def test_an_image_edited_on_the_same_handle_cannot_be_cited(b, tmp_path):
    from PIL import Image

    png = tmp_path / "scan.png"
    Image.new("RGB", (40, 40)).save(png)
    b.add_files("imgs", [png], root=tmp_path, copy=False)
    ref = b["imgs"].rows()[0]["unit_ref"]
    Image.new("RGB", (80, 80)).save(png)
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.cite(ref, bbox=(0, 0, 10, 10))
    assert err.value.code == "gone"


def test_status_and_chunks_survive_a_missing_text_original(b, tmp_path):
    (tmp_path / "keep.txt").write_text("alpha beta gamma " * 50)
    (tmp_path / "lose.txt").write_text("delta epsilon " * 50)
    b.add_files("notes", [tmp_path / "keep.txt", tmp_path / "lose.txt"], root=tmp_path, copy=False)

    @laceleaf.tool(columns={"n": int})
    def size(chunk):
        return {"n": len(chunk.text)}

    b.run(size, over=b.chunks("notes", chars=200), into="sizes")
    (tmp_path / "lose.txt").unlink()
    reopened = laceleaf.open(b.core.root)
    keep = next(r["unit_ref"] for r in reopened["notes"].rows() if r["file"] == "keep.txt")
    chunk_parents = {r["parent_ref"] for r in reopened.chunks("notes", chars=200).rows()}
    assert chunk_parents == {keep}
    assert {r["file"] for r in reopened["sizes"].rows()} == {"keep.txt", "lose.txt"}
    done = [r for r in reopened.status().rows() if r["layer"] == "sizes" and r["state"] == "done"]
    assert done and all(r["unit_ref"].startswith(keep.rpartition(".")[0] + "~") for r in done)


def test_a_moved_original_added_again_from_its_new_place_is_readable(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["memo"])
    b.add_files("docs", {"a.pdf": a}, copy=False)
    moved = a.rename(tmp_path / "moved.pdf")
    b.add_files("docs", {"a.pdf": moved}, copy=False)
    assert _page(laceleaf.open(b.core.root), "docs", "a.pdf").text() == "memo"



def test_a_citation_path_never_leads_to_changed_bytes(b, tmp_path):
    a = make_pdf(tmp_path / "memo.pdf", ["Flock Safety contract 500"])
    b.add_files("docs", [a], root=tmp_path, copy=False)
    b.run(find_vendor, over=b.pages("docs"), into="found")
    ref = b["found"].rows()[0]["vendor"]
    before = b.read(ref)
    assert before.path is not None
    make_pdf(a, ["A replacement PDF"])

    after = laceleaf.open(b.core.root).read(ref)
    for cite in (before, after):
        assert (cite.quote, cite.file, cite.page) == ("Flock Safety contract", "memo.pdf", 1)
        with pytest.raises(laceleaf.LaceleafError) as err:
            _ = cite.path
        assert err.value.code == "gone"


@pytest.mark.parametrize("together", [True, False])
def test_twin_originals_do_not_share_one_link(b, tmp_path, together):
    first = make_pdf(tmp_path / "first.pdf", ["same bytes"])
    second = tmp_path / "second.pdf"
    second.write_bytes(first.read_bytes())
    if together:
        b.add_files("docs", [first, second], root=tmp_path, copy=False)
    else:
        b.add_files("docs", [first], root=tmp_path, copy=False)
        b.add_files("docs", [second], root=tmp_path, copy=False)
    first.unlink()
    assert _page(laceleaf.open(b.core.root), "docs", "second.pdf").text() == "same bytes"


def test_a_deleted_image_cannot_be_cited(b, tmp_path):
    from PIL import Image

    png = tmp_path / "scan.png"
    Image.new("RGB", (40, 40)).save(png)
    b.add_files("imgs", [png], root=tmp_path, copy=False)
    ref = b["imgs"].rows()[0]["unit_ref"]
    png.unlink()
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.cite(ref, bbox=(0, 0, 10, 10))
    assert err.value.code == "gone"


def test_a_copied_twin_in_the_same_collection_survives_the_linked_original(b, tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["same bytes"])
    twin = tmp_path / "b.pdf"
    twin.write_bytes(a.read_bytes())
    b.add_files("docs", [a], root=tmp_path, copy=False)
    b.add_files("docs", [twin], root=tmp_path)
    a.unlink()
    assert _page(laceleaf.open(b.core.root), "docs", "b.pdf").text() == "same bytes"


@pytest.mark.parametrize("change", ["delete", "edit"])
@pytest.mark.parametrize("copy", [True, False])
def test_a_twin_added_after_the_first_original_changed_is_readable(b, tmp_path, change, copy):
    first = make_pdf(tmp_path / "dup1.pdf", ["same bytes"])
    data = first.read_bytes()
    b.add_files("docs", [first], root=tmp_path, copy=False)
    if change == "delete":
        first.unlink()
    else:
        make_pdf(first, ["edited"])
    second = tmp_path / "dup2.pdf"
    second.write_bytes(data)
    b.add_files("docs", {"dup2.pdf": second}, copy=copy)
    assert _page(laceleaf.open(b.core.root), "docs", "dup2.pdf").text() == "same bytes"


def test_a_cached_page_render_of_a_replaced_original_is_gone_until_rescanned(b, tmp_path):
    folder = tmp_path / "drop"
    folder.mkdir()
    a = make_pdf(folder / "a.pdf", ["Flock Safety contract 500"])
    b.sync_folder("docs", folder, copy=False)
    ref = next(r["unit_ref"] for r in b.pages("docs").rows())
    old = b.render_page(ref)
    assert b.render_page(ref) == old
    make_pdf(a, ["Flock Safety contract 900, amended with more text"])

    with pytest.raises(laceleaf.LaceleafError, match="has changed since") as err:
        b.render_page(ref)
    assert err.value.code == "gone"
    b.sync_folder("docs", folder, copy=False)
    new_ref = next(r["unit_ref"] for r in b.pages("docs").rows())
    new = b.render_page(new_ref)
    assert new != old and new.read_bytes() != old.read_bytes()
