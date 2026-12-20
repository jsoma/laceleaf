"""The process-wide byte-facts cache: one PDF page text extraction per (blob, page), shared across calls and buckets."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.media import blobs

WORDS = [f"w{i:02d}" for i in range(12)]


def _count_extractions(monkeypatch: pytest.MonkeyPatch) -> Counter[tuple[str, int]]:
    reads: Counter[tuple[str, int]] = Counter()
    real = blobs.pdf_page_text

    def counting(path: str, number: int) -> str:
        reads[(Path(path).name, number)] += 1
        return real(path, number)

    monkeypatch.setattr(blobs, "pdf_page_text", counting)
    return reads


@laceleaf.tool(columns={"page": int, "word": int})
def word_rows(f: laceleaf.File) -> list[dict[str, Any]]:
    return [
        {"page": page, "word": i, "cite": f.cite(page=page, start=4 * i, end=4 * i + 3)}
        for page in (1, 2)
        for i in range(len(WORDS))
    ]


def _word_spans(b: laceleaf.Bucket, pdf: Path) -> None:
    b.add_files("bills", [pdf])
    b["bills"].run(word_rows, into="spans", strict=True)


def _forget_byte_facts() -> None:
    """Start the read calls with nothing cached, as a new process would."""
    try:
        from laceleaf.media.byte_facts import BYTE_FACTS
    except ImportError:
        return
    BYTE_FACTS.clear()


def _bill(tmp_path: Path, name: str = "bill.pdf", upper: bool = False) -> Path:
    first = " ".join(w.upper() if upper else w for w in WORDS)
    return make_pdf(tmp_path / name, [first, " ".join(w.upper() for w in WORDS)])


def test_separate_read_calls_extract_each_page_once(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _word_spans(b, _bill(tmp_path))
    _forget_byte_facts()
    reads = _count_extractions(monkeypatch)

    rows = b["spans"].project("page, word, cite").rows()
    cites = list(b["spans"].citations())
    read_back = [b.read(c.ref) for c in cites]
    for c in read_back[:3]:
        c.show()

    assert len(rows) == len(cites) == 2 * len(WORDS)
    assert [c.quote for c in read_back] == [c.quote for c in cites]
    assert reads and set(reads.values()) == {1}, dict(reads)
    assert {page for _, page in reads} == {1, 2}


def test_each_physical_copy_is_extracted_once_per_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Facts are keyed by the file on disk, not by its name: two buckets' copies are two files, each read once."""
    pdf = _bill(tmp_path)
    one = laceleaf.open(tmp_path / "one", create=True)
    two = laceleaf.open(tmp_path / "two", create=True)
    try:
        _word_spans(one, pdf)
        _word_spans(two, pdf)
        _forget_byte_facts()
        reads = _count_extractions(monkeypatch)
        for _ in range(2):
            quotes_one = [c.quote for c in one["spans"].citations()]
            quotes_two = [c.quote for c in two["spans"].citations()]
    finally:
        one.close()
        two.close()
    assert quotes_one == quotes_two
    assert sum(reads.values()) == 4, dict(reads)   # 2 copies x 2 pages, each once


@pytest.mark.parametrize("damaged_first", [True, False])
def test_a_copy_whose_bytes_differ_from_its_name_shares_nothing(tmp_path: Path, damaged_first: bool) -> None:
    """Two buckets hold a blob with the same sha256 name; one copy's bytes were rewritten (w00 -> W00)."""
    pdf = _bill(tmp_path)
    healthy = laceleaf.open(tmp_path / "healthy", create=True)
    damaged = laceleaf.open(tmp_path / "damaged", create=True)
    try:
        _word_spans(healthy, pdf)
        _word_spans(damaged, pdf)
        refs = [c.ref for c in healthy["spans"].citations()]
        _forget_byte_facts()
        (blob,) = (tmp_path / "damaged" / "blobs").rglob("*.pdf")
        blob.write_bytes(_bill(tmp_path, "upper.pdf", upper=True).read_bytes())

        def read_damaged() -> None:
            with pytest.raises(laceleaf.LaceleafError):
                damaged.read(refs[0])

        if damaged_first:
            read_damaged()
        assert [healthy.read(r).quote for r in refs[:2]] == ["w00", "w01"]
        read_damaged()
    finally:
        healthy.close()
        damaged.close()


def _damage(blob: Path, mode: str) -> None:
    if mode == "missing":
        blob.unlink()
    elif mode == "perm":
        blob.chmod(0o000)
    else:
        blob.write_bytes(b"%PDF-1.4 garbage" + b"\x00" * 64)


@pytest.mark.parametrize("mode", ["missing", "corrupt", "perm"])
def test_a_blob_damaged_after_first_use_fails_warm_as_it_does_cold(
    b: laceleaf.Bucket, tmp_path: Path, mode: str
) -> None:
    from laceleaf.media.byte_facts import BYTE_FACTS

    _word_spans(b, _bill(tmp_path))
    ref = b["spans"].citations()[0].ref
    assert b.read(ref).quote == "w00"   # warm: the page text is cached
    (blob,) = (tmp_path / "bucket" / "blobs").rglob("*.pdf")
    try:
        _damage(blob, mode)
        with pytest.raises(Exception) as warm:
            b.read(ref)
        BYTE_FACTS.clear()
        with pytest.raises(Exception) as cold:
            b.read(ref)
    finally:
        if blob.exists():
            blob.chmod(0o644)
    assert (type(warm.value), getattr(warm.value, "code", None)) == (type(cold.value), getattr(cold.value, "code", None))


def test_a_pulled_copy_fetches_then_reuses_the_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = laceleaf.open(tmp_path / "desk", create=True)
    _word_spans(src, _bill(tmp_path))
    url = (tmp_path / "remote").as_uri()
    src.publish(url)
    src.close()
    _forget_byte_facts()
    reads = _count_extractions(monkeypatch)
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        ref = str(copy.sql("SELECT cite FROM spans_evidence ORDER BY cite LIMIT 1").fetchall()[0][0])
        first = copy.read(ref)
        assert not list((tmp_path / "cache" / "blobs").rglob("*.pdf"))   # nothing fetched yet
        assert first.text is not None and first.quote in first.text      # fetched and parsed once
        assert len(list((tmp_path / "cache" / "blobs").rglob("*.pdf"))) == 1
        again = copy.read(ref)
        assert again.text == first.text
        assert [c.quote for c in copy["spans"].citations()][:2] == ["w00", "w01"]
    assert sum(reads.values()) == 2, dict(reads)   # each page parsed once, after the fetch


def test_the_cap_counts_keys_and_per_entry_overhead() -> None:
    """100k distinct keys whose values are empty strings stay near the 1 MB cap."""
    import tracemalloc

    from laceleaf.media.byte_facts import ByteFacts

    tracemalloc.start()
    try:
        facts = ByteFacts(cap_bytes=1 << 20)
        base = tracemalloc.get_traced_memory()[0]
        for i in range(100_000):
            facts.get_or_compute((2049, 1_000_000 + i, 4096, 1_700_000_000_000_000_000 + i, 1, "text", ()), lambda: "")
        held = tracemalloc.get_traced_memory()[0] - base
    finally:
        tracemalloc.stop()
    assert facts.size <= facts.cap_bytes
    assert held < 2 * facts.cap_bytes, f"{held} bytes traced for a {facts.cap_bytes}-byte cap"


def test_a_different_settings_key_misses_the_cache() -> None:
    """OCR-style facts put every result-changing setting (engine, DPI, orientation) in the key."""
    from laceleaf.media.byte_facts import ByteFacts

    facts = ByteFacts(cap_bytes=1 << 20)
    calls: list[tuple[Any, ...]] = []

    def ocr(settings: tuple[Any, ...]) -> str:
        calls.append(settings)
        return f"text at {settings}"

    sha = "ab" * 32
    for settings in [("rapidocr", "1", 200, False), ("rapidocr", "1", 300, False), ("rapidocr", "1", 200, True),
                     ("other", "1", 200, False), ("rapidocr", "1", 200, False)]:
        facts.get_or_compute((sha, 1, "ocr", settings), lambda s=settings: ocr(s))
    assert len(calls) == 4
    assert facts.get_or_compute((sha, 1, "ocr", ("rapidocr", "1", 300, False)), lambda: "x") == (
        "text at ('rapidocr', '1', 300, False)"
    )


def test_the_byte_cap_evicts_least_recently_used_first(monkeypatch: pytest.MonkeyPatch) -> None:
    from laceleaf.media.byte_facts import ByteFacts

    facts = ByteFacts(cap_bytes=3 * 1400)   # three 1000-char values with their keys and per-entry overhead
    computed: list[str] = []

    def value(name: str) -> str:
        computed.append(name)
        return name * 1000

    for name in "abc":
        facts.get_or_compute(name, lambda n=name: value(n))
    facts.get_or_compute("a", lambda: value("a"))          # a is now most recently used
    facts.get_or_compute("d", lambda: value("d"))          # evicts b, the least recently used
    assert facts.size <= facts.cap_bytes
    facts.get_or_compute("a", lambda: value("a"))
    facts.get_or_compute("b", lambda: value("b"))
    assert computed == ["a", "b", "c", "d", "b"]
    facts.get_or_compute("huge", lambda: value("h" * 10))   # bigger than the whole cap: returned, not kept
    assert facts.size <= facts.cap_bytes
    facts.clear()
    assert facts.size == 0

    monkeypatch.setenv("LACELEAF_BYTE_CACHE_MB", "3")
    assert ByteFacts().cap_bytes == 3 << 20


def test_a_second_handle_writing_and_a_replaced_file_still_read_correctly(tmp_path: Path) -> None:
    pdf = _bill(tmp_path)
    reader = laceleaf.open(tmp_path / "desk", create=True)
    try:
        _word_spans(reader, pdf)
        assert [c.quote for c in reader["spans"].citations()][:2] == ["w00", "w01"]

        writer = laceleaf.open(tmp_path / "desk")
        try:
            _bill(tmp_path, upper=True)           # same name, new bytes
            writer.add_files("bills", [pdf])
            writer["bills"].run(word_rows, into="spans", strict=True)
        finally:
            writer.close()

        quotes = [c.quote for c in reader["spans"].citations()]
        assert quotes[:2] == ["W00", "W01"]
        assert all(reader.read(c.ref).quote == c.quote for c in reader["spans"].citations())
    finally:
        reader.close()


def test_weight_samples_large_containers_in_constant_time() -> None:
    import sys
    import time

    from laceleaf.media.byte_facts import _weight
    from laceleaf.units.locations import Box
    from laceleaf.units.pdf_geometry import PageChar

    small = tuple(range(16))
    assert _weight(small) == sys.getsizeof(small) + sum(sys.getsizeof(v) for v in small)

    box = Box(0.1, 0.2, 0.2, 0.3, page=1, width=612.0, height=792.0)
    sample_char = PageChar(0, "A", box, 12.0)
    exact_one = _weight(sample_char)
    large_chars = tuple(PageChar(i, "A", box, 12.0) for i in range(50_000))
    large_dirs = (0,) * 50_000

    t0 = time.perf_counter()
    w_chars = _weight(large_chars)
    w_dirs = _weight(large_dirs)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.05, f"_weight took {elapsed:.3f}s on 50k items; expected O(1)"
    expected_chars = sys.getsizeof(large_chars) + 50_000 * exact_one
    expected_dirs = sys.getsizeof(large_dirs) + 50_000 * sys.getsizeof(0)
    assert abs(w_chars - expected_chars) <= 0.05 * expected_chars
    assert abs(w_dirs - expected_dirs) <= 0.05 * expected_dirs
