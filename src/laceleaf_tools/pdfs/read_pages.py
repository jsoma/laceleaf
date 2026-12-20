"""Read every PDF page of a collection: embedded text where it is usable, OCR for the pages the gate flags.

`read_pages` runs the `page_text` gate over every page into `<into>_embedded`, then `ocr` reads the flagged
pages into `<into>_ocr`. Views present both as one relation with one row per page.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
import unicodedata
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf import offline as offline_mod
from laceleaf.log import _LEVEL_NAMES, _QUIET_VALUES, ENV_LACELEAF_LOG, get_logger
from laceleaf.pipeline.calls import _MAX_FAILURES, _guard_on_progress
from laceleaf.pipeline.plan import Plan
from laceleaf.pipeline.run import Summary
from laceleaf.schema import lit, q
from laceleaf.sources import splitters as _splitters
from laceleaf.storage.handles import _set_meta

from . import ocr as _ocr
from ._pdf import inspect_page_for_ocr
from .ocr import OcrEngineRef, _engine_label, _ocr_pages_tool, ocr_pages, page_text

__all__ = ["ocr", "read_pages"]

_log = get_logger()

# Same shape as the `lines` column `ocr_pages` writes, so `<into>` has one column type with or without OCR.
_BOX_LIST_SQL = "STRUCT(text VARCHAR, x0 DOUBLE, y0 DOUBLE, x1 DOUBLE, y1 DOUBLE)[]"
_NO_LINES = f"CAST(NULL AS {_BOX_LIST_SQL}) AS lines"
_PROGRESS_LOG_EVERY_S = 5.0
_PROGRESS_BAR_DELAY_S = 2.0
_IMAGES_EMB_SUFFIX = "_images_embedded"
_IMAGES_OCR_SUFFIX = "_images_ocr"


def _image_files_rel(b: laceleaf.Bucket, collection: str | laceleaf.Relation) -> laceleaf.Relation:
    """Narrow `unit_ref`-only relation of standalone image files in `collection` (resolves projected/filtered refs)."""
    return _splitters.image_files(b, collection)


def _is_whole_collection(b: laceleaf.Bucket, collection: str | laceleaf.Relation) -> bool:
    whole = _splitters._whole(collection)
    return whole is not None and b.names().get(whole) == "collection"


def _views(
    into: str,
    *,
    has_images: bool = False,
) -> dict[str, str]:
    emb, ocr_layer = q(f"{into}_embedded"), q(f"{into}_ocr")
    # OCR rows join the gate on the versioned page ref, so a replaced PDF's old OCR drops out at once.
    has_text = "length(trim(o.text)) > 0"
    pdf_into = (
        f"SELECT e.file, e.page, e.text, 'embedded' AS method, {_NO_LINES}, e.words, e.unit_ref, e.input_unit_ref, e.cite, "
        "e.garbled, e.garbled_score "
        f"FROM {emb} e WHERE NOT e.needs_ocr AND NOT EXISTS "
        f"(SELECT 1 FROM {ocr_layer} o WHERE o.input_unit_ref = e.input_unit_ref AND {has_text}) "
        "UNION ALL "
        "SELECT e.file, e.page, o.text, o.method, o.lines, o.words, o.unit_ref, o.input_unit_ref, o.cite, "
        "false AS garbled, CAST(NULL AS DOUBLE) AS garbled_score "
        f"FROM {ocr_layer} o JOIN {emb} e ON e.input_unit_ref = o.input_unit_ref WHERE {has_text}"
    )
    pdf_pending = (
        f"SELECT e.file, e.page, e.input_unit_ref AS unit_ref, e.reason FROM {emb} e "
        f"WHERE e.needs_ocr AND NOT EXISTS (SELECT 1 FROM {ocr_layer} o WHERE o.input_unit_ref = e.input_unit_ref)"
    )
    pdf_coverage = (
        "SELECT count(*) AS pages, "
        "count(*) FILTER (WHERE NOT e.needs_ocr AND NOT coalesce(d.has_text, false)) AS embedded, "
        "count(*) FILTER (WHERE d.has_text OR (e.needs_ocr AND d.input_unit_ref IS NOT NULL)) AS ocr_done, "
        "count(*) FILTER (WHERE e.needs_ocr AND d.input_unit_ref IS NULL) AS pending "
        f"FROM {emb} e LEFT JOIN (SELECT o.input_unit_ref, bool_or({has_text}) AS has_text "
        f"FROM {ocr_layer} o GROUP BY o.input_unit_ref) d ON d.input_unit_ref = e.input_unit_ref"
    )
    if not has_images:
        return {
            # One row per page: its non-empty OCR row if it has one, else its embedded text if the gate passed it.
            into: pdf_into,
            f"{into}_pending": pdf_pending,
            # Each page counts once: `embedded` when served from embedded text, `ocr_done` when it has an OCR row
            # that is served or stands in for a flagged page, `pending` when flagged with no OCR row.
            f"{into}_coverage": pdf_coverage,
        }
    img_emb, img_ocr = q(f"{into}{_IMAGES_EMB_SUFFIX}"), q(f"{into}{_IMAGES_OCR_SUFFIX}")
    img_into = (
        "SELECT e.file, CAST(NULL AS BIGINT) AS page, o.text, o.method, o.lines, o.words, o.unit_ref, o.input_unit_ref, o.cite, "
        "false AS garbled, CAST(NULL AS DOUBLE) AS garbled_score "
        f"FROM {img_ocr} o JOIN {img_emb} e ON e.input_unit_ref = o.input_unit_ref WHERE {has_text}"
    )
    img_pending = (
        f"SELECT e.file, CAST(NULL AS BIGINT) AS page, e.input_unit_ref AS unit_ref, e.reason FROM {img_emb} e "
        f"WHERE e.needs_ocr AND NOT EXISTS (SELECT 1 FROM {img_ocr} o WHERE o.input_unit_ref = e.input_unit_ref)"
    )
    img_coverage = (
        "SELECT count(*) AS pages, "
        "count(*) FILTER (WHERE NOT e.needs_ocr AND NOT coalesce(d.has_text, false)) AS embedded, "
        "count(*) FILTER (WHERE d.has_text OR (e.needs_ocr AND d.input_unit_ref IS NOT NULL)) AS ocr_done, "
        "count(*) FILTER (WHERE e.needs_ocr AND d.input_unit_ref IS NULL) AS pending "
        f"FROM {img_emb} e LEFT JOIN (SELECT o.input_unit_ref, bool_or({has_text}) AS has_text "
        f"FROM {img_ocr} o GROUP BY o.input_unit_ref) d ON d.input_unit_ref = e.input_unit_ref"
    )
    return {
        into: f"{pdf_into} UNION ALL {img_into}",
        f"{into}_pending": f"{pdf_pending} UNION ALL {img_pending}",
        f"{into}_coverage": (
            "SELECT CAST(sum(pages) AS BIGINT) AS pages, CAST(sum(embedded) AS BIGINT) AS embedded, "
            "CAST(sum(ocr_done) AS BIGINT) AS ocr_done, CAST(sum(pending) AS BIGINT) AS pending "
            f"FROM ({pdf_coverage} UNION ALL {img_coverage})"
        ),
    }


def _set_up(
    b: laceleaf.Bucket,
    into: str,
    *,
    save_views: bool,
    has_images: bool | None = None,
) -> None:
    """Create empty `<into>_ocr` (and `<into>_images_ocr` when images exist), and save the three views."""
    names = b.names()
    if f"{into}_ocr" not in names:
        nothing = b[f"{into}_embedded"].filter("false").project("input_unit_ref AS unit_ref")
        b.pages(nothing).run(ocr_pages(force=True), into=f"{into}_ocr")
    img_emb_name = f"{into}{_IMAGES_EMB_SUFFIX}"
    img_ocr_name = f"{into}{_IMAGES_OCR_SUFFIX}"
    include_images = (img_emb_name in names) if has_images is None else has_images
    if include_images and img_ocr_name not in names:
        nothing_img = b.sql("SELECT CAST(NULL AS VARCHAR) AS unit_ref, CAST(NULL AS VARCHAR) AS file WHERE false")
        b.run(ocr_pages(force=True), over=nothing_img, into=img_ocr_name)
    if save_views or any(n not in names for n in (into, f"{into}_pending", f"{into}_coverage")):
        for name, sql in _views(into, has_images=include_images).items():
            b.save_view(name, sql)


def _engine_tool(engine: Any) -> tuple[ConfiguredTool, str]:
    """The forced `ocr_pages` tool for `engine=`, and the engine's `name` or `name:lang` label."""
    if isinstance(engine, ConfiguredTool) and engine.fn is _ocr_pages_tool.fn:
        settings = {k: v for k, v in (engine.settings or {}).items() if k != "force"}
    elif isinstance(engine, OcrEngineRef):
        settings = {"engine": engine}
    elif isinstance(engine, str) and engine.strip():
        litellm = engine.startswith(_ocr.LITELLM_ENGINE_PREFIX)
        name, _, lang = (engine, "", "") if litellm else engine.partition(":")
        settings = {"engine": name, **({"lang": lang} if lang else {})}
    else:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"engine= takes an engine name such as 'rapidocr' or 'rapidocr:ar', an OcrEngineRef, or an "
            f"ocr_pages(...) tool, not {engine!r}",
        )
    tool = ocr_pages(**settings, force=True)
    bound = dict(tool.settings or {})
    return tool, _engine_label(str(bound["engine"]), bound.get("lang"))


def _pages(n: int) -> str:
    return "1 page" if n == 1 else f"{n} pages"




def _selected_ref_col(pages: Any) -> str:
    if not isinstance(pages, laceleaf.Relation):
        raise laceleaf.LaceleafError("invalid_argument", f"pages= takes a relation of pages or files, not {type(pages).__name__}")
    col = "input_unit_ref" if "input_unit_ref" in pages.columns else "unit_ref"
    if col not in pages.columns:
        raise laceleaf.LaceleafError("no_unit_ref", "pages= needs a relation with a unit_ref or input_unit_ref column")
    return col


def _selected_pages(b: laceleaf.Bucket, emb: laceleaf.Relation, pages: Any) -> laceleaf.Relation:
    """The `<into>_embedded` rows of the PDF pages a relation names: rows of pages, of a page layer, or of files."""
    col = _selected_ref_col(pages)
    refs = [r["unit_ref"] for r in b.pages(pages.project(f"{q(col)} AS unit_ref")).project("unit_ref").rows()]
    if not refs:
        return emb.filter("false")
    return emb.filter("input_unit_ref IN (SELECT unnest(?::VARCHAR[]))", params=[refs])


def _selected_images(img_emb: laceleaf.Relation, pages: Any) -> laceleaf.Relation:
    """The `<into>_images_embedded` rows of the standalone image files a relation names."""
    col = _selected_ref_col(pages)
    refs = [
        str(r["unit_ref"])
        for r in pages.project(f"{q(col)} AS unit_ref").distinct().rows()
        if r["unit_ref"] is not None
    ]
    if not refs:
        return img_emb.filter("false")
    return img_emb.filter("input_unit_ref IN (SELECT unnest(?::VARCHAR[]))", params=[refs])


# Scripts RapidOCR's default model does not read, by the first word of their Unicode character names.
_SCRIPT_LANGS: dict[str, tuple[str, str]] = {
    "ARABIC": ("Arabic", "ar"),
    "CYRILLIC": ("Cyrillic", "ru"),
    "DEVANAGARI": ("Devanagari", "hi"),
    "HANGUL": ("Korean", "ko"),
    "THAI": ("Thai", "th"),
    "GREEK": ("Greek", "el"),
    "TAMIL": ("Tamil", "ta"),
    "TELUGU": ("Telugu", "te"),
    "KANNADA": ("Kannada", "kn"),
}
_MIN_SCRIPT_LETTERS = 20


def _script_hint(texts: Iterable[str]) -> tuple[str, str] | None:
    """`(script, lang)` when most letters in `texts` are in a script the default RapidOCR model does not read."""
    scripts: Counter[str] = Counter()
    for text in texts:
        for ch in text:
            if ch.isalpha():
                scripts[unicodedata.name(ch, "UNKNOWN").split(" ", 1)[0]] += 1
    letters = scripts.total()
    if letters < _MIN_SCRIPT_LETTERS:
        return None
    top, count = scripts.most_common(1)[0]
    return _SCRIPT_LANGS[top] if top in _SCRIPT_LANGS and count * 2 > letters else None


def _sibling_texts(b: laceleaf.Bucket, into: str, chosen: laceleaf.Relation) -> list[str]:
    """Embedded text of up to 20 gate-passed pages in the files of the chosen pages: the cheap script signal."""
    files = sorted({r["file"] for r in chosen.project("file").rows()})
    if not files:
        return []
    rows = b.sql(
        f"SELECT substr(text, 1, 2000) FROM {q(f'{into}_embedded')} "
        "WHERE NOT needs_ocr AND file IN (SELECT unnest(?::VARCHAR[])) LIMIT 20", params=[list(files)]
    ).fetchall()
    return [str(t) for (t,) in rows if t]


def _info_silenced() -> bool:
    """True when `LACELEAF_LOG` silences INFO lines (`quiet`, or a level above INFO)."""
    raw = os.environ.get(ENV_LACELEAF_LOG, "").strip().lower()
    return raw in _QUIET_VALUES or _LEVEL_NAMES.get(raw, 0) > 20


def _load_tqdm() -> Any:
    try:
        return importlib.import_module("tqdm").tqdm
    except ImportError:
        return None


class _OcrProgress:
    """`on_progress` for an OCR run: a tqdm bar on stderr after 2 s, else an INFO line about every 5 s."""

    def __init__(
        self,
        total: int,
        on_progress: Callable[[laceleaf.RunProgress], Any] | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._user = on_progress
        self._clock = clock
        self._last_log = clock()
        self._bar: Any = None
        self._log_lines = False
        if total > 0 and not _info_silenced():
            bar = _load_tqdm()
            if bar is not None:
                self._bar = bar(
                    total=total, desc="ocr", unit="page", file=sys.stderr, delay=_PROGRESS_BAR_DELAY_S, leave=False
                )
            else:
                self._log_lines = True

    def __call__(self, p: laceleaf.RunProgress) -> Any:
        if self._bar is not None:
            self._bar.update(max(0, p.done - self._bar.n))
        elif self._log_lines and p.done < p.total:
            now = self._clock()
            if now - self._last_log >= _PROGRESS_LOG_EVERY_S:
                self._last_log = now
                _log.info("ocr: %d/%d pages", p.done, p.total)
        return self._user(p) if self._user is not None else None

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


# `engine="<name>:auto"`: every RapidOCR recognition language, in tie order (default first), and the scripts whose
# letters count for it (first word of the Unicode character name). Only installed models are tried.
_AUTO_LANGS: dict[str | None, frozenset[str]] = {
    None: frozenset({"LATIN"}),
    "en": frozenset({"LATIN"}),
    "latin": frozenset({"LATIN"}),
    "ar": frozenset({"ARABIC"}),
    "cyrillic": frozenset({"CYRILLIC"}),
    "eslav": frozenset({"CYRILLIC"}),
    "devanagari": frozenset({"DEVANAGARI"}),
    "ch": frozenset({"CJK"}),
    "chinese_cht": frozenset({"CJK"}),
    "japan": frozenset({"HIRAGANA", "KATAKANA", "CJK"}),
    "korean": frozenset({"HANGUL"}),
    "el": frozenset({"GREEK"}),
    "th": frozenset({"THAI"}),
    "ta": frozenset({"TAMIL"}),
    "te": frozenset({"TELUGU"}),
    "ka": frozenset({"KANNADA"}),
}
_AUTO_DPI = 200
_AUTO_PER_FILE_LINES = 10  # with more files to choose for than this, per-file lines go to debug
_AUTO_PROGRESS_SECONDS = 5.0
_KEPT = ""  # the remembered choice for a file whose text layer is kept


def _own_letters(text: str, scripts: frozenset[str]) -> int:
    return sum(1 for ch in text if ch.isalpha() and unicodedata.name(ch, "?").split(" ", 1)[0] in scripts)


def _auto_langs(name: str) -> dict[str | None, frozenset[str]]:
    """The models `<name>:auto` tries and the scripts each one's letters count in. For rapidocr: the installed ones
    (as the loader finds them), one per distinct recognition model; a lang that shares another's model (ch, japan
    and en share the default's) adds its scripts to it."""
    if name != "rapidocr":
        return dict(_AUTO_LANGS)
    langs: dict[str | None, frozenset[str]] = {}
    by_model: dict[str, str | None] = {}
    for lang, scripts in _AUTO_LANGS.items():
        model = _ocr.installed_rapidocr_model(lang)
        if model is None:
            continue
        kept = by_model.setdefault(model, lang)
        langs[kept] = langs.get(kept, frozenset()) | scripts
    return langs


def _unread_script(text: str, langs: dict[str | None, frozenset[str]]) -> str | None:
    """The script most of `text`'s letters are in, when none of `langs` reads it (its stored layer is then kept)."""
    scripts: Counter[str] = Counter(unicodedata.name(ch, "?").split(" ", 1)[0] for ch in text if ch.isalpha())
    letters = scripts.total()
    if letters < _MIN_SCRIPT_LETTERS:
        return None
    top, count = scripts.most_common(1)[0]
    covered = frozenset().union(*langs.values())
    return top.title() if count * 2 > letters and top not in covered else None


def _stored_script_lang(text: str, langs: dict[str | None, frozenset[str]]) -> tuple[str | None, str] | None:
    """`(lang, script)` when most of the stored text's letters are in one non-Latin script that one of `langs` reads:
    that script names the model, so no probe is needed. Latin or too little text says nothing (a broken layer often
    shows another script's page as Latin letters), and the caller probes."""
    scripts: Counter[str] = Counter(unicodedata.name(ch, "?").split(" ", 1)[0] for ch in text if ch.isalpha())
    letters = scripts.total()
    if letters < _MIN_SCRIPT_LETTERS:
        return None
    top, count = scripts.most_common(1)[0]
    if top == "LATIN" or count * 2 <= letters:
        return None
    for lang, reads in langs.items():
        if top in reads:
            return lang, top.title()
    return None


def _pick_lang(
    b: laceleaf.Bucket, name: str, langs: dict[str | None, frozenset[str]], sample: laceleaf.Relation, file: str,
    say: Callable[..., None], *, is_image: bool = False,
) -> str | None:
    """OCR the one page or image in `sample` with each of `langs`; the lang whose text has the most letters of its script."""
    ref = sample.rows()[0]["input_unit_ref"]
    if is_image:
        unit = sample.project("input_unit_ref AS unit_ref").row(ref)
        assert isinstance(unit, laceleaf.File)
        probe_image = unit.image()
    else:
        page = b.pages(sample.project("input_unit_ref AS unit_ref")).row(ref)
        assert isinstance(page, laceleaf.Page)
        prep = inspect_page_for_ocr(page.path, page.number, dpi=_AUTO_DPI, force=True)
        probe_image = prep.image
    entry = _ocr._REGISTRY.get(name)
    scores: list[tuple[int, str | None]] = []
    say("ocr: %s: trying %d models on one page (each model loads once, a few seconds each)", file, len(langs))
    for lang, scripts in langs.items():
        try:
            lines = _ocr._engine_runner(entry, lang=lang, cpu_threads=None)(probe_image, 0) if probe_image else []
        except laceleaf.LaceleafError:
            continue  # a model the loader refuses (offline with no local copy): not a candidate
        scores.append((_own_letters(" ".join(ln["text"] for ln in lines), scripts), lang))
    ranked = sorted(scores, key=lambda s: -s[0])  # stable: ties keep the default-first order
    best, lang = ranked[0] if ranked else (0, None)
    if best == 0:
        say("ocr: %s -> %s (no letters from any model)", file, name)
        return None
    runner_up = ranked[1][0] if len(ranked) > 1 else 0
    say("ocr: %s -> %s (%d vs %d letters)", file, _engine_label(name, lang), best, runner_up)
    return lang


def _file_ids(b: laceleaf.Bucket, collection: str | laceleaf.Relation, by_file: dict[str, list[str]]) -> dict[str, str]:
    """Each file's content identity: its `sha256` in the collection, else its page/file refs (versioned)."""
    ids = {f: "|".join(sorted(refs)) for f, refs in by_file.items()}
    if isinstance(collection, laceleaf.Relation):
        rel: laceleaf.Relation | None = collection
    else:
        rel = b[collection] if collection in b.names() else None
    if rel is not None and "sha256" in rel.columns and "file" in rel.columns:
        chosen = rel.filter("file IN (SELECT unnest(?::VARCHAR[]))", params=[list(by_file)])
        ids.update({r["file"]: r["sha256"] for r in chosen.project("file, sha256").rows()
                    if r["sha256"]})
    return ids


def _auto_default_pages(emb: laceleaf.Relation) -> laceleaf.Relation:
    """Scans, and every page of a file with a garbled page (a bad font or encoding is the file's, not one page's)."""
    bad = [r["file"] for r in emb.filter("garbled").project("file").distinct().rows()]
    if not bad:
        return emb.filter("needs_ocr")
    return emb.filter("needs_ocr OR file IN (SELECT unnest(?::VARCHAR[]))", params=[bad])


def _auto_choice(
    b: laceleaf.Bucket, name: str, langs: dict[str | None, frozenset[str]], emb: laceleaf.Relation, file: str,
    sample_ref: str, text: str, say: Callable[..., None], *, is_image: bool = False,
) -> str:
    """The engine label for one file, or `_KEPT`: by its stored text's script when that decides, else by a probe."""
    if (script := _unread_script(text, langs)) is not None:
        say("ocr: %s -> kept its text layer (%s; no installed OCR model reads it)", file, script)
        return _KEPT
    if (stored := _stored_script_lang(text, langs)) is not None:
        choice = _engine_label(name, stored[0])
        say("ocr: %s -> %s (its stored text is mostly %s)", file, choice, stored[1])
        return choice
    sample = emb.filter(f"input_unit_ref = {lit(sample_ref)}")
    return _engine_label(name, _pick_lang(b, name, langs, sample, file, say, is_image=is_image))


def _select_units(
    b: laceleaf.Bucket,
    collection: str | laceleaf.Relation,
    emb: laceleaf.Relation,
    img_emb: laceleaf.Relation | None,
    pages: laceleaf.Relation | None,
    *,
    default_filter: Callable[[laceleaf.Relation], laceleaf.Relation],
) -> tuple[laceleaf.Relation, laceleaf.Relation | None]:
    """Single selection resolver for both PDF and image layers across `ocr()` and `:auto`."""
    if pages is not None:
        return _selected_pages(b, emb, pages), (None if img_emb is None else _selected_images(img_emb, pages))
    whole = _is_whole_collection(b, collection)
    pdf_base = default_filter(emb)
    chosen_pdf = pdf_base if whole else _selected_pages(b, pdf_base, b.pages(collection))
    if img_emb is None:
        return chosen_pdf, None
    img_base = default_filter(img_emb)
    chosen_img = img_base if whole else _selected_images(img_base, _image_files_rel(b, collection))
    return chosen_pdf, chosen_img


def _collect_auto_samples(
    b: laceleaf.Bucket,
    collection: str | laceleaf.Relation,
    emb: laceleaf.Relation,
    img_emb: laceleaf.Relation | None,
    pages: laceleaf.Relation | None,
) -> tuple[dict[str, list[str]], dict[str, str], dict[str, bool]]:
    chosen_pdf, chosen_img = _select_units(b, collection, emb, img_emb, pages, default_filter=_auto_default_pages)
    by_file: dict[str, list[str]] = {}
    sample_text: dict[str, str] = {}
    sample_is_image: dict[str, bool] = {}
    for r in chosen_pdf.order("file, char_count DESC, page").project("file, input_unit_ref, text").rows():
        by_file.setdefault(r["file"], []).append(r["input_unit_ref"])
        sample_text.setdefault(r["file"], r["text"] or "")
        sample_is_image.setdefault(r["file"], False)
    if chosen_img is not None:
        for r in chosen_img.order("file, char_count DESC").project("file, input_unit_ref, text").rows():
            by_file.setdefault(r["file"], []).append(r["input_unit_ref"])
            sample_text.setdefault(r["file"], r["text"] or "")
            sample_is_image.setdefault(r["file"], True)
    return by_file, sample_text, sample_is_image


def _auto_group_rel(
    b: laceleaf.Bucket, into: str, emb: laceleaf.Relation, img_emb_name: str | None, refs: list[str],
) -> laceleaf.Relation:
    ref_list = "SELECT unnest($1::VARCHAR[])"
    if img_emb_name is not None:
        return b.sql(
            f"SELECT input_unit_ref FROM {q(f'{into}_embedded')} WHERE input_unit_ref IN ({ref_list}) "
            f"UNION ALL "
            f"SELECT input_unit_ref FROM {q(img_emb_name)} WHERE input_unit_ref IN ({ref_list})",
            params=[refs],
        )
    return emb.filter(f"input_unit_ref IN ({ref_list})", params=[refs])


def _summarize(rel: laceleaf.Relation, summary: Summary) -> laceleaf.Relation:
    _set_meta(rel).summary = summary
    return rel


def _add_pass(total: Summary, part: Summary) -> None:
    for key in ("processed", "with_results", "nothing_found", "failed", "reused", "waiting", "removed",
                "dropped", "reused_from_preview"):
        setattr(total, key, getattr(total, key) + getattr(part, key))
    total.failures.extend(part.failures[:_MAX_FAILURES - len(total.failures)])
    total.notices.extend(part.notices)
    total.stop_reason = part.stop_reason if part.stopped else total.stop_reason
    total.cost_limit_reached |= part.cost_limit_reached
    if part.cost is not None:
        total.cost = (total.cost or 0) + part.cost
    for reason, count in part.rerun.items():
        total.rerun[reason] = total.rerun.get(reason, 0) + count
    for model, usage in part.usage.items():
        counts = total.usage.setdefault(model, {})
        for key, value in usage.items():
            counts[key] = counts.get(key, 0) + value


def _ocr_auto(
    b: laceleaf.Bucket, collection: str | laceleaf.Relation, name: str, *, into: str, pages: laceleaf.Relation | None,
    reuse: bool, parallel: int | None, on_progress: Callable[[laceleaf.RunProgress], Any] | None,
) -> laceleaf.Relation:
    """`engine="<name>:auto"`: per file, pick a model on one sample page (remembered in `<into>_auto` by the file's
    content and the installed models), then OCR the file's pages with it. Rows from another engine (such as
    read_pages' default-model rows) are replaced; pages already read with the chosen engine are reused."""
    entry = _ocr._REGISTRY.get(name)
    if "lang" not in entry.options:
        raise laceleaf.LaceleafError("invalid_argument", f"engine={name + ':auto'!r} needs an OCR engine that takes lang=")
    emb = b[f"{into}_embedded"]
    img_emb_name = f"{into}{_IMAGES_EMB_SUFFIX}" if f"{into}{_IMAGES_EMB_SUFFIX}" in b.names() else None
    img_emb = b[img_emb_name] if img_emb_name is not None else None
    by_file, sample_text, sample_is_image = _collect_auto_samples(b, collection, emb, img_emb, pages)
    total = Summary(into)
    if not by_file:
        return _summarize(b[into], total)
    memory_name = f"{into}_auto"
    with offline_mod.offline_scope(b.offline, models_dir=b.models_dir):
        langs = _auto_langs(name)
        models = ",".join(_engine_label(name, lang) for lang in langs)
        ids = _file_ids(b, collection, by_file)
        remembered: dict[str, str] = {}
        if reuse and memory_name in b.names():
            rows = b[memory_name].filter(f"engine = {lit(name)} AND models = {lit(models)}").rows()
            remembered = {r["file_id"]: r["choice"] for r in rows}
        new: list[dict[str, str]] = []
        by_label: dict[str, list[str]] = {}
        todo = sum(1 for file in by_file if ids[file] not in remembered)
        _log.info(
            "ocr: %s:auto on %d files, %d pages; choosing a model for %d of them, then reading (keep it running)",
            name, len(by_file), sum(len(refs) for refs in by_file.values()), todo,
        )
        quiet = todo > _AUTO_PER_FILE_LINES
        say = _log.debug if quiet else _log.info
        done, last = 0, time.monotonic()
        for file, refs in by_file.items():
            choice = remembered.get(ids[file])
            if choice is None:
                is_img = sample_is_image[file]
                sample_emb = img_emb if is_img and img_emb is not None else emb
                choice = _auto_choice(b, name, langs, sample_emb, file, refs[0], sample_text[file], say, is_image=is_img)
                done += 1
                if quiet and time.monotonic() - last >= _AUTO_PROGRESS_SECONDS:
                    _log.info("ocr: chose a model for %d/%d files", done, todo)
                    last = time.monotonic()
                remembered[ids[file]] = choice
                new.append({"file_id": ids[file], "engine": name, "models": models, "choice": choice, "file": file})
            if choice != _KEPT:
                by_label.setdefault(choice, []).extend(refs)
    if new:
        b.add_table(memory_name, new, key=["file_id", "engine", "models"])
        if quiet:
            counts = Counter("text layer kept" if n["choice"] == _KEPT else n["choice"] for n in new)
            _log.info("ocr: models chosen: %s", ", ".join(f"{label} for {n} files" for label, n in counts.most_common()))
    for label, refs in by_label.items():
        group = _auto_group_rel(b, into, emb, img_emb_name, refs)
        result = ocr(b, collection, into=into, engine=label, pages=group, reuse=reuse, parallel=parallel, on_progress=on_progress)
        _add_pass(total, result.summary)
        if total.stopped:
            break
    return _summarize(b[into], total)


def _image_ocr_plan(
    b: laceleaf.Bucket,
    collection: str | laceleaf.Relation,
    into: str,
    tool: ConfiguredTool,
    chosen_img: laceleaf.Relation | None,
    *,
    reuse: bool,
) -> tuple[laceleaf.Relation | None, Plan | None]:
    if chosen_img is None:
        return None, None
    img_refs = [
        str(r["input_unit_ref"])
        for r in chosen_img.project("input_unit_ref").distinct().rows()
        if r["input_unit_ref"] is not None
    ]
    col_imgs = _image_files_rel(b, collection)
    img_over = (
        col_imgs.filter("unit_ref IN (SELECT unnest(?::VARCHAR[]))", params=[img_refs])
        if img_refs
        else col_imgs.filter("false")
    )
    img_plan = b.plan(tool, over=img_over, into=f"{into}{_IMAGES_OCR_SUFFIX}", reuse=reuse)
    assert isinstance(img_plan, Plan)
    return img_over, img_plan


def _run_ocr_passes(
    b: laceleaf.Bucket,
    tool: ConfiguredTool,
    passes: Sequence[tuple[laceleaf.Relation, str]],
    *,
    reuse: bool,
    parallel: int | None,
    report: _OcrProgress,
    into: str,
) -> Summary:
    total = Summary(into)
    for over, target in passes:
        summary = b.run(tool, over=over, into=target, reuse=reuse, parallel=parallel, on_progress=report).summary
        _add_pass(total, summary)
        if total.stopped:
            break
    return total


def ocr(
    b: laceleaf.Bucket,
    collection: str | laceleaf.Relation = "files",
    *,
    into: str = "page_text",
    engine: str | OcrEngineRef | ConfiguredTool = "rapidocr",
    pages: laceleaf.Relation | None = None,
    reuse: bool = True,
    parallel: int | None = None,
    on_progress: Callable[[laceleaf.RunProgress], Any] | None = None,
) -> laceleaf.Relation:
    """OCR pages that `read_pages` read, so `b[into]` serves their OCR text; returns `b[into]`.

        laceleaf_tools.ocr(b, "files")                          # every page the gate flagged
        laceleaf_tools.ocr(b, "files", engine="rapidocr:ar")    # Arabic model; replaces other engines' rows
        laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")  # scans and files with garbled text, in each file's script
        laceleaf_tools.ocr(b, "files", pages=b["files"].filter("file = 'scan.pdf'"))   # these pages, even with text
        laceleaf_tools.ocr(b, "files", pages=b["page_text"].filter("garbled"))         # pages whose letters look garbled

    `"rapidocr:auto"` with no `pages=` re-reads scanned pages and every page of a file that has a garbled page. It
    takes each file's model from the script of its stored text when that is not Latin; otherwise it OCRs one page of
    the file (the one with the most stored text, else the first) with every
    installed RapidOCR language model (no download), keeps the model whose text has the most letters in its own
    script (Arabic, Cyrillic, Devanagari, Greek, Thai, Han, Hangul, kana, Latin, ...), logs
    `ocr: <file> -> rapidocr:<lang> (<n> vs <runner-up> letters)`, and OCRs the file's pages with it, replacing
    rows from other engines such as `read_pages`' default-model OCR; `method` names the chosen model. A file with no
    letters from any model gets the default. A file whose stored text is mostly in a script no installed model
    reads (Bengali, Hebrew, ...) keeps it. The choice per file is kept in table `<into>_auto`, keyed by the file's
    content and the installed models, so a rerun with `reuse=True` neither probes nor OCRs again.

    `engine` is an engine name, `name:lang`, an `OcrEngineRef`, or an `ocr_pages(...)` tool. Supported RapidOCR
    engine shortcuts: `"rapidocr"` (default Chinese/Japanese/English/Latin multi-script model), `"rapidocr:ar"`
    (`arabic`, `fa`/`persian`), `"rapidocr:ch"` (`zh`), `"rapidocr:chinese_cht"` (`zh-tw`/`zh-hk`),
    `"rapidocr:cyrillic"` (`ru`, `uk`, `bg`, `sr`, `be`, `kk`), `"rapidocr:eslav"`, `"rapidocr:devanagari"` (`hi`,
    `mr`, `ne`, `sa`), `"rapidocr:el"` (`greek`), `"rapidocr:en"`, `"rapidocr:latin"` (`fr`, `de`, `es`, `pt`,
    `it`, `nl`, `pl`, `tr`, `vi`, `id`), `"rapidocr:japan"` (`ja`), `"rapidocr:ka"` (`kn`/Kannada),
    `"rapidocr:korean"` (`ko`), `"rapidocr:ta"` (Tamil), `"rapidocr:te"` (Telugu), and `"rapidocr:th"` (Thai).
    Each page keeps one OCR row: pages done with the same settings are skipped (`reuse=False` redoes them), and a
    different engine, lang or engine version replaces the row. `pages=` takes any relation of pages or files
    (`b[into]`, `b[f"{into}_pending"]`, a filtered `b["files"]`, a search result) and OCRs exactly those pages.

    In a web app, run it in a thread with its own handle, and raise `laceleaf.Stop` from `on_progress` to stop
    (`stop` is a `threading.Event`; start with `threading.Thread(target=work, args=(path, stop)).start()`):

        def work(path, stop):
            def check(_progress):
                if stop.is_set(): raise laceleaf.Stop("cancelled")
            with laceleaf.open(path) as b: laceleaf_tools.ocr(b, on_progress=check)
    """
    auto = (
        isinstance(engine, str)
        and engine.strip().endswith(":auto")
        and not engine.strip().startswith(_ocr.LITELLM_ENGINE_PREFIX)
    )
    tool, label = (None, "") if auto else _engine_tool(engine)
    guarded_progress = _guard_on_progress(on_progress)
    reuse_saved = bool(reuse)
    emb_name, target = f"{into}_embedded", f"{into}_ocr"
    if emb_name not in b.names():
        raise laceleaf.LaceleafError(
            "unknown_name", f'{emb_name!r} does not exist yet; call laceleaf_tools.read_pages(b, "{collection}") first'
        )
    _set_up(b, into, save_views=False)
    if auto:
        assert isinstance(engine, str)
        name = engine.strip().rpartition(":")[0]
        return _ocr_auto(
            b,
            collection,
            name,
            into=into,
            pages=pages,
            reuse=reuse_saved,
            parallel=parallel,
            on_progress=guarded_progress,
        )
    assert tool is not None
    emb = b[emb_name]
    img_emb_name = f"{into}{_IMAGES_EMB_SUFFIX}"
    img_emb = b[img_emb_name] if img_emb_name in b.names() else None
    chosen, chosen_img = _select_units(
        b, collection, emb, img_emb, pages, default_filter=lambda rel: rel.filter("needs_ocr"),
    )
    over = b.pages(chosen.project("input_unit_ref AS unit_ref"))
    plan = b.plan(tool, over=over, into=target, reuse=reuse_saved)
    assert isinstance(plan, Plan)

    img_over, img_plan = _image_ocr_plan(b, collection, into, tool, chosen_img, reuse=reuse_saved)
    to_run = plan.to_run + (img_plan.to_run if img_plan is not None else 0)
    if to_run:
        _log.info("ocr: %s with %s", _pages(to_run), label)
        hint = _script_hint(_sibling_texts(b, into, chosen)) if label == "rapidocr" and plan.to_run else None
        if hint is not None:
            warnings.warn(
                f"ocr: other pages of these files are mostly {hint[0]} text, which the default rapidocr model "
                f'does not read; pass engine="rapidocr:{hint[1]}"',
                UserWarning,
                stacklevel=2,
            )
    pdf_total = plan.to_run + plan.reused
    img_total = (img_plan.to_run + img_plan.reused) if img_plan is not None else 0
    passes: list[tuple[laceleaf.Relation, str]] = []
    if pdf_total > 0 or img_total == 0:
        passes.append((over, target))
    if img_over is not None and img_total > 0:
        passes.append((img_over, f"{into}{_IMAGES_OCR_SUFFIX}"))
    report = _OcrProgress(to_run, guarded_progress)
    started = time.monotonic()
    try:
        summary = _run_ocr_passes(
            b, tool, passes, reuse=reuse_saved, parallel=parallel, report=report, into=into,
        )
    finally:
        report.close()
    processed, failed, failures = summary.processed, summary.failed, summary.failures
    if processed:
        _log.info(
            "ocr: %s in %.1f s (%d read, %d failed)",
            _pages(processed), time.monotonic() - started, summary.with_results + summary.nothing_found, failed,
        )
        if 0 < failed < processed:
            ref, msg = failures[0] if failures else (None, "")
            head = msg.strip().splitlines()[0] if msg.strip() else msg
            warnings.warn(
                f"ocr: {failed} of {processed} pages failed; first failure ({ref}): {head}. "
                "b.errors() lists them.",
                UserWarning,
                stacklevel=2,
            )
    if pages is None:
        _log_garbled(b, collection, into, who="ocr", still=True)  # this call read scans only; say what it left
    return _summarize(b[into], summary)


_ocr_fn = ocr   # `read_pages` takes a parameter named `ocr`


def read_pages(
    b: laceleaf.Bucket,
    collection: str | laceleaf.Relation = "files",
    *,
    into: str = "page_text",
    ocr: str | OcrEngineRef | ConfiguredTool | None = "rapidocr",
    parallel: int | None = None,
    on_progress: Callable[[laceleaf.RunProgress], Any] | None = None,
) -> laceleaf.Relation:
    """Read the text of every PDF page and standalone image file in `collection` and save views over it; returns `b[into]`.

    Runs `page_text()` over all PDF pages into `<into>_embedded` (and over standalone image files such as PNG/JPG
    or `video_frames` outputs into `<into>_images_embedded` when present; `b.pages()` remains PDF-only), then
    `laceleaf_tools.ocr(b, collection, engine=ocr)` over the pages and images the gate flags. `ocr=None` reads only
    embedded text and flags scans/images; call `laceleaf_tools.ocr` later to OCR. Saves three views:

    - `<into>`: `file, page, text, method, lines, words, unit_ref, input_unit_ref, cite, garbled, garbled_score`, one row
      per page or image with usable text (`page` is NULL for standalone images; `method` is `embedded`, `ocr:<engine>`
      or `ocr:<engine>:<lang>`). `garbled` flags embedded letters that look wrong for their script (`garbled_score`
      over 1.5); those pages keep their text and are counted in one INFO line.
    - `<into>_pending`: flagged pages and images with no OCR row. `unit_ref` is the PDF page ref or image file ref.
    - `<into>_coverage`: one row of `pages, embedded, ocr_done, pending`.

    Calling it again reruns only new or changed pages. A narrowed `collection` (`b["files"].filter("file = 'x.pdf'")`)
    reads and returns only those files; the saved views keep every page read so far. `read_pages` already OCRs scanned pages by default; do not
    follow it unconditionally with `laceleaf_tools.ocr(..., engine="rapidocr:auto")` (which re-OCRs scans under a
    different engine name) unless garbled or non-Latin pages are flagged. `on_progress(p)` receives
    `laceleaf.RunProgress` (`.layer`, `.done`, `.total`, `.failed`, `.reused`, `.elapsed_s`, `.to_dict()`), emitted
    separately for the embedded-text pass (`<into>_embedded`) and the OCR pass (`<into>_ocr`).

    A page with a text layer is not OCRed even when that layer is wrong (mojibake, or Latin letters on an Arabic
    page). `garbled` is an advisory check of each embedded page's letters against typical text in its script:
    `garbled_score` is 0 for typical text and over 1.5 when flagged, and NULL on OCRed pages, pages with under 50
    letters, and scripts the check has no model for (Tamil, Gujarati, Khmer, ...). It catches legacy-font and
    misdecoded layers and junk Latin OCR over other scripts; it misses a few wrong accents in mostly-right text, and
    plausible text in the wrong language. Show the flagged pages and the borderline ones, compare their text with
    the page, and OCR the ones that are wrong:

        for r in b["page_text"].filter("garbled_score > 1").order("garbled_score DESC").rows():
            print(r["file"], r["page"], r["garbled"], r["garbled_score"], r["text"][:200])
        laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")    # scans + files with a garbled page, in their script

    To check a file the score does not flag, print its stored text and compare it with the page; when it is wrong,
    OCR the file with its language:

        for r in b["page_text"].filter("file = ?", params=["law.pdf"]).order("page").rows():
            print(r["page"], r["method"], r["text"][:200])
        laceleaf_tools.ocr(b, "files", engine="rapidocr:ar", pages=b["files"].filter("file = ?", params=["law.pdf"]))

    When you don't know the language: `engine="rapidocr:auto"`. `help(laceleaf_tools.ocr)` lists the language engines
    (`rapidocr:devanagari`, `rapidocr:cyrillic`, ...).
    """
    guarded_progress = _guard_on_progress(on_progress)
    whole = _is_whole_collection(b, collection)
    pdf_over = b.pages(collection)
    pdf_refs = None if whole else [str(r["unit_ref"]) for r in pdf_over.project("unit_ref").rows() if r["unit_ref"] is not None]
    summary = Summary(into)
    _add_pass(summary, b.run(page_text(), over=pdf_over, into=f"{into}_embedded", parallel=parallel, on_progress=guarded_progress).summary)
    img_emb_name = f"{into}{_IMAGES_EMB_SUFFIX}"
    img_rel = _image_files_rel(b, collection)
    img_refs = [str(r["unit_ref"]) for r in img_rel.rows() if r["unit_ref"] is not None]
    if img_refs and not summary.stopped:
        _add_pass(summary, b.run(page_text(), over=img_rel, into=img_emb_name, parallel=parallel, on_progress=guarded_progress).summary)
    # The saved views always cover every page read so far; a narrowed call only chooses what to read and what to return.
    _set_up(b, into, save_views=True, has_images=img_emb_name in b.names())

    def _result() -> laceleaf.Relation:
        rel = b[into]
        if not whole:
            rel = rel.filter("list_contains(?, input_unit_ref)", params=[(pdf_refs or []) + img_refs])
        return _summarize(rel, summary)

    if summary.stopped:
        return _result()
    if ocr is not None:
        _add_pass(summary, _ocr_fn(b, collection, into=into, engine=ocr, parallel=parallel, on_progress=guarded_progress).summary)
        return _result()  # ocr() says which garbled pages it left
    row = b.sql(f"SELECT pending, pages FROM {q(f'{into}_coverage')}").fetchone()
    flagged, total = (int(row[0]), int(row[1])) if row is not None and row[0] is not None else (0, 0)
    if flagged and whole:
        into_arg = "" if into == "page_text" else f', into="{into}"'
        _log.info(
            'read_pages: %d of %d pages have no usable text; laceleaf_tools.ocr(b, "%s"%s) reads them',
            flagged, total, collection, into_arg,
        )
    elif flagged:
        _log.info("read_pages: %d of %d pages in %s have no usable text", flagged, total, into)
    _log_garbled(b, collection, into)
    return _result()


def _log_garbled(
    b: laceleaf.Bucket, collection: str | laceleaf.Relation, into: str, *, who: str = "read_pages", still: bool = False,
) -> None:
    """One INFO line when pages served from embedded text may be garbled; the user decides whether to OCR them."""
    row = b.sql(f"SELECT count(*) FROM {q(into)} WHERE garbled").fetchone()
    garbled = row[0] if row is not None else 0
    if garbled:
        into_arg = "" if into == "page_text" else f', into="{into}"'
        _log.info(
            '%s: %s %s%s garbled (b["%s"].filter("garbled") lists them); '
            'laceleaf_tools.ocr(b, "%s"%s, engine="rapidocr:auto") re-reads those files',
            who, _pages(garbled), "still " if still else "", "looks" if garbled == 1 else "look", into, collection, into_arg,
        )
