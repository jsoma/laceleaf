"""Build src/laceleaf/pdfs/data/garbled_trigrams.npz, the character-trigram model behind `page_text`'s `garbled` column.

    python -I scripts/build_garbled_trigrams.py DATA_DIR OUT.npz [--cap 20000] [--heldout 600]

DATA_DIR holds Tatoeba per-language exports, one directory per ISO 639-3 code:
DATA_DIR/<code>/<code>_sentences.tsv.bz2 from https://downloads.tatoeba.org/exports/per_language/<code>/
(CC BY 2.0 FR). The files are read as text only.

Per language, sentences are deduplicated and put in a fixed pseudo-random order (BLAKE2 of the sentence id). The first
`--heldout` sentences are held out; the next `--cap` are training text. Mandarin (`cmn`) is split into Traditional
and Simplified sentences by a short list of characters that differ between the two, and each half is capped
separately (`--cjk-cap` for Chinese and Japanese). Training pools every language into one Witten-Bell smoothed trigram model over normalised letters (see
`laceleaf.pdfs.garbled.letters`); trigrams and bigrams seen fewer than `--min-count` times are pruned.

Baselines: each language's held-out sentences are joined into ~1,500-character chunks and scored with the model.
A script's baseline is the median over its `BASELINE` languages (all of its languages when it has none of them) of
each language's median chunk cost. A language with fewer
than 3 chunks adds no baseline, and neither does a script with fewer than 5,000 training sentences in all. A script
with no baseline is not scored at runtime.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import math
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from laceleaf.pdfs import garbled as _garbled  # noqa: E402

LANGUAGES = [
    # Latin script
    "eng", "spa", "fra", "deu", "por", "ita", "pol", "nld", "ind", "tur", "vie", "ces", "ron", "hun", "swe", "fin",
    "dan", "nob", "nno", "lit", "lvs", "est", "hrv", "bos", "slk", "slv", "cat", "glg", "eus", "afr", "sqi", "isl",
    "cym", "gle", "bre", "oci", "lat", "nds", "tgl", "ilo", "ceb", "war", "jav", "zsm", "swh", "hau", "lin", "run",
    "kab", "aze", "uzb", "tuk", "kmr",
    # Cyrillic, Greek, Armenian, Georgian, Tifinagh
    "rus", "ukr", "bel", "bul", "srp", "mkd", "kaz", "kir", "tat", "bak", "chv", "oss", "tgk", "mon", "ell", "hye",
    "kat", "zgh",
    # Arabic and Hebrew scripts
    "ara", "pes", "urd", "ckb", "uig", "heb", "yid",
    # Indic, Southeast Asian
    "hin", "mar", "npi", "ben", "asm", "tam", "tha", "khm",
    # East Asian
    "cmn", "jpn", "kor",
]
# Languages whose held-out text sets their script's baseline. The other languages only widen what the model knows, so
# a page in, say, Icelandic scores lower than it would if Icelandic were missing, without raising the Latin baseline.
BASELINE = {
    "eng", "spa", "fra", "deu", "por", "ita", "pol", "nld", "ind", "tur", "vie", "rus", "ukr", "ell", "ara", "pes",
    "urd", "heb", "hin", "mar", "ben", "tha", "cmn-Hant", "cmn-Hans", "jpn", "kor",
}
TRAD = set("們這個說會來對時為國學過還後麼話點開當從現樣機關經問長見頭兩車東電間讓氣書買錢認識歡愛嗎媽寫聽覺應該號夠難發")
SIMP = set("们这个说会来对时为国学过还后么话点开当从现样机关经问长见头两车东电间让气书买钱认识欢爱吗妈写听觉应该号够难发")
CHUNK = 1500
MIN_CHUNKS = 3
MIN_SCRIPT_SENTENCES = 5000  # a script trained on fewer sentences (Tamil, Khmer in Tatoeba) gets no baseline
SCRIPT_ALIASES: dict[str, str | None] = {"CJK": "HAN", "HALFWIDTH": "KATAKANA", "FULLWIDTH": None}
CJK_LANGUAGES = {"cmn-Hant", "cmn-Hans", "jpn"}


def sentences(path: Path) -> list[tuple[str, str]]:
    """(id, text) rows of a Tatoeba sentences export, deduplicated by text, in a fixed pseudo-random order."""
    seen: set[str] = set()
    rows = []
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t", 2)
            if len(parts) == 3 and parts[2].strip() and parts[2] not in seen:
                seen.add(parts[2])
                rows.append((parts[0], parts[2]))
    rows.sort(key=lambda r: hashlib.blake2b(r[0].encode(), digest_size=8).digest())
    return rows


def groups(code: str, rows: list[tuple[str, str]]) -> dict[str, list[str]]:
    """One group per language; Mandarin splits into Traditional (`cmn-Hant`) and Simplified (`cmn-Hans`), and a
    sentence that uses none of the listed characters goes in both."""
    if code != "cmn":
        return {code: [t for _, t in rows]}
    out: dict[str, list[str]] = {"cmn-Hant": [], "cmn-Hans": []}
    for _, t in rows:
        trad, simp = sum(c in TRAD for c in t), sum(c in SIMP for c in t)
        if trad >= simp:
            out["cmn-Hant"].append(t)
        if simp >= trad:
            out["cmn-Hans"].append(t)
    return out


def runs(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.flatnonzero(np.diff(table)) + 1
    starts = np.concatenate(([0], change)).astype(np.int32)
    return starts, table[starts]


def unicode_tables() -> dict[str, np.ndarray]:
    """Run tables: kept code points (L* or M*), and each letter's script (first word of its Unicode name; CJK
    ideographs are HAN)."""
    keep = np.zeros(0x110000, np.uint8)
    script = np.zeros(0x110000, np.uint16)
    names: list[str] = []
    for cp in range(0x110000):
        ch = chr(cp)
        keep[cp] = unicodedata.category(ch)[0] in "LM"
        word = unicodedata.name(ch, "").split(" ")[0] if ch.isalpha() else ""
        name = SCRIPT_ALIASES.get(word, word)
        if name:
            if name not in names:
                names.append(name)
            script[cp] = 1 + names.index(name)
    out: dict[str, np.ndarray] = {}
    out["keep_starts"], out["keep_vals"] = runs(keep)
    out["script_starts"], out["script_ids"] = runs(script)
    out["script_names"] = np.array(names)
    out["unicode_version"] = np.array(unicodedata.unidata_version)
    return out


def quantise(p: np.ndarray) -> np.ndarray:
    return np.clip(np.round(-np.log2(p) * _garbled.Q), 0, 255).astype(np.uint8)


def table(hashes: np.ndarray, p: np.ndarray, salt: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Delta-coded sorted uint32 keys and quantised costs."""
    keys = (hashes ^ np.uint64(salt)).astype(np.uint32)
    order = np.argsort(keys, kind="stable")
    keys, vals = keys[order], quantise(p[order])
    return np.diff(keys, prepend=np.uint32(0)).astype(np.uint32), vals


def _unique(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(keys, return_counts=True)


def train(texts: list[np.ndarray], min_count: int) -> dict[str, np.ndarray]:
    """Witten-Bell trigram tables over normalised code point arrays (each starts and ends with a space)."""
    cp = np.concatenate(texts)
    sp = cp == _garbled.SPACE
    cp = np.concatenate((cp[:1], cp[1:][~(sp[1:] & sp[:-1])]))
    a, b, c = cp[:-2], cp[1:-1], cp[2:]
    s1, n1 = _unique(cp)
    big = (cp[:-1] << np.uint64(21)) | cp[1:]
    s2, n2 = _unique(big)
    tri = (a << np.uint64(42)) | (b << np.uint64(21)) | c
    s3, n3 = _unique(tri)
    mask21 = np.uint64((1 << 21) - 1)

    # unigrams, with an out-of-vocabulary share for unseen characters
    big_n, types = int(n1.sum()), len(s1)
    p0 = 1.0 / 65536
    p1 = (n1 + types * p0) / (big_n + types)
    oov = -math.log2(types * p0 / (big_n + types))

    # bigrams: contexts b with token count N(b) and type count T(b)
    ctx1, inv1 = np.unique(s2 >> np.uint64(21), return_inverse=True)
    n_ctx1 = np.bincount(inv1, weights=n2)
    t_ctx1 = np.bincount(inv1).astype(np.float64)
    lam1 = t_ctx1 / (n_ctx1 + t_ctx1)
    p1_of_c = p1[np.searchsorted(s1, s2 & mask21)]
    p2 = (n2 + t_ctx1[inv1] * p1_of_c) / (n_ctx1[inv1] + t_ctx1[inv1])

    # trigrams: contexts ab
    ctx2, inv2 = np.unique(s3 >> np.uint64(21), return_inverse=True)
    n_ctx2 = np.bincount(inv2, weights=n3)
    t_ctx2 = np.bincount(inv2).astype(np.float64)
    lam2 = t_ctx2 / (n_ctx2 + t_ctx2)
    p2_of_bc = p2[np.searchsorted(s2, s3 & ((np.uint64(1) << np.uint64(42)) - np.uint64(1)))]
    p3 = (n3 + t_ctx2[inv2] * p2_of_bc) / (n_ctx2[inv2] + t_ctx2[inv2])

    def split2(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return k >> np.uint64(21), k & mask21

    keep3, keep2, keepc2 = n3 >= min_count, n2 >= min_count, n_ctx2 >= min_count
    ta, tb, tc = s3 >> np.uint64(42), (s3 >> np.uint64(21)) & mask21, s3 & mask21
    out: dict[str, np.ndarray] = {}
    out["k3"], out["v3"] = table(_garbled.h3(ta, tb, tc)[keep3], p3[keep3])
    out["k2"], out["v2"] = table(_garbled.h2(*split2(s2))[keep2], p2[keep2])
    out["kc2"], out["vc2"] = table(_garbled.h2(*split2(ctx2))[keepc2], lam2[keepc2], int(_garbled.SALT_C2))
    out["kc1"], out["vc1"] = table(_garbled.h1(ctx1), lam1, int(_garbled.SALT_C1))
    out["k1"], out["v1"] = table(_garbled.h1(s1), p1)
    out["oov"] = np.array(oov, np.float32)
    print(f"chars={len(cp):,} stored tri={keep3.sum():,} bi={keep2.sum():,} ctx2={keepc2.sum():,} "
          f"uni={len(s1):,} oov={oov:.1f} bits", file=sys.stderr)
    return out


def chunks(lines: list[str]) -> list[str]:
    out, cur = [], ""
    for line in lines:
        cur += line + "\n"
        if len(cur) >= CHUNK:
            out.append(cur)
            cur = ""
    return out


def baselines(model: _garbled._Model, heldout: dict[str, list[str]], trained: dict[str, int]) -> dict[str, float]:
    """Per script: median over languages of each language's median held-out chunk cost, from the `BASELINE`
    languages when the script has any, else from all of its languages. Scripts trained on fewer than
    `MIN_SCRIPT_SENTENCES` sentences get none."""
    per_script: dict[str, dict[str, float]] = {}
    sentences_by_script: dict[str, int] = {}
    for lang, lines in sorted(heldout.items()):
        costs, scripts = [], []
        for chunk in chunks(lines):
            cp = model.letters(chunk)
            costs.append(model.bits(cp))
            scripts.append(model.script(cp))
        if len(costs) < MIN_CHUNKS:
            continue
        script = max(set(scripts), key=scripts.count)
        if script is not None:
            per_script.setdefault(script, {})[lang] = statistics.median(costs)
            sentences_by_script[script] = sentences_by_script.get(script, 0) + trained[lang]
    out = {}
    for script, by_lang in sorted(per_script.items()):
        if sentences_by_script[script] >= MIN_SCRIPT_SENTENCES:
            core = [v for lang, v in by_lang.items() if lang in BASELINE]
            out[script] = statistics.median(core or list(by_lang.values()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cap", type=int, default=20000, help="training sentences per language")
    ap.add_argument("--cjk-cap", type=int, default=20000, help="training sentences for Chinese and Japanese")
    ap.add_argument("--heldout", type=int, default=600, help="held-out sentences per language")
    ap.add_argument("--min-count", type=int, default=2, help="prune trigrams and bigrams seen fewer times")
    ap.add_argument("--languages", default=" ".join(LANGUAGES))
    args = ap.parse_args()

    z: dict[str, Any] = unicode_tables()
    keep_starts, keep_vals = z["keep_starts"].astype(np.int64), z["keep_vals"].astype(bool)
    texts: list[np.ndarray] = []
    heldout: dict[str, list[str]] = {}
    used: list[str] = []
    trained: dict[str, int] = {}
    for code in args.languages.split():
        path = args.data / code / f"{code}_sentences.tsv.bz2"
        for name, lines in groups(code, sentences(path)).items():
            held = min(args.heldout, len(lines) // 5)
            heldout[name] = lines[:held]
            train_lines = lines[held:held + (args.cjk_cap if name in CJK_LANGUAGES else args.cap)]
            texts.append(_garbled.letters("\n".join(train_lines), keep_starts, keep_vals))
            used.append(f"{name}:{len(train_lines)}")
            trained[name] = len(train_lines)
            print(f"{name}: {len(train_lines)} training, {held} held out", file=sys.stderr)
    z.update(train(texts, args.min_count))
    model = _garbled._Model({**z, "base_scripts": np.array([""]), "base_bits": np.array([0.0])})
    base = baselines(model, heldout, trained)
    z["base_scripts"] = np.array(list(base))
    z["base_bits"] = np.array(list(base.values()), np.float32)
    z["source"] = np.array(
        "Tatoeba (https://tatoeba.org), per-language sentence exports downloaded 2026-12-09 from "
        "https://downloads.tatoeba.org/exports/per_language/; licence CC BY 2.0 FR "
        "(https://creativecommons.org/licenses/by/2.0/fr/). Contains character-trigram statistics only, no sentences."
    )
    z["languages"] = np.array(used)
    z["settings"] = np.array(f"cap={args.cap} cjk_cap={args.cjk_cap} heldout={args.heldout} min_count={args.min_count} chunk={CHUNK}")
    np.savez_compressed(args.out, **z)
    print({k: round(v, 2) for k, v in base.items()}, file=sys.stderr)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
