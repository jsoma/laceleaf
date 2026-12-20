"""Internal module. Do not import directly; use the `garbled` columns of `laceleaf_tools.read_pages` (see help(laceleaf)).

Advisory check for embedded text whose letters are wrong (legacy-font mappings, Latin-only OCR of other scripts,
mojibake). One character-trigram model covers every script. A page's text becomes letters and combining marks only
(NFC, casefolded, Arabic tatweel dropped, every other run of characters one space), and its score is the mean trigram
cost in bits per character minus the typical cost of held-out training text in the page's dominant script (scaled
down for Chinese and Japanese, see `_SCALE`). 0 means typical text for the script; above `GARBLED_THRESHOLD` the page
is flagged. Pages with fewer than `MIN_LETTERS` letters, and pages whose dominant script has no baseline in the model
(Tamil, Gujarati, Khmer, ...: too few training sentences), get no score.

The model (`data/garbled_trigrams.npz`, built by `scripts/build_garbled_trigrams.py` from Tatoeba sentences; see the
NOTICE file beside it) loads on first use and is cached for the process.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from importlib import resources
from typing import Any

import numpy as np

GARBLED_THRESHOLD = 1.5
MIN_LETTERS = 50
# Chinese and Japanese: the short everyday sentences the model learns from cover little formal Han vocabulary, so
# clean government pages ran 2.5 to 9.6 bits per character over the baseline, while misdecoded legacy encodings and
# shifted code points ran 10.4 or more. Their excess is scaled so that the flag line sits at 10.5 bits per character.
_LOGOGRAPHIC_FLAG_BITS = 10.5
_SCALE = {"HAN": GARBLED_THRESHOLD / _LOGOGRAPHIC_FLAG_BITS, "JAPANESE": GARBLED_THRESHOLD / _LOGOGRAPHIC_FLAG_BITS}
_MODEL_FILE = "garbled_trigrams.npz"
Q = 8.0  # stored costs are -log2 p in 1/8-bit steps
SPACE = 32
_TATWEEL = 0x0640
_HANGUL = re.compile("[\uac00-\ud7a3]+")
_M32 = np.uint64(0xFFFFFFFF)
# Salts that keep the two context tables' keys apart from the bigram and unigram keys.
SALT_C2 = np.uint64(0x5555)
SALT_C1 = np.uint64(0x3333)
TABLES = ("3", "2", "c2", "c1", "1")


def h1(c: Any) -> Any:
    return ((c * np.uint64(0x9E3779B1)) ^ np.uint64(0x1234567)) & _M32


def h2(b: Any, c: Any) -> Any:
    return ((b * np.uint64(0x85EBCA77) + c * np.uint64(0x9E3779B1)) ^ np.uint64(0xABCDEF1)) & _M32


def h3(a: Any, b: Any, c: Any) -> Any:
    x = a * np.uint64(0xC2B2AE3D) + b * np.uint64(0x85EBCA77) + c * np.uint64(0x9E3779B1)
    return (x ^ (x >> np.uint64(29))) & _M32


def letters(text: str, keep_starts: Any, keep_vals: Any) -> Any:
    """uint64 code points of NFC, casefolded `text` with Hangul as jamo, tatweel and Private Use Area code points
    dropped, and each run of other non-letters one space.

    `keep_starts`/`keep_vals` are run starts over code points and whether each run is kept (Unicode L* or M*).
    """
    folded = unicodedata.normalize("NFC", text).casefold()
    # Hangul syllables become their jamo, so Korean is modelled over ~70 letters instead of ~11,000 syllables.
    folded = _HANGUL.sub(lambda m: unicodedata.normalize("NFD", m.group()), folded)
    cp = np.frombuffer((" " + folded + " ").encode("utf-32-le", errors="replace"), dtype=np.uint32).astype(np.int64)
    # Private Use Area code points (positional glyph variants in some Thai and Indic fonts) carry no letter: drop them.
    pua = ((cp >= 0xE000) & (cp <= 0xF8FF)) | (cp >= 0xF0000)
    cp = cp[(cp != _TATWEEL) & ~pua]
    keep = keep_vals[np.searchsorted(keep_starts, cp, side="right") - 1]
    cp = np.where(keep, cp, SPACE)
    space = cp == SPACE
    cp = np.concatenate((cp[:1], cp[1:][~(space[1:] & space[:-1])]))
    return cp.astype(np.uint64)


class _Model:
    """Sorted 32-bit hash keys with uint8 costs for trigrams, bigrams, backoff weights and unigrams, plus per-script
    baselines. Built from a mapping of arrays (the .npz file, or the build script's arrays before saving)."""

    def __init__(self, z: Any) -> None:
        self.tables = {name: (np.cumsum(z[f"k{name}"], dtype=np.uint32), z[f"v{name}"]) for name in TABLES}
        self.oov = float(z["oov"])
        self.keep_starts, self.keep_vals = z["keep_starts"].astype(np.int64), z["keep_vals"].astype(bool)
        self.script_starts, self.script_ids = z["script_starts"].astype(np.int64), z["script_ids"].astype(np.int64)
        self.script_names = [str(s) for s in z["script_names"]]
        ids = {n: i + 1 for i, n in enumerate(self.script_names)}
        self._han = ids.get("HAN", 0)
        self._kana = [ids[n] for n in ("HIRAGANA", "KATAKANA") if n in ids]
        # typical bits per character of held-out text, by script; a script without one is not scored
        self.baseline = dict(zip((str(s) for s in z["base_scripts"]), (float(v) for v in z["base_bits"]), strict=True))

    def _lookup(self, name: str, q: Any) -> tuple[Any, Any]:
        keys, vals = self.tables[name]
        q = q.astype(np.uint32)
        idx = np.searchsorted(keys, q)
        idx[idx >= len(keys)] = 0
        return keys[idx] == q, vals[idx].astype(np.float64) / Q

    def letters(self, text: str) -> Any:
        return letters(text, self.keep_starts, self.keep_vals)

    def bits(self, cp: Any) -> float:
        """Mean trigram cost in bits per character of normalised code points `cp` (at least 3)."""
        a, b, c = cp[:-2], cp[1:-1], cp[2:]
        f3, s3 = self._lookup("3", h3(a, b, c))
        f2, s2 = self._lookup("2", h2(b, c))
        fc2, w2 = self._lookup("c2", h2(a, b) ^ SALT_C2)
        fc1, w1 = self._lookup("c1", h1(b) ^ SALT_C1)
        f1, s1 = self._lookup("1", h1(c))
        uni = np.where(f1, s1, self.oov)
        big = np.where(f2, s2, np.where(fc1, w1, 0.0) + uni)
        return float(np.where(f3, s3, np.where(fc2, w2, 0.0) + big).mean())

    def script(self, cp: Any) -> str | None:
        """The most common script among the letters of `cp`, by the first word of their Unicode names. Han and kana
        count together: `JAPANESE` when kana are at least a tenth of them, else `HAN`."""
        ids = self.script_ids[np.searchsorted(self.script_starts, cp.astype(np.int64), side="right") - 1]
        counts = np.bincount(ids, minlength=len(self.script_names) + 1)
        counts[0] = 0
        if not counts.any():
            return None
        kana = int(counts[self._kana].sum())
        han = int(counts[self._han]) + kana if self._han else 0
        if self._han:
            counts[self._kana] = 0
            counts[self._han] = han
        top = int(counts.argmax())
        if top == self._han and kana * 10 >= han:
            return "JAPANESE"
        return self.script_names[top - 1]

    def score(self, text: str) -> float | None:
        cp = self.letters(text)
        if int((cp != np.uint64(SPACE)).sum()) < MIN_LETTERS:
            return None
        script = self.script(cp)
        if script is None or script not in self.baseline:
            return None
        return round((self.bits(cp) - self.baseline[script]) * _SCALE.get(script, 1.0), 3)


_model: _Model | None = None
_lock = threading.Lock()


def _load() -> _Model:
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                with resources.files("laceleaf.pdfs").joinpath("data", _MODEL_FILE).open("rb") as fh, np.load(fh) as z:
                    _model = _Model(z)
    return _model


def garbled_score(text: str) -> float | None:
    """Excess trigram bits per letter over the page's script baseline: 0 is typical, above the threshold is flagged.

    None when the text has fewer than 50 letters or its script has no baseline in the model.
    """
    return _load().score(text)


def is_garbled(score: float | None) -> bool:
    return score is not None and score > GARBLED_THRESHOLD
