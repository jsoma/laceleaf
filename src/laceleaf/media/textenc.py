"""Decode text bytes in legacy and undeclared encodings: charset labels, ISO-2022-JP, detection, cp1252 fallback.

In an app, use the public calls, which also store and index the result in a bucket (one directory, three lines):

    b = laceleaf.open("project.bucket", create=True); b.sync_folder("files", "docs")
    b.run(laceleaf_tools.html_text, over="files", into="web_text")   # .html: visible text, legacy charsets decoded
    b.run(laceleaf_tools.plain_text, over="files", into="notes")     # .txt: the same decoding
    hits = b.search(["web_text", "notes"], "harbor", snippets=True, highlights=True).rows()

This module is internal: its functions can change without notice.
"""
from __future__ import annotations

import codecs

# WHATWG Encoding Standard labels that Python's codec registry does not know, or knows as a narrower encoding than
# browsers use (Windows-made Shift_JIS, EUC-KR and GB2312 pages use the vendor supersets).
_LABELS = {
    "windows-874": "cp874", "x-windows-874": "cp874", "tis-620": "cp874", "iso-8859-11": "cp874", "dos-874": "cp874",
    "shift_jis": "cp932", "shift-jis": "cp932", "sjis": "cp932", "x-sjis": "cp932", "ms_kanji": "cp932",
    "csshiftjis": "cp932", "windows-31j": "cp932", "ms932": "cp932",
    "euc-jp": "euc_jp", "x-euc-jp": "euc_jp", "cseucpkdfmtjapanese": "euc_jp",
    "euc-kr": "cp949", "ks_c_5601-1987": "cp949", "ks_c_5601-1989": "cp949", "ksc5601": "cp949", "korean": "cp949",
    "windows-949": "cp949", "csksc56011987": "cp949",
    "gb2312": "gb18030", "gbk": "gb18030", "x-gbk": "gb18030", "gb_2312-80": "gb18030", "csgb2312": "gb18030",
    "chinese": "gb18030", "iso-ir-58": "gb18030",
    "big5": "big5hkscs", "big5-hkscs": "big5hkscs", "cn-big5": "big5hkscs", "x-x-big5": "big5hkscs",
    "iso-8859-9": "cp1254", "latin5": "cp1254",
    "iso-8859-8-i": "iso8859_8", "logical": "iso8859_8", "visual": "iso8859_8",
    "x-mac-cyrillic": "mac_cyrillic", "x-user-defined": "cp1252",
}

# Single-byte Western code pages: when detection proposes one of these for bytes that also decode as cp1252, keep
# cp1252. Detectors are unreliable at telling these apart on short text, and cp1252 is what laceleaf has always used.
_WESTERN = {
    "cp1252", "latin_1", "iso8859_15", "cp1250", "iso8859_2", "mac_roman", "mac_latin2", "cp850", "cp437",
    "cp775", "iso8859_4", "iso8859_13", "cp1257", "iso8859_10", "iso8859_14", "iso8859_16", "iso8859_3", "cp858",
}

_DETECT_BYTES = 256 * 1024


def _canonical(names: set[str]) -> frozenset[str]:
    return frozenset(codecs.lookup(n).name for n in names)


_WESTERN_NAMES = _canonical(_WESTERN)


def codec_for_label(label: str) -> str | None:
    """The Python codec for a charset label from HTML, HTTP or a user, or None when it is unknown."""
    key = label.strip().strip("'\"").lower()
    if not key:
        return None
    if key in _LABELS:
        return _LABELS[key]
    try:
        name = codecs.lookup(key).name
    except LookupError:
        return None
    return _LABELS.get(name.replace("_", "-"), name)


def _strict(raw: bytes, codec: str) -> str | None:
    try:
        return raw.decode(codec)
    except (UnicodeDecodeError, LookupError):
        return None


def detect_encoding(raw: bytes) -> str | None:
    """The codec charset-normalizer finds for non-UTF-8 bytes, or None. Western single-byte guesses map to cp1252."""
    if not raw:
        return None
    from charset_normalizer import from_bytes

    best = from_bytes(raw[:_DETECT_BYTES]).best()
    if best is None or best.encoding is None:
        return None
    name = codecs.lookup(best.encoding).name
    if name in _WESTERN_NAMES:
        return "cp1252"
    return _LABELS.get(name.replace("_", "-"), name)


def decode_text(raw: bytes, *, declared: str | None = None, errors: str = "replace") -> tuple[str, str]:
    """Decode bytes and name the codec used.

    Order: a UTF-8/16/32 BOM; ISO-2022-JP when its escape sequences are present; strict UTF-8 (a page saved as
    UTF-8 often keeps a stale iso-8859-1 meta); the `declared` charset label when it decodes strictly; a detected
    legacy codec (see `legacy_codec`; its few undefined bytes are replaced); the declared codec, else cp1252, with
    undefined bytes handled by `errors` ("strict" raises).
    A leading BOM is removed.
    """
    for bom, codec in ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
                       (codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16")):
        if raw.startswith(bom):
            text = _strict(raw, codec)
            if text is not None:
                return text.removeprefix("﻿"), codec
    if b"\x1b$B" in raw or b"\x1b$@" in raw or b"\x1b(J" in raw:
        text = _strict(raw, "iso2022_jp")
        if text is not None:
            return text, "iso2022_jp"
    text = _strict(raw, "utf-8")
    if text is not None:
        return text, "utf-8"
    declared_codec = codec_for_label(declared) if declared else None
    if declared_codec and declared_codec not in ("utf-8", "utf_8"):
        text = _strict(raw, declared_codec)
        if text is not None:
            return text.removeprefix("\ufeff"), declared_codec
    if detected := legacy_codec(raw):
        return raw.decode(detected, errors="replace").removeprefix("﻿"), detected
    # A declared charset the bytes do not quite fit (a chart of every byte value) still beats cp1252, as in browsers.
    fallback = declared_codec if declared_codec and declared_codec not in ("utf-8", "utf_8") else "cp1252"
    return raw.decode(fallback, errors=errors).removeprefix("﻿"), fallback


# Encodings real legacy documents use. Detection outside this set (cp1006, mac_iceland, ...) is a guess on noise.
# cp1258 (Vietnamese) and cp857 (DOS Turkish) are left out: detection proposes them for Italian, Catalan or
# symbol-heavy cp1252 text.
_LEGACY = {
    "cp932", "shift_jis", "euc_jp", "euc_jis_2004", "euc_jisx0213", "iso2022_jp", "gb18030", "gbk", "gb2312", "big5",
    "big5hkscs", "cp950", "cp949", "euc_kr", "johab", "cp1251", "koi8_r", "koi8_u", "iso8859_5", "mac_cyrillic", "cp866",
    "cp855", "cp1256", "iso8859_6", "cp864", "cp720", "cp1255", "iso8859_8", "cp862", "cp1253", "iso8859_7", "cp737",
    "cp874", "tis_620", "iso8859_11", "cp1254", "iso8859_9",
}
_LEGACY_NAMES = _canonical(_LEGACY)
_MIN_NON_ASCII_BYTES = 16
_MIN_NON_LATIN1_CHARS = 8
_CONTROL_BYTES = bytes(b for b in range(32) if b not in (9, 10, 12, 13, 27)) + b"\x7f"


def legacy_codec(raw: bytes) -> str | None:
    """A detected non-Western codec (for example cp932) for bytes that are not UTF-8, or None.

    Only codecs real legacy documents use count, and only for text: no control bytes (ESC allowed, for ISO-2022),
    at least 16 non-ASCII bytes, and at least 8 decoded chars outside Latin-1, so a few stray high bytes in an
    otherwise ASCII file are never re-read as Japanese or Urdu.
    """
    if len(raw.translate(None, _CONTROL_BYTES)) != len(raw):
        return None
    if sum(1 for b in raw[:_DETECT_BYTES] if b >= 0x80) < _MIN_NON_ASCII_BYTES:
        return None
    detected = detect_encoding(raw)
    if detected is None or codecs.lookup(detected).name not in _LEGACY_NAMES or _mostly_halfwidth_katakana(raw, detected):
        # charset-normalizer misses short Thai (or guesses cp932, which reads Thai bytes as halfwidth katakana).
        return "cp874" if _looks_like_thai(raw[:_DETECT_BYTES]) else None
    text = _mostly_decodes(raw[:_DETECT_BYTES], detected)
    if text is None or sum(1 for ch in text if ord(ch) > 0xFF) < _MIN_NON_LATIN1_CHARS:
        return None
    return detected


def _mostly_halfwidth_katakana(raw: bytes, codec: str) -> bool:
    """True for cp932 text that is mostly halfwidth katakana, which real Japanese text hardly ever is."""
    if codecs.lookup(codec).name != "cp932":
        return False
    text = raw[:_DETECT_BYTES].decode(codec, errors="replace")
    non_ascii = [ch for ch in text if ord(ch) > 0x7F]
    return sum(1 for ch in non_ascii if "\uff61" <= ch <= "\uff9f") > 0.5 * len(non_ascii)


def _mostly_decodes(raw: bytes, codec: str) -> str | None:
    """`raw` decoded with undefined bytes replaced, when they are at most 3% of its non-ASCII chars, else None.

    Real pages mix in a few bytes from another encoding (a UTF-8 snippet in a TIS-620 page); a browser shows them
    as replacement chars. One extra is allowed for a head cut mid-character.
    """
    text = raw.decode(codec, errors="replace")
    non_ascii = sum(1 for ch in text if ord(ch) > 0x7F)
    return text if text.count("\ufffd") <= 1 + 0.03 * non_ascii else None


_THAI_MARKS = frozenset(chr(c) for c in (0x0E31, *range(0x0E34, 0x0E3B), *range(0x0E47, 0x0E4F)))


def _looks_like_thai(raw: bytes) -> bool:
    """True when the bytes read as Thai in cp874: mostly Thai consonants, with vowel and tone marks after Thai letters.

    Western text read as cp874 turns accented letters into isolated Thai marks after Latin letters ("é" is a tone
    mark), so it fails the mark test.
    """
    text = _mostly_decodes(raw, "cp874")
    if text is None:
        return False
    high = [ch for ch in text if ord(ch) > 0x7F]
    consonants = sum(1 for ch in high if "\u0e01" <= ch <= "\u0e2e")
    marks = [i for i, ch in enumerate(text) if ch in _THAI_MARKS]
    # Thai prose is mostly consonants, with a vowel or tone mark on a good share of them. Nordic cp1252 read as cp874
    # gives vowels and digits (ä→ไ, ö→๖) and no marks; other Western letters give marks after Latin letters.
    if consonants < _MIN_NON_LATIN1_CHARS or consonants < 0.4 * len(high) or len(marks) < 0.1 * consonants:
        return False
    attached = sum(1 for i in marks if i > 0 and "\u0e01" <= text[i - 1] <= "\u0e4e")
    return attached >= 0.98 * len(marks)


def looks_like_legacy_text(head: bytes) -> bool:
    """True when bytes that are neither UTF-8 nor cp1252 text decode in a detected legacy codec (for example Shift_JIS)."""
    return legacy_codec(head) is not None
