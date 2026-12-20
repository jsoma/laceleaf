"""Legacy and undeclared text encodings decode to the right text in HTML, plain-text files, CSV tables and zipped CSVs."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

import laceleaf
import laceleaf_tools
from laceleaf.media.byte_facts import file_text
from laceleaf.media.formats import inspect_file

RUSSIAN = (
    "Все люди рождаются свободными и равными в своем достоинстве и правах. Они наделены разумом и совестью "
    "и должны поступать в отношении друг друга в духе братства. Каждый человек должен обладать всеми правами "
    "и всеми свободами, провозглашенными настоящей Декларацией, без какого бы то ни было различия."
)
JAPANESE = (
    "日本国民は、正当に選挙された国会における代表者を通じて行動し、われらとわれらの子孫のために、"
    "諸国民との協和による成果と、わが国全土にわたつて自由のもたらす恵沢を確保し、政府の行為によつて"
    "再び戦争の惨禍が起ることのないやうにすることを決意し、ここに主権が国民に存することを宣言する。"
)
THAI = (
    "ประกาศกระทรวงทรัพยากรธรรมชาติและสิ่งแวดล้อม เรื่อง กำหนดโครงการ กิจการ หรือการดำเนินการ "
    "ซึ่งต้องจัดทำรายงานการประเมินผลกระทบสิ่งแวดล้อม และหลักเกณฑ์ วิธีการ และเงื่อนไขในการจัดทำรายงาน"
)
ARABIC = (
    "يولد جميع الناس أحراراً متساوين في الكرامة والحقوق. وقد وهبوا عقلاً وضميراً وعليهم أن يعامل بعضهم "
    "بعضاً بروح الإخاء. لكل إنسان حق التمتع بكافة الحقوق والحريات الواردة في هذا الإعلان، دون أي تمييز."
)


def _html(body: str, meta: str | None) -> str:
    head = f'<meta charset="{meta}">' if meta else ""
    return f"<html><head>{head}<title>t</title></head><body><p>{body}</p></body></html>"


@pytest.mark.parametrize(
    ("text", "codec", "label"),
    [
        (THAI, "cp874", "windows-874"),  # the WHATWG label for Thai; Python has no codec by this name
        (THAI, "cp874", "tis-620"),
        (JAPANESE + "①②", "cp932", "Shift_JIS"),  # Windows-made Shift_JIS pages use cp932 extensions
        (RUSSIAN, "cp1251", "windows-1251"),
    ],
)
def test_html_declared_label_decodes(text: str, codec: str, label: str) -> None:
    decoded, _enc = laceleaf_tools.decode_html_bytes(_html(text, label).encode(codec))
    assert text in decoded


@pytest.mark.parametrize(
    ("text", "codec"),
    [
        (RUSSIAN, "cp1251"),
        (RUSSIAN, "koi8_r"),
        (JAPANESE, "euc_jp"),
        (JAPANESE, "shift_jis"),
        (JAPANESE, "iso2022_jp"),  # 7-bit, so it also decodes "successfully" as UTF-8
        (ARABIC, "cp1256"),
        (THAI, "cp874"),  # TIS-620: charset-normalizer does not know it
    ],
)
def test_html_without_charset_is_detected(text: str, codec: str) -> None:
    decoded, _enc = laceleaf_tools.decode_html_bytes(_html(text, None).encode(codec))
    assert text in decoded


def test_html_declared_label_wins_over_bytes_it_does_not_define() -> None:
    # A charset chart page: declared iso-8859-8, with a byte (0xA1) that encoding leaves undefined.
    raw = _html("\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd", "iso-8859-8").encode("iso8859_8") + b"\xa1"
    text, enc = laceleaf_tools.decode_html_bytes(raw)
    assert enc == "iso8859-8"
    assert "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd" in text
    assert text.endswith("\ufffd")


WESTERN = {
    "fr": "Le café où l'élève a déjà mangé une crème brûlée, à côté de la fenêtre, était fermé. ",
    "sv": "Regeringen meddelade på tisdagen att skatten på bensin ska höjas för att säkra välfärden. ",
    "fi": "Helsingissä järjestettiin keskiviikkona mielenosoitus, jossa vaadittiin työntekijöille lisää ääntä. ",
    "da": "Bøgerne blev købt på førstehåndsmarkedet, og prisen på æbler steg i år. ",
    "it": "Però così il governo può già dire che la città è più sicura, perché l'attività è calata. ",
    "ca": "Això és el que va passar a l'Ajuntament: la comissió va aprovar el pressupost però no la reforma. ",
    "de": "Die Bürgermeisterin äußerte sich über die Größe der Straße und die Gebühren für Grünflächen. ",
    "pt": "A população não está satisfeita com a eleição; o ministério diz que a situação é estável. ",
    "es": "El niño comió piña en la montaña y el señor aprobó la ley de educación pública. ",
}


@pytest.mark.parametrize("lang", sorted(WESTERN))
@pytest.mark.parametrize("repeat", [2, 8, 30])
def test_western_cp1252_text_is_not_read_as_another_script(tmp_path: Path, lang: str, repeat: int) -> None:
    text = WESTERN[lang] * repeat
    assert text in laceleaf_tools.decode_html_bytes(_html(text, None).encode("cp1252"))[0]
    path = tmp_path / f"{lang}.txt"
    path.write_bytes(text.encode("cp1252"))
    assert file_text(path) == text


def test_utf8_page_with_a_wrong_single_byte_meta_stays_utf8() -> None:
    body = "Le président a déclaré: « l’économie »"
    for label in ("windows-1252", "iso-8859-1", "utf-16"):
        text, enc = laceleaf_tools.decode_html_bytes(_html(body, label).encode("utf-8"))
        assert body in text, label
        assert enc == "utf-8", label


def test_html_utf8_and_cp1252_unchanged() -> None:
    assert laceleaf_tools.decode_html_bytes(_html("naïve café", None).encode("utf-8")) == (_html("naïve café", None), "utf-8")
    raw = _html("Smart “quotes” – and a dash", None).encode("cp1252")
    assert "Smart “quotes” – and a dash" in laceleaf_tools.decode_html_bytes(raw)[0]


@pytest.mark.parametrize(("text", "codec"), [(RUSSIAN, "cp1251"), (JAPANESE, "cp932"), (ARABIC, "cp1256")])
def test_plain_text_file_is_text_and_decodes(tmp_path: Path, text: str, codec: str) -> None:
    path = tmp_path / "note.txt"
    path.write_bytes(text.encode(codec))
    assert inspect_file(path, "note.txt").kind == "text"
    assert file_text(str(path)) == text


def test_add_table_reads_legacy_csv(tmp_path: Path) -> None:
    path = tmp_path / "holidays.csv"
    path.write_bytes("国民の祝日・休日月日,国民の祝日・休日名称\n1955/1/1,元日\n1955/1/15,成人の日\n".encode("cp932"))
    with laceleaf.open(str(tmp_path / "b.bucket"), create=True) as b:
        rows = b.add_table("holidays", str(path), key="国民の祝日・休日月日").rows()
    assert [r["国民の祝日・休日名称"] for r in rows] == ["元日", "成人の日"]


def test_add_table_explicit_encoding(tmp_path: Path) -> None:
    path = tmp_path / "rates.csv"
    path.write_bytes("код,название\nUSD,Доллар США\nEUR,Евро\n".encode("cp1251"))
    with laceleaf.open(str(tmp_path / "b.bucket"), create=True) as b:
        rows = b.add_table("rates", str(path), key="код", encoding="cp1251").rows()
    assert [r["название"] for r in rows] == ["Доллар США", "Евро"]


def test_unzip_csv_reads_legacy_member(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("people.csv", ("作家名,作品名\n夏目漱石,こころ\n" + "芥川竜之介,羅生門\n" * 3).encode("cp932"))
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "list.zip").write_bytes(buf.getvalue())
    with laceleaf.open(str(tmp_path / "b.bucket"), create=True) as b:
        b.add_files("zips", str(tmp_path / "in" / "*.zip"), root=str(tmp_path / "in"))
        b.run(laceleaf_tools.unzip_csv, over="zips", into="rows")
        assert b.errors().fetchall() == []
        text = " ".join(str(r) for r in b["rows"].rows(resolve_citations=False))
    assert "夏目漱石" in text
    assert "こころ" in text


def test_short_thai_is_cp874_not_cp932() -> None:
    from laceleaf.media.textenc import decode_text

    thai = "รัฐบาลประกาศมาตรการช่วยเหลือประชาชนที่ได้รับผลกระทบจากน้ำท่วม "
    raw = (thai * 3).encode("cp874")[:32]
    assert decode_text(raw)[1] == "cp874"


@pytest.mark.parametrize(("codec", "ext"), [("cp932", "csv"), ("euc_jp", "txt")])
def test_legacy_file_with_long_ascii_prefix_is_text(tmp_path: Path, codec: str, ext: str) -> None:
    header = ",".join(f"col{i}" for i in range(1200)) + "\n"  # more than 4 KB of ASCII before any non-ASCII byte
    text = header + "国民の祝日・休日月日,国民の祝日・休日名称\n" + "1955/1/1,元日\n1955/1/15,成人の日\n" * 3
    path = tmp_path / f"wide.{ext}"
    path.write_bytes(text.encode(codec))
    assert inspect_file(path, path.name).kind == "text"
    if codec == "cp932":  # detection on an EUC-JP file that is almost all ASCII is a separate, weaker case
        assert file_text(str(path)) == text


def test_stale_utf8_meta_decodes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import laceleaf_tools.files.html as html_mod

    calls = []
    real = html_mod.decode_text

    def counting(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(html_mod, "decode_text", counting)
    raw = _html(JAPANESE, "utf-8").encode("cp932")
    text, enc = html_mod.decode_html_bytes(raw)
    assert JAPANESE in text and enc == "cp932"
    assert len(calls) == 1
