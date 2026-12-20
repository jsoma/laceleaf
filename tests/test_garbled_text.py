"""The advisory `garbled` check: a character-trigram score of a page's letters against its script's typical text."""
from __future__ import annotations

from pathlib import Path

import pytest

import laceleaf
from laceleaf.media.blobs import evaluate_ocr_gate_text
from laceleaf.pdfs import garbled as _garbled

ENGLISH = (
    "The city council approved the water main contract on Tuesday after a long debate about costs. "
    "Residents of the harbor district said the old pipes had burst three times since the spring."
)
FRENCH = (
    "Le conseil municipal a approuvé mardi le contrat de rénovation des conduites d'eau après un long débat "
    "sur les coûts. Les habitants du quartier du port ont signalé trois fuites depuis le printemps."
)
SPANISH = (
    "El ayuntamiento aprobó el martes el contrato para renovar las tuberías de agua tras un largo debate "
    "sobre los costes. Los vecinos del barrio del puerto denunciaron tres averías desde la primavera."
)
RUSSIAN = (
    "Городской совет во вторник утвердил контракт на замену водопровода после долгого обсуждения расходов. "
    "Жители портового района сообщили, что старые трубы прорывало трижды с весны."
)
# One newsroom-style paragraph per language the model has a baseline for; each must score under the flag line.
CLEAN = {
    'de': 'Der Stadtrat hat am Dienstag nach einer langen Debatte über die Kosten den Vertrag für die neue Wasserleitung genehmigt. Anwohner des Hafenviertels berichteten, die alten Rohre seien seit dem Frühjahr dreimal geplatzt.',
    'pt': 'A câmara municipal aprovou na terça-feira o contrato para renovar as canalizações de água, depois de um longo debate sobre os custos. Os moradores do bairro do porto relataram três roturas desde a primavera.',
    'it': "Il consiglio comunale ha approvato martedì il contratto per rinnovare le condutture dell'acqua dopo un lungo dibattito sui costi. Gli abitanti del quartiere del porto hanno segnalato tre guasti dalla primavera.",
    'pl': 'Rada miejska zatwierdziła we wtorek umowę na wymianę wodociągu po długiej debacie o kosztach. Mieszkańcy dzielnicy portowej poinformowali, że stare rury pękały trzy razy od wiosny.',
    'nl': 'De gemeenteraad heeft dinsdag na een lang debat over de kosten het contract voor de nieuwe waterleiding goedgekeurd. Bewoners van de havenwijk meldden dat de oude leidingen sinds het voorjaar drie keer zijn gesprongen.',
    'id': 'Dewan kota menyetujui kontrak perbaikan pipa air pada hari Selasa setelah perdebatan panjang tentang biaya. Warga di kawasan pelabuhan mengatakan pipa lama sudah pecah tiga kali sejak musim semi.',
    'tr': 'Belediye meclisi, maliyetler üzerine uzun bir tartışmanın ardından salı günü su borusu yenileme sözleşmesini onayladı. Liman mahallesinin sakinleri eski boruların ilkbahardan bu yana üç kez patladığını söyledi.',
    'vi': 'Hội đồng thành phố đã phê duyệt hợp đồng thay thế đường ống nước vào thứ Ba sau một cuộc tranh luận dài về chi phí. Người dân khu cảng cho biết các đường ống cũ đã bị vỡ ba lần kể từ mùa xuân.',
    'uk': 'Міська рада у вівторок затвердила договір на заміну водогону після тривалого обговорення витрат. Мешканці портового району повідомили, що старі труби проривало тричі від початку весни.',
    'el': 'Το δημοτικό συμβούλιο ενέκρινε την Τρίτη τη σύμβαση για την αντικατάσταση του δικτύου ύδρευσης μετά από μακρά συζήτηση για το κόστος. Οι κάτοικοι της συνοικίας του λιμανιού ανέφεραν τρεις βλάβες από την άνοιξη.',
    'ar': 'وافق المجلس البلدي يوم الثلاثاء على عقد تجديد شبكة المياه بعد نقاش طويل حول التكاليف. وقال سكان حي الميناء إن الأنابيب القديمة انفجرت ثلاث مرات منذ الربيع.',
    'fa': 'شورای شهر روز سه\u200cشنبه پس از بحثی طولانی درباره هزینه\u200cها قرارداد نوسازی لوله\u200cهای آب را تصویب کرد. ساکنان محله بندر گفتند لوله\u200cهای قدیمی از بهار تاکنون سه بار ترکیده است.',
    'ur': 'شہر کی کونسل نے منگل کو اخراجات پر طویل بحث کے بعد پانی کی پائپ لائن بدلنے کے معاہدے کی منظوری دے دی۔ بندرگاہ کے علاقے کے رہائشیوں نے بتایا کہ پرانے پائپ بہار سے اب تک تین بار پھٹ چکے ہیں۔',
    'he': 'מועצת העיר אישרה ביום שלישי את החוזה להחלפת צנרת המים לאחר דיון ארוך על העלויות. תושבי שכונת הנמל אמרו שהצינורות הישנים התפוצצו שלוש פעמים מאז האביב.',
    'hi': 'नगर परिषद ने मंगलवार को लागत पर लंबी बहस के बाद पानी की पाइपलाइन बदलने के अनुबंध को मंजूरी दी। बंदरगाह इलाके के निवासियों ने बताया कि पुरानी पाइपें वसंत से अब तक तीन बार फट चुकी हैं।',
    'bn': 'নগর পরিষদ মঙ্গলবার খরচ নিয়ে দীর্ঘ বিতর্কের পর পানির পাইপলাইন বদলের চুক্তি অনুমোদন করেছে। বন্দর এলাকার বাসিন্দারা জানিয়েছেন, পুরনো পাইপগুলো বসন্ত থেকে এ পর্যন্ত তিনবার ফেটে গেছে।',
    'th': 'สภาเทศบาลอนุมัติสัญญาเปลี่ยนท่อประปาเมื่อวันอังคารหลังจากการอภิปรายเรื่องค่าใช้จ่ายเป็นเวลานาน ชาวบ้านในย่านท่าเรือกล่าวว่าท่อเก่าแตกมาแล้วสามครั้งตั้งแต่ฤดูใบไม้ผลิ',
    'zh-Hans': '市议会星期二在就费用进行长时间辩论后，批准了更换供水管道的合同。港口区的居民说，旧水管自春天以来已经破裂了三次，许多家庭因此停水。',
    'zh-Hant': '市議會星期二在就費用進行長時間辯論後，批准了更換供水管道的合約。港口區的居民說，舊水管自春天以來已經破裂了三次，許多家庭因此停水。',
    'ja': '市議会は火曜日、費用をめぐる長い議論の末、水道管の交換契約を承認した。港地区の住民によると、古い水道管は春から三回破裂しており、多くの家庭で断水が起きた。',
    'ko': '시의회는 화요일 비용을 둘러싼 긴 논의 끝에 수도관 교체 계약을 승인했다. 항구 지역 주민들은 낡은 수도관이 봄 이후 세 차례 터졌다고 말했다.',
}
# Excerpts of real garbled text layers (from multilingual evaluation PDFs).
JO_LEGACY_ARABIC = (  # legacy font: كالصناعات التي يحق لعمالها ... stored with wrong Arabic code points
    " كالصناعات التي يحؽ لعماليا تأسيس نقابات لسنة .1999 \uf0b7 قرار صادر عف كزير العمؿ خاص بالانمكذج الكاجب عمى "
    "صاحب العمؿ تعبئتو لمتبميغ عف ام امراض مينيا اك الاشتباه لدل العامميف لسنة .1999 \uf0b7 قرار صادر عف كزير العمؿ "
    "باعتماد مرجع طبي لسنة 2002 \uf0b7 قرار خاص بنمكذج الميزانية العمكمية لنقابات العمؿ كنقابات اصحاب العمؿ لسنة .2002"
)
SUTONNY_BENGALI = (  # SutonnyMJ-style layer: Bengali stored as ASCII look-alikes
    "K 11 GwcÖj, 2022 Zvwi‡L ivóªcwZi m¤§wZjvf Kwiqv‡Q Ges GZØviv GB AvBbwU me©mvavi‡Yi AeMwZi Rb¨ cÖKvk Kiv hvB‡Z‡Q :— "
    "2022 m‡bi 04 bs AvBb ¯’vbxq miKvi (†cŠimfv) AvBb, 2009 Gi AwaKZi ms‡kvabK‡í cÖYxZ AvBb"
)
BROKEN_MATRA_HINDI = (  # font maps र and ध to the vowel sign ि (प्रसारित करता as प्रसारित किता)
    "ं, धनणार्ों औि कार्ाक्रमों के बािे में सूचना प्रसारित किता है। \uf0b7 अपनी वेबसाइट से स्टेट-ऑफ-द-आटा सूचना "
    "पुनप्रााधि सुवविाएं प्रदान किना। \uf0b7 इलेक्ट्रॉधनक फोटो लाइब्रेिी को ववकधसत किना, ववकासात्मक मुद्दों के साथ-साथ "
    "ऐधतहाधसक रुधच की तस्वीिों को शाधमल किना।"
)
LATIN_OCR_OF_PERSIAN = (  # Latin-only OCR layer over a Persian scan
    "w. 1..5~)::. , U\" )9 ~ &..Jt jl JL. ~ J); fSl.\\> c.....,I <..AKo ~ ~lo , l..53J,L:S u )3, - \\ o ~ c.:.,~t; ti) "
    "IJ J}- l..5~J::. c,~~I) , ~;> 31 c...,.....j J ::.,J.> c.:.,_,;19 01.I ~,=J ~~J::., c.:.,w.1..5~)::. 9 U\"Jlg ~ ul>L."
)
TAMIL = (
    "நகர சபை செவ்வாய்க்கிழமை செலவுகள் குறித்த நீண்ட விவாதத்திற்குப் பிறகு குடிநீர் குழாய்களை மாற்றும் ஒப்பந்தத்திற்கு ஒப்புதல் அளித்தது."
)
# Latin-only OCR of Cyrillic, in the style of a real layer that stores ЗАКОН as 3AKOH.
_CYR_LAT = {"а": "a", "б": "6", "в": "B", "г": "r", "д": ".r.", "е": "e", "ж": ">K", "з": "3", "и": "u", "й": "ii",
            "к": "K", "л": "JI", "м": "M", "н": "H", "о": "o", "п": "n", "р": "p", "с": "c", "т": "T", "у": "y",
            "ф": "<l>", "х": "x", "ц": "Q", "ч": "4", "ш": "rn", "щ": "m", "ъ": "b", "ы": "bI", "ь": "b", "э": "3",
            "ю": "IO", "я": "5I"}


def _shift(text: str) -> str:
    """A codepoint-shift font: every ASCII letter moves one place along the alphabet."""
    out = []
    for c in text:
        if "a" <= c <= "z":
            out.append(chr((ord(c) - 97 + 1) % 26 + 97))
        elif "A" <= c <= "Z":
            out.append(chr((ord(c) - 65 + 1) % 26 + 65))
        else:
            out.append(c)
    return "".join(out)


def _cyr_latin(text: str) -> str:
    return "".join((_CYR_LAT[c.lower()].upper() if c != c.lower() else _CYR_LAT[c]) if c.lower() in _CYR_LAT else c
                   for c in text)


def _prebase(text: str) -> str:
    """Devanagari ि moved before its consonant, as in visual-order legacy layers (कि stored as िक)."""
    out = list(text)
    for i in range(1, len(out)):
        if out[i] == "\u093f" and out[i - 1] != "\u093f":
            out[i - 1], out[i] = out[i], out[i - 1]
    return "".join(out)


CLEAN_ALL = {"en": ENGLISH, "fr": FRENCH, "es": SPANISH, "ru": RUSSIAN, **CLEAN}


@pytest.mark.parametrize("lang", sorted(CLEAN_ALL))
def test_clean_text_is_not_flagged(lang: str) -> None:
    score = _garbled.garbled_score(CLEAN_ALL[lang])
    assert score is not None
    assert not _garbled.is_garbled(score), score


DAMAGED = {
    "shift-en": _shift(ENGLISH),
    "shift-fr": _shift(FRENCH),
    "cyrillic-as-latin": _cyr_latin(RUSSIAN),
    "legacy-font-arabic": JO_LEGACY_ARABIC,
    "sutonny-bengali": SUTONNY_BENGALI,
    "broken-matra-hindi": BROKEN_MATRA_HINDI,
    "prebase-matra-hindi": _prebase(CLEAN["hi"]),
    "latin-ocr-of-persian": LATIN_OCR_OF_PERSIAN,
    "cp1251-read-as-cp1252": CLEAN["uk"].encode("cp1251").decode("cp1252"),
    "utf8-read-as-cp1252-greek": CLEAN["el"].encode("utf-8").decode("cp1252", "replace"),
    "utf8-read-as-cp1252-arabic": CLEAN["ar"].encode("utf-8").decode("cp1252", "replace"),
    "gbk-read-as-big5": CLEAN["zh-Hans"].encode("gbk").decode("big5", "ignore"),
    "utf8-read-as-gbk-japanese": CLEAN["ja"].encode("utf-8").decode("gbk", "ignore"),
}


@pytest.mark.parametrize("name", sorted(DAMAGED))
def test_garbled_text_is_flagged(name: str) -> None:
    score = _garbled.garbled_score(DAMAGED[name])
    assert score is not None
    assert _garbled.is_garbled(score), score


def test_script_without_a_baseline_has_no_score() -> None:
    assert _garbled.garbled_score(TAMIL) is None


def test_hangul_and_kana_pick_their_own_baselines() -> None:
    m = _garbled._load()
    assert m.script(m.letters(CLEAN["ko"])) == "HANGUL"
    assert m.script(m.letters(CLEAN["ja"])) == "JAPANESE"
    assert m.script(m.letters(CLEAN["zh-Hant"])) == "HAN"


def test_private_use_code_points_and_tatweel_are_dropped() -> None:
    m = _garbled._load()
    assert list(m.letters("ab\uf70acd")) == list(m.letters("abcd"))
    assert list(m.letters("عـــلم")) == list(m.letters("علم"))


@pytest.mark.parametrize("text", ["", "   \n ", "1234 5678 -- 42.00", "Invoice total 420 for pumps"])
def test_short_or_letterless_text_has_no_score(text: str) -> None:
    assert _garbled.garbled_score(text) is None


def test_gate_decision_carries_the_score_for_passed_pages() -> None:
    assert evaluate_ocr_gate_text(_shift(ENGLISH)).garbled_score == pytest.approx(_garbled.garbled_score(_shift(ENGLISH)))
    ok = evaluate_ocr_gate_text(ENGLISH)
    assert ok.reason == "ok" and ok.garbled_score is not None and not _garbled.is_garbled(ok.garbled_score)
    assert evaluate_ocr_gate_text("   ").garbled_score is None


def test_page_ocr_gate_scores_once_per_page(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_w3_ocr_gate import _make_image_and_text_pdf

    _make_image_and_text_pdf(tmp_path / "img.pdf", image_rects=[(48, 48, 200, 200)], lines=[ENGLISH])
    b.add_files("files", str(tmp_path / "img.pdf"), root=str(tmp_path))
    calls: list[str] = []
    real = _garbled.garbled_score

    def spy(text: str) -> float | None:
        calls.append(text)
        return real(text)

    monkeypatch.setattr(_garbled, "garbled_score", spy)
    pages = b.pages("files")
    page = pages.row(pages.rows()[0]["unit_ref"])
    decision = page.ocr_gate()
    assert decision.image_coverage > 0 and not decision.needs_ocr
    assert decision.garbled_score is not None
    assert len(calls) == 1


def test_lone_surrogates_do_not_raise() -> None:
    from laceleaf.pdfs import garbled as _garbled

    score = _garbled.garbled_score("The council approved the contract \ud800 on Tuesday night. " * 10)
    assert score is None or score >= 0
