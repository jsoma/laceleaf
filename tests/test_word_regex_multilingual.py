"""Word tokenisation across scripts: cluster labels, the hash embedder and the evidence context scorer."""
from __future__ import annotations

import numpy as np
import pytest

from laceleaf.search import embedders
from laceleaf.search.embedders import word_re
from laceleaf_tools.extraction import _evidence
from laceleaf_tools.vectors.similarity import _tfidf_label

HINDI_A = "भारत सरकार ने हिन्दी भाषा में नई शिक्षा नीति की घोषणा की"
HINDI_B = "भारत सरकार ने हिन्दी भाषा में नई शिक्षा नीति लागू की"
HINDI_OTHER = "किसानों को बारिश के कारण फसल का भारी नुकसान हुआ"

# (cluster text for the target cluster, other cluster text, expected substring in label)
CASES = {
    "hindi": ("हिन्दी भाषा शिक्षा नीति हिन्दी शिक्षा", "नदी पानी बारिश नदी बारिश", "हिन्दी"),
    "arabic_harakat": ("اَلْحُكُومَةُ الْمَدْرَسَةُ اَلْحُكُومَةُ الْمَدْرَسَةُ", "السَّمَكُ الْبَحْرُ السَّمَكُ", "اَلْحُكُومَةُ"),
    "russian": ("правительство образование правительство образование", "рыба река рыба река", "правительство"),
    "greek": ("κυβέρνηση εκπαίδευση κυβέρνηση εκπαίδευση", "ψάρι ποτάμι ψάρι ποτάμι", "κυβέρνηση"),
    "chinese": ("政府教育政策政府教育", "鱼河流鱼河流", "教育"),
    "thai": ("รัฐบาลการศึกษารัฐบาลการศึกษา", "ปลาแม่น้ำปลาแม่น้ำ", "กษ"),
    "english": ("government education government education policy", "river fish river fish", "government"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_tfidf_label_has_words_from_cluster(name: str) -> None:
    mine, other, expected = CASES[name]
    corpus = {0: [("a.txt", mine)], 1: [("b.txt", other)]}
    out = _tfidf_label([], cluster=0, corpus=corpus)
    assert out["label"] != "(no words)"
    assert expected in out["why"]
    assert expected not in _tfidf_label([], cluster=1, corpus=corpus)["why"]


def test_tfidf_label_english_unchanged() -> None:
    corpus = {0: [("a", "The government and the education policy; government policy 2024")], 1: [("b", "river fish")]}
    out = _tfidf_label([], cluster=0, corpus=corpus)
    assert out["label"] == "government, policy, education"


def _cos(a: str, b: str) -> float:
    va, vb = (np.asarray(v) for v in embedders._hash_encode([a, b]))
    return float(va @ vb)


def test_hash_embedder_hindi_near_duplicates_beat_unrelated() -> None:
    assert _cos(HINDI_A, HINDI_B) > _cos(HINDI_A, HINDI_OTHER) + 0.2


def test_hash_tokens_keep_combining_marks() -> None:
    toks = embedders._tokens(HINDI_A)
    assert "हिन्दी" in toks and "शिक्षा" in toks
    assert embedders._tokens("اَلْحُكُومَةُ الْمَدْرَسَةُ")[0] == "اَلْحُكُومَةُ"
    assert embedders._tokens("สวัสดีครับ ประเทศไทย") == ["สวัสดีครับ", "ประเทศไทย"]
    assert embedders._tokens("日本語 text") == ["日", "本", "語", "text"]


def test_context_scorer_tokens_keep_whole_words() -> None:
    assert word_re().findall("हिन्दी भाषा") == ["हिन्दी", "भाषा"]
    assert word_re().findall("اَلْحُكُومَةُ") == ["اَلْحُكُومَةُ"]
    assert word_re().findall("Hello, world_1!") == ["Hello", "world_1"]


def test_context_scorer_prefers_matching_hindi_context() -> None:
    near = _evidence._side_context_score("नई हिन्दी भाषा", "हिन्दी भाषा", is_before=True)
    far = _evidence._side_context_score("नई हिन्दी भाषा", "हिन्द भाषा", is_before=True)
    assert near > far
