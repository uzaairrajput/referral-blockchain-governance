import os
from pathlib import Path

import pytest

from medgov.nlp.symptoms import LexiconExtractor, build_extractor

LEX = LexiconExtractor()


@pytest.mark.parametrize("text,present,negated", [
    ("fever, cough and shortness of breath, no chest pain", {"fever", "cough", "shortness_of_breath"}, {"chest_pain"}),
    ("Bad diarhea since last night, no fevr", {"diarrhea"}, {"fever"}),
    ("coughng and wheezng", {"cough", "wheezing"}, set()),
    ("I have a sweet tooth and drink coffee at night", set(), set()),
    ("denies headache but has nausea", {"nausea"}, {"headache"}),
])
def test_lexicon(text, present, negated):
    e = LEX.extract(text)
    assert set(e.present) == present and set(e.negated) == negated


BIOBERT = "alvaroalon2/biobert_diseases_ner"
_hf_home = Path(os.getenv("HF_HOME", "D:/blockchain-implementation/.cache/huggingface"))


@pytest.mark.skipif(not (_hf_home / "hub" / "models--alvaroalon2--biobert_diseases_ner").exists(),
                    reason="BioBERT model not downloaded")
def test_biobert_ner(monkeypatch):
    monkeypatch.setenv("HF_HOME", str(_hf_home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    ext = build_extractor(BIOBERT)
    assert ext.engine.startswith("hf-ner")
    e = ext.extract("Patient reports chest pressure, diaphoresis and nausea. Denies vomiting.")
    assert {"chest_pain", "sweating", "nausea"} <= set(e.present) and "vomiting" in e.negated


def test_fuzzy_does_not_turn_real_words_into_symptoms():
    # "stinging" ~ "tingling" once mapped a UTI to numbness -> stroke at 87%
    assert "numbness" not in LEX.extract("Stinging when urinating").present
    assert "injury" not in LEX.extract("I am going on holiday to Spain in June").present   # not "sprain"
    assert LEX.extract("Bad diarhea, no fevr").present == ["diarrhea"]                     # real typos still work


@pytest.mark.parametrize("text,expected", [
    ("Elephant sitting on my chest, clammy", {"chest_pain", "sweating"}),
    ("Grandad can't lift his arm and his words are jumbled", {"weakness", "slurred_speech"}),
    ("heart was pounding", {"palpitations"}),
    ("Keep needing to pee urgently", {"urinary_frequency"}),
])
def test_lay_language(text, expected):
    assert expected <= set(LEX.extract(text).present)


MINILM = _hf_home / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
NON_MEDICAL = ["The weather is cold and rainy today", "My phone battery drains really fast",
               "I need a sick note for my employer", "I ran a marathon last month", "How do I reset my password"]


@pytest.mark.skipif(not MINILM.exists(), reason="MiniLM not downloaded")
def test_semantic_extractor(monkeypatch):
    monkeypatch.setenv("HF_HOME", str(_hf_home)); monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    ext = build_extractor("", "sentence-transformers/all-MiniLM-L6-v2")
    assert "semantic" in ext.engine
    for t in NON_MEDICAL:
        assert ext.extract(t).present == [], t
    e = ext.extract("Sharp pain in the lower right of my belly, no fever")
    assert "abdominal_pain" in e.present and "back_pain" not in e.present and "fever" in e.negated


def test_blind_set_is_frozen():
    import hashlib
    from medgov.ml import evaluate
    digest = hashlib.sha256(evaluate.BLIND_PATH.read_bytes()).hexdigest()
    assert digest == "eaf96f61d7f8cf881f13d9e84716bf5620d1922ee34a01558f66bbe0489b93c9", "blind set was edited"
