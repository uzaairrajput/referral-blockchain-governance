"""Symptom extraction (the diagram's "BioBERT-based NER") and normalisation
("Symptom Normalization: Fever | Cough | Chest Pain").

Two extractors share one normaliser:
* LexiconExtractor - offline, deterministic clinical lexicon with negation
  handling (NegEx-style). Default.
* HFNERExtractor - any Hugging Face token-classification model from the
  BioBERT family (set NER_MODEL, e.g. "d4data/biomedical-ner-all"). Its spans
  are mapped onto the same canonical vocabulary. Models are cached under
  HF_HOME, which this project points at the D: drive.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

# canonical symptom -> surface forms (lower-case)
SYMPTOM_LEXICON: dict[str, list[str]] = {
    "fever": ["fever", "febrile", "high temperature", "temperature", "pyrexia", "feverish", "hot and cold"],
    "chills": ["chills", "rigors", "shivering"],
    "cough": ["cough", "coughing", "productive cough", "dry cough"],
    "shortness_of_breath": ["shortness of breath", "short of breath", "sob", "dyspnea", "dyspnoea", "breathless",
                            "difficulty breathing", "trouble breathing", "can't breathe", "cant breathe", "hard to breathe"],
    "wheezing": ["wheezing", "wheeze"],
    "chest_pain": ["chest pain", "chest tightness", "chest pressure", "tight chest", "pain in my chest", "pain in chest",
                   "chest discomfort", "angina"],
    "palpitations": ["palpitations", "heart racing", "racing heart", "heart pounding", "irregular heartbeat", "skipped beats"],
    "syncope": ["syncope", "fainted", "fainting", "passed out", "blacked out", "loss of consciousness"],
    "dizziness": ["dizziness", "dizzy", "lightheaded", "light-headed", "vertigo", "room spinning"],
    "headache": ["headache", "head ache", "migraine", "head pain", "head hurts", "head is pounding"],
    "neck_stiffness": ["stiff neck", "neck stiffness"],
    "confusion": ["confusion", "confused", "altered mental status", "disoriented", "disorientation"],
    "weakness": ["weakness", "weak"],
    "numbness": ["numbness", "numb", "tingling", "pins and needles"],
    "slurred_speech": ["slurred speech", "slurring", "trouble speaking", "difficulty speaking"],
    "facial_droop": ["facial droop", "face drooping", "face droop", "drooping face"],
    "vision_changes": ["blurred vision", "blurry vision", "double vision", "vision loss", "loss of vision"],
    "seizure": ["seizure", "seizures", "convulsion", "convulsions", "fit"],
    "abdominal_pain": ["abdominal pain", "stomach pain", "stomach ache", "stomachache", "belly pain", "abd pain",
                       "tummy ache", "cramps", "abdominal cramps", "pain in my stomach"],
    "nausea": ["nausea", "nauseous", "nauseated", "queasy", "feel sick"],
    "vomiting": ["vomiting", "vomit", "vomited", "throwing up", "threw up", "emesis"],
    "diarrhea": ["diarrhea", "diarrhoea", "loose stools", "watery stools", "runs"],
    "blood_in_stool": ["blood in stool", "bloody stool", "black stool", "melena", "rectal bleeding"],
    "dysuria": ["dysuria", "burning urination", "painful urination", "burns when i pee", "burning when i pee",
                "pain when urinating", "burning when urinating"],
    "urinary_frequency": ["urinary frequency", "frequent urination", "peeing a lot", "urinating often", "urgency"],
    "hematuria": ["hematuria", "blood in urine", "bloody urine"],
    "flank_pain": ["flank pain", "side pain", "kidney pain"],
    "back_pain": ["back pain", "backache", "lower back pain", "back hurts"],
    "joint_pain": ["joint pain", "arthralgia", "knee pain", "hip pain", "shoulder pain", "ankle pain", "wrist pain"],
    "swelling": ["swelling", "swollen", "edema", "oedema", "leg swelling"],
    "injury": ["fall", "fell", "injury", "injured", "trauma", "sprain", "twisted", "accident", "hit my"],
    "fatigue": ["fatigue", "tired", "exhausted", "exhaustion", "lethargic", "lethargy", "malaise"],
    "body_aches": ["body aches", "body ache", "myalgia", "muscle aches", "muscle pain", "aching all over"],
    "sore_throat": ["sore throat", "throat pain", "pharyngitis", "scratchy throat"],
    "runny_nose": ["runny nose", "rhinorrhea", "nasal congestion", "congestion", "stuffy nose", "sneezing"],
    "loss_of_smell": ["loss of smell", "loss of taste", "anosmia", "can't smell", "cant smell"],
    "rash": ["rash", "hives", "urticaria", "itchy skin", "itching", "skin redness", "spots"],
    "facial_swelling": ["lip swelling", "swollen lips", "facial swelling", "swollen face", "tongue swelling",
                        "swollen tongue", "throat swelling"],
    "sweating": ["sweating", "sweaty", "diaphoresis", "diaphoretic", "night sweats", "cold sweat"],
    "anxiety": ["anxiety", "anxious", "panic", "panic attack", "nervous"],
    "depressed_mood": ["depressed", "depression", "hopeless", "low mood", "sad all the time"],
    "suicidal_ideation": ["suicidal", "suicide", "kill myself", "end my life", "want to die", "self harm", "self-harm"],
    "insomnia": ["insomnia", "can't sleep", "cant sleep", "trouble sleeping"],
}

# Everyday ("lay") wording patients actually use. Added after blind testing
# showed textbook terms alone miss about half of real-language symptoms.
LAY_TERMS: dict[str, list[str]] = {
    "fever": ["burning up", "temp", "high temp", "running a temperature", "running a fever", "hot to the touch",
              "spiking a fever", "spiking a temperature"],
    "body_aches": ["ache everywhere", "aching everywhere", "achy", "aches and pains", "everything aches"],
    "sweating": ["clammy", "drenched in sweat", "soaked in sweat", "sweating buckets"],
    "palpitations": ["irregular heartbeat", "heartbeat is irregular", "fluttering", "heart flutters"],
    "syncope": ["almost fainted", "nearly fainted", "collapsed", "woke up on the floor", "lost consciousness",
                "keeled over"],
    "vomiting": ["puking", "puke", "puked", "throw up", "chucking up"],
    "diarrhea": ["loose motions", "the runs", "the trots"],
    "abdominal_pain": ["upset stomach", "cramping", "stomach cramps", "abdominal ache", "stomach hurts"],
    "dysuria": ["hurts to pee", "hurts when i pee", "stings when i pee", "burning pee"],
    "injury": ["rolled my ankle", "slipped", "landed on", "pulled my back", "pulled a muscle", "knocked my",
               "crashed", "got hit"],
    "rash": ["itchy bumps", "bumps", "blotchy", "blotches", "itches", "itchy"],
    "fatigue": ["no energy", "low energy", "drained", "worn out", "wiped out"],
    "depressed_mood": ["worthless", "feeling empty", "don't want to get out of bed", "no motivation"],
    "anxiety": ["worrying", "can't stop worrying", "on edge", "panicky"],
    "weakness": ["no strength"],
}
for _canon, _forms in LAY_TERMS.items():
    SYMPTOM_LEXICON[_canon] = SYMPTOM_LEXICON[_canon] + [f for f in _forms if f not in SYMPTOM_LEXICON[_canon]]

SYMPTOM_VOCAB: list[str] = sorted(SYMPTOM_LEXICON)

_NEGATORS = re.compile(r"\b(no|not|denies|denied|deny|without|negative\s+for|free\s+of|never|nor|absence\s+of|don'?t\s+have|do\s+not\s+have|haven'?t\s+had)\b", re.I)
_CLAUSE_BREAK = re.compile(r"[.;,!?]|\b(but|however|although|though|except|and\s+now)\b", re.I)


def display_name(canonical: str) -> str:
    return canonical.replace("_", " ").title()


@dataclass(frozen=True)
class Extraction:
    present: list[str]
    negated: list[str]
    engine: str


def _build_matchers():
    pairs = [(form, canon) for canon, forms in SYMPTOM_LEXICON.items() for form in forms]
    pairs.sort(key=lambda p: -len(p[0]))  # longest match first
    return [(re.compile(r"(?<![a-z])" + re.escape(form).replace(r"\ ", r"\s+") + r"(?![a-z])", re.I), canon)
            for form, canon in pairs]


# Patients often put the body part first ("my throat is sore", "pressure in my
# chest"). These patterns cover that word order generally, not specific phrases.
_POSS = r"(?:my\s+|the\s+|his\s+|her\s+|their\s+)?"
_IS = r"(?:is\s+|are\s+|was\s+|were\s+|feels?\s+|felt\s+|keeps?\s+|kept\s+|has\s+been\s+|had\s+been\s+|got\s+|went\s+)?(?:really\s+|very\s+|so\s+|a\s+bit\s+)?"
_PHRASE_PATTERNS: list[tuple[str, str]] = [
    (rf"throat\s+{_IS}(?:sore|scratchy|painful|hurts|hurting|burning|raw)", "sore_throat"),
    (rf"nose\s+{_IS}(?:running|runny|blocked|stuffed|stuffy|congested)", "runny_nose"),
    (rf"(?:pain|pressure|tightness|ache|heaviness|discomfort|squeezing)\s+(?:in|on|across|around)\s+{_POSS}chest", "chest_pain"),
    (rf"chest\s+{_IS}(?:hurts|hurting|tight|heavy|aching|painful|squeezing)", "chest_pain"),
    (rf"heart\s+{_IS}(?:racing|races|pounding|pounds|fluttering|flutters|skipping|skips|beating\s+fast|irregular)", "palpitations"),
    (rf"speech\s+{_IS}(?:slurred|slurring|garbled)", "slurred_speech"),
    (rf"face\s+{_IS}(?:drooping|droops|droopy|sagging)", "facial_droop"),
    (rf"blood\s+in\s+{_POSS}(?:stool|poo|poop|bowel\s+movement)s?", "blood_in_stool"),
    (rf"blood\s+in\s+{_POSS}(?:urine|pee)", "hematuria"),
    (r"(?:need|have|having|needing)\s+to\s+(?:go|pee|urinate)\s+(?:all\s+the\s+time|constantly|a\s+lot|often|frequently)", "urinary_frequency"),
    (rf"(?:lips?|tongue|face|eyes?)\s+{_IS}(?:swelling|swollen|puffy|puffing\s+up)", "facial_swelling"),
    (rf"head\s+{_IS}(?:pounding|throbbing|hurts|hurting|aching|splitting|killing\s+me)", "headache"),
    (r"(?:can'?t|cannot|struggling\s+to|hard\s+to)\s+(?:catch\s+(?:my\s+)?)?breath", "shortness_of_breath"),
    (rf"(?:stomach|belly|tummy|abdomen)\s+{_IS}(?:hurts|hurting|aching|painful|cramping|upset)", "abdominal_pain"),
    (rf"neck\s+{_IS}(?:stiff|rigid)", "neck_stiffness"),
    (rf"back\s+{_IS}(?:hurts|hurting|aching|killing\s+me)", "back_pain"),
    # added after blind set v2
    (rf"(?:weight|elephant|pressing|crushing|something\s+heavy|sitting|squeezing)\s+(?:\w+\s+){{0,2}}(?:on|across)\s+{_POSS}chest", "chest_pain"),
    (rf"heart\s?beat\s+{_IS}(?:irregular|fast|racing|pounding|all\s+over\s+the\s+place)", "palpitations"),
    (rf"heart\s+{_IS}beating\s+(?:fast|irregularly|really\s+fast|out\s+of\s+my\s+chest)", "palpitations"),
    (rf"(?:can'?t|cannot|unable\s+to|couldn'?t)\s+(?:lift|move|raise|feel)\s+{_POSS}(?:arm|leg|hand|foot)", "weakness"),
    (rf"(?:arm|leg|hand|side)\s+(?:went|is|has\s+gone|feels)\s+(?:weak|limp|dead|heavy)", "weakness"),
    (rf"(?:words?|speech)\s+{_IS}(?:jumbled|muddled|mixed\s+up|not\s+making\s+sense)|jumbled\s+words", "slurred_speech"),
    (rf"(?:pain|ache|cramps?|cramping)\s+in\s+(?:the\s+)?(?:(?:lower|upper)\s+)?(?:(?:right|left)\s+)?(?:side\s+)?(?:of\s+)?{_POSS}(?:belly|stomach|abdomen|tummy)", "abdominal_pain"),
    (r"(?:stings?|stinging|burns?|burning|hurts?|painful)\s+(?:\w+\s+)?(?:when|while|to)\s+(?:i\s+)?(?:pee|peeing|urinate|urinating|wee)", "dysuria"),
    (r"(?:need|needing|have|having|keep\s+needing)\s+to\s+(?:go|pee|urinate|wee)\s+(?:urgently|right\s+away|all\s+the\s+time|constantly|a\s+lot|often|frequently)", "urinary_frequency"),
    (r"swollen\s+(?:lips?|tongue|face|eyes?|eyelids?)", "facial_swelling"),
    (rf"(?:lips?|tongue|face|eyes?)\s+{_IS}puffed\s+up", "facial_swelling"),
]

_MATCHERS = ([(re.compile(r"(?<![a-z])" + p + r"(?![a-z])", re.I), c) for p, c in _PHRASE_PATTERNS]
             + _build_matchers())


_SURFACE_TO_CANON = {form: canon for canon, forms in SYMPTOM_LEXICON.items() for form in forms}
_SINGLE_WORD_FORMS = [f for f in _SURFACE_TO_CANON if " " not in f and len(f) >= 4]
_COMMON_WORDS = {"feel", "feels", "felt", "week", "weeks", "never", "fine", "have", "having", "tried", "head",
                 "back", "since", "with", "that", "this", "from", "still", "some", "really", "rest", "fell",
                 "faint", "sweet", "word", "words", "cold", "hold", "told", "coffee", "night", "light", "right"}


def normalise(span: str) -> str | None:
    """Map a free-text symptom span (e.g. from NER) to a canonical symptom.
    Exact lexicon match first, then fuzzy match for misspellings ("diarhea")."""
    s = span.lower().strip()
    for pat, canon in _MATCHERS:
        if pat.search(s):
            return canon
    if len(s) >= 4:
        close = difflib.get_close_matches(s, _SURFACE_TO_CANON.keys(), n=1, cutoff=0.85)
        if close and close[0][0] == s[0]:
            return _SURFACE_TO_CANON[close[0]]
    return None


def covered_mask(text: str) -> list[bool]:
    """Characters already explained by an exact lexicon/phrase match."""
    taken = [False] * (len(text) + 1)
    for pat, _ in _MATCHERS:
        for m in pat.finditer(text):
            for i in range(m.start(), m.end()):
                taken[i] = True
    return taken


def _is_negated(text: str, start: int) -> bool:
    window = text[max(0, start - 60): start]
    breaks = list(_CLAUSE_BREAK.finditer(window))
    if breaks:
        window = window[breaks[-1].end():]
    return bool(_NEGATORS.search(window))


class LexiconExtractor:
    engine = "clinical-lexicon+negex"

    def extract(self, text: str) -> Extraction:
        taken = [False] * (len(text) + 1)
        present, negated = [], []
        for pat, canon in _MATCHERS:
            for m in pat.finditer(text):
                if any(taken[m.start():m.end()]):
                    continue
                for i in range(m.start(), m.end()):
                    taken[i] = True
                target = negated if _is_negated(text, m.start()) else present
                if canon not in target:
                    target.append(canon)
        # misspelling-tolerant pass over words not already matched ("diarhea", "fevr")
        for m in re.finditer(r"[A-Za-z]{4,}", text):
            if any(taken[m.start():m.end()]) or m.group().lower() in _COMMON_WORDS:
                continue
            # a capitalised word mid-sentence is a name/place ("Spain"), never a misspelt symptom
            if m.group()[0].isupper() and m.start() > 0 and not re.search(r"[.!?]\s*$", text[:m.start()]):
                continue
            word = m.group().lower()
            close = difflib.get_close_matches(word, _SINGLE_WORD_FORMS, n=1, cutoff=0.85)
            # typos almost never change the first letter; requiring it stops one real word
            # turning into another (e.g. "stinging" -> "tingling" -> numbness -> stroke)
            if close and close[0][0] == word[0]:
                canon = _SURFACE_TO_CANON[close[0]]
                target = negated if _is_negated(text, m.start()) else present
                if canon not in target:
                    target.append(canon)
        negated = [n for n in negated if n not in present]
        return Extraction(sorted(present), sorted(negated), self.engine)


class HFNERExtractor:
    """BioBERT-family NER. Falls back to the lexicon for anything it misses."""

    SYMPTOM_LABELS = {"sign_symptom", "symptom", "disease_disorder", "problem", "disease"}

    def __init__(self, model_name: str):
        from transformers import pipeline  # imported lazily: heavy
        self.engine = f"hf-ner:{model_name}+lexicon"
        self._ner = pipeline("token-classification", model=model_name, aggregation_strategy="simple")
        self._lex = LexiconExtractor()

    def extract(self, text: str) -> Extraction:
        base = self._lex.extract(text)
        present, negated = set(base.present), set(base.negated)
        for ent in self._ner(text):
            label = str(ent.get("entity_group", "")).lower()
            if label not in self.SYMPTOM_LABELS:
                continue
            # use the original text slice (wordpiece "##" fragments are unusable)
            canon = normalise(text[int(ent["start"]):int(ent["end"])])
            if not canon:
                continue
            (negated if _is_negated(text, int(ent["start"])) else present).add(canon)
        negated -= present
        return Extraction(sorted(present), sorted(negated), self.engine)


def build_extractor(model_name: str = "", semantic_model: str = ""):
    """lexicon (+ BioBERT NER if `model_name`) (+ meaning-based matching if `semantic_model`)."""
    base = LexiconExtractor()
    if model_name:
        try:
            base = HFNERExtractor(model_name)
        except Exception as exc:  # missing model offline etc.
            print(f"[nlp] NER model '{model_name}' unavailable ({exc}); using lexicon")
    if semantic_model:
        try:
            from .semantic import SemanticExtractor
            return SemanticExtractor(base=base, model_name=semantic_model)
        except Exception as exc:
            print(f"[nlp] semantic model '{semantic_model}' unavailable ({exc}); continuing without it")
    return base
