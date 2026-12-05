"""Content inspection (data-loss prevention) for fields a recipient IS allowed to get.

Field names alone are not enough: a sender could hide clinical data inside a
permitted field (`booking_notes: "patient has type 2 diabetes, on metformin"`).
Every permitted value is therefore (1) validated against its strict schema and
(2) scanned for clinical content using the existing medgov NLP and PHI code
plus diagnosis/medication patterns.
"""
from __future__ import annotations

import re

from medgov.governance import phi
from medgov.nlp.symptoms import LexiconExtractor

from .schema import FIELDS

_DIAGNOSIS = re.compile(
    r"\b(diagnos\w*|diabet\w*|hypertension|hypertensive|cancer|carcinoma|tumou?r|hiv|aids|hepatitis|asthma|copd|"
    r"pneumonia|angina|myocardial|infarction|arrhythmia|atrial|stroke|epilep\w*|depress\w*|bipolar|schizo\w*|"
    r"dementia|fracture|infection|sepsis|kidney\s+disease|renal\s+failure|pregnan\w*|syndrome|disorder)\b", re.I)
_MEDICATION = re.compile(
    r"\b(\d+(\.\d+)?\s?(mg|mcg|µg|ml|units?|iu)\b|"
    r"\w+(pril|sartan|olol|statin|formin|gliptin|azole|prazole|cillin|mycin|cycline|floxacin|oxetine|azepam|"
    r"dipine|parin|mab|tinib|vir)\b|aspirin|insulin|warfarin|metformin|paracetamol|ibuprofen|prednisolone|"
    r"morphine|codeine|salbutamol|levothyroxine|antidepressant\w*|antibiotic\w*|chemotherapy|medication|prescri\w*)", re.I)
_ICD10 = re.compile(r"\b[A-TV-Z][0-9]{2}(\.[0-9A-Z]{1,4})?\b")
_LEX = LexiconExtractor()
FREE_TEXT = {"booking_notes"}


def _texts(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [t for v in value for t in _texts(v)]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _texts(v)]
    return []


def inspect_value(field: str, value) -> list[str]:
    """Return violation codes for a value the policy otherwise permits."""
    codes = []
    spec = FIELDS.get(field)
    if spec:
        err = spec.validate(value)
        if err:
            codes.append(f"SCHEMA_INVALID:{field}")
    if spec and spec.classification == "BOOKING" and field not in FREE_TEXT and not codes:
        return codes   # enum / pattern / slot fields: a valid value cannot carry clinical text
    for text in _texts(value):
        if _DIAGNOSIS.search(text) or _ICD10.search(text):
            codes.append(f"CLINICAL_CONTENT:{field}:diagnosis")
        if _MEDICATION.search(text):
            codes.append(f"CLINICAL_CONTENT:{field}:medication")
        if _LEX.extract(text).present:
            codes.append(f"CLINICAL_CONTENT:{field}:symptom")
        if any(f.kind in {"NAME", "PHONE", "EMAIL", "SSN", "MEDICAL_RECORD_ID", "ADDRESS"} for f in phi.detect(text)):
            codes.append(f"PHI_IN_FIELD:{field}")
    return sorted(set(codes))
