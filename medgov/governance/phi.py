"""PHI detection and redaction based on the HIPAA Safe Harbor identifier list
(45 CFR 164.514(b)(2)). Used on every user question (before NLP / LLM) and on
every agent reply (before it leaves the system).

Regex detection is deterministic and auditable but cannot catch every free-text
name. For production, add a trained de-identification model (e.g. Microsoft
Presidio or a clinical de-id NER model) behind the same `detect()` interface."""
from __future__ import annotations

import re
from dataclasses import dataclass

_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_CAP = r"[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?"

# Order matters: more specific patterns first.
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("URL", re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I)),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MEDICAL_RECORD_ID", re.compile(
        r"\b(?:mrn|medical\s+record(?:\s+(?:number|no\.?))?|subject[_\s]?id|hadm[_\s]?id|stay[_\s]?id|patient\s+(?:id|number|no\.?))"
        r"\s*[:#=]?\s*[A-Za-z0-9-]{3,}", re.I)),
    ("ACCOUNT_ID", re.compile(
        r"\b(?:account|policy|member|insurance|health\s+plan|license|licence|passport)\s*(?:number|no\.?|#|id)?\s*[:#=]?\s*[A-Z0-9-]*\d[A-Z0-9-]{3,}", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")),
    ("DATE", re.compile(
        rf"\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b|\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b"
        rf"|\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"
        rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS}(?:,?\s+\d{{4}})?\b", re.I)),
    ("ADDRESS", re.compile(
        r"\b\d{1,5}\s+(?:[A-Za-z]+\s){1,3}(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|way|place|pl)\b\.?", re.I)),
    ("ZIP", re.compile(r"\b\d{5}(?:-\d{4})?\b")),
    ("AGE_OVER_89", re.compile(r"\b(?:9\d|1[0-2]\d)\s*(?:-|\s)?(?:years?(?:\s|-)old|y/?o|yrs?)\b", re.I)),
    ("LONG_ID", re.compile(r"\b\d{7,}\b")),
    # Names: self-introductions, titles, "patient X", possessives "John Smith's".
    ("NAME", re.compile(rf"(?i:\bmy\s+name\s+is|\bname\s*:|\bi\s+am|\bi'm|\bthis\s+is)\s+({_CAP}(?:\s+{_CAP})?)")),
    ("NAME", re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof)\.?\s+{_CAP}(?:\s+{_CAP})?")),
    ("NAME", re.compile(rf"(?i:\bpatient(?:\s+named)?)\s+{_CAP}(?:\s+{_CAP})?")),
    ("NAME", re.compile(rf"\b{_CAP}\s+{_CAP}(?='s\b)")),
]

# Capitalised words that are not names (avoid "I am Feeling" style false hits).
_NOT_NAMES = {
    "Feeling", "Having", "Not", "Very", "So", "Really", "Sick", "Tired", "Fine", "Okay", "Ok", "Worried",
    "Scared", "Pregnant", "Diabetic", "Asthmatic", "The", "A", "An", "In", "At", "Experiencing", "Getting",
}


@dataclass(frozen=True)
class PHIFinding:
    kind: str
    start: int
    end: int
    text: str


def detect(text: str) -> list[PHIFinding]:
    found: list[PHIFinding] = []
    taken = [False] * (len(text) + 1)
    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            # For self-intro NAME pattern only the captured name is PHI.
            start, end = (m.start(1), m.end(1)) if m.lastindex else (m.start(), m.end())
            span = text[start:end]
            if kind == "NAME" and span.split()[0] in _NOT_NAMES:
                continue
            if any(taken[start:end]):
                continue
            for i in range(start, end):
                taken[i] = True
            found.append(PHIFinding(kind, start, end, span))
    return sorted(found, key=lambda f: f.start)


def redact(text: str, findings: list[PHIFinding] | None = None) -> tuple[str, list[PHIFinding]]:
    findings = detect(text) if findings is None else findings
    out = text
    for f in sorted(findings, key=lambda f: f.start, reverse=True):
        out = out[: f.start] + f"[{f.kind}]" + out[f.end:]
    return out, findings
