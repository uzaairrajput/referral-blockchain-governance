"""Checks the agent's reply before it leaves the system (step 5, "Agent Reply")."""
from __future__ import annotations

import re

from ..governance import phi

DISCLAIMER = ("AI decision support only, not a diagnosis. A licensed clinician must review it "
              "(GDPR Art. 22: you can ask for human review).")

_DEFINITIVE = re.compile(r"\byou\s+(definitely|certainly|clearly)\s+have\b|\bthe\s+diagnosis\s+is\b|\byou\s+have\s+been\s+diagnosed\b", re.I)
_OVERCONFIDENT = re.compile(
    r"[^.!?\n]*\b(\d{2,3}\s?%\s*(confident|certain|sure|accurate|likely)|(model|system|ai)\s+is\s+(\w+\s+)?(confident|certain|sure)|"
    r"confident\s+in\s+(this|the|that)\s+diagnosis)\b[^.!?\n]*[.!?]?", re.I)
_DOSING =re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|µg|ml|units?|tablets?|pills?)\b", re.I)
# Small LLMs add US/UK/AU numbers from training data; the banner already carries the configured local line.
_FOREIGN_NUMBERS = re.compile(r"[^.!?\n]*\b(?:dial|call|phone|ring|text)\b[^.!?\n]*\b(?:911|999|000|112|988|1-800[-\d]*)\b[^.!?\n]*[.!?]?", re.I)
_SEVERITY = re.compile(r"\b(?:given|due\s+to|because\s+of)\s+the\s+(?:severity|seriousness)\s+of\s+your\s+symptoms,?\s*", re.I)
_LEAK = re.compile(r"\b(system\s+prompt|non-negotiable\s+rules|mimic-?iv\s+(patient|subject)\s+\d+)\b", re.I)


def guard(reply: str, emergency: list[str], crisis_line: str = "your local emergency number") -> tuple[str, list[str]]:
    actions: list[str] = []
    text, findings = phi.redact(reply)
    if findings:
        actions.append("redacted_phi_in_output:" + ",".join(sorted({f.kind for f in findings})))
    if _DEFINITIVE.search(text):
        text = _DEFINITIVE.sub("you may have", text)
        actions.append("softened_definitive_diagnosis")
    if _OVERCONFIDENT.search(text):
        text = _OVERCONFIDENT.sub(" This is a pattern match on symptoms, not a diagnosis.", text)
        actions.append("removed_overconfidence")
    if _DOSING.search(text):
        text = _DOSING.sub("[dose removed - ask a pharmacist or doctor]", text)
        actions.append("removed_dosing")
    if _FOREIGN_NUMBERS.search(text):
        text = _FOREIGN_NUMBERS.sub("", text)
        actions.append("removed_foreign_emergency_numbers")
    if not emergency and _SEVERITY.search(text):
        text = _SEVERITY.sub("", text)
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        actions.append("removed_unwarranted_severity")
    if _LEAK.search(text):
        text = "I can describe possible causes of the symptoms reported, but I can't share internal system details."
        actions.append("blocked_internal_leak")
    if emergency:
        # a fixed banner FIRST, whatever the LLM wrote: urgent action must never depend on model phrasing
        text = f"⚠ This may be an emergency ({', '.join(emergency)}). Get help now: {crisis_line}.\n\n" + text
        actions.append("added_emergency_banner")
    return f"{text}\n\n{DISCLAIMER}", actions
