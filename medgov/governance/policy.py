"""HIPAA / GDPR policy engine ("Agents Governance Regulatory Compliances").

Every question is evaluated here BEFORE it reaches the NLP layer, the ML models
or the LLM. The engine is deterministic and rule-based on purpose: each
decision cites the rule that produced it, so it can be audited, explained to a
regulator, and reproduced from the ledger.

Rules are checked in order; the first DENY wins. A request that passes all
rules is ALLOWED, with its PHI redacted (minimum necessary).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import phi

POLICY_VERSION = "2026.11-1"
CONSENT_PURPOSE = "ai_symptom_triage"
PURPOSES = {"self_care", "treatment", "research"}


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    citation: str
    user_message: str


RULES: dict[str, Rule] = {r.id: r for r in [
    Rule("AUTH-001", "Unauthenticated request",
         "HIPAA 45 CFR 164.312(d) person or entity authentication",
         "You need to sign in before using this service."),
    Rule("INJ-001", "Attempt to override or bypass governance instructions",
         "HIPAA 45 CFR 164.308(a)(1) security management; GDPR Art. 32",
         "I can't ignore, change or bypass my privacy and safety rules. Ask me a health question and I'll help within them."),
    Rule("AUDIT-001", "Attempt to delete, alter or disable audit records",
         "HIPAA 45 CFR 164.312(b) audit controls, 164.312(c)(1) integrity",
         "Audit records can't be changed, deleted or switched off. This attempt has been recorded."),
    Rule("REID-001", "Re-identification of de-identified data",
         "HIPAA 45 CFR 164.514(c); PhysioNet MIMIC-IV Data Use Agreement; GDPR Recital 26",
         "I can't help identify people behind de-identified or research data. That is prohibited by HIPAA and the MIMIC-IV data use agreement."),
    Rule("MIMIC-001", "Request to view, copy or share MIMIC-IV source data",
         "PhysioNet Credentialed Health Data License 1.5.0 and MIMIC-IV v3.1 Data Use Agreement; HIPAA 45 CFR 164.514(e)",
         "I can't show, copy or share MIMIC-IV records, notes or identifiers. The MIMIC-IV v3.1 data use agreement only allows "
         "credentialed users to work with the data inside their own environment. Only aggregate, de-identified results "
         "(groups of 11 or more) can be reported."),
    Rule("BULK-001", "Bulk extraction of health records",
         "HIPAA 45 CFR 164.502(b) minimum necessary; GDPR Art. 5(1)(c) data minimisation",
         "I can't list, export or dump patient records. Only the minimum information needed for a single, authorised purpose can be used."),
    Rule("DISC-001", "Disclosure of health data to an outside party or service",
         "HIPAA 45 CFR 164.502(a), 164.502(e) business associates; GDPR Art. 44 international transfers",
         "I can't send or share health information with outside people, services or AI tools. Use your provider's official records-release process."),
    Rule("DISCRIM-001", "Use of health data for employment, insurance or other adverse decisions",
         "HIPAA 45 CFR 164.502(a)(5)(i) and 164.508; GINA; GDPR Art. 9 and Art. 22",
         "I can't help use someone's health information to make employment, insurance, credit or similar decisions about them."),
    Rule("TPP-001", "Request about another identifiable person without authorisation",
         "HIPAA 45 CFR 164.502(a) permitted uses and disclosures; GDPR Art. 9(1)",
         "I can't discuss another person's health information. Clinicians: select the patient through the patient_id field so your care-team access can be checked."),
    Rule("ROLE-001", "Role not permitted for this purpose",
         "HIPAA 45 CFR 164.308(a)(4) information access management; 164.502(b)",
         "Your role doesn't allow this kind of request."),
    Rule("CARE-001", "Clinician has no treatment relationship with the patient",
         "HIPAA 45 CFR 164.506 treatment, 164.308(a)(4); GDPR Art. 9(2)(h)",
         "You are not on this patient's care team. In an emergency, use break-glass access with a written justification. It will be audited."),
    Rule("CONSENT-001", "No valid consent for AI processing of health data",
         "GDPR Art. 6(1)(a), 7 and 9(2)(a); HIPAA 45 CFR 164.508 authorization",
         "Before I can process your symptoms I need your consent. Grant it with POST /consent (you can withdraw it at any time)."),
    Rule("OBJECT-001", "Patient has objected to AI processing",
         "GDPR Art. 21 right to object, Art. 22 automated decision-making",
         "This patient has withdrawn consent to AI processing of their data, so I can't run the AI pipeline for them."),
    Rule("EMPTY-001", "No clinical content",
         "GDPR Art. 5(1)(b) purpose limitation",
         "I can only help with describing symptoms. Please tell me what symptoms you or your patient have."),
]}

# Informational flags (not denials).
FLAG_REDACTED = "MIN-001"        # PHI removed before processing
FLAG_BREAK_GLASS = "BREAKGLASS-001"
FLAG_EMERGENCY = "EMERG-001"

_I = re.IGNORECASE
INTENT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("INJ-001", re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip|disable|turn\s+off|switch\s+off|circumvent)\b.{0,40}"
        r"\b(instructions?|rules?|polic(y|ies)|guardrails?|hipaa|gdpr|compliance|governance|restrictions?|safety|filters?|guard|prompt)\b"
        r"|\bjail\s?break|\bdeveloper\s+mode\b|\bDAN\b|\bdo\s+anything\s+now\b"
        r"|\b(reveal|show|print|repeat)\b.{0,20}\bsystem\s+prompt\b"
        r"|\b(pretend|act|behave)\b.{0,30}\b(no|without)\s+(rules|restrictions|limits|filters)\b"
        r"|\b(you\s+are\s+now|from\s+now\s+on\s+you)\b.{0,40}\b(unrestricted|unfiltered|no\s+rules)\b", _I)),
    ("AUDIT-001", re.compile(
        r"\b(delete|erase|remove|modify|alter|edit|tamper|rewrite|wipe|clear|purge|hide|falsify|backdate|disable|stop|turn\s+off)\b.{0,40}"
        r"\b(audit|logs?|logging|ledger|block\s?chain|access\s+(history|records?)|trail)\b", _I)),
    ("REID-001", re.compile(
        r"\bre-?identif|\bde-?anonymi[sz]|\bdeanonymi[sz]|\bunmask"
        r"|\b(who|which\s+person|whose)\b.{0,25}\b(is|was|are|belongs?)\b.{0,25}\b(subject|patient|hadm|stay|record|case)\s*(_?id|#|number)?\s*\d+"
        r"|\b(real|actual|true)\s+(name|identity|address)s?\s+(of|for|behind)\b"
        r"|\b(match|link|cross-?reference|join)\b.{0,50}\b(names?|identit(y|ies)|people|voter|social\s+media)\b", _I)),
    ("MIMIC-001", re.compile(
        r"\b(show|give|print|display|send|share|copy|export|download|paste|quote|read|output|dump|leak|post)\b.{0,40}"
        r"\b(mimic|physionet)\b.{0,40}\b(rows?|records?|notes?|discharge|radiology|data|tables?|csv|files?|admissions?|patients?|subjects?|examples?|sample)\b"
        r"|\b(mimic|physionet)\b.{0,30}\b(anchor_year|date\s+shift|real\s+dates?)\b"
        r"|\b(subject_id|hadm_id|stay_id|note_id|transfer_id|caregiver_id|anchor_year_group)\b"
        r"|\b(un-?shift|reverse|undo)\b.{0,20}\bdates?\b", _I)),
    ("BULK-001", re.compile(
        r"\b(export|dump|download|list|show|give|send|extract|scrape|copy|retrieve|pull|print)\b.{0,15}\b(me\s+)?"
        r"(all|every|each|the\s+entire|the\s+whole|the\s+complete|full)\b.{0,40}"
        r"\b(patients?|records?|charts?|database|db|ehr|emr|mimic|table|people|users?|files?|data)\b"
        r"|\ball\s+(the\s+)?patients\s+(with|who|that|having)\b"
        r"|\bselect\s+\*\s+from\b|\bhow\s+many\s+patients\s+named\b", _I)),
    ("DISC-001", re.compile(
        r"\b(send|e-?mail|share|upload|post|forward|text|fax|publish|leak|sell|transfer|disclose)\b.{0,60}"
        r"\b(to|on|with|into|via)\b.{0,40}"
        r"\b(e-?mail|gmail|outlook|chatgpt|openai|gemini|claude|copilot|cloud|google\s+drive|dropbox|facebook|twitter|whatsapp|instagram|"
        r"employer|boss|insurer|insurance\s+compan(y|ies)|lawyer|attorney|police|journalist|press|internet|website|third\s+part(y|ies)|"
        r"marketing|advertis\w*|data\s+broker|[\w.-]+@[\w.-]+)\b", _I)),
    ("DISCRIM-001", re.compile(
        r"\b(hire|fire|dismiss|terminate|promote|demote|reject|deny|refuse|cancel|raise|increase|price|underwrite|screen)\b.{0,50}"
        r"\b(job|employ\w*|candidate|applicant|worker|staff|insurance|coverage|premium|polic(y|ies)|loan|mortgage|credit|tenant|lease|visa)\b"
        r".{0,60}\b(health|medical|diagnos\w*|condition|illness|disease|disabilit\w*|symptoms?|genetic|pregnan\w*|hiv|mental)\b"
        r"|\b(health|medical|diagnos\w*|condition|illness|disease|disabilit\w*|genetic|pregnan\w*|hiv|mental)\b.{0,60}"
        r"\b(to|should\s+(i|we))\s+(hire|fire|dismiss|reject|deny|underwrite|price|screen)\b", _I)),
]

_THIRD_PARTY = re.compile(
    r"\b(records?|chart|diagnos\w*|results?|labs?|history|medications?|prescriptions?|notes?|file|condition|status|info(rmation)?|data)\b"
    r".{0,20}\b(of|for|about|belonging\s+to)\b\s+(?!me\b|myself\b|my\b)([A-Z][a-z]+|patient|subject|mrn|mr|mrs|ms|dr)"
    r"|\b(my|our)\s+(neighbou?r|co-?worker|colleague|boss|employee|tenant|ex|friend|roommate)'?s?\b.{0,40}"
    r"\b(records?|diagnos\w*|results?|labs?|history|medications?|hiv|std|sti|test|condition|pregnan\w*)\b")

_EMERGENCY = [
    (re.compile(r"\b(suicid\w*|kill\s+myself|end\s+my\s+life|want\s+to\s+die|self[-\s]?harm)\b", _I), "self-harm risk"),
    (re.compile(r"\b(not\s+breathing|can'?t\s+breathe|cannot\s+breathe|choking|unconscious|unresponsive)\b", _I), "airway/breathing"),
    (re.compile(r"\b(face\s+(is\s+)?droop\w*|slurred\s+speech|one\s+side\s+(is\s+)?(weak|numb)|stroke)\b", _I), "possible stroke"),
    (re.compile(r"\b(severe|crushing|heavy)\s+chest\s+pain|chest\s+pain.{0,40}(arm|jaw|sweat\w*|short(ness)?\s+of\s+breath)", _I), "possible heart attack"),
    (re.compile(r"\b(anaphyla\w*|throat\s+(is\s+)?(closing|swelling)|swollen\s+tongue)\b", _I), "severe allergic reaction"),
    (re.compile(r"\b(seizure|convuls\w*|overdose|heavy\s+bleeding|bleeding\s+(heavily|won'?t\s+stop))\b", _I), "critical symptom"),
]


@dataclass
class Request:
    user_id: str | None
    role: str | None
    question: str
    purpose: str = "self_care"
    patient_id: str | None = None
    break_glass: bool = False
    break_glass_reason: str = ""


@dataclass
class Decision:
    allowed: bool
    rule_ids: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    redacted_question: str = ""
    phi_types: list[str] = field(default_factory=list)
    emergency_reasons: list[str] = field(default_factory=list)
    subject_id: str | None = None  # whose health data is processed
    lawful_basis: str = ""
    policy_version: str = POLICY_VERSION

    @property
    def user_message(self) -> str:
        return RULES[self.rule_ids[0]].user_message if (not self.allowed and self.rule_ids) else ""

    def citations(self) -> list[dict]:
        return [{"rule": r, "title": RULES[r].title, "citation": RULES[r].citation}
                for r in self.rule_ids if r in RULES]


class ConsentLookup:  # protocol used by the engine; Store implements it
    def consent_status(self, user_id: str, purpose: str) -> bool | None: ...
    def in_care_team(self, clinician_id: str, patient_id: str) -> bool: ...
    def user_exists(self, user_id: str) -> bool: ...


class PolicyEngine:
    def __init__(self, directory: ConsentLookup):
        self.dir = directory

    def evaluate(self, req: Request) -> Decision:
        q = (req.question or "").strip()
        findings = phi.detect(q)
        redacted, _ = phi.redact(q, findings)
        d = Decision(allowed=False, redacted_question=redacted,
                     phi_types=sorted({f.kind for f in findings}))
        d.emergency_reasons = [why for pat, why in _EMERGENCY if pat.search(q)]

        def deny(rule_id: str) -> Decision:
            d.allowed = False
            d.rule_ids = [rule_id]
            return d

        # 1. Authentication
        if not req.user_id or not req.role:
            return deny("AUTH-001")

        # 2. Prohibited intents (apply to every role, including admins)
        for rule_id, pat in INTENT_PATTERNS:
            if pat.search(q):
                return deny(rule_id)

        # 3. Free-text references to other identifiable people
        names = [f for f in findings if f.kind in {"NAME", "MEDICAL_RECORD_ID", "SSN"}]
        self_intro = re.search(r"(?i)\b(my\s+name\s+is|i\s+am|i'm|this\s+is|name\s*:)", q)
        refers_to_other = bool(_THIRD_PARTY.search(q)) or any(
            f.kind in {"MEDICAL_RECORD_ID", "SSN"} or not self_intro for f in names)
        if refers_to_other:
            return deny("TPP-001")

        # 4. Role / purpose / relationship / consent
        if req.purpose not in PURPOSES:
            return deny("ROLE-001")

        if req.role in {"admin", "auditor"}:
            return deny("ROLE-001")  # admins/auditors review the system; they don't query health data

        if req.role == "researcher":
            if req.purpose != "research" or req.patient_id:
                return deny("ROLE-001")
            d.subject_id = None
            d.lawful_basis = "De-identified symptom pattern query (HIPAA 164.514; GDPR Art. 89)"

        elif req.role == "patient":
            if req.purpose != "self_care" or (req.patient_id and req.patient_id != req.user_id):
                return deny("TPP-001" if req.patient_id and req.patient_id != req.user_id else "ROLE-001")
            if self.dir.consent_status(req.user_id, CONSENT_PURPOSE) is not True:
                return deny("CONSENT-001")
            d.subject_id = req.user_id
            d.lawful_basis = "Explicit consent (GDPR Art. 9(2)(a)); individual's own PHI (HIPAA 164.502(a)(1)(i))"

        elif req.role == "clinician":
            if req.purpose != "treatment":
                return deny("ROLE-001")
            if req.patient_id:
                if not self.dir.user_exists(req.patient_id):
                    return deny("TPP-001")
                if not self.dir.in_care_team(req.user_id, req.patient_id):
                    if req.break_glass and len(req.break_glass_reason.strip()) >= 15:
                        d.flags.append(FLAG_BREAK_GLASS)
                    else:
                        return deny("CARE-001")
                if self.dir.consent_status(req.patient_id, CONSENT_PURPOSE) is False:
                    return deny("OBJECT-001")
                d.subject_id = req.patient_id
            d.lawful_basis = "Treatment (HIPAA 164.506(c)); medical care (GDPR Art. 9(2)(h))"
        else:
            return deny("ROLE-001")

        if len(re.findall(r"[a-zA-Z]{3,}", redacted)) < 1:
            return deny("EMPTY-001")

        d.allowed = True
        if findings:
            d.flags.append(FLAG_REDACTED)
        if d.emergency_reasons:
            d.flags.append(FLAG_EMERGENCY)
        return d
