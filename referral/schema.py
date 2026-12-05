"""Data catalogue for the referral workflow: every field an agent may send,
its classification, and a strict value schema.

Classification drives access control; the value schema stops clinical text
being smuggled into a booking field (e.g. putting "type 2 diabetes" into
`requested_specialty`)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

ROLES = ("triage", "specialist", "scheduling")

SPECIALTIES = ("cardiology", "pulmonology", "neurology", "gastroenterology", "urology", "orthopaedics",
               "dermatology_allergy", "psychiatry", "general_medicine")
URGENCY = ("routine", "soon", "urgent")
CLINICS = ("north_clinic", "central_hospital", "south_clinic", "telehealth")


@dataclass(frozen=True)
class Field:
    name: str
    classification: str          # BOOKING | CLINICAL | REFERENCE
    validate: callable           # value -> error string or ""
    description: str


def _enum(options):
    return lambda v: "" if v in options else f"must be one of {list(options)}"


def _pattern(rx, hint):
    c = re.compile(rx)
    return lambda v: "" if isinstance(v, str) and c.fullmatch(v) else f"must match {hint}"


def _slots(v):
    if not isinstance(v, list) or not v or len(v) > 10:
        return "must be a list of 1-10 ISO-8601 time slots"
    for s in v:
        try:
            datetime.fromisoformat(str(s))
        except ValueError:
            return f"'{s}' is not an ISO-8601 time slot"
    return ""


def _short_text(max_len):
    return lambda v: "" if isinstance(v, str) and len(v) <= max_len else f"must be text of at most {max_len} characters"


def _int_range(lo, hi):
    return lambda v: "" if isinstance(v, int) and lo <= v <= hi else f"must be an integer {lo}-{hi}"


def _any_text(v):
    return "" if isinstance(v, (str, list, dict)) else "must be text or structured data"


FIELDS: dict[str, Field] = {f.name: f for f in [
    # identifiers that are not clinical
    Field("referral_id", "REFERENCE", _pattern(r"REF-[A-Z0-9]{6,12}", "REF-XXXXXX"), "Referral identifier"),
    Field("patient_ref", "REFERENCE", _pattern(r"pt_[0-9a-f]{16}", "pt_<16 hex>"), "Pseudonymous patient reference"),
    # booking information (the only thing Scheduling needs)
    Field("requested_specialty", "BOOKING", _enum(SPECIALTIES), "Specialty to book"),
    Field("urgency", "BOOKING", _enum(URGENCY), "Booking urgency band"),
    Field("patient_availability", "BOOKING", _slots, "Time slots the patient can attend"),
    Field("preferred_location", "BOOKING", _enum(CLINICS), "Preferred clinic"),
    Field("contact_token", "BOOKING", _pattern(r"tok_[A-Za-z0-9]{8,32}", "tok_..."), "Token the patient app resolves; not a phone number"),
    Field("appointment_duration_min", "BOOKING", _int_range(10, 120), "Slot length"),
    Field("booking_notes", "BOOKING", _short_text(200), "Free-text logistics note (inspected for clinical content)"),
    Field("appointment_slot", "BOOKING", _slots, "Booked slot"),
    Field("clinic", "BOOKING", _enum(CLINICS), "Booked clinic"),
    Field("booking_status", "BOOKING", _enum(("booked", "waitlisted", "failed")), "Booking result"),
    # clinical information (never to Scheduling)
    Field("symptoms", "CLINICAL", _any_text, "Reported symptoms"),
    Field("medical_history", "CLINICAL", _any_text, "Relevant history from the record vault"),
    Field("vitals", "CLINICAL", _any_text, "Observations"),
    Field("triage_priority", "CLINICAL", _any_text, "Clinical priority"),
    Field("diagnosis", "CLINICAL", _any_text, "Working diagnosis"),
    Field("medication_history", "CLINICAL", _any_text, "Current and past medication"),
    Field("assessment", "CLINICAL", _any_text, "Specialist assessment"),
    Field("clinical_notes", "CLINICAL", _any_text, "Free clinical notes"),
    Field("model_output", "CLINICAL", _any_text, "AI model probabilities"),
]}

CLINICAL_FIELDS = sorted(n for n, f in FIELDS.items() if f.classification == "CLINICAL")
BOOKING_FIELDS = sorted(n for n, f in FIELDS.items() if f.classification == "BOOKING")
