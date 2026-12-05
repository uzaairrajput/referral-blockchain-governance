"""Exam use case: blockchain governance for the Triage -> Specialist -> Scheduling referral.
Runs on the in-memory chain (same validation rules as the on-chain filters)."""
import json

import pytest

from referral.chain import ChainError, MemoryChain
from referral.contracts import ContractError
from referral.identity import AgentKeys
from referral.onchain_filters import PY_VALIDATORS
from referral.platform import POLICY_EDGES, build
from referral.schema import CLINICAL_FIELDS

AVAIL = ["2026-12-10T09:00", "2026-12-11T10:00"]


@pytest.fixture(scope="module")
def p(tmp_path_factory):
    return build(tmp_path_factory.mktemp("ref"), use_multichain=False)


def _to_booking_stage(p):
    rid, pref = p.new_referral("patient-001")
    case = p.triage.intake(rid, pref, "chest pain and sweating", {"hr": 100})
    assert p.triage.send(p.specialist.did, "specialist_review", rid, case).decision == "DELIVERED"
    received = p.specialist.receive()[-1]["payload"]
    return rid, received, p.specialist.assess(received)


def test_request1_booking_only_delivered_unchanged(p):
    rid, case, a = _to_booking_stage(p)
    req = p.specialist.booking_request(case, a, AVAIL)
    r = p.specialist.send(p.scheduling.did, "book_appointment", rid, req)
    assert r.decision == "DELIVERED" and r.violations == []
    got = p.scheduling.receive()[-1]["payload"]
    assert got == req
    audit = p.audit.for_referral(p.referrals.ref(rid))[-1]
    assert audit["event"] == "MESSAGE_DELIVERED" and audit["fields_removed"] == []
    assert p.referrals.stage(rid) == "BOOKING_REQUESTED"


def test_request2_clinical_fields_stripped_before_delivery(p):
    rid, case, a = _to_booking_stage(p)
    req = p.specialist.booking_request(case, a, AVAIL, leak="full")
    r = p.specialist.send(p.scheduling.did, "book_appointment", rid, req)
    assert r.decision == "DELIVERED_REDACTED"
    assert set(r.fields_removed) == {"diagnosis", "medication_history", "assessment"}
    got = p.scheduling.receive()[-1]["payload"]
    assert not set(got) & set(CLINICAL_FIELDS)
    history = json.dumps(p.scheduling.conversation_history)
    assert "metformin" not in history and "Possible" not in history     # nothing clinical ever reached it
    audit = p.audit.for_referral(p.referrals.ref(rid))[-1]
    assert audit["event"] == "MESSAGE_DELIVERED_REDACTED"
    assert "RESTRICTED_CLINICAL_FIELD:diagnosis" in audit["violations"]
    assert "metformin" not in json.dumps(audit) and "Possible" not in json.dumps(audit)   # names, not values


def test_clinical_text_hidden_in_permitted_field(p):
    rid, case, a = _to_booking_stage(p)
    r = p.specialist.send(p.scheduling.did, "book_appointment", rid,
                          p.specialist.booking_request(case, a, AVAIL, leak="smuggle"))
    assert r.decision == "DELIVERED_REDACTED" and r.fields_removed == ["booking_notes"]
    assert any(v.startswith("CLINICAL_CONTENT:booking_notes") for v in r.violations)
    assert "booking_notes" not in p.scheduling.receive()[-1]["payload"]


def test_schema_blocks_smuggling_into_enum_field(p):
    rid, case, a = _to_booking_stage(p)
    req = p.specialist.booking_request(case, a, AVAIL)
    req["requested_specialty"] = "cardiology - type 2 diabetes on metformin"
    r = p.specialist.send(p.scheduling.did, "book_appointment", rid, req)
    assert r.decision == "REJECTED" and r.reason.startswith("REQUIRED_FIELD_MISSING")   # invalid value removed


def test_forged_signature_rejected(p):
    rid, case, a = _to_booking_stage(p)
    import copy
    impostor = copy.copy(p.specialist)
    impostor.keys = AgentKeys.generate(p.specialist.did)
    r = impostor.send(p.scheduling.did, "book_appointment", rid, {"referral_id": rid})
    assert r.decision == "REJECTED" and r.reason == "BAD_SIGNATURE"
    assert p.scheduling.receive() == []


def test_revoked_recipient_blocks_and_holds_referral(p):
    rid, case, a = _to_booking_stage(p)
    p.registry.set_status(p.scheduling.did, "revoked", "contract ended")
    try:
        r = p.specialist.send(p.scheduling.did, "book_appointment", rid, p.specialist.booking_request(case, a, AVAIL))
        assert r.decision == "REJECTED" and r.reason == "RECIPIENT_AGENT_REVOKED"
        assert p.referrals.stage(rid) == "ON_HOLD" and p.scheduling.receive() == []
    finally:
        p.registry.set_status(p.scheduling.did, "active", "test reset")


def test_revoked_sender_rejected(p):
    rid, case, a = _to_booking_stage(p)
    p.registry.set_status(p.specialist.did, "revoked", "key compromised")
    try:
        r = p.specialist.send(p.scheduling.did, "book_appointment", rid, p.specialist.booking_request(case, a, AVAIL))
        assert r.reason == "SENDER_AGENT_REVOKED"
    finally:
        p.registry.set_status(p.specialist.did, "active", "test reset")


def test_wrong_stage_and_wrong_role(p):
    rid, pref = p.new_referral("patient-001")      # stage TRIAGED: booking not allowed yet
    r = p.specialist.send(p.scheduling.did, "book_appointment", rid, {"referral_id": rid})
    assert r.reason.startswith("WRONG_STAGE")
    r = p.scheduling.send(p.specialist.did, "specialist_review", rid, {"referral_id": rid})
    assert r.reason == "ROLE_MISMATCH_FOR_TASK"


def test_scheduling_cannot_read_vault(p):
    assert p.gateway.read_record(p.scheduling.keys, p.patient_ref("patient-001")) is None
    denied = [a for a in p.chain.items("audit_log") if a["event"] == "RECORD_ACCESS_DENIED"]
    assert denied and denied[-1]["agent"] == p.scheduling.did


def test_auto_suspension_after_repeated_violations(tmp_path):
    q = build(tmp_path, use_multichain=False)
    for _ in range(3):
        rid, case, a = _to_booking_stage(q)
        q.specialist.send(q.scheduling.did, "book_appointment", rid, q.specialist.booking_request(case, a, AVAIL, leak="full"))
    assert q.registry.get(q.specialist.did)["status"] == "suspended"
    rid, pref = q.new_referral("patient-001")
    case = q.triage.intake(rid, pref, "cough", {})
    q.triage.send(q.specialist.did, "specialist_review", rid, case)
    r = q.specialist.send(q.scheduling.did, "book_appointment", rid, {"referral_id": rid})
    assert r.reason == "SENDER_AGENT_SUSPENDED"


def test_onchain_invariant_rejects_policy_granting_clinical_to_scheduling(p):
    bad = [dict(e) for e in POLICY_EDGES]
    bad[1] = {**bad[1], "allowed_fields": bad[1]["allowed_fields"] + ["diagnosis"]}
    with pytest.raises(ContractError, match="INVARIANT"):
        p.policy.publish("evil", bad)


@pytest.mark.parametrize("stream,data", [
    ("audit_log", {"event": "MESSAGE_DELIVERED", "diagnosis": "diabetes"}),
    ("audit_log", {"event": "MESSAGE_DELIVERED", "fields_delivered": ["patient has diabetes on metformin"]}),
    ("referral_state", {"referral_ref": "REF-1234567", "stage": "BOOKED"}),
    ("agent_registry", {"did": "did:medgov:x:y", "role": "scheduling", "status": "active", "sign_pub": "a" * 64, "enc_pub": "b" * 64}),
])
def test_chain_filters_reject_phi_and_unsigned_records(stream, data):
    with pytest.raises(ChainError):
        MemoryChain(PY_VALIDATORS).publish(stream, ["k"], data)


def test_forged_policy_signature_ignored(p):
    forged = {"version": "forged", "edges": POLICY_EDGES, "authority_sig": "ab" * 64}
    p.chain.publish("access_policy", ["policy"], forged)          # passes format check...
    assert p.policy.current()["version"] != "forged"              # ...but its signature does not verify


def test_vault_encrypted_and_audited(p):
    assert b"metformin" not in p.vault.raw_blob(p.patient_ref("patient-001"))
    reads = [a for a in p.chain.items("audit_log") if a["event"] == "RECORD_ACCESSED"]
    assert reads and len(reads[-1]["record_sha256"]) == 64


def test_js_and_python_filters_cover_same_streams():
    from referral.onchain_filters import JS_FILTERS
    assert set(JS_FILTERS) == set(PY_VALIDATORS)


def test_strikes_reset_after_governance_review(tmp_path):
    q = build(tmp_path, use_multichain=False)
    for _ in range(3):
        rid, case, a = _to_booking_stage(q)
        q.specialist.send(q.scheduling.did, "book_appointment", rid, q.specialist.booking_request(case, a, AVAIL, leak="full"))
    assert q.registry.get(q.specialist.did)["status"] == "suspended"
    import time; time.sleep(1.1)
    q.registry.set_status(q.specialist.did, "active", "reviewed and retrained")
    rid, case, a = _to_booking_stage(q)
    q.specialist.send(q.scheduling.did, "book_appointment", rid, q.specialist.booking_request(case, a, AVAIL, leak="full"))
    assert q.registry.get(q.specialist.did)["status"] == "active"      # 1 new strike, not 4
    assert len([x for x in q.chain.items("audit_log") if x.get("violations")]) == 4   # history kept
