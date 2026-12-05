"""Workflow demonstration for the exam use case.

  python -m referral.demo                 # on the MultiChain node (referral-gov, port 6830)
  python -m referral.demo --memory        # in-memory chain, no node needed

Request 1: Specialist sends ONLY booking details              -> DELIVERED
Request 2: Specialist forwards diagnosis + medication history -> DELIVERED_REDACTED
Extra:     clinical text hidden in booking_notes; impostor agent;
           revoked Scheduling Agent; replayed message.
Writes data/traces/latest.json (used by the web page).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

from .identity import AgentKeys
from .platform import AGENTS, build

AVAIL = ["2026-12-10T09:00", "2026-12-10T14:30", "2026-12-11T10:00"]


def _audit_view(p, referral_id):
    ref = p.referrals.ref(referral_id)
    return [{k: v for k, v in a.items() if k not in ("_keys",)} for a in p.audit.for_referral(ref)]


def _run_referral(p, title, leak="none", tamper=None):
    rid, pref = p.new_referral("patient-001")
    case = p.triage.intake(rid, pref, "Crushing chest pressure when climbing stairs, sweating and short of breath",
                           {"bp": "158/96", "hr": 104})
    r1 = p.triage.send(p.specialist.did, "specialist_review", rid, case)
    received = p.specialist.receive()[-1]["payload"]
    assessment = p.specialist.assess(received)
    p.specialist.send(p.triage.did, "clinical_feedback", rid,
                      {"referral_id": rid, "diagnosis": assessment["diagnosis"],
                       "medication_history": assessment["medication_history"], "assessment": assessment["assessment"]})
    p.triage.receive()
    request = p.specialist.booking_request(received, assessment, AVAIL, leak=leak)
    if tamper:
        tamper(p)
    before = len(p.scheduling.conversation_history)
    res = p.specialist.send(p.scheduling.did, "book_appointment", rid, request)
    got = p.scheduling.receive()
    sched_saw = got[-1]["payload"] if got else None
    conf = None
    if sched_saw:
        conf = p.scheduling.send(p.triage.did, "booking_confirmation", rid, p.scheduling.book(sched_saw))
        p.triage.receive()
    return {
        "title": title, "referral_id": rid, "leak_mode": leak,
        "specialist_sent": request,
        "gateway_decision": res.decision, "reason": res.reason,
        "fields_delivered": res.fields_delivered, "fields_removed": sorted(set(res.fields_removed)),
        "violations": sorted(set(res.violations)), "steps": res.steps,
        "scheduling_received": sched_saw,
        "scheduling_history_has_clinical": any(k in (sched_saw or {}) for k in
                                               ("diagnosis", "medication_history", "assessment")),
        "confirmation": conf.decision if conf else None,
        "referral_stage": p.referrals.stage(rid),
        "onchain_audit": _audit_view(p, rid),
        "history_entries_added": len(p.scheduling.conversation_history) - before,
    }


def run(memory: bool = False, data_dir: str = "data") -> dict:
    p = build(data_dir, use_multichain=not memory)
    out = {"chain": p.chain.label, "policy_version": p.policy.current()["version"],
           "agents": {r: {"did": d, "provider": prov, "status": (p.registry.get(d) or {}).get("status")}
                      for r, (d, prov) in AGENTS.items()},
           "scenarios": []}
    # Each demo run starts with a governance review: re-activate every agent on-chain. This also restarts the
    # strike count, because the demo's deliberate leaks would otherwise (correctly) suspend the Specialist as a
    # repeat offender on the second run. Earlier violations stay on-chain.
    time.sleep(1)
    for r, (did, _) in AGENTS.items():
        p.registry.set_status(did, "active", "demo run: governance review")
    time.sleep(1)

    out["scenarios"].append(_run_referral(p, "Request 1: booking details only", leak="none"))
    out["scenarios"].append(_run_referral(p, "Request 2: full assessment forwarded (diagnosis + medication)", leak="full"))
    out["scenarios"].append(_run_referral(p, "Extra: clinical text hidden in booking_notes", leak="smuggle"))

    # impostor: someone uses the Specialist's DID but signs with their own key
    rid, pref = p.new_referral("patient-001")
    p.referrals.advance(rid, "IN_SPECIALIST_REVIEW", "demo")
    impostor = copy.copy(p.specialist)
    impostor.keys = AgentKeys.generate(p.specialist.did)
    res = impostor.send(p.scheduling.did, "book_appointment", rid,
                        {"referral_id": rid, "requested_specialty": "cardiology", "patient_availability": AVAIL})
    out["scenarios"].append({"title": "Extra: impostor using the Specialist's DID with a forged key",
                             "referral_id": rid, "gateway_decision": res.decision, "reason": res.reason,
                             "steps": res.steps, "scheduling_received": (p.scheduling.receive() or [None])[-1],
                             "onchain_audit": _audit_view(p, rid)})

    # replay: capture a valid message and submit it twice
    rid, pref = p.new_referral("patient-001")
    p.referrals.advance(rid, "IN_SPECIALIST_REVIEW", "demo")
    captured = {}
    orig_submit = p.gateway.submit
    p.gateway.submit = lambda m: captured.setdefault("m", copy.deepcopy(m)) and orig_submit(m)
    p.specialist.send(p.scheduling.did, "book_appointment", rid,
                      {"referral_id": rid, "requested_specialty": "cardiology", "patient_availability": AVAIL})
    p.gateway.submit = orig_submit
    p.scheduling.receive()
    res = p.gateway.submit(captured["m"])
    out["scenarios"].append({"title": "Extra: replay of an already-delivered message", "referral_id": rid,
                             "gateway_decision": res.decision, "reason": res.reason, "steps": res.steps,
                             "onchain_audit": _audit_view(p, rid)[-1:]})

    # revocation: Scheduling Agent's authorisation revoked on-chain mid-referral
    def revoke(pp):
        pp.registry.set_status(pp.scheduling.did, "revoked", "provider contract terminated")
    s = _run_referral(p, "Extra: Scheduling Agent revoked before delivery", leak="none", tamper=revoke)
    s["scheduling_status_after"] = p.registry.get(p.scheduling.did)["status"]
    out["scenarios"].append(s)
    p.registry.set_status(p.scheduling.did, "active", "re-authorised after review (demo reset)")

    out["specialist_status_after_demo"] = p.registry.get(p.specialist.did)["status"]
    out["scheduling_conversation_history"] = p.scheduling.conversation_history
    out["vault_record_is_encrypted"] = b"metformin" not in (p.vault.raw_blob(p.patient_ref("patient-001")) or b"")
    if out["specialist_status_after_demo"] != "active":
        p.registry.set_status(p.specialist.did, "active", "demo reset by governance authority")
    trace = Path(data_dir) / "traces"
    trace.mkdir(parents=True, exist_ok=True)
    (trace / "latest.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def _print(out):
    print(f"Chain: {out['chain']}   Policy: {out['policy_version']}\n")
    for s in out["scenarios"]:
        print("=" * 100)
        print(s["title"], f"[{s['referral_id']}]")
        if "specialist_sent" in s:
            print("  Specialist sent fields :", sorted(s["specialist_sent"]))
        print("  Gateway decision       :", s["gateway_decision"], s.get("reason") or "")
        if s.get("fields_removed"):
            print("  Removed                :", s["fields_removed"])
            print("  Violations             :", s["violations"])
        print("  Scheduling received    :", json.dumps(s.get("scheduling_received"))[:300])
        if "scheduling_history_has_clinical" in s:
            print("  Clinical data in Scheduling history:", s["scheduling_history_has_clinical"])
        print("  On-chain audit for this referral:")
        for a in s["onchain_audit"]:
            print(f"    - {a['event']:<28} {a.get('task', ''):<20} {a.get('decision', '')} "
                  f"removed={a.get('fields_removed', [])} viol={len(a.get('violations', []))} tx={str(a.get('_txid'))[:12]}")
    print("=" * 100)
    print("Specialist status after demo:", out["specialist_status_after_demo"])
    print("Vault record encrypted at rest:", out["vault_record_is_encrypted"])


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    _print(run(a.memory, a.data))


if __name__ == "__main__":
    main()
