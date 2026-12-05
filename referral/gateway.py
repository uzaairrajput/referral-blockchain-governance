"""Governance Gateway: the Policy Enforcement Point (PEP).

Agents cannot talk to each other directly. Every inter-agent message is sealed
to the gateway, signed by the sender, and submitted here. The gateway asks the
on-chain contracts (the Policy Decision Point) and enforces the answer BEFORE
anything reaches the recipient:

  1  Envelope       well-formed, fresh timestamp, unseen nonce (anti-replay)
  2  Sender         registered, active, credential not expired      (AgentRegistryContract)
  3  Signature      Ed25519 signature matches the sender's on-chain key
  4  Decrypt        payload sealed to the gateway; AAD binds it to this header
  5  Recipient      registered and active; otherwise referral -> ON_HOLD
  6  Roles          sender/recipient roles match the task           (ReferralContract)
  7  Stage          the referral is at the stage this task needs
  8  Policy         edge (sender role -> recipient role, task)      (AccessPolicyContract), default deny
  9  Field filter   keep allowed fields; drop restricted ones; validate + inspect permitted values
 10  Decide         block mode: reject all; redact mode: forward permitted subset
 11  Deliver        re-seal ONLY the permitted payload to the recipient's on-chain key
 12  Audit          on-chain record of the decision: hashes + field NAMES, never values
 13  Sanctions      repeated violations -> sender automatically suspended on-chain

Plaintext exists only in this process's memory for the duration of the check
(in production the gateway runs in a confidential-computing enclave); it is
never written to disk or to the chain.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from .contracts import (TASK_STAGE, AccessPolicyContract, AgentRegistryContract, AuditContract, ContractError,
                        ReferralContract)
from .identity import aad_for, canonical, open_sealed, seal, sha256_hex, unb64, verify_signature
from .inspection import inspect_value
from .schema import FIELDS

CLOCK_SKEW_S = 120
AUTO_SUSPEND_AFTER = 3          # violations by one sender before automatic suspension


@dataclass
class GatewayResult:
    decision: str                       # DELIVERED | DELIVERED_REDACTED | REJECTED
    reason: str = ""
    fields_delivered: list[str] = field(default_factory=list)
    fields_removed: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    audit: dict | None = None
    steps: list[tuple[str, str]] = field(default_factory=list)   # (step, outcome) trace for demos


class GovernanceGateway:
    def __init__(self, registry: AgentRegistryContract, policy: AccessPolicyContract, referrals: ReferralContract,
                 audit: AuditContract, enc_key: X25519PrivateKey, sign_key: Ed25519PrivateKey):
        self.registry, self.policy, self.referrals, self.audit = registry, policy, referrals, audit
        self.enc_key, self.sign_key = enc_key, sign_key
        from cryptography.hazmat.primitives import serialization
        self.enc_pub_hex = enc_key.public_key().public_bytes(serialization.Encoding.Raw,
                                                             serialization.PublicFormat.Raw).hex()
        self.inboxes: dict[str, list[dict]] = {}
        self._seen_nonces: set[str] = set()
        self.vault = None                      # set by the platform (off-chain clinical record vault)

    # ------------------------------------------------------------------
    def submit(self, msg: dict) -> GatewayResult:
        r = GatewayResult(decision="REJECTED")
        h = msg.get("header") or {}
        ref = self.referrals.ref(h.get("referral_id", "")) if h.get("referral_id") else None
        box = msg.get("box") or {}
        in_hash = sha256_hex(canonical(box)) if box else None

        def reject(code: str, step: str, recipient_hold: bool = False) -> GatewayResult:
            r.decision, r.reason = "REJECTED", code
            r.steps.append((step, f"REJECTED: {code}"))
            if recipient_hold and h.get("referral_id"):
                try:
                    self.referrals.advance(h["referral_id"], "ON_HOLD", "gateway")
                    r.steps.append(("referral", "ON_HOLD until the task is reassigned to an active agent"))
                except ContractError:
                    pass
            r.audit = self._audit("MESSAGE_REJECTED", h, ref, r, in_hash, None, version)
            return r

        version = None
        # 1 envelope ------------------------------------------------------
        need = ("msg_id", "sender", "recipient", "task", "referral_id", "ts", "nonce")
        if any(k not in h for k in need) or not box or "sender_sig" not in msg:
            return reject("MALFORMED_ENVELOPE", "1 envelope")
        if abs(time.time() - h["ts"]) > CLOCK_SKEW_S:
            return reject("STALE_MESSAGE", "1 envelope")
        if h["nonce"] in self._seen_nonces:
            return reject("REPLAYED_MESSAGE", "1 envelope")
        self._seen_nonces.add(h["nonce"])
        r.steps.append(("1 envelope", "well-formed, fresh, nonce unseen"))

        # 2 sender identity & status ----------------------------------------
        sender, code = self.registry.check_active(h["sender"])
        if code:
            return reject(f"SENDER_{code}", "2 sender")
        r.steps.append(("2 sender", f"{h['sender']} active ({sender['role']}, {sender['provider']})"))

        # 3 signature ----------------------------------------------------
        signed = canonical({"header": h, "payload_sha256": in_hash})
        if not verify_signature(sender["sign_pub"], msg["sender_sig"], signed):
            return reject("BAD_SIGNATURE", "3 signature")
        r.steps.append(("3 signature", "Ed25519 signature valid for on-chain key"))

        # 4 decrypt --------------------------------------------------------
        try:
            payload = json.loads(open_sealed(self.enc_key, box, aad_for(h)))
        except Exception:
            return reject("DECRYPT_FAILED_OR_TAMPERED", "4 decrypt")
        if not isinstance(payload, dict):
            return reject("PAYLOAD_NOT_OBJECT", "4 decrypt")
        r.steps.append(("4 decrypt", f"payload opened in memory: {len(payload)} fields"))

        # 5 recipient ----------------------------------------------------
        recipient, code = self.registry.check_active(h["recipient"])
        if code:
            return reject(f"RECIPIENT_{code}", "5 recipient", recipient_hold=code != "UNKNOWN_AGENT")
        r.steps.append(("5 recipient", f"{h['recipient']} active ({recipient['role']})"))

        # 6 roles ----------------------------------------------------------
        if h["task"] not in TASK_STAGE:
            return reject("UNKNOWN_TASK", "6 roles")
        need_stage, next_stage, s_role, r_role = TASK_STAGE[h["task"]]
        if (sender["role"], recipient["role"]) != (s_role, r_role):
            return reject("ROLE_MISMATCH_FOR_TASK", "6 roles")
        r.steps.append(("6 roles", f"{s_role} -> {r_role} may perform '{h['task']}'"))

        # 7 stage ----------------------------------------------------------
        stage = self.referrals.stage(h["referral_id"])
        if stage != need_stage:
            return reject(f"WRONG_STAGE:{stage or 'NONE'}", "7 stage")
        r.steps.append(("7 stage", f"referral at {stage}"))

        # 8 policy ---------------------------------------------------------
        edge, version = self.policy.edge(s_role, r_role, h["task"])
        if not edge:
            return reject("NO_POLICY_DEFAULT_DENY", "8 policy")
        allowed = set(edge["allowed_fields"])
        r.steps.append(("8 policy", f"policy {version}: {sorted(allowed)} (mode={edge['mode']})"))

        # 9 field-level filter + content inspection --------------------------
        out = {}
        for name, value in payload.items():
            spec = FIELDS.get(name)
            if name not in allowed:
                r.fields_removed.append(name)
                if spec is None:
                    r.violations.append(f"UNKNOWN_FIELD:{name}")
                elif spec.classification == "CLINICAL":
                    r.violations.append(f"RESTRICTED_CLINICAL_FIELD:{name}")
                else:
                    r.violations.append(f"FIELD_NOT_PERMITTED:{name}")
                continue
            if spec and spec.classification == "CLINICAL":
                codes = [f"SCHEMA_INVALID:{name}"] if spec.validate(value) else []
            else:
                codes = inspect_value(name, value)
            if codes:
                r.fields_removed.append(name)
                r.violations.extend(codes)
                continue
            out[name] = value
        r.steps.append(("9 field filter", f"kept {sorted(out)}; removed {sorted(r.fields_removed) or 'none'}"))

        missing = [f for f in edge.get("required_fields", []) if f not in out]
        if missing:
            return reject("REQUIRED_FIELD_MISSING:" + ",".join(missing), "9 field filter")

        # 10 decide ----------------------------------------------------------
        if r.violations and edge["mode"] == "block":
            r.fields_delivered = []
            res = reject("POLICY_VIOLATION_BLOCKED", "10 decide")
            self._sanction(h["sender"], r)
            return res
        r.decision = "DELIVERED_REDACTED" if r.violations else "DELIVERED"
        r.steps.append(("10 decide", r.decision))

        # 11 deliver: re-seal only the permitted fields to the recipient ----------
        out_box = seal(recipient["enc_pub"], json.dumps(out).encode(), aad_for(h))
        out_hash = sha256_hex(canonical(out_box))
        self.inboxes.setdefault(h["recipient"], []).append({
            "header": h, "box": out_box,
            "gateway_sig": self.sign_key.sign(canonical({"header": h, "payload_sha256": out_hash})).hex(),
            "redacted": bool(r.violations)})
        r.fields_delivered = sorted(out)
        r.steps.append(("11 deliver", f"re-sealed {r.fields_delivered} to recipient's X25519 key"))
        if next_stage:
            self.referrals.advance(h["referral_id"], next_stage, h["sender"])
            r.steps.append(("referral", f"{stage} -> {next_stage}"))

        # 12 audit -----------------------------------------------------------
        r.audit = self._audit("MESSAGE_DELIVERED_REDACTED" if r.violations else "MESSAGE_DELIVERED",
                              h, ref, r, in_hash, out_hash, version)
        r.steps.append(("12 audit", f"on-chain audit tx {r.audit.get('_txid', '')[:16]}"))

        # 13 sanctions -------------------------------------------------------
        if r.violations:
            self._sanction(h["sender"], r)
        return r

    # ------------------------------------------------------------------
    def _audit(self, event, h, ref, r: GatewayResult, in_hash, out_hash, version) -> dict | None:
        try:
            return self.audit.record({
                "event": event, "msg_id": h.get("msg_id"), "referral_ref": ref,
                "sender": h.get("sender"), "recipient": h.get("recipient"), "task": h.get("task"),
                "decision": r.decision, "reason_code": r.reason or None,
                "fields_delivered": r.fields_delivered, "fields_removed": sorted(set(r.fields_removed)),
                "violations": sorted(set(r.violations)), "policy_version": version,
                "payload_in_sha256": in_hash, "payload_out_sha256": out_hash, "ts": int(time.time())})
        except ContractError as exc:
            r.steps.append(("12 audit", f"AUDIT FAILED: {exc}"))
            return None

    def _sanction(self, sender_did: str, r: GatewayResult) -> None:
        # strikes count since the agent's last status decision (registration or re-activation after review);
        # older violations stay on-chain for auditors but don't re-suspend a reviewed agent
        rec = self.registry.get(sender_did) or {}
        since = rec.get("changed", rec.get("issued", 0))
        count = sum(1 for a in self.audit.chain.items("audit_log")
                    if a.get("sender") == sender_did and a.get("violations") and a.get("ts", 0) >= since)
        r.steps.append(("13 sanctions", f"{sender_did}: {count} of {AUTO_SUSPEND_AFTER} strikes since last review"))
        if count >= AUTO_SUSPEND_AFTER:
            self.registry.set_status(sender_did, "suspended", f"auto: {count} policy violations")
            self.audit.record({"event": "AGENT_STATUS_CHANGED", "agent": sender_did, "status": "suspended",
                               "reason_code": "AUTO_SUSPEND_REPEATED_VIOLATIONS", "ts": int(time.time())})
            r.steps.append(("13 sanctions", f"{sender_did} SUSPENDED on-chain"))

    # ------------------------------------------------------------------
    def read_record(self, requester, patient_ref: str):
        """Vault read on behalf of an agent: role-checked, signed, audited on-chain."""
        from .vault import VAULT_READ_ROLES
        h = {"did": requester.did, "patient_ref": patient_ref, "ts": int(time.time())}
        sig = requester.sign(canonical(h))
        rec, code = self.registry.check_active(h["did"])
        ok = (not code and verify_signature(rec["sign_pub"], sig, canonical(h))
              and rec["role"] in VAULT_READ_ROLES)
        if not ok:
            self.audit.record({"event": "RECORD_ACCESS_DENIED", "agent": h["did"], "record_ref": patient_ref,
                               "reason_code": code or "ROLE_NOT_PERMITTED", "ts": h["ts"]})
            return None
        got = self.vault.get(patient_ref)
        if not got:
            return None
        record, digest = got
        self.audit.record({"event": "RECORD_ACCESSED", "agent": h["did"], "record_ref": patient_ref,
                           "record_sha256": digest, "ts": h["ts"]})
        return record

    def fetch(self, recipient_did: str) -> list[dict]:
        """Recipient collects its sealed messages (only it can open them)."""
        msgs, self.inboxes[recipient_did] = self.inboxes.get(recipient_did, []), []
        return msgs
