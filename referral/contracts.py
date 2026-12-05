"""Governance smart contracts.

On-chain part: the JavaScript stream filters (onchain_filters.py), run by every node.
Off-chain part: these classes, which build signed transactions and read contract
state back from the chain. State is never cached: every decision reads the latest
on-chain record, so a revocation takes effect for the very next message.

  AgentRegistryContract  who an agent is (DID, keys, role, provider) and whether it is active
  AccessPolicyContract   which fields each (sender role -> recipient role, task) may carry
  ReferralContract       the referral lifecycle; which task is valid at which stage
  AuditContract          tamper-evident record of every gateway decision (no PHI)
"""
from __future__ import annotations

import hashlib
import hmac
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .chain import ChainError
from .identity import canonical, verify_signature
from .onchain_filters import PY_VALIDATORS

STATUSES = ("active", "suspended", "revoked")

# task -> (stage the referral must be in, stage it moves to when delivered, sender role, recipient role)
TASK_STAGE = {
    "specialist_review":    ("TRIAGED", "IN_SPECIALIST_REVIEW", "triage", "specialist"),
    "book_appointment":     ("IN_SPECIALIST_REVIEW", "BOOKING_REQUESTED", "specialist", "scheduling"),
    "clinical_feedback":    ("IN_SPECIALIST_REVIEW", None, "specialist", "triage"),
    "booking_confirmation": ("BOOKING_REQUESTED", "BOOKED", "scheduling", "triage"),
}
TRANSITIONS = {
    "CREATED": {"TRIAGED", "ON_HOLD"},
    "TRIAGED": {"IN_SPECIALIST_REVIEW", "ON_HOLD"},
    "IN_SPECIALIST_REVIEW": {"BOOKING_REQUESTED", "ON_HOLD"},
    "BOOKING_REQUESTED": {"BOOKED", "ON_HOLD"},
    "ON_HOLD": {"TRIAGED", "IN_SPECIALIST_REVIEW", "BOOKING_REQUESTED"},
    "BOOKED": set(),
}


class ContractError(RuntimeError):
    pass


class Authority:
    """Governance authority (the platform's consortium of providers) that signs registry,
    policy and lifecycle transactions. In production: an HSM-held key or a multisig."""

    def __init__(self, key: Ed25519PrivateKey):
        self.key = key
        from cryptography.hazmat.primitives import serialization
        self.pub_hex = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    def sign(self, record: dict) -> dict:
        body = {k: v for k, v in record.items() if k != "authority_sig"}
        return {**body, "authority_sig": self.key.sign(canonical(body)).hex()}

    def verify(self, record: dict) -> bool:
        body = {k: v for k, v in record.items() if not k.startswith("_") and k != "authority_sig"}
        return verify_signature(self.pub_hex, record.get("authority_sig", ""), canonical(body))


def _publish(chain, stream: str, keys: list[str], data: dict) -> str:
    reason = PY_VALIDATORS[stream](data)          # same rule the on-chain filter enforces
    if reason:
        raise ContractError(f"{stream}: {reason}")
    try:
        return chain.publish(stream, keys, data)
    except ChainError as exc:
        raise ContractError(f"{stream} rejected on-chain: {exc}") from exc


class AgentRegistryContract:
    def __init__(self, chain, authority: Authority):
        self.chain, self.auth = chain, authority

    def register(self, did: str, provider: str, role: str, sign_pub: str, enc_pub: str,
                 valid_days: int = 365, **extra) -> dict:
        rec = self.auth.sign({"did": did, "provider": provider, "role": role, "sign_pub": sign_pub,
                              "enc_pub": enc_pub, "status": "active", "issued": int(time.time()),
                              "expires": int(time.time()) + valid_days * 86400, **extra})
        rec["_txid"] = _publish(self.chain, "agent_registry", [did], rec)
        return rec

    def set_status(self, did: str, status: str, reason: str) -> dict:
        if status not in STATUSES:
            raise ContractError("unknown status")
        cur = self.get(did)
        if not cur:
            raise ContractError(f"unknown agent {did}")
        rec = self.auth.sign({**{k: v for k, v in cur.items() if not k.startswith("_") and k != "authority_sig"},
                              "status": status, "status_reason": reason[:120], "changed": int(time.time())})
        rec["_txid"] = _publish(self.chain, "agent_registry", [did], rec)
        return rec

    def get(self, did: str) -> dict | None:
        """Latest record for the DID whose authority signature verifies."""
        for rec in reversed(self.chain.items("agent_registry", did)):
            if rec.get("did") == did and self.auth.verify(rec):
                return rec
        return None

    def check_active(self, did: str) -> tuple[dict | None, str]:
        rec = self.get(did)
        if not rec:
            return None, "UNKNOWN_AGENT"
        if rec["status"] != "active":
            return rec, f"AGENT_{rec['status'].upper()}"
        if rec["expires"] < time.time():
            return rec, "CREDENTIAL_EXPIRED"
        return rec, ""


class AccessPolicyContract:
    def __init__(self, chain, authority: Authority):
        self.chain, self.auth = chain, authority

    def publish(self, version: str, edges: list[dict]) -> dict:
        rec = self.auth.sign({"version": version, "edges": edges, "published": int(time.time())})
        rec["_txid"] = _publish(self.chain, "access_policy", ["policy"], rec)
        return rec

    def current(self) -> dict:
        for rec in reversed(self.chain.items("access_policy", "policy")):
            if self.auth.verify(rec):
                return rec
        raise ContractError("no valid access policy on chain")

    def edge(self, sender_role: str, recipient_role: str, task: str) -> tuple[dict | None, str]:
        pol = self.current()
        for e in pol["edges"]:
            if (e["sender_role"], e["recipient_role"], e["task"]) == (sender_role, recipient_role, task):
                return e, pol["version"]
        return None, pol["version"]


class ReferralContract:
    def __init__(self, chain, authority: Authority, pseudonym_key: bytes):
        self.chain, self.auth, self.key = chain, authority, pseudonym_key

    def ref(self, referral_id: str) -> str:
        """Keyed pseudonym of the referral id: the raw id never goes on-chain."""
        return hmac.new(self.key, f"referral:{referral_id}".encode(), hashlib.sha256).hexdigest()[:32]

    def stage(self, referral_id: str) -> str | None:
        for rec in reversed(self.chain.items("referral_state", self.ref(referral_id))):
            if self.auth.verify(rec):
                return rec["stage"]
        return None

    def advance(self, referral_id: str, stage: str, by: str) -> dict:
        cur = self.stage(referral_id)
        if cur is None and stage != "CREATED":
            raise ContractError("referral does not exist")
        if cur is not None and stage not in TRANSITIONS[cur]:
            raise ContractError(f"illegal transition {cur} -> {stage}")
        rec = self.auth.sign({"referral_ref": self.ref(referral_id), "stage": stage, "by": by[:80],
                              "prev_stage": cur or "", "ts": int(time.time())})
        rec["_txid"] = _publish(self.chain, "referral_state", [rec["referral_ref"]], rec)
        return rec


class AuditContract:
    def __init__(self, chain, gateway_key: Ed25519PrivateKey):
        self.chain, self.key = chain, gateway_key

    def record(self, event: dict) -> dict:
        body = {k: v for k, v in event.items() if v is not None}
        body["gateway_sig"] = self.key.sign(canonical(body)).hex()
        keys = [body.get("msg_id", "-"), body.get("referral_ref", "-"), body["event"]]
        body["_txid"] = _publish(self.chain, "audit_log", [k for k in keys if k], body)
        return body

    def for_referral(self, referral_ref: str) -> list[dict]:
        return self.chain.items("audit_log", referral_ref)
