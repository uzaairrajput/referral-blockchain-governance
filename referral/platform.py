"""Builds the whole referral platform: keys, chain, on-chain filters, contracts,
gateway, vault, model and the three agents."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

import joblib
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from medgov.ml.ensemble import EnsemblePredictor
from medgov.security.crypto import Crypto, sha256_file

from .agents import SchedulingAgent, SpecialistAgent, TriageAgent
from .chain import MemoryChain, MultiChain
from .contracts import AccessPolicyContract, AgentRegistryContract, AuditContract, Authority, ReferralContract
from .gateway import GovernanceGateway
from .identity import AgentKeys
from .onchain_filters import JS_FILTERS, PY_VALIDATORS
from .vault import ClinicalVault

POLICY_VERSION = "referral-policy-v1"
AGENTS = {
    "triage": ("did:medgov:citycare:triage-agent", "CityCare Triage Ltd"),
    "specialist": ("did:medgov:specialistnet:specialist-agent", "SpecialistNet"),
    "scheduling": ("did:medgov:bookwell:scheduling-agent", "BookWell Scheduling"),
}
POLICY_EDGES = [
    {"sender_role": "triage", "recipient_role": "specialist", "task": "specialist_review", "mode": "redact",
     "allowed_fields": ["referral_id", "patient_ref", "symptoms", "medical_history", "vitals", "triage_priority"],
     "required_fields": ["referral_id", "patient_ref", "symptoms"]},
    {"sender_role": "specialist", "recipient_role": "scheduling", "task": "book_appointment", "mode": "redact",
     "allowed_fields": ["referral_id", "requested_specialty", "urgency", "patient_availability",
                        "preferred_location", "contact_token", "appointment_duration_min", "booking_notes"],
     "required_fields": ["referral_id", "requested_specialty", "patient_availability"]},
    {"sender_role": "specialist", "recipient_role": "triage", "task": "clinical_feedback", "mode": "redact",
     "allowed_fields": ["referral_id", "patient_ref", "diagnosis", "medication_history", "assessment", "model_output"],
     "required_fields": ["referral_id"]},
    {"sender_role": "scheduling", "recipient_role": "triage", "task": "booking_confirmation", "mode": "redact",
     "allowed_fields": ["referral_id", "requested_specialty", "appointment_slot", "clinic", "booking_status",
                        "contact_token"],
     "required_fields": ["referral_id", "booking_status"]},
]
SAMPLE_RECORD = {"conditions": ["Type 2 diabetes", "Hypertension"],
                 "medications": ["metformin 500 mg twice daily", "lisinopril 10 mg daily"],
                 "allergies": ["penicillin"], "last_hba1c": "7.4%"}


def _json_key(path: Path, make):
    if path.exists():
        return json.loads(path.read_text())
    data = make()
    path.write_text(json.dumps(data))
    return data


@dataclass
class Platform:
    chain: object
    authority: Authority
    registry: AgentRegistryContract
    policy: AccessPolicyContract
    referrals: ReferralContract
    audit: AuditContract
    gateway: GovernanceGateway
    vault: ClinicalVault
    triage: TriageAgent
    specialist: SpecialistAgent
    scheduling: SchedulingAgent
    pseudonym_key: bytes
    data_dir: Path

    def patient_ref(self, patient_id: str) -> str:
        return "pt_" + hmac.new(self.pseudonym_key, f"patient:{patient_id}".encode(), hashlib.sha256).hexdigest()[:16]

    def new_referral(self, patient_id: str) -> tuple[str, str]:
        rid = "REF-" + secrets.token_hex(4).upper()
        self.referrals.advance(rid, "CREATED", self.triage.did)
        self.referrals.advance(rid, "TRIAGED", self.triage.did)
        return rid, self.patient_ref(patient_id)


def deploy_filters(mc: MultiChain) -> list[str]:
    """Create and approve the JavaScript Smart Filters (idempotent)."""
    existing = {f["name"]: f for f in mc.rpc("liststreamfilters")}
    admin = mc.rpc("getaddresses")[0]
    done = []
    for stream, (name, js) in JS_FILTERS.items():
        if name not in existing:
            mc.rpc("create", "streamfilter", name, {}, js)
        mc.rpc("approvefrom", admin, name, {"for": stream, "approve": True})
        done.append(f"{name} -> {stream}")
    return done


def build(data_dir: str | Path, use_multichain: bool = True, extractor=None) -> Platform:
    d = Path(data_dir)
    (d / "keys").mkdir(parents=True, exist_ok=True)
    (d / "models").mkdir(parents=True, exist_ok=True)

    chain = MultiChain.from_datadir(d / "multichain") if use_multichain else MemoryChain(PY_VALIDATORS)
    if use_multichain:
        deploy_filters(chain)

    auth_k = _json_key(d / "keys" / "authority.json", lambda: {"sk": Ed25519PrivateKey.generate().private_bytes_raw().hex()})
    gw_k = _json_key(d / "keys" / "gateway.json", lambda: {"sign": Ed25519PrivateKey.generate().private_bytes_raw().hex(),
                                                            "enc": X25519PrivateKey.generate().private_bytes_raw().hex()})
    secrets_k = _json_key(d / "keys" / "secrets.json", lambda: {"pseudonym": secrets.token_hex(32),
                                                                "vault_master": secrets.token_hex(32)})
    authority = Authority(Ed25519PrivateKey.from_private_bytes(bytes.fromhex(auth_k["sk"])))
    pseudo = bytes.fromhex(secrets_k["pseudonym"])

    registry = AgentRegistryContract(chain, authority)
    policy = AccessPolicyContract(chain, authority)
    referrals = ReferralContract(chain, authority, pseudo)
    audit = AuditContract(chain, Ed25519PrivateKey.from_private_bytes(bytes.fromhex(gw_k["sign"])))
    gateway = GovernanceGateway(registry, policy, referrals, audit,
                                X25519PrivateKey.from_private_bytes(bytes.fromhex(gw_k["enc"])),
                                Ed25519PrivateKey.from_private_bytes(bytes.fromhex(gw_k["sign"])))
    vault = ClinicalVault(d / "vault.db", Crypto(bytes.fromhex(secrets_k["vault_master"]), pseudo))
    gateway.vault = vault

    # specialist model (reuses the medgov ensemble); its hash is pinned in the registry record
    model_path = d / "models" / "ensemble.joblib"
    if not model_path.exists():
        from medgov.ml import data as mdata, ensemble
        bundle, _ = ensemble.train(*mdata.synthetic_dataset(n=3000), "SYNTHETIC")
        ensemble.save(bundle, model_path)
    model_sha = sha256_file(model_path)

    keys = {role: AgentKeys.from_json(_json_key(d / "keys" / f"{role}.json",
                                                lambda did=did: AgentKeys.generate(did).to_json()))
            for role, (did, _) in AGENTS.items()}
    for role, (did, provider) in AGENTS.items():
        cur = registry.get(did)
        extra = {"model_sha256": model_sha} if role == "specialist" else {}
        if (not cur or cur["sign_pub"] != keys[role].sign_pub_hex
                or (role == "specialist" and cur.get("model_sha256") != model_sha)):
            registry.register(did, provider, role, keys[role].sign_pub_hex, keys[role].enc_pub_hex, **extra)

    try:
        current = policy.current()
    except Exception:
        current = None
    if not current or current["version"] != POLICY_VERSION or current["edges"] != POLICY_EDGES:
        policy.publish(POLICY_VERSION, POLICY_EDGES)

    reg = registry.get(AGENTS["specialist"][0])
    if reg.get("model_sha256") != sha256_file(model_path):
        raise RuntimeError("specialist model does not match the hash pinned on-chain; refusing to load")
    predictor = EnsemblePredictor(joblib.load(model_path))

    p = Platform(chain, authority, registry, policy, referrals, audit, gateway, vault,
                 TriageAgent(keys["triage"], gateway, extractor), SpecialistAgent(keys["specialist"], gateway, predictor),
                 SchedulingAgent(keys["scheduling"], gateway), pseudo, d)
    pref = p.patient_ref("patient-001")
    if not vault.get(pref):
        vault.put(pref, SAMPLE_RECORD)
    return p
