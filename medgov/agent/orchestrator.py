"""The agentic pipeline from the diagram:

 1. User prompt  ->  2. Blockchain-based governance check  ->  3. NLP layer
 (BioBERT NER + normalisation)  ->  multi-hot  ->  RF / SVM / GB  ->  ensemble
 ->  final prediction  ->  LLM phrasing + output guard  ->  5. Agent reply.

Every request, allowed or denied, produces a signed ledger block.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict

import joblib

from ..config import Settings, get_settings
from ..governance.ledger import Ledger, MultiChainAnchor
from ..governance.policy import CONSENT_PURPOSE, POLICY_VERSION, PolicyEngine, Request, RULES
from ..ml.ensemble import EnsemblePredictor
from ..nlp.symptoms import build_extractor, display_name
from ..security.crypto import Crypto, sha256_file
from ..security.store import Store, User
from . import output_guard
from .llm import (SYSTEM_PROMPT, LLMUnavailable, OllamaClient, build_user_prompt, crisis_reply,
                  emergency_from_symptoms, template_reply)


class ModelIntegrityError(RuntimeError):
    pass


class GovernedAgent:
    def __init__(self, settings: Settings | None = None, use_llm: bool = True):
        self.s = settings or get_settings()
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.crypto = Crypto(self.s.secret("MEDGOV_MASTER_KEY"), self.s.secret("MEDGOV_PEPPER"))
        self.store = Store(self.s.db_path, self.crypto)
        anchor = (MultiChainAnchor(self.s.multichain_rpc_url, self.s.multichain_rpc_user,
                                   self.s.multichain_rpc_password, self.s.multichain_stream)
                  if self.s.multichain_rpc_url else None)
        self.ledger = Ledger(self.s.ledger_path, self.s.secret("MEDGOV_LEDGER_SIGNING_KEY"), anchor)
        self.policy = PolicyEngine(self.store)
        self.extractor = build_extractor(self.s.ner_model, self.s.semantic_model)
        self.llm = (OllamaClient(self.s.ollama_url, self.s.ollama_model, self.s.llm_timeout_s, self.s.allow_remote_llm)
                    if use_llm else None)
        self._predictor: EnsemblePredictor | None = None
        purged = self.store.purge_expired(self.s.retention_days)
        if purged:
            self.ledger.append({"type": "retention_purge", "records": purged, "retention_days": self.s.retention_days})

    # --- model provenance -------------------------------------------------
    def register_model(self, metrics: dict) -> dict:
        return self.ledger.append({"type": "model_registered", "sha256": sha256_file(self.s.model_path),
                                   "metrics": metrics})

    @property
    def predictor(self) -> EnsemblePredictor:
        if self._predictor is None:
            path = self.s.model_path
            if not path.exists():
                raise ModelIntegrityError("No trained model. Run: python -m medgov.cli train")
            reg = self.ledger.latest("model_registered")
            actual = sha256_file(path)
            if not reg or reg["event"]["sha256"] != actual:
                raise ModelIntegrityError("Model file hash does not match the hash registered on the ledger; refusing to load.")
            self._predictor = EnsemblePredictor(joblib.load(path))
        return self._predictor

    # --- consent / rights -------------------------------------------------
    def set_consent(self, user: User, granted: bool) -> dict:
        self.store.set_consent(user.user_id, CONSENT_PURPOSE, granted, POLICY_VERSION)
        block = self.ledger.append({"type": "consent_granted" if granted else "consent_withdrawn",
                                    "subject_ref": self.store.ledger_ref(user.user_id),
                                    "purpose": CONSENT_PURPOSE, "policy_version": POLICY_VERSION})
        return {"purpose": CONSENT_PURPOSE, "granted": granted, "audit_block": block["index"]}

    def export_my_data(self, user: User) -> dict:
        data = self.store.export_subject(user.user_id)
        self.ledger.append({"type": "subject_access", "subject_ref": self.store.ledger_ref(user.user_id)})
        return data

    def erase_my_data(self, user: User) -> dict:
        ref = self.store.ledger_ref(user.user_id)
        n = self.store.erase_subject(user.user_id)  # also destroys the salt behind `ref`
        block = self.ledger.append({"type": "subject_erasure", "subject_ref": ref, "records_deleted": n})
        return {"records_deleted": n, "audit_block": block["index"],
                "note": "Your data and keys were destroyed. Ledger entries remain but can no longer be linked to you."}

    # --- main pipeline ------------------------------------------------
    def ask(self, user: User | None, question: str, purpose: str = "self_care", patient_id: str | None = None,
            break_glass: bool = False, break_glass_reason: str = "") -> dict:
        request_id = str(uuid.uuid4())
        t0 = time.time()
        req = Request(user.user_id if user else None, user.role if user else None, question, purpose,
                      patient_id, break_glass, break_glass_reason)

        # Step 2: governance check (before ANY processing)
        decision = self.policy.evaluate(req)
        actor_ref = self.store.ledger_ref(user.user_id) if user else "anonymous"
        gov_event = {
            "type": "governance_decision", "request_id": request_id, "actor_ref": actor_ref,
            "role": req.role, "purpose": purpose, "allowed": decision.allowed,
            "rules": decision.rule_ids, "flags": decision.flags, "phi_types_redacted": decision.phi_types,
            "question_hmac": self.crypto.content_hash(question), "policy_version": POLICY_VERSION,
        }
        if decision.subject_id and decision.subject_id != (user.user_id if user else None):
            gov_event["subject_ref"] = self.store.ledger_ref(decision.subject_id)
        if break_glass:
            gov_event["break_glass_reason_hmac"] = self.crypto.content_hash(break_glass_reason)
        gov_block = self.ledger.append(gov_event)

        if not decision.allowed:
            msg = decision.user_message
            if decision.emergency_reasons:  # safety first, even when the data request is refused
                msg = "⚠ If this is an emergency, call your local emergency number now. " + msg
            return {"request_id": request_id, "decision": "denied", "message": msg,
                    "policy": decision.citations(), "audit": {"block": gov_block["index"], "hash": gov_block["hash"]}}

        # Step 3: NLP on the REDACTED text only (minimum necessary)
        ext = self.extractor.extract(decision.redacted_question)
        # Step 4: multi-hot -> RF/SVM/GB -> soft-voting ensemble
        pred = self.predictor.predict(ext.present)
        top = pred.top if not pred.unknown_input else []
        audience = "clinician" if req.role == "clinician" else ("researcher" if req.role == "researcher" else "patient")
        symptoms = [display_name(s) for s in ext.present]
        negated = [display_name(s) for s in ext.negated]
        # Emergency detection on the EXTRACTED symptoms too, so any wording counts
        # ("crushing pressure on my chest + clammy" = possible heart attack).
        emergency = list(dict.fromkeys(decision.emergency_reasons + emergency_from_symptoms(ext.present)))

        # Step 5: LLM phrasing (local only), then output guard
        engine = "template"
        if "self-harm risk" in emergency:
            # Never leave a person in crisis to a small LLM's improvisation: fixed, reviewed wording.
            raw, engine = crisis_reply(self.s.crisis_line), "crisis-template"
        elif self.llm and top:
            try:
                raw = self.llm.chat(SYSTEM_PROMPT, build_user_prompt(
                    decision.redacted_question, symptoms, negated, top, pred.agreement, audience,
                    emergency))
                engine = self.llm.name
            except LLMUnavailable:
                raw = template_reply(symptoms, top, pred.agreement, audience, emergency)
                engine = "template (local LLM unavailable)"
        else:
            raw = template_reply(symptoms, top, pred.agreement, audience, emergency)
        reply, guard_actions = output_guard.guard(raw, emergency, self.s.crisis_line)

        resp_block = self.ledger.append({
            "type": "agent_response", "request_id": request_id, "governance_block": gov_block["index"],
            "reply_hmac": self.crypto.content_hash(reply), "nlp_engine": ext.engine, "llm_engine": engine,
            "model_sha256": (self.ledger.latest("model_registered") or {}).get("event", {}).get("sha256"),
            "top_condition": top[0]["condition"] if top else None, "guard_actions": guard_actions,
            "latency_ms": int((time.time() - t0) * 1000),
        })

        result = {
            "request_id": request_id, "decision": "allowed", "message": reply,
            "emergency": emergency,
            "symptoms": symptoms, "negated_symptoms": negated,
            "prediction": {"top": top, "per_model": pred.per_model, "model_agreement": pred.agreement},
            "governance": {"lawful_basis": decision.lawful_basis, "flags": decision.flags,
                           "redacted_phi_types": decision.phi_types, "policy_version": POLICY_VERSION,
                           "flag_notes": {f: RULES.get(f).title if f in RULES else f for f in decision.flags}},
            "engines": {"nlp": ext.engine, "llm": engine},
            "audit": {"governance_block": gov_block["index"], "response_block": resp_block["index"],
                      "hash": resp_block["hash"]},
        }
        if decision.subject_id:
            # stored encrypted with the subject's own key; only redacted text is kept
            self.store.save_interaction(decision.subject_id, {
                "request_id": request_id, "by_role": req.role, "redacted_question": decision.redacted_question,
                "symptoms": symptoms, "prediction": top, "reply": reply})
        return result
