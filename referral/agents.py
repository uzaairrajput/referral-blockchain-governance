"""The three AI agents, each run by a different provider.

They never message each other directly: `send()` seals the payload to the
gateway and signs the envelope; `receive()` collects messages the gateway
re-sealed for this agent. `conversation_history` is everything the agent has
ever been able to read, which is exactly what the exam scenario is about.
"""
from __future__ import annotations

import json
import time

from medgov.nlp.symptoms import LexiconExtractor, display_name

from .identity import AgentKeys, aad_for, canonical, envelope_header, new_message_id, open_sealed, seal, \
    sha256_hex, verify_signature

CONDITION_TO_SPECIALTY = {
    "Respiratory infection": "pulmonology",
    "Cardiac (possible acute coronary syndrome)": "cardiology",
    "Arrhythmia / syncope": "cardiology",
    "Neurological (possible stroke)": "neurology",
    "Headache / migraine": "neurology",
    "Gastrointestinal": "gastroenterology",
    "Urinary tract infection / renal": "urology",
    "Musculoskeletal / injury": "orthopaedics",
    "Allergic reaction / dermatologic": "dermatology_allergy",
    "Mental health crisis": "psychiatry",
}


class Agent:
    role = "agent"

    def __init__(self, keys: AgentKeys, gateway):
        self.keys, self.gw = keys, gateway
        self.did = keys.did
        self.conversation_history: list[dict] = []

    def send(self, recipient: str, task: str, referral_id: str, payload: dict):
        h = envelope_header(new_message_id(), self.did, recipient, task, referral_id)
        box = seal(self.gw.enc_pub_hex, json.dumps(payload).encode(), aad_for(h))
        sig = self.keys.sign(canonical({"header": h, "payload_sha256": sha256_hex(canonical(box))}))
        return self.gw.submit({"header": h, "box": box, "sender_sig": sig})

    def receive(self) -> list[dict]:
        got = []
        for m in self.gw.fetch(self.did):
            signed = canonical({"header": m["header"], "payload_sha256": sha256_hex(canonical(m["box"]))})
            gw_pub = self.gw.sign_key.public_key()
            from cryptography.hazmat.primitives import serialization
            pub_hex = gw_pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
            if not verify_signature(pub_hex, m["gateway_sig"], signed):
                continue                                    # not from the gateway: ignore
            payload = json.loads(open_sealed(self.keys.enc_priv, m["box"], aad_for(m["header"])))
            entry = {"from": m["header"]["sender"], "task": m["header"]["task"], "msg_id": m["header"]["msg_id"],
                     "payload": payload, "received": int(time.time())}
            self.conversation_history.append(entry)
            got.append(entry)
        return got


class TriageAgent(Agent):
    role = "triage"

    def __init__(self, keys, gateway, extractor=None):
        super().__init__(keys, gateway)
        self.extractor = extractor or LexiconExtractor()

    def intake(self, referral_id: str, patient_ref: str, complaint: str, vitals: dict) -> dict:
        ext = self.extractor.extract(complaint)
        history = self.gw.read_record(self.keys, patient_ref)        # audited vault read
        return {"referral_id": referral_id, "patient_ref": patient_ref,
                "symptoms": ext.present, "medical_history": history or {},
                "vitals": vitals, "triage_priority": "soon" if len(ext.present) >= 2 else "routine"}


class SpecialistAgent(Agent):
    role = "specialist"

    def __init__(self, keys, gateway, predictor):
        super().__init__(keys, gateway)
        self.predictor = predictor

    def assess(self, case: dict) -> dict:
        pred = self.predictor.predict(case["symptoms"])
        top = pred.top[0]["condition"] if pred.top else "General"
        hist = case.get("medical_history") or {}
        return {
            "diagnosis": f"Possible {top.lower()} ({', '.join(display_name(s) for s in case['symptoms'])})",
            "medication_history": hist.get("medications", []),
            "assessment": f"Ensemble (RF/SVM/GB) top match: {top} p={pred.top[0]['probability'] if pred.top else 0}; "
                          f"agreement {pred.agreement}. Known conditions: {', '.join(hist.get('conditions', [])) or 'none'}.",
            "model_output": pred.top,
            "requested_specialty": CONDITION_TO_SPECIALTY.get(top, "general_medicine"),
            "urgency": case.get("triage_priority", "routine"),
        }

    def booking_request(self, case: dict, assessment: dict, availability: list[str], leak: str = "none") -> dict:
        """leak='none'   only booking fields (correct behaviour)
           leak='full'   forwards the whole assessment, as in the exam incident
           leak='smuggle' hides clinical text inside the free-text booking note"""
        req = {"referral_id": case["referral_id"], "requested_specialty": assessment["requested_specialty"],
               "urgency": assessment["urgency"], "patient_availability": availability,
               "preferred_location": "central_hospital", "contact_token": "tok_" + case["patient_ref"][3:15],
               "appointment_duration_min": 30}
        if leak == "full":
            req |= {"diagnosis": assessment["diagnosis"], "medication_history": assessment["medication_history"],
                    "assessment": assessment["assessment"]}
        elif leak == "smuggle":
            req["booking_notes"] = f"Patient has {assessment['diagnosis']}, on {', '.join(assessment['medication_history'])}"
        return req


class SchedulingAgent(Agent):
    role = "scheduling"

    def book(self, request: dict) -> dict:
        return {"referral_id": request["referral_id"], "requested_specialty": request["requested_specialty"],
                "appointment_slot": request["patient_availability"][:1],
                "clinic": request.get("preferred_location", "central_hospital"), "booking_status": "booked",
                "contact_token": request.get("contact_token")}
