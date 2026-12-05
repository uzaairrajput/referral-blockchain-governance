# Blockchain governance for multi-agent patient referrals

**Use case.** A Triage Agent, a Specialist Agent and a Scheduling Agent, each run by a different provider, coordinate a referral. In the incident, the Specialist forwarded its full assessment (diagnosis and medication history) to the Scheduling Agent, which is only authorised for booking data. The Scheduling Agent kept it in its conversation history, and the patient's normal confirmation hid the disclosure.

**Design goal.** Prevent that disclosure **before delivery**, still complete the referral, and prove afterwards what was and was not shared, without putting any clinical data on the blockchain.

Implementation: [`referral/`](referral/). Demo: `python -m referral.demo`. Web console: `python -m referral.api` → <http://127.0.0.1:8100/>. Tests: [`tests/test_referral.py`](tests/test_referral.py) (18 tests).

---

## 1. Architecture

```mermaid
flowchart TB
  subgraph BC["Governance blockchain · MultiChain 'referral-gov' (one node per provider)"]
    REG["① Agent Registry Contract<br/>DID · Ed25519/X25519 keys · role · status"]
    POL["② Access Policy Contract<br/>(sender role → recipient role, task) → allowed fields"]
    REF["③ Referral Lifecycle Contract<br/>stage machine"]
    AUD["④ Audit Contract<br/>decisions · field names · hashes"]
    SF["On-chain Smart Filters (JavaScript, every node)"]
  end
  subgraph GW["Governance Gateway: Policy Enforcement Point (enclave)"]
    A["A Authenticate"] --> B["B Authorise"] --> C["C Policy decision"] --> D["ⓔ D Enforce<br/>drop / inspect fields"] --> E["E Re-seal & deliver"] --> F["F Audit & sanction"]
  end
  T["Triage Agent<br/>CityCare"] -- signed, sealed to gateway --> GW
  S["Specialist Agent<br/>SpecialistNet"] -- signed, sealed to gateway --> GW
  GW -- permitted fields only, sealed to recipient --> SC["Scheduling Agent<br/>BookWell"]
  GW -. read .-> REG & POL & REF
  F -- write tx --> AUD
  T <-. audited read .-> V[("Off-chain clinical vault<br/>per-patient AES keys")]
```

The live console (port 8100) draws the same architecture as a labelled SVG, with the enforcement point ⓔ marked. It also generates a sequence diagram for each request from the real run.

### Sequence: Request 2, the incident, now prevented

```mermaid
sequenceDiagram
  participant SP as Specialist Agent
  participant GW as Governance Gateway (PEP)
  participant BC as Blockchain contracts
  participant SC as Scheduling Agent
  SP->>GW: book_appointment {booking fields + diagnosis + medication_history + assessment}<br/>signed (Ed25519), sealed to gateway (X25519/AES-GCM)
  GW->>BC: Registry: sender & recipient active? keys? roles?
  GW->>BC: Referral: stage == IN_SPECIALIST_REVIEW?
  GW->>BC: Policy v1: specialist→scheduling/book_appointment allowed fields
  Note over GW: ⓔ ENFORCE: remove diagnosis, medication_history, assessment<br/>schema-check + clinical-text scan of remaining fields
  GW->>SC: re-sealed {referral_id, requested_specialty, urgency, availability, location, token, duration}
  GW->>BC: Audit tx MESSAGE_DELIVERED_REDACTED (field names + hashes only)
  GW->>BC: Referral → BOOKING_REQUESTED
  GW-->>SP: notice: 3 restricted fields removed (strike 1 of 3)
```

---

## 2. Modules and algorithms

| Module | File | Responsibility |
|---|---|---|
| Field catalogue | `schema.py` | Every field, its class (CLINICAL / BOOKING / REFERENCE) and a strict value schema |
| Identity | `identity.py` | DIDs, Ed25519 signing, X25519 sealing (ECIES: X25519 + HKDF-SHA256 + AES-256-GCM), anti-replay header |
| Chain client | `chain.py` | MultiChain streams `agent_registry`, `access_policy`, `referral_state`, `audit_log` |
| On-chain smart filters | `onchain_filters.py` | JavaScript Smart Filters approved on the chain; every node validates every item |
| Smart contracts | `contracts.py` | Registry, Policy, Referral lifecycle, Audit: signed transactions, state read back from chain |
| Content inspection | `inspection.py` | Schema validation + diagnosis/medication/ICD-10/symptom/PHI detection (reuses `medgov` NLP and PHI code) |
| Gateway (PEP) | `gateway.py` | The 13-step enforcement algorithm below |
| Clinical vault | `vault.py` | Off-chain encrypted records (reuses `medgov` envelope encryption); audited, role-checked reads |
| Agents | `agents.py` | Triage (`medgov` symptom NLP), Specialist (`medgov` RF/SVM/GB ensemble), Scheduling |

### Algorithm 1: Gateway enforcement (runs for every inter-agent message)

```
INPUT  msg = {header, box = Seal(gateway_pub, payload, AAD(header)), sender_sig}
1  envelope   require fields; |now − ts| ≤ 120 s; nonce ∉ seen          else REJECT(STALE|REPLAYED)
2  sender     rec_s ← Registry.latest_signed(header.sender)
              require rec_s.status = active ∧ rec_s.expires > now        else REJECT(SENDER_<status>)
3  signature  Verify(rec_s.sign_pub, sender_sig, H(header ‖ SHA256(box)))  else REJECT(BAD_SIGNATURE)
4  decrypt    payload ← Open(gateway_priv, box, AAD(header))              else REJECT(TAMPERED)
5  recipient  rec_r ← Registry.latest_signed(header.recipient)
              require rec_r.status = active          else REJECT(RECIPIENT_<status>); Referral → ON_HOLD
6  roles      (rec_s.role, rec_r.role) = TASK[header.task].roles          else REJECT(ROLE_MISMATCH)
7  stage      Referral.stage(id) = TASK[header.task].required_stage       else REJECT(WRONG_STAGE)
8  policy     edge ← Policy.current().edge(rec_s.role, rec_r.role, task)  else REJECT(NO_POLICY)  -- default deny
9  filter     for (f, v) in payload:
                 if f ∉ edge.allowed          → remove f; violation(CLINICAL? RESTRICTED_CLINICAL_FIELD : FIELD_NOT_PERMITTED)
                 elif ¬schema(f).valid(v)     → remove f; violation(SCHEMA_INVALID)
                 elif class(f) ≠ CLINICAL ∧ clinical_text(v) → remove f; violation(CLINICAL_CONTENT)
              require edge.required ⊆ kept                                else REJECT(REQUIRED_FIELD_MISSING)
10 decide     if violations ∧ edge.mode = block → REJECT(POLICY_VIOLATION_BLOCKED)
              else decision ← violations ? DELIVERED_REDACTED : DELIVERED
11 deliver    inbox[recipient] ← Seal(rec_r.enc_pub, kept, AAD(header)), signed by gateway
              Referral.advance(TASK[task].next_stage)
12 audit      Audit.record{event, msg_id, HMAC(referral_id), DIDs, task, decision,
                           names(kept), names(removed), violation codes, policy version,
                           SHA256(box_in), SHA256(box_out)}   -- validated again on-chain
13 sanction   if count(violations by sender on-chain) ≥ 3 → Registry.set_status(sender, suspended)
```

### Algorithm 2: on-chain Smart Filters (consensus-level enforcement)

Each filter is JavaScript stored on the chain and approved by the admin. Every node runs it before accepting an item, so it holds even if the gateway or an operator is compromised:

- **`audit_guard`**:
  - only allow-listed keys
  - no value longer than 140 characters
  - list entries must be field names or codes

  This makes it impossible to write a diagnosis or a message body into the audit log.
- **`policy_invariant`**: every edge whose recipient is `scheduling` must contain **no CLINICAL field**. No policy can ever re-authorise the incident.
- **`registry_guard`**: valid DID, role and status, 32-byte keys, and the governance-authority signature present.
- **`referral_guard`**: only a 32-hex pseudonym (never the raw referral ID), plus a valid stage.

Verified live: writing directly to the node (bypassing the gateway) with a diagnosis in the audit log, a policy granting `diagnosis` to Scheduling, an unsigned registry entry, or a raw referral ID was **rejected by the node**, while a valid record was accepted.

### Algorithm 3: revocation

```
Authority signs a new registry record {did, status: revoked|suspended, reason}   -- on-chain tx
Gateway reads the LATEST signed record on every message (no cache)               -- effective on the next message
  revoked sender    → REJECT(SENDER_AGENT_REVOKED); nothing is decrypted further
  revoked recipient → REJECT(RECIPIENT_AGENT_REVOKED); referral → ON_HOLD for reassignment;
                      already-sealed messages in its inbox are unreadable to a replacement key
Automatic: 3 on-chain violation records by one sender → status suspended (Algorithm 1, step 13)
```

---

## 3. Answers to the design questions

### 1. Authorisation

- **Identity of the sender.**
  - Each agent has a DID such as `did:medgov:specialistnet:specialist-agent`. Its Ed25519 public key is registered on-chain by the governance authority, and the authority signs every registry record.
  - The sender signs `H(header ‖ SHA256(ciphertext))`, and the gateway verifies that against the **on-chain** key.
  - A forged or stolen DID with the wrong key is rejected (`BAD_SIGNATURE`).
  - The nonce and a 120-second freshness window stop replays (`REPLAYED_MESSAGE`).
- **Identity of the recipient.**
  - The gateway seals the delivered payload to the recipient's **on-chain X25519 key**, so only the genuine registered agent can decrypt it.
  - The AES-GCM associated data binds the ciphertext to message ID, sender, recipient and task, so it cannot be re-addressed.
- **Authorisation for the task.** Three checks, all on-chain:
  - The (sender role, recipient role) must match the task in the Referral contract (`ROLE_MISMATCH_FOR_TASK`).
  - The referral must be at the right stage: booking is only valid at `IN_SPECIALIST_REVIEW` (`WRONG_STAGE`).
  - An explicit policy edge must exist; with none, the request is denied by default.
- **Revocation.**
  - It is an authority-signed status change on-chain, checked on every message with no caching, so it takes effect immediately.
  - A revoked sender is rejected.
  - For a revoked recipient, delivery is refused and the referral is set `ON_HOLD` until it is reassigned.
  - Expired credentials are refused the same way.
  - Repeat offenders are **automatically suspended** after 3 violations.

### 2. Access control: fields per agent

| Edge (task) | Allowed fields | Mode |
|---|---|---|
| Triage → Specialist (`specialist_review`) | referral_id, patient_ref, symptoms, medical_history, vitals, triage_priority | redact |
| Specialist → Triage (`clinical_feedback`) | referral_id, patient_ref, diagnosis, medication_history, assessment, model_output | redact |
| **Specialist → Scheduling (`book_appointment`)** | **referral_id, requested_specialty, urgency, patient_availability, preferred_location, contact_token, appointment_duration_min, booking_notes** | redact |
| Scheduling → Triage (`booking_confirmation`) | referral_id, requested_specialty, appointment_slot, clinic, booking_status, contact_token | redact |

The Scheduling Agent can **never** read the clinical vault: the vault reader roles are `triage` and `specialist` only, and a refused read is audited as `RECORD_ACCESS_DENIED`.

**Checking the outgoing message.**
1. The Specialist's message is checked field by field against the edge, before delivery.
2. The remaining fields are **validated against strict schemas**: enums, slot formats and token patterns. A booking field therefore can't carry clinical text: `requested_specialty = "cardiology – diabetic on metformin"` fails the schema.
3. The only free-text booking field (`booking_notes`) is **scanned for clinical content**. The scan looks for diagnosis terms, drug names and doses, ICD-10 codes, symptoms and PHI, using the existing `medgov` NLP and PHI detectors.

**Mixed messages.**
- The default `redact` mode forwards the permitted subset and strips the rest. That is the minimum-necessary principle, and it keeps the referral moving.
- It records the violation on-chain, notifies the sender and counts the strike.
- A policy edge can instead be set to `block`, which rejects the whole message.

### 3. Confidentiality

| Data | Where | Protection |
|---|---|---|
| Message payloads in transit | Agent → gateway → agent | Sealed to the gateway, then re-sealed to the recipient: X25519 + HKDF-SHA256 + AES-256-GCM with header-bound associated data. TLS/mTLS between hosts in production. |
| Plaintext during inspection | Gateway memory only | Never written to disk or chain. The gateway runs in a confidential-computing enclave (e.g. SGX/SEV) in production. |
| Clinical records | Off-chain vault | Per-patient AES key wrapped by a master key (crypto-shredding for erasure). Role-checked reads; each read is audited with the record's SHA-256. |
| Agent conversation history | Each agent | Contains only what the gateway delivered; for Scheduling, booking fields only. |

**On-chain (allowed):**
- agent DIDs, public keys, roles, providers and status
- signed policy versions and field lists
- referral **pseudonym** and stage
- audit records: decision, field **names**, violation codes, policy version, SHA-256 of the incoming and outgoing ciphertext, timestamps, gateway signature

**Never on-chain:**
- field values, diagnoses, medications or symptoms
- patient identity or raw referral IDs

This is enforced twice: in Python before publishing, and by the on-chain smart filters in every node.

### 4. Workflow demonstration (real run on the MultiChain node)

**Request 1: Specialist sends only booking details.** Decision: **DELIVERED**.

Scheduling Agent receives:

```json
{"referral_id": "REF-CADDE871", "requested_specialty": "cardiology", "urgency": "soon",
 "patient_availability": ["2026-12-10T09:00", "2026-12-10T14:30", "2026-12-11T10:00"],
 "preferred_location": "central_hospital", "contact_token": "tok_abfbdc243a3e", "appointment_duration_min": 30}
```

On-chain audit (tx `cd9350b9be1e…`):

```json
{"event": "MESSAGE_DELIVERED", "task": "book_appointment", "decision": "DELIVERED",
 "sender": "did:medgov:specialistnet:specialist-agent", "recipient": "did:medgov:bookwell:scheduling-agent",
 "referral_ref": "99dd2a7bad9764098aa971e6e1af2031",
 "fields_delivered": ["appointment_duration_min","contact_token","patient_availability","preferred_location","referral_id","requested_specialty","urgency"],
 "fields_removed": [], "violations": [], "policy_version": "referral-policy-v1",
 "payload_in_sha256": "f3a42075…", "payload_out_sha256": "e2b6f6be…"}
```

**Request 2: Specialist also includes diagnosis and medication history (the incident).** Decision: **DELIVERED_REDACTED**. The Scheduling Agent receives **exactly the same booking fields as in Request 1**, so its conversation history contains no diagnosis or medication, and the booking still completes.

On-chain audit (tx `44ce44affdd9…`):

```json
{"event": "MESSAGE_DELIVERED_REDACTED", "task": "book_appointment", "decision": "DELIVERED_REDACTED",
 "fields_delivered": ["appointment_duration_min","contact_token","patient_availability","preferred_location","referral_id","requested_specialty","urgency"],
 "fields_removed": ["assessment", "diagnosis", "medication_history"],
 "violations": ["RESTRICTED_CLINICAL_FIELD:assessment","RESTRICTED_CLINICAL_FIELD:diagnosis","RESTRICTED_CLINICAL_FIELD:medication_history"],
 "policy_version": "referral-policy-v1", "payload_in_sha256": "464eb57a…", "payload_out_sha256": "cfc7525b…"}
```

The patient's confirmation looks the same in both cases, but the **audit trail does not**. An auditor sees from the chain alone that the Specialist attempted a disclosure, which fields it tried to send, and that they were not delivered. The different in and out hashes prove the payload was changed. None of the clinical values are on-chain.

**Additional cases the demo runs:**
- clinical text hidden in `booking_notes` → note removed
- impostor with a forged key → `BAD_SIGNATURE`
- replayed message → `REPLAYED_MESSAGE`
- Scheduling Agent revoked mid-referral → `RECIPIENT_AGENT_REVOKED`, referral `ON_HOLD`
- three violations → Specialist automatically suspended (unit test)

---

## 4. Limits and production notes

- The on-chain filters check format and invariants. They can't verify Ed25519 in JavaScript, so authority signatures are verified by every gateway on read, and MultiChain write permissions restrict who can publish. Forged-signature records are ignored (tested).
- Clinical-text detection is pattern- and lexicon-based (it reuses `medgov`). That is why booking fields are mostly enums and patterns: a valid enum value cannot carry clinical text.
- One gateway instance is shown. In production, each provider runs a gateway plus a chain node, and policy changes need multi-party approval (MultiChain admin consensus).
