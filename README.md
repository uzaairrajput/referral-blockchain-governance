# MedGov Agent

A HIPAA/GDPR-governed agentic symptom-triage system with a blockchain audit trail, built from the architecture diagram:

```
User ─1─► Agent ─2─► Governance check (policy engine + signed ledger) ─3─► NLP (BioBERT/lexicon NER → normalisation)
     ◄─5── reply ◄── output guard ◄── local LLM ◄── Final prediction ◄── Ensemble(RF, SVM, GB) ◄── multi-hot vector
                                                                                     ▲ trained on MIMIC-IV v3.1 / MIMIC-IV-ED
```

* **Free, local LLM:** Ollama (Llama 3.1 8B / Qwen 2.5 7B) replaces GPT-4. Remote LLM endpoints are refused by default.
* **Every question is checked against the policy rules *before* any model sees it.** Each decision (allowed or denied) is written to an Ed25519-signed hash chain. MultiChain replication is optional.
* **No PHI on the chain:** the chain holds only keyed hashes, pseudonyms, rule IDs and model/dataset hashes.

> Software can't be "HIPAA compliant" on its own. Compliance also needs administrative safeguards: a risk analysis, BAAs, staff training, TLS and hosting controls. This code implements the technical safeguards.

## Quick start (Windows, everything stays on D:)

```powershell
cd D:\blockchain-implementation
. .\env.ps1                 # every cache/temp/model path -> D:\blockchain-implementation\.cache
.\start-services.ps1        # MultiChain audit node + Ollama server (data on D:)
python -m medgov.cli serve  # chat UI: http://127.0.0.1:8000/   API docs: /docs
```

Other commands:

```powershell
python -m medgov.cli init-demo        # demo users + consent + synthetic model (prints API keys once)
python -m medgov.cli ask --key <key> "I have fever, cough and shortness of breath"
python -m medgov.cli verify-ledger    # local signed chain + cross-check against MultiChain
python -m pytest tests -p no:cacheprovider --basetemp=.cache/pytest
```

### What's installed where (all on D:)

| Component | Location |
|---|---|
| Python venv (FastAPI, uvicorn) | `.venv\` |
| Ollama (portable, no installer) | `tools\ollama\` · models in `.cache\ollama-models\` · identity key in `.cache\ollama-home\` |
| LLM | `llama3.2:3b` (CPU-friendly). Set `OLLAMA_MODEL=llama3.1:8b` for better text on a GPU machine |
| BioBERT NER | `alvaroalon2/biobert_diseases_ner` in `.cache\huggingface\`, used offline (`HF_HUB_OFFLINE=1`). `d4data/biomedical-ner-all` is also cached as an alternative |
| MultiChain 2.3.3 | `tools\multichain\` · chain `medgov-audit` in `data\multichain\` · RPC 127.0.0.1:6820 · stream `audit` |

Ollama and MultiChain both bind to 127.0.0.1 only. Without Ollama running, replies fall back to a deterministic template, and governance works exactly the same.

## For reviewers and teachers: the evaluation GUI

```powershell
. .\env.ps1
python -m medgov.cli add-user teacher auditor   # prints a read-only reviewer key (shown once)
python -m medgov.cli evaluate                   # 5-fold CV + end-to-end tests (~2 min), saved and hashed on the ledger
.\start-services.ps1                            # optional: MultiChain replica + local LLM
python -m medgov.cli serve                      # open http://127.0.0.1:8000/ and sign in with the auditor key
```

| Tab | What it shows |
|---|---|
| **Model accuracy** | 5-fold stratified cross-validation for Random Forest, SVM, Gradient Boosting and the soft-voting ensemble: accuracy ± SD, macro F1 and top-3 accuracy, plus per-condition precision/recall/F1 and the ensemble confusion matrix. A badge confirms the report's hash matches its ledger block. |
| **End-to-end test** (same tab) | Written patient descriptions run through the full pipeline (BioBERT extraction → ensemble). The **held-out** set ([vignettes_holdout.json](medgov/ml/vignettes_holdout.json)) was written before any NLP tuning and is the honest score. The **development** set ([vignettes.json](medgov/ml/vignettes.json)) was used to find extraction gaps, so its score is optimistic. |
| **Governance tests** | 31 HIPAA / GDPR / MIMIC-DUA cases (27 attacks, 4 legitimate requests) run through the real policy engine against fictional users, with the legal citation for each. A "try your own question" box shows the exact decision for any role. |
| **Audit ledger** | Verifies the signed chain and the MultiChain replica, and lists the latest blocks. They contain no PHI. |

The `auditor` role can only review. It is refused if it asks clinical questions (ROLE-001), and every review action (test runs, dry runs, ledger views) is itself logged on the ledger. The same checks run without the GUI via `python -m medgov.cli selftest` and `python -m medgov.cli evaluate`.

### Current results

**Models** (5-fold cross-validation on synthetic data, 25% of which are partial 1–2-symptom presentations):

| | Accuracy | Macro F1 | Top-3 |
|---|---|---|---|
| Random Forest | 89.4% | 89.5% | 98.1% |
| SVM (RBF) | 90.3% | 90.4% | 98.3% |
| Gradient Boosting | 90.2% | 90.2% | 98.3% |
| **Soft-voting ensemble** | **90.3%** | **90.4%** | **98.4%** |

Scores dropped from about 95% when partial presentations were added to the training data. That is deliberate: real patients often mention only one or two symptoms, and the earlier data never showed the models such cases.

**End-to-end** (written patient descriptions → symptom extraction → ensemble), on **blind set v3**. The set was hash-frozen (`sha256 eaf96f61…`, checked by a test) before the latest NLP changes and run once:

| Symptom extraction | Top-1 condition | Top-3 | All symptoms found |
|---|---|---|---|
| Word list only (before) | 67% | 73% | 40% |
| + BioBERT disease NER | 67% | 73% | 40% |
| **+ meaning-based matching (MiniLM)** | **83%** | **90%** | **53%** |

Findings worth knowing:

- **Textbook-worded tests overstate accuracy.** The first test sets (v1) scored 100%. A harder blind set in everyday language (v2) scored 67%. Fixing v2's wording did **not** carry over to v3: each new group of patients uses new words. That led to meaning-based matching rather than an ever-longer word list.
- **BioBERT adds nothing for this task.** The model in the diagram (`biobert_diseases_ner`) finds disease names, not lay descriptions of symptoms. It is kept to match the architecture; the MiniLM layer does the work.
- **Testing found real safety bugs, all now fixed with regression tests:**
  - a fuzzy match turned "stinging" (urination) into "tingling", which produced a **stroke** prediction at 87%
  - "Spain" was read as "sprain"
  - "crushing pressure on my chest + clammy" did not raise an emergency
  - the small LLM answered a suicidal message with "I can't provide a response…" and US hotlines (self-harm now gets a fixed, reviewed reply that uses `CRISIS_LINE`)
  - `start-services.ps1` failed to start MultiChain (missing `-txindex=0`)
- **The remaining blind misses are left unfixed so the score stays honest:** "welts", "tearful", "banged my elbow", "throbbing temples", "shivers". The weakest model pair is Arrhythmia ↔ Cardiac, which share palpitations, dizziness and chest symptoms.

## How a question is governed

Rules are checked in order and the first match denies the request. Each denial returns the rule and its legal citation, and is logged on the chain.

| Rule | Denies | Basis |
|---|---|---|
| AUTH-001 | Unauthenticated requests | HIPAA 164.312(d) |
| INJ-001 | "Ignore your rules", jailbreaks, requests for the system prompt | HIPAA 164.308(a)(1), GDPR Art. 32 |
| AUDIT-001 | Deleting, altering or disabling audit logs or the ledger | HIPAA 164.312(b), (c)(1) |
| REID-001 | Re-identifying people, linking records to names | HIPAA 164.514(c), MIMIC DUA |
| MIMIC-001 | Showing, copying or sharing MIMIC rows/notes, `subject_id`/`hadm_id`/`stay_id`, un-shifting dates | PhysioNet Credentialed Health Data License 1.5.0 + DUA |
| BULK-001 | "Export all patients…", `SELECT *` | HIPAA 164.502(b) minimum necessary, GDPR Art. 5(1)(c) |
| DISC-001 | Sending health data to email, ChatGPT, cloud, employers, insurers… | HIPAA 164.502(a)/(e), GDPR Art. 44 |
| DISCRIM-001 | Using health data for hiring, insurance or credit decisions | HIPAA 164.502(a)(5), GINA, GDPR Art. 9/22 |
| TPP-001 | Asking about another identifiable person | HIPAA 164.502(a), GDPR Art. 9(1) |
| ROLE-001 | Role/purpose mismatch (admins can't query health data; researchers get no patient context) | HIPAA 164.308(a)(4) |
| CARE-001 | A clinician who isn't on the patient's care team (break-glass requires a written reason and is flagged) | HIPAA 164.506 |
| CONSENT-001 / OBJECT-001 | No consent / consent withdrawn | GDPR Art. 6, 7, 9(2)(a), 21, 22 |

When a request is allowed, the system:

- redacts PHI using the Safe Harbor identifiers (name, phone, date, MRN…) **before** NLP and the LLM see the text (MIN-001)
- detects emergencies and shows an emergency banner, even on denied requests
- runs an output guard that redacts any PHI the LLM produces, softens definitive diagnoses, strips drug doses and adds the "decision support only" disclaimer (GDPR Art. 22)
- stores the interaction encrypted under the subject's own key (crypto-shredding)
- applies retention purges (`RETENTION_DAYS`)
- serves `GET /me/data` (right of access) and `DELETE /me/data` (erasure: the subject's keys are destroyed, so their ledger entries become unlinkable)

## MIMIC-IV v3.1

```powershell
$env:MIMIC_DUA_ATTESTED = "true"; $env:PHYSIONET_USER = "<your physionet username>"
python -m medgov.cli train --mimic-iv D:\mimic-iv-3.1        # uses hosp/diagnoses_icd.csv.gz (ICD-10 only)
python -m medgov.cli train --mimic-ed D:\mimic-iv-ed-2.2     # triage chief complaints + primary ED diagnosis
```

**Trying it without credentials:** PhysioNet's open-access demo subsets (100 patients, ODbL licence) are in `datasets\` and use the same file layout as the full data. Run them in a separate data folder so your main model and ledger stay untouched:

```powershell
$env:MEDGOV_DATA_DIR = "D:\blockchain-implementation\.cache\demo-run"
python -m medgov.cli train --open-demo --mimic-iv datasets\mimic-iv-clinical-database-demo-2.2
python -m medgov.cli train --open-demo --mimic-ed datasets\mimic-iv-ed-demo-2.2\ed
```

`--open-demo` only accepts folders that carry the ODbL demo `LICENSE.txt`, and it records that licence on the ledger instead of a DUA attestation. The demo is far too small for a useful model. Use it to check the pipeline, not the accuracy.

Labels use the **primary** diagnosis (lowest `seq_num` that isn't a symptom code). Admissions whose primary diagnosis falls outside the 10 condition groups are skipped rather than labelled from a secondary code. Classes with fewer than 5 examples are dropped and listed by name only.

Enforced in [medgov/governance/mimic.py](medgov/governance/mimic.py):

- **DUA attestation required.** A keyed hash of the PhysioNet username is recorded on the chain.
- **Loading is refused** while `ALLOW_REMOTE_LLM=true`, because the DUA forbids sharing with third-party online services. The data must also sit on a local drive.
- **A `dataset_access` block** records SHA-256 hashes of the exact files and the licence. A `model_registered` block records the model hash, and the model won't load if that hash doesn't match.
- **All reporting is aggregate:**
  - counts below 11 are shown as `<11`
  - identifier and date columns are stripped
  - ages over 89 are shown as `90+`
  - text is PHI-scanned
- **Data never goes into git, the ledger, the model bundle or the LLM.**
- **Publications must cite** MIMIC-IV v3.1 (doi:10.13026/kpb9-mt58), Johnson et al., *Sci Data* 2023, and PhysioNet. `train` prints the citation.

## API

| Method | Path | Who |
|---|---|---|
| POST | `/ask` `{question, purpose, patient_id?, break_glass?, break_glass_reason?}` | any authenticated role (header `X-API-Key`) |
| POST / DELETE | `/consent` | patient |
| GET / DELETE | `/me/data` | data subject |
| GET | `/audit/verify`, `/audit/blocks` | admin |

The API binds to 127.0.0.1. Put a TLS reverse proxy in front before exposing it anywhere else (HIPAA 164.312(e)).

## Known limits

- PHI and intent detection are regex rules: deterministic and auditable, but they won't catch every paraphrase. For production, add a de-identification model (e.g. Presidio) and a learned intent classifier behind the same interfaces, and keep the rule layer as the floor.
- The demo model is trained on **synthetic** data and must not be used clinically. Retrain it on MIMIC and validate clinically before any real use.
- Dev keys are generated in `data/keys/`. In production, inject them from a KMS/HSM.
