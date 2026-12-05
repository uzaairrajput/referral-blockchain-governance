"""MIMIC-IV v3.1 data-use governance and de-identified medical reporting.

MIMIC-IV v3.1 is released on PhysioNet under the PhysioNet Credentialed Health
Data License 1.5.0 and its Data Use Agreement (DUA). This module enforces the
parts of those terms (plus HIPAA de-identification practice) that software can
enforce:

DUA-1  Only credentialed users who signed the DUA may use the data
       -> explicit attestation required (MIMIC_DUA_ATTESTED=true) and recorded
          on the ledger with a keyed hash of the PhysioNet username.
DUA-2  No attempt to re-identify individuals or institutions
       -> policy rule REID-001 / MIMIC-001; identifiers stripped from reports.
DUA-3  No sharing of the data with anyone not covered by the DUA, including
       online / third-party AI services (PhysioNet "responsible use of MIMIC
       data with online services" guidance)
       -> loading MIMIC is refused while ALLOW_REMOTE_LLM is on; the local LLM
          never receives MIMIC rows.
DUA-4  Data stays in the credentialed user's controlled environment
       -> path must be on a local fixed drive; never written into the ledger,
          the model bundle or any report.
DUA-5  Report any discovered identifiable information to PhysioNet
       -> `scan_for_identifiers()` + a `mimic_phi_suspected` ledger event.
REP-1  Aggregate results only, with small cells suppressed (count < 11 shown
       as "<11"), a conservative statistical-disclosure rule (HCUP/CMS style)
       applied to everything this system reports about MIMIC.
REP-2  No subject_id / hadm_id / stay_id / note_id, no (shifted) dates, ages
       over 89 shown as "90+".
REP-3  Publications must cite MIMIC-IV v3.1, the MIMIC-IV paper and PhysioNet.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from pathlib import Path

from ..security.crypto import sha256_file
from . import phi

DATASET = "MIMIC-IV"
DATASET_VERSION = "3.1"
LICENSE = "PhysioNet Credentialed Health Data License 1.5.0 + Data Use Agreement"
SMALL_CELL_THRESHOLD = 11
CITATION = (
    "Johnson, A., Bulgarelli, L., Pollard, T., Gow, B., Moody, B., Horng, S., Celi, L. A., & Mark, R. (2024). "
    "MIMIC-IV (version 3.1). PhysioNet. https://doi.org/10.13026/kpb9-mt58 ; "
    "Johnson, A.E.W., et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data 10, 1 (2023). "
    "https://doi.org/10.1038/s41597-022-01899-x ; "
    "Goldberger, A., et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23), e215-e220 (2000)."
)

IDENTIFIER_COLUMNS = {"subject_id", "hadm_id", "stay_id", "note_id", "transfer_id", "caregiver_id",
                      "emar_id", "pharmacy_id", "poe_id", "order_provider_id", "provider_id"}
DATE_COLUMNS_RE = re.compile(r"(time|date|dod|anchor_year)", re.I)


class MimicGovernanceError(RuntimeError):
    pass


DEMO_CITATION = (
    "MIMIC-IV Clinical Database Demo v2.2 (https://physionet.org/content/mimic-iv-demo/2.2/) and "
    "MIMIC-IV-ED Demo v2.2 (https://physionet.org/content/mimic-iv-ed-demo/2.2/), PhysioNet, ODbL v1.0; "
    "Goldberger, A., et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23), e215-e220 (2000).")
DEMO_LICENSE ="Open Data Commons Open Database License v1.0 (ODbL) - MIMIC-IV open demo"


def is_open_demo(data_dir: Path) -> bool:
    """The PhysioNet MIMIC-IV / MIMIC-IV-ED *demo* subsets are open access under
    ODbL. Recognised by the licence file shipped in the folder (or its parent)."""
    p = Path(data_dir).resolve()
    for d in (p, p.parent):
        lic = d / "LICENSE.txt"
        if lic.exists() and "Open Database License" in lic.read_text(errors="ignore")[:500] and "demo" in d.name.lower():
            return True
    return False


def require_open_demo(remote_llm_enabled: bool, data_dir: Path) -> None:
    if not is_open_demo(data_dir):
        raise MimicGovernanceError("--open-demo is only for the PhysioNet MIMIC-IV demo folders (ODbL LICENSE.txt). "
                                   "Full MIMIC-IV v3.1 needs the credentialed DUA path.")
    if remote_llm_enabled:
        raise MimicGovernanceError("Turn ALLOW_REMOTE_LLM off: even demo data is processed locally only in this system.")


def require_dua(remote_llm_enabled: bool, data_dir: Path) -> str:
    """Raise unless the DUA preconditions hold. Returns the keyed user hash."""
    if os.getenv("MIMIC_DUA_ATTESTED", "").lower() != "true":
        raise MimicGovernanceError(
            "MIMIC-IV v3.1 requires PhysioNet credentialing and a signed DUA. Set MIMIC_DUA_ATTESTED=true and "
            "PHYSIONET_USER=<your username> to attest that you are the credentialed user.")
    user = os.getenv("PHYSIONET_USER", "").strip()
    if not user:
        raise MimicGovernanceError("Set PHYSIONET_USER to the credentialed PhysioNet username.")
    if remote_llm_enabled:
        raise MimicGovernanceError(
            "ALLOW_REMOTE_LLM is on. The MIMIC DUA forbids sharing data with third-party online services; "
            "turn it off before loading MIMIC.")
    p = Path(data_dir).resolve()
    if not p.exists():
        raise MimicGovernanceError(f"{p} does not exist")
    if str(p).startswith("\\\\"):
        raise MimicGovernanceError("MIMIC must be stored on a local drive, not a network share.")
    return hmac.new(b"physionet-user", user.encode(), hashlib.sha256).hexdigest()[:32]


def dataset_fingerprint(files: list[Path]) -> dict:
    """File hashes prove which data version trained a model without revealing it."""
    return {f.name: sha256_file(f) for f in files}


def suppress(count: int) -> int | str:
    return f"<{SMALL_CELL_THRESHOLD}" if count < SMALL_CELL_THRESHOLD else int(count)


def cap_age(age: int | float) -> int | str:
    return "90+" if age is not None and age > 89 else age


def sanitize_report(obj):
    """Recursively strip identifier/date fields, cap ages, suppress small counts
    and redact any PHI-looking text. Apply to every report built from MIMIC."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in IDENTIFIER_COLUMNS or DATE_COLUMNS_RE.search(kl):
                continue
            if kl in {"age", "anchor_age"} and isinstance(v, (int, float)):
                out[k] = cap_age(v)
            elif kl in {"n", "count", "support", "n_train", "n_test", "patients", "admissions", "stays"} \
                    and isinstance(v, int):
                out[k] = suppress(v)
            else:
                out[k] = sanitize_report(v)
        return out
    if isinstance(obj, list):
        return [sanitize_report(v) for v in obj]
    if isinstance(obj, str):
        return phi.redact(obj)[0]
    return obj


def scan_for_identifiers(texts) -> list[str]:
    """DUA-5: look for residual identifiers in free text (e.g. notes). Returns
    the PHI types found, never the text itself."""
    kinds = set()
    for t in texts:
        for f in phi.detect(str(t)):
            if f.kind in {"EMAIL", "SSN", "PHONE", "NAME", "URL"}:
                kinds.add(f.kind)
    return sorted(kinds)
