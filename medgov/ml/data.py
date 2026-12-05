"""Training data.

* `load_mimic_ed(dir)` builds (symptoms, label) pairs from MIMIC-IV-ED
  (`triage.csv[.gz]` chief complaints + `diagnosis.csv[.gz]` primary ICD-10).
  You need PhysioNet credentialed access; the data must stay on your machine
  (no external AI services - MIMIC DUA). Point it at a folder on D:.
* `synthetic_dataset()` generates clearly-labelled SYNTHETIC data so the whole
  pipeline can be run and tested without MIMIC. It is NOT for clinical use.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..nlp.symptoms import LexiconExtractor, SYMPTOM_VOCAB

CONDITIONS = [
    "Respiratory infection",
    "Cardiac (possible acute coronary syndrome)",
    "Arrhythmia / syncope",
    "Neurological (possible stroke)",
    "Headache / migraine",
    "Gastrointestinal",
    "Urinary tract infection / renal",
    "Musculoskeletal / injury",
    "Allergic reaction / dermatologic",
    "Mental health crisis",
]

# ICD-10 prefix -> condition group (primary ED diagnosis, seq_num == 1)
ICD10_GROUPS: list[tuple[tuple[str, ...], str]] = [
    (("J0", "J1", "J20", "J21", "J22", "J40", "J45", "U07", "B34", "R05", "R06"), CONDITIONS[0]),
    (("I20", "I21", "I22", "I24", "I25", "R07"), CONDITIONS[1]),
    (("I44", "I45", "I46", "I47", "I48", "I49", "R00", "R55"), CONDITIONS[2]),
    (("I6", "G45", "G46", "R47", "R41", "G40", "R56"), CONDITIONS[3]),
    (("G43", "G44", "R51"), CONDITIONS[4]),
    (("A08", "A09", "K2", "K5", "K8", "K9", "R10", "R11", "R19"), CONDITIONS[5]),
    (("N10", "N20", "N23", "N30", "N39", "R30", "R31"), CONDITIONS[6]),
    (("M", "S", "T14"), CONDITIONS[7]),
    (("L", "T78", "T88.6"), CONDITIONS[8]),
    # Acute mental-health presentations only (psychosis, mood, anxiety, self-harm).
    # Substance-use F1x codes such as F17 nicotine dependence are NOT a crisis.
    (("F2", "F3", "F41", "F43", "R4585", "T1491", "X71", "X72", "X73", "X74", "X75", "X76", "X77",
      "X78", "X79", "X80", "X81", "X82", "X83"), CONDITIONS[9]),
]

# condition -> (core symptoms, high prob) and (associated symptoms, mid prob)
PROFILES: dict[str, tuple[list[str], list[str]]] = {
    CONDITIONS[0]: (["fever", "cough"], ["sore_throat", "runny_nose", "shortness_of_breath", "fatigue", "body_aches", "chills", "headache", "wheezing", "loss_of_smell"]),
    CONDITIONS[1]: (["chest_pain"], ["shortness_of_breath", "sweating", "nausea", "dizziness", "fatigue", "palpitations"]),
    CONDITIONS[2]: (["palpitations", "dizziness"], ["syncope", "chest_pain", "shortness_of_breath", "fatigue", "weakness"]),
    CONDITIONS[3]: (["weakness", "numbness"], ["slurred_speech", "facial_droop", "confusion", "vision_changes", "dizziness", "headache", "seizure"]),
    CONDITIONS[4]: (["headache"], ["nausea", "vision_changes", "dizziness", "vomiting", "neck_stiffness", "fatigue"]),
    CONDITIONS[5]: (["abdominal_pain"], ["nausea", "vomiting", "diarrhea", "fever", "blood_in_stool", "fatigue"]),
    CONDITIONS[6]: (["dysuria", "urinary_frequency"], ["flank_pain", "fever", "hematuria", "abdominal_pain", "back_pain", "nausea", "chills"]),
    CONDITIONS[7]: (["injury"], ["back_pain", "joint_pain", "swelling", "weakness"]),
    CONDITIONS[8]: (["rash"], ["facial_swelling", "shortness_of_breath", "wheezing", "swelling", "nausea"]),
    CONDITIONS[9]: (["anxiety", "depressed_mood"], ["suicidal_ideation", "insomnia", "palpitations", "fatigue", "confusion"]),
}


def icd10_to_condition(code: str) -> str | None:
    code = (code or "").replace(".", "").upper()
    best, best_len = None, 0
    for prefixes, cond in ICD10_GROUPS:
        for p in prefixes:
            p = p.replace(".", "")
            if code.startswith(p) and len(p) > best_len:
                best, best_len = cond, len(p)
    return best


def synthetic_dataset(n: int = 6000, seed: int = 7, partial_share: float = 0.25) -> tuple[list[list[str]], list[str]]:
    """Synthetic presentations. `partial_share` of them are PARTIAL (1-2 symptoms,
    core symptoms may be missing), because real patients often mention only one
    or two things ("blood in my pee"). Without these the model had never seen a
    lone associated symptom and guessed an unrelated class."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in range(n):
        cond = CONDITIONS[i % len(CONDITIONS)]
        core, assoc = PROFILES[cond]
        if rng.random() < partial_share:
            pool = core + assoc
            weights = np.array([3.0] * len(core) + [1.0] * len(assoc))
            k = 1 if rng.random() < 0.5 else 2
            s = set(rng.choice(pool, size=min(k, len(pool)), replace=False, p=weights / weights.sum()))
        else:
            s = {c for c in core if rng.random() < 0.85}
            s |= {a for a in assoc if rng.random() < 0.35}
            s |= {v for v in SYMPTOM_VOCAB if rng.random() < 0.015}  # background noise
        if not s:
            s = {core[0]}
        X.append(sorted(s))
        y.append(cond)
    return X, y


def _read(path_base: Path):
    import pandas as pd
    for suffix in (".csv.gz", ".csv"):
        p = path_base.with_name(path_base.name + suffix)
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(f"{path_base}.csv(.gz) not found")


# ICD-10-CM symptom ("R" chapter and a few others) codes -> canonical symptom.
# Used for MIMIC-IV v3.1 hosp/diagnoses_icd, which has coded symptoms but no
# free-text chief complaint.
ICD10_SYMPTOMS: list[tuple[str, str]] = [
    ("R509", "fever"), ("R50", "fever"), ("R6883", "chills"), ("R05", "cough"), ("R0600", "shortness_of_breath"),
    ("R0602", "shortness_of_breath"), ("R060", "shortness_of_breath"), ("R062", "wheezing"), ("R07", "chest_pain"),
    ("R002", "palpitations"), ("R55", "syncope"), ("R42", "dizziness"), ("R51", "headache"), ("R410", "confusion"),
    ("R4182", "confusion"), ("R531", "weakness"), ("R538", "fatigue"), ("R5383", "fatigue"), ("R20", "numbness"),
    ("R4781", "slurred_speech"), ("R29810", "facial_droop"), ("R56", "seizure"), ("H538", "vision_changes"),
    ("R10", "abdominal_pain"), ("R112", "vomiting"), ("R110", "nausea"), ("R111", "vomiting"), ("R197", "diarrhea"),
    ("K921", "blood_in_stool"), ("K625", "blood_in_stool"), ("R300", "dysuria"), ("R35", "urinary_frequency"),
    ("R31", "hematuria"), ("M545", "back_pain"), ("M255", "joint_pain"), ("R60", "swelling"), ("R21", "rash"),
    ("L50", "rash"), ("R61", "sweating"), ("R45851", "suicidal_ideation"), ("R450", "anxiety"),
    ("R43", "loss_of_smell"), ("R0981", "runny_nose"), ("M791", "body_aches"), ("G470", "insomnia"),
    ("R072", "chest_pain"), ("W0", "injury"), ("W1", "injury"), ("R4589", "depressed_mood"), ("R6884", "neck_stiffness"),
]


def icd10_to_symptom(code: str) -> str | None:
    code = (code or "").replace(".", "").upper()
    best, best_len = None, 0
    for prefix, sym in ICD10_SYMPTOMS:
        if code.startswith(prefix) and len(prefix) > best_len:
            best, best_len = sym, len(prefix)
    return best


def load_mimic_iv_hosp(mimic_iv_dir: str | Path, limit: int | None = None) -> tuple[list[list[str]], list[str], list[Path]]:
    """MIMIC-IV v3.1: <dir>/hosp/diagnoses_icd.csv.gz.

    Per admission: features = coded symptoms (ICD-10 R-codes etc.), label = the
    PRIMARY diagnosis, i.e. the lowest-seq_num non-symptom code. If that primary
    code is outside the condition groups (e.g. sepsis) the admission is skipped:
    falling through to a secondary code (e.g. nicotine dependence) would give a
    wrong label. Identifiers (subject_id, hadm_id) are used only for the
    in-memory group-by and are dropped before anything is returned."""
    import pandas as pd
    base = Path(mimic_iv_dir) / "hosp" / "diagnoses_icd"
    df = _read(base)
    src = [p for p in (base.with_suffix(".csv.gz"), base.with_suffix(".csv")) if p.exists()]
    df = df[df["icd_version"] == 10][["hadm_id", "seq_num", "icd_code"]]
    if limit:
        keep = df["hadm_id"].drop_duplicates().head(limit)
        df = df[df["hadm_id"].isin(keep)]
    df = df.sort_values(["hadm_id", "seq_num"])
    df["symptom"] = df["icd_code"].map(icd10_to_symptom)
    X, y = [], []
    for _, g in df.groupby("hadm_id", sort=False):
        syms = sorted(set(g["symptom"].dropna()))
        primary = g.loc[g["symptom"].isna(), "icd_code"]
        if not syms or primary.empty:
            continue
        cond = icd10_to_condition(str(primary.iloc[0]))
        if cond:
            X.append(syms)
            y.append(cond)
    del df
    if not X:
        raise ValueError("no usable MIMIC-IV admissions after mapping")
    return X, y, src


def load_mimic_ed(mimic_ed_dir: str | Path, limit: int | None = None) -> tuple[list[list[str]], list[str], list[Path]]:
    d = Path(mimic_ed_dir)
    src = [p for n in ("triage", "diagnosis") for p in (d / f"{n}.csv.gz", d / f"{n}.csv") if p.exists()]
    triage = _read(d / "triage")[["stay_id", "chiefcomplaint"]]
    diag = _read(d / "diagnosis")
    diag = diag[(diag["seq_num"] == 1) & (diag["icd_version"] == 10)][["stay_id", "icd_code"]]
    df = triage.merge(diag, on="stay_id").dropna()
    if limit:
        df = df.head(limit)
    ext = LexiconExtractor()
    X, y = [], []
    for cc, icd in zip(df["chiefcomplaint"], df["icd_code"]):
        cond = icd10_to_condition(str(icd))
        if not cond:
            continue
        syms = ext.extract(str(cc).replace(",", ", ")).present
        if syms:
            X.append(syms)
            y.append(cond)
    if not X:
        raise ValueError("no usable MIMIC-IV-ED rows after mapping")
    return X, y, src
