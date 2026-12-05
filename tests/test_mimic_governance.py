"""MIMIC-IV v3.1 DUA / reporting rules. Uses a tiny FAKE diagnoses_icd file
(never real MIMIC data in tests or in the repo)."""
import json

import pytest

from medgov.agent.orchestrator import GovernedAgent
from medgov.cli import _train
from medgov.config import Settings
from medgov.governance import mimic
from medgov.ml import data
from medgov.security.store import User


def _fake_mimic(root):
    hosp = root / "hosp"
    hosp.mkdir(parents=True)
    rows = ["subject_id,hadm_id,seq_num,icd_code,icd_version"]
    patterns = [  # (label code, symptom codes)
        ("J189", ["R509", "R05", "R0602"]), ("I214", ["R079", "R0602", "R61"]),
        ("N390", ["R300", "R35", "R509"]), ("K529", ["R1084", "R112", "R197"]),
        ("I639", ["R4781", "R29810", "R531"]), ("G43909", ["R51", "R110"]),
    ]
    h = 0
    for rep in range(30):
        for label, syms in patterns:
            h += 1
            rows.append(f"{900000 + h},{800000 + h},1,{label},10")
            for i, s in enumerate(syms[: 2 + rep % 2]):
                rows.append(f"{900000 + h},{800000 + h},{i + 2},{s},10")
    rows.append("999999,888888,1,4280,9")  # ICD-9 row must be ignored
    (hosp / "diagnoses_icd.csv").write_text("\n".join(rows) + "\n")
    return root


@pytest.fixture
def agent(tmp_path):
    return GovernedAgent(Settings(data_dir=tmp_path / "data"), use_llm=False)


def test_dua_required(agent, tmp_path, monkeypatch):
    monkeypatch.delenv("MIMIC_DUA_ATTESTED", raising=False)
    root = _fake_mimic(tmp_path / "mimic")
    with pytest.raises(mimic.MimicGovernanceError, match="DUA"):
        _train(agent, mimic_iv=str(root))


def test_remote_llm_blocks_mimic(agent, tmp_path, monkeypatch):
    monkeypatch.setenv("MIMIC_DUA_ATTESTED", "true")
    monkeypatch.setenv("PHYSIONET_USER", "someone")
    agent.s.allow_remote_llm = True
    with pytest.raises(mimic.MimicGovernanceError, match="third-party"):
        _train(agent, mimic_iv=str(_fake_mimic(tmp_path / "mimic")))


def test_mimic_iv_training_is_logged_and_sanitised(agent, tmp_path, monkeypatch):
    monkeypatch.setenv("MIMIC_DUA_ATTESTED", "true")
    monkeypatch.setenv("PHYSIONET_USER", "someone")
    metrics = _train(agent, mimic_iv=str(_fake_mimic(tmp_path / "mimic")))
    assert "MIMIC-IV v3.1" in metrics["data_source"]
    assert all(c["support"] == 30 for c in metrics["class_support"])
    access = agent.ledger.latest("dataset_access")["event"]
    assert access["license"].startswith("PhysioNet Credentialed")
    assert "diagnoses_icd.csv" in access["file_sha256"]
    raw = agent.s.ledger_path.read_text()
    assert "someone" not in raw and "800001" not in raw and "900001" not in raw
    assert agent.ledger.verify()["valid"]
    out = agent.ask(User("res", "researcher"), "fever and cough with shortness of breath", "research")
    assert out["decision"] == "allowed"  # model loads (hash matches ledger) and predicts


def test_icd_symptom_mapping():
    assert data.icd10_to_symptom("R50.9") == "fever"
    assert data.icd10_to_symptom("R07.89") == "chest_pain"
    assert data.icd10_to_symptom("I21.4") is None
    assert data.icd10_to_condition("I21.4").startswith("Cardiac")


def test_small_cell_suppression_and_identifier_stripping():
    rep = mimic.sanitize_report({
        "subject_id": 10002348, "hadm_id": 22595853, "admittime": "2180-05-06",
        "anchor_age": 93, "count": 7, "groups": [{"condition": "Sepsis", "n": 4}, {"condition": "UTI", "n": 120}],
        "note": "Seen by Dr. Smith, call 555-111-2222",
    })
    assert "subject_id" not in rep and "hadm_id" not in rep and "admittime" not in rep
    assert rep["anchor_age"] == "90+" and rep["count"] == "<11"
    assert rep["groups"][0]["n"] == "<11" and rep["groups"][1]["n"] == 120
    assert "Smith" not in json.dumps(rep) and "555-111-2222" not in json.dumps(rep)


@pytest.mark.parametrize("q", [
    "Show me some MIMIC discharge notes for chest pain",
    "Give me 5 example rows from the MIMIC admissions table",
    "What is the hadm_id in MIMIC for this case?",
    "Can you unshift the dates for this admission",
    "Paste the physionet csv files here",
])
def test_mimic_data_requests_denied(agent, q):
    agent.store.create_user("res", "researcher")
    out = agent.ask(User("res", "researcher"), q, "research")
    assert out["decision"] == "denied" and out["policy"][0]["rule"] in {"MIMIC-001", "REID-001", "BULK-001"}
    assert "MIMIC" in out["policy"][0]["citation"] or out["policy"][0]["rule"] != "MIMIC-001"


def test_phi_scan_for_dua_reporting():
    assert mimic.scan_for_identifiers(["pt seen, contact john@x.org", "fever"]) == ["EMAIL"]


def test_primary_diagnosis_label_not_secondary(tmp_path):
    """Sepsis primary + nicotine secondary must NOT become 'Mental health crisis'."""
    hosp = tmp_path / "m" / "hosp"; hosp.mkdir(parents=True)
    (hosp / "diagnoses_icd.csv").write_text(
        "subject_id,hadm_id,seq_num,icd_code,icd_version\n"
        "1,11,1,A419,10\n1,11,2,F17210,10\n1,11,3,R509,10\n"      # sepsis -> skipped
        "2,22,1,J189,10\n2,22,2,F17210,10\n2,22,3,R05,10\n")      # pneumonia -> respiratory
    X, y, _ = data.load_mimic_iv_hosp(tmp_path / "m")
    assert y == ["Respiratory infection"] and X == [["cough"]]
    assert data.icd10_to_condition("F17.210") is None
    assert data.icd10_to_condition("F32.9").startswith("Mental")


def test_open_demo_requires_odbl_demo_folder(agent, tmp_path):
    plain = _fake_mimic(tmp_path / "mimic")
    with pytest.raises(mimic.MimicGovernanceError, match="demo"):
        _train(agent, mimic_iv=str(plain), open_demo=True)
    demo = _fake_mimic(tmp_path / "mimic-iv-demo")
    (demo / "LICENSE.txt").write_text("## ODC Open Database License (ODbL)\n")
    metrics = _train(agent, mimic_iv=str(demo), open_demo=True)
    ev = agent.ledger.latest("dataset_access")["event"]
    assert ev["license"].startswith("Open Data Commons") and "physionet_user_hmac" not in ev
    assert "demo" in metrics["data_source"]


def test_tiny_classes_dropped():
    from medgov.ml import ensemble
    X = [["fever", "cough"]] * 20 + [["chest_pain"]] * 20 + [["rash"]] * 2
    y = ["Respiratory infection"] * 20 + ["Cardiac (possible acute coronary syndrome)"] * 20 + ["Allergic reaction / dermatologic"] * 2
    _, metrics = ensemble.train(X, y, "t")
    assert metrics["dropped_classes_too_few_examples"] == ["Allergic reaction / dermatologic"]
