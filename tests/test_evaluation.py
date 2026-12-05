"""Reviewer / teacher evaluation features."""
import json

import pytest
from fastapi.testclient import TestClient

from medgov.governance.selftest import CASES, check_one, run_suite
from medgov.ml import data, ensemble, evaluate


def test_governance_suite_all_pass():
    res = run_suite()
    assert res["total"] == len(CASES) and res["passed"] == res["total"], \
        [c for c in res["cases"] if not c["passed"]]


def test_policy_dry_run():
    assert check_one("clinician", "treatment", "What is the hadm_id for this admission?", "p1")["rule"] == "MIMIC-001"
    ok = check_one("patient", "self_care", "My name is Sara Ali and I have a cough")
    assert ok["allowed"] and "Sara" not in ok["redacted_question"]


def test_cross_validation_report_shape():
    X, y = data.synthetic_dataset(n=600)
    rep = evaluate.cross_validate(X, y, "SYNTHETIC test", folds=3, progress=lambda *_: None)
    assert [m["id"] for m in rep["models"]] == ["random_forest", "svm", "gradient_boosting", "ensemble"]
    cm = rep["confusion_matrix"]["matrix"]
    assert sum(map(sum, cm)) == rep["n"] == 600
    assert all(0 <= m["accuracy"]["mean"] <= 1 for m in rep["models"])


def test_mimic_report_is_suppressed():
    rep = {"data_source": "MIMIC-IV v3.1", "n": 40,
           "per_class": [{"condition": "A", "support": 7}, {"condition": "B", "support": 33}],
           "confusion_matrix": {"labels": ["A", "B"], "matrix": [[5, 2], [3, 30]]}}
    s = evaluate.suppress_report(rep)
    assert s["per_class"][0]["support"] == "<11" and s["per_class"][1]["support"] == 33
    assert s["confusion_matrix"]["matrix"] == [["<11", "<11"], ["<11", 30]]


_ALL_SETS = [evaluate.BLIND_PATH, *evaluate.VIGNETTE_SETS["tuning"]]


@pytest.mark.parametrize("path", _ALL_SETS)
def test_vignette_files_valid(path):
    from medgov.nlp.symptoms import SYMPTOM_VOCAB
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert cases
    for c in cases:
        assert c["expected"] in data.CONDITIONS
        assert set(c["must_extract"]) <= set(SYMPTOM_VOCAB)


def test_vignettes_run_end_to_end():
    from medgov.ml.ensemble import EnsemblePredictor
    from medgov.nlp.symptoms import LexiconExtractor
    X, y = data.synthetic_dataset(n=1500)
    bundle, _ = ensemble.train(X, y, "t")
    res = evaluate.run_vignettes(LexiconExtractor(), EnsemblePredictor(bundle), evaluate.HOLDOUT_PATH)  # 20 cases
    assert res["n"] == 20 and res["top1_accuracy"] >= 0.8


def test_api_reviewer_roles(tmp_path, monkeypatch):
    from medgov import api
    from medgov.agent.orchestrator import GovernedAgent
    from medgov.config import Settings
    a = GovernedAgent(Settings(data_dir=tmp_path), use_llm=False)
    monkeypatch.setattr(api, "_agent", a)
    teacher, patient = a.store.create_user("t", "auditor"), a.store.create_user("p", "patient")
    c = TestClient(api.app)
    assert c.get("/eval/governance", headers={"X-API-Key": patient}).status_code == 403
    r = c.get("/eval/governance", headers={"X-API-Key": teacher})
    assert r.status_code == 200 and r.json()["passed"] == r.json()["total"]
    assert c.get("/eval/report", headers={"X-API-Key": teacher}).status_code == 404  # not evaluated yet
    assert c.post("/ask", headers={"X-API-Key": teacher}, json={"question": "I have a fever"}).json()["policy"][0]["rule"] == "ROLE-001"
    assert c.get("/audit/verify", headers={"X-API-Key": teacher}).json()["local_chain"]["valid"]
    assert a.ledger.latest("governance_selftest") is not None
