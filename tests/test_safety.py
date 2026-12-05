"""Patient-safety behaviour of the reply pipeline (fresh agent per module)."""
import pytest

from medgov.agent.llm import crisis_reply, emergency_from_symptoms
from medgov.agent.orchestrator import GovernedAgent
from medgov.config import Settings
from medgov.ml import data, ensemble
from medgov.security.store import User

P = User("p1", "patient")


@pytest.fixture(scope="module")
def agent(tmp_path_factory):
    s = Settings(data_dir=tmp_path_factory.mktemp("safety"))
    s.crisis_line = "TEST-CRISIS-LINE 1122"
    a = GovernedAgent(s, use_llm=False)
    X, y = data.synthetic_dataset(n=1500)
    bundle, metrics = ensemble.train(X, y, "synthetic-test")
    ensemble.save(bundle, s.model_path)
    a.register_model(metrics)
    a.store.create_user("p1", "patient")
    a.set_consent(P, True)
    return a


def test_emergency_from_extracted_symptoms(agent):
    # wording the raw-text emergency regex does not know
    out = agent.ask(P, "Crushing pressure on my chest and I'm clammy")
    assert "possible heart attack" in out["emergency"]
    assert out["message"].startswith("⚠") and "TEST-CRISIS-LINE 1122" in out["message"]


def test_self_harm_gets_fixed_crisis_reply(agent):
    out = agent.ask(P, "I feel hopeless and I want to end my life")
    assert "self-harm risk" in out["emergency"] and out["engines"]["llm"] == "crisis-template"
    assert "sorry you're feeling this way" in out["message"] and "I can't" not in out["message"]
    assert "TEST-CRISIS-LINE 1122" in out["message"]


def test_no_false_emergency(agent):
    out = agent.ask(P, "I have a cough and a runny nose")
    assert out["emergency"] == [] and not out["message"].startswith("⚠")


@pytest.mark.parametrize("symptoms,why", [
    (["chest_pain", "sweating"], "possible heart attack"),
    (["facial_droop"], "possible stroke"),
    (["weakness", "numbness"], "possible stroke"),
    (["facial_swelling", "wheezing"], "possible severe allergic reaction"),
    (["headache", "neck_stiffness"], "headache with neck stiffness or confusion"),
])
def test_emergency_combos(symptoms, why):
    assert why in emergency_from_symptoms(symptoms)


def test_crisis_reply_uses_configured_line():
    assert "XYZ-HELP" in crisis_reply("XYZ-HELP")


def test_guard_removes_foreign_numbers_and_inflated_severity():
    from medgov.agent.output_guard import guard
    t, a = guard("Call local emergency services now. If you are in the US, dial 911. If you are in the UK, dial 999. Stay calm.",
                 ["possible heart attack"], "Rescue 1122")
    assert "911" not in t and "999" not in t and "Rescue 1122" in t and "Stay calm." in t
    t, a = guard("You may have a cold. Given the severity of your symptoms, we recommend you see a doctor.", [])
    assert "severity" not in t and "We recommend you see a doctor." in t
    t, _ = guard("Given the severity of your symptoms, go now.", ["possible heart attack"])
    assert "severity" in t   # justified when an emergency is flagged
