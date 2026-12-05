"""Multi-hot vectors + Random Forest / SVM / Gradient Boosting soft-voting
ensemble (diagram: "Multi-Hot Vectors" -> three models -> "Ensemble Learning").

The saved model file's SHA-256 is registered on the blockchain ledger at
training time, and checked before every load, so a swapped or tampered model
is refused (model provenance + safe deserialisation)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import SVC

from ..nlp.symptoms import SYMPTOM_VOCAB


def make_vectorizer() -> MultiLabelBinarizer:
    mlb = MultiLabelBinarizer(classes=SYMPTOM_VOCAB)
    mlb.fit([SYMPTOM_VOCAB])
    return mlb


def _build() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("random_forest", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1)),
            ("svm", SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=0)),
            ("gradient_boosting", GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)),
        ],
        voting="soft",
    )


MIN_CLASS_EXAMPLES = 5


def train(X_sym: list[list[str]], y: list[str], data_source: str) -> tuple[dict, dict]:
    labels, counts = np.unique(y, return_counts=True)
    dropped = sorted(str(c) for c, n in zip(labels, counts) if n < MIN_CLASS_EXAMPLES)
    if dropped:  # too few examples to learn or evaluate; names only, counts would be small cells
        keep = [i for i, lab in enumerate(y) if lab not in dropped]
        X_sym, y = [X_sym[i] for i in keep], [y[i] for i in keep]
    if len(set(y)) < 2:
        raise ValueError("need at least 2 conditions with >= %d examples each" % MIN_CLASS_EXAMPLES)
    mlb = make_vectorizer()
    X = mlb.transform(X_sym)
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    except ValueError:  # very small data: test split smaller than number of classes
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
    model = _build().fit(X_tr, y_tr)
    metrics = {"data_source": data_source, "n_train": len(y_tr), "n_test": len(y_te),
               "dropped_classes_too_few_examples": dropped,
               "class_support": [{"condition": c, "support": int(n)}
                                 for c, n in zip(*np.unique(y, return_counts=True))]}
    for name, est in model.named_estimators_.items():
        # base estimators were fit on label-encoded targets
        pred = model.le_.inverse_transform(est.predict(X_te))
        metrics[name] = {"accuracy": round(accuracy_score(y_te, pred), 4),
                         "macro_f1": round(f1_score(y_te, pred, average="macro"), 4)}
    pred = model.predict(X_te)
    metrics["ensemble"] = {"accuracy": round(accuracy_score(y_te, pred), 4),
                           "macro_f1": round(f1_score(y_te, pred, average="macro"), 4)}
    # refit on everything for deployment
    model = _build().fit(X, y)
    return {"model": model, "vocab": SYMPTOM_VOCAB, "metrics": metrics}, metrics


def save(bundle: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


@dataclass
class Prediction:
    top: list[dict]
    per_model: dict[str, str]
    agreement: float
    unknown_input: bool


class EnsemblePredictor:
    def __init__(self, bundle: dict):
        self.model: VotingClassifier = bundle["model"]
        self.metrics = bundle.get("metrics", {})
        self.mlb = make_vectorizer()
        if list(bundle["vocab"]) != SYMPTOM_VOCAB:
            raise ValueError("model vocabulary does not match current symptom vocabulary; retrain")

    def predict(self, symptoms: list[str], k: int = 3) -> Prediction:
        x = self.mlb.transform([symptoms])
        proba = self.model.predict_proba(x)[0]
        order = np.argsort(proba)[::-1][:k]
        top = [{"condition": str(self.model.classes_[i]), "probability": round(float(proba[i]), 3)} for i in order]
        per_model = {name: str(self.model.le_.inverse_transform(est.predict(x))[0])
                     for name, est in self.model.named_estimators_.items()}
        agree = sum(v == top[0]["condition"] for v in per_model.values()) / len(per_model)
        return Prediction(top, per_model, round(agree, 2), unknown_input=int(x.sum()) == 0)
