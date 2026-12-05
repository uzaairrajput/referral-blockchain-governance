"""Model evaluation for reviewers (e.g. a teacher / examiner).

1. `cross_validate()` - stratified k-fold CV of Random Forest, SVM, Gradient
   Boosting and the soft-voting ensemble on the training data: accuracy, macro
   F1, top-3 accuracy (mean +/- sd), per-condition precision / recall / F1 and the
   ensemble's confusion matrix (out-of-fold predictions).
2. `run_vignettes()` - END-TO-END check: hand-written patient descriptions go
   through the real NLP extractor (BioBERT / lexicon) and the deployed ensemble,
   so it measures extraction + classification together.

When the data is MIMIC, every count in the report is passed through the
small-cell rule (< 11 shown as "<11") before it is saved or displayed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from .ensemble import MIN_CLASS_EXAMPLES, _build, make_vectorizer

MODEL_LABELS = {"random_forest": "Random Forest", "svm": "SVM (RBF)",
                "gradient_boosting": "Gradient Boosting", "ensemble": "Soft-voting ensemble"}

_HERE = Path(__file__).parent
VIGNETTES_PATH = _HERE / "vignettes.json"
HOLDOUT_PATH = _HERE / "vignettes_holdout.json"
BLIND_PATH = _HERE / "vignettes_blind_v3.json"
# Each set's history matters for honesty. Only "blind" has never been used to change the code.
VIGNETTE_SETS = {
    "blind": BLIND_PATH,                                   # frozen (sha256 recorded) before the last NLP changes
    "tuning": [VIGNETTES_PATH, HOLDOUT_PATH, _HERE / "vignettes_blind_v2.json"],   # all used to find/fix gaps
}
VIGNETTE_SET_NOTES = {
    "blind": "Written and hash-frozen before the latest NLP changes; never used for tuning. This is the honest score.",
    "tuning": "Development (v1), first hold-out and blind v2 sets. All were used to find and fix NLP gaps, so scores are optimistic.",
}


def _top_k(proba: np.ndarray, classes: np.ndarray, y_true: list[str], k: int = 3) -> float:
    top = np.argsort(proba, axis=1)[:, ::-1][:, :k]
    return float(np.mean([y in classes[t] for y, t in zip(y_true, top)]))


def cross_validate(X_sym: list[list[str]], y: list[str], data_source: str, folds: int = 5,
                   progress=print) -> dict:
    labels, counts = np.unique(y, return_counts=True)
    dropped = sorted(str(c) for c, n in zip(labels, counts) if n < max(MIN_CLASS_EXAMPLES, folds))
    if dropped:
        keep = [i for i, lab in enumerate(y) if lab not in dropped]
        X_sym, y = [X_sym[i] for i in keep], [y[i] for i in keep]
    y_arr = np.array(y)
    classes = np.unique(y_arr)
    if len(classes) < 2:
        raise ValueError("not enough data for cross-validation")
    X = make_vectorizer().transform(X_sym)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)

    names = ["random_forest", "svm", "gradient_boosting", "ensemble"]
    fold_scores = {n: {"accuracy": [], "macro_f1": [], "top3_accuracy": []} for n in names}
    oof = {n: np.empty(len(y_arr), dtype=object) for n in names}
    t0 = time.time()
    for f, (tr, te) in enumerate(skf.split(X, y_arr), 1):
        voting = clone(_build()).fit(X[tr], y_arr[tr])
        for n in names:
            if n == "ensemble":
                proba, pred = voting.predict_proba(X[te]), voting.predict(X[te])
            else:
                est = voting.named_estimators_[n]
                proba = est.predict_proba(X[te])
                pred = voting.le_.inverse_transform(est.predict(X[te]))
            oof[n][te] = pred
            fold_scores[n]["accuracy"].append(accuracy_score(y_arr[te], pred))
            fold_scores[n]["macro_f1"].append(f1_score(y_arr[te], pred, average="macro", labels=classes, zero_division=0))
            fold_scores[n]["top3_accuracy"].append(_top_k(proba, voting.classes_, list(y_arr[te])))
        progress(f"fold {f}/{folds} done ({time.time() - t0:.0f}s)")

    models = []
    for n in names:
        s = fold_scores[n]
        models.append({"id": n, "name": MODEL_LABELS[n], **{
            k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)} for k, v in s.items()}})

    p, r, f1, sup = precision_recall_fscore_support(y_arr, oof["ensemble"].astype(str), labels=classes, zero_division=0)
    per_class = [{"condition": str(c), "precision": round(float(a), 3), "recall": round(float(b), 3),
                  "f1": round(float(d), 3), "support": int(e)} for c, a, b, d, e in zip(classes, p, r, f1, sup)]
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, pr in zip(y_arr, oof["ensemble"]):
        cm[idx[t], idx[pr]] += 1

    return {
        "data_source": data_source, "folds": folds, "n": len(y_arr), "created": time.time(),
        "dropped_classes_too_few_examples": dropped,
        "classes": [str(c) for c in classes],
        "models": models,
        "per_class": per_class,
        "confusion_matrix": {"labels": [str(c) for c in classes], "matrix": cm.tolist()},
        "notes": ("SYNTHETIC data: scores show the pipeline works, not clinical accuracy."
                  if "SYNTHETIC" in data_source.upper() else
                  "Out-of-fold scores on locally held MIMIC data; counts < 11 suppressed."),
    }


def suppress_report(report: dict) -> dict:
    """Apply the MIMIC small-cell rule to every count in an evaluation report."""
    from ..governance.mimic import suppress
    if "SYNTHETIC" in report["data_source"].upper():
        return report
    rep = json.loads(json.dumps(report))
    rep["n"] = suppress(rep["n"])
    for row in rep["per_class"]:
        row["support"] = suppress(row["support"])
    rep["confusion_matrix"]["matrix"] = [[suppress(v) if v else 0 for v in r] for r in rep["confusion_matrix"]["matrix"]]
    return rep


def run_vignettes(extractor, predictor, path=None) -> dict:
    paths = path if isinstance(path, list) else [path or VIGNETTES_PATH]
    cases = [c for p in paths for c in json.loads(Path(p).read_text(encoding="utf-8"))]
    rows, top1, top3, extracted_ok = [], 0, 0, 0
    for c in cases:
        ext = extractor.extract(c["text"])
        pred = predictor.predict(ext.present)
        ranked = [] if pred.unknown_input else [p["condition"] for p in pred.top]  # nothing extracted -> no prediction
        hit1 = bool(ranked) and ranked[0] == c["expected"]
        hit3 = c["expected"] in ranked
        want = set(c.get("must_extract", []))
        ext_ok = want <= set(ext.present)
        top1 += hit1; top3 += hit3; extracted_ok += ext_ok
        rows.append({"text": c["text"], "expected": c["expected"], "predicted": ranked[0] if ranked else None,
                     "probability": pred.top[0]["probability"] if ranked else None,
                     "top3": ranked, "symptoms": ext.present, "negated": ext.negated,
                     "missing_symptoms": sorted(want - set(ext.present)),
                     "top1_correct": hit1, "top3_correct": hit3, "extraction_correct": ext_ok,
                     "model_agreement": pred.agreement})
    n = len(cases)
    return {"n": n, "top1_accuracy": round(top1 / n, 3), "top3_accuracy": round(top3 / n, 3),
            "extraction_accuracy": round(extracted_ok / n, 3), "nlp_engine": extractor.engine, "cases": rows}
