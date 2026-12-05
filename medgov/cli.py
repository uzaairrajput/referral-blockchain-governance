r"""Command line:

  python -m medgov.cli init-demo            create demo users + consent, train synthetic model
  python -m medgov.cli train [--mimic-iv D:\mimic-iv-3.1 | --mimic-ed DIR] [--limit N]
  python -m medgov.cli add-user ID ROLE
  python -m medgov.cli ask --key KEY "question" [--purpose P] [--patient ID]
  python -m medgov.cli evaluate [--folds 5] [--mimic-iv DIR | --mimic-ed DIR] [--open-demo]
  python -m medgov.cli selftest
  python -m medgov.cli add-user teacher auditor   (read-only reviewer key)
  python -m medgov.cli verify-ledger
  python -m medgov.cli serve [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import sys

from .agent.orchestrator import GovernedAgent


def _load_dataset(agent: GovernedAgent, mimic_iv=None, mimic_ed=None, limit=None, open_demo=False, purpose="training"):
    """Governed data loading shared by `train` and `evaluate` (DUA gate + ledger record)."""
    from .governance import mimic
    from .ml import data
    if mimic_iv or mimic_ed:
        folder = mimic_iv or mimic_ed
        if open_demo:
            mimic.require_open_demo(agent.s.allow_remote_llm, folder)
            user_hash, licence, access = None, mimic.DEMO_LICENSE, "open-access demo"
        else:
            user_hash = mimic.require_dua(agent.s.allow_remote_llm, folder)  # DUA-1, DUA-3, DUA-4
            licence, access = mimic.LICENSE, "local, credentialed"
        if mimic_iv:
            X, y, files = data.load_mimic_iv_hosp(mimic_iv, limit)
            source = f"{mimic.DATASET} {'demo' if open_demo else 'v' + mimic.DATASET_VERSION} hosp/diagnoses_icd ({access})"
        else:
            X, y, files = data.load_mimic_ed(mimic_ed, limit)
            source = f"MIMIC-IV-ED{' demo' if open_demo else ''} ({access})"
        event = {  # on-chain proof of WHICH data was used, by WHOM (keyed hash), under WHAT licence
            "type": "dataset_access", "dataset": source, "license": licence, "purpose": purpose,
            "file_sha256": mimic.dataset_fingerprint(files), "rows_used": mimic.suppress(len(y)),
        }
        if user_hash:
            event["physionet_user_hmac"] = user_hash
        agent.ledger.append(event)
    else:
        X, y = data.synthetic_dataset()
        source = "SYNTHETIC demo data - not for clinical use"
    return X, y, source


def _train(agent: GovernedAgent, mimic_iv: str | None = None, mimic_ed: str | None = None,
           limit: int | None = None, open_demo: bool = False) -> dict:
    from .governance import mimic
    from .ml import ensemble
    X, y, source = _load_dataset(agent, mimic_iv, mimic_ed, limit, open_demo)
    bundle, metrics = ensemble.train(X, y, source)
    metrics = mimic.sanitize_report(metrics)  # REP-1/REP-2 small-cell suppression, no identifiers
    bundle["metrics"] = metrics
    ensemble.save(bundle, agent.s.model_path)
    block = agent.register_model(metrics)
    print(json.dumps(metrics, indent=2))
    print(f"model registered on ledger at block {block['index']} sha256={block['event']['sha256'][:16]}...")
    if mimic_iv or mimic_ed:
        print("\nIf you publish these results you must cite:\n" + (mimic.DEMO_CITATION if open_demo else mimic.CITATION))
    return metrics


def _evaluate(agent: GovernedAgent, mimic_iv=None, mimic_ed=None, limit=None, open_demo=False, folds=5) -> dict:
    from .ml import evaluate
    from .security.crypto import sha256_file
    X, y, source = _load_dataset(agent, mimic_iv, mimic_ed, limit, open_demo, purpose="evaluation")
    report = evaluate.suppress_report(evaluate.cross_validate(X, y, source, folds))
    report["vignettes"] = {name: {**evaluate.run_vignettes(agent.extractor, agent.predictor, path),
                                  "note": evaluate.VIGNETTE_SET_NOTES[name]}
                           for name, path in evaluate.VIGNETTE_SETS.items()}
    vign = report["vignettes"]["blind"]
    path = agent.s.data_dir / "models" / "evaluation.json"
    path.write_text(json.dumps(report, indent=2))
    ens = next(m for m in report["models"] if m["id"] == "ensemble")
    block = agent.ledger.append({
        "type": "model_evaluated", "report_sha256": sha256_file(path), "data_source": source,
        "folds": folds, "ensemble_accuracy": ens["accuracy"]["mean"], "ensemble_macro_f1": ens["macro_f1"]["mean"],
        "vignette_top1": vign["top1_accuracy"],
        "model_sha256": (agent.ledger.latest("model_registered") or {}).get("event", {}).get("sha256"),
    })
    for m in report["models"]:
        print(f"{m['name']:24s} acc {m['accuracy']['mean']:.3f}+/-{m['accuracy']['sd']:.3f}  "
              f"macroF1 {m['macro_f1']['mean']:.3f}  top3 {m['top3_accuracy']['mean']:.3f}")
    print(f"End-to-end BLIND vignettes: top1 {vign['top1_accuracy']:.0%}, top3 {vign['top3_accuracy']:.0%}, "
          f"symptom extraction {vign['extraction_accuracy']:.0%} ({vign['nlp_engine']})")
    print(f"report saved to {path}; ledger block {block['index']}")
    return report


def main(argv=None) -> int:
    try:  # Windows consoles default to cp1252, which cannot print emergency banners (U+26A0)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(prog="medgov")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--mimic-iv", help="MIMIC-IV v3.1 root (contains hosp/)")
    t.add_argument("--mimic-ed", help="MIMIC-IV-ED folder (triage, diagnosis)"); t.add_argument("--limit", type=int)
    t.add_argument("--open-demo", action="store_true", help="PhysioNet open-access MIMIC-IV demo (ODbL), no DUA")
    ev = sub.add_parser("evaluate", help="cross-validate all models + end-to-end vignettes")
    ev.add_argument("--mimic-iv"); ev.add_argument("--mimic-ed"); ev.add_argument("--limit", type=int)
    ev.add_argument("--open-demo", action="store_true"); ev.add_argument("--folds", type=int, default=5)
    sub.add_parser("selftest", help="run the governance (HIPAA/GDPR/MIMIC) test battery")
    sub.add_parser("init-demo")
    u = sub.add_parser("add-user"); u.add_argument("user_id"); u.add_argument("role")
    c = sub.add_parser("care-team"); c.add_argument("clinician_id"); c.add_argument("patient_id")
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--key", required=True)
    a.add_argument("--purpose", default=None); a.add_argument("--patient")
    a.add_argument("--break-glass", default="")
    a.add_argument("--no-llm", action="store_true")
    sub.add_parser("verify-ledger")
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("medgov.api:app", host="127.0.0.1", port=args.port)
        return 0

    if args.cmd == "selftest":
        from .governance.selftest import run_suite
        res = run_suite()
        for c in res["cases"]:
            print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['expected']:12s} {c['got']:12s} [{c['role']}] {c['question'][:70]}")
        print(f"\n{res['passed']}/{res['total']} governance checks passed")
        return 0 if res["passed"] == res["total"] else 1

    agent = GovernedAgent(use_llm=not getattr(args, "no_llm", False))
    if args.cmd == "evaluate":
        _evaluate(agent, args.mimic_iv, args.mimic_ed, args.limit, args.open_demo, args.folds)
    elif args.cmd == "train":
        _train(agent, args.mimic_iv, args.mimic_ed, args.limit, args.open_demo)
    elif args.cmd == "init-demo":
        keys = {uid: agent.store.create_user(uid, role) for uid, role in
                [("patient-001", "patient"), ("patient-002", "patient"), ("dr-ahmed", "clinician"),
                 ("researcher-01", "researcher"), ("admin-01", "admin")]}
        agent.store.assign_care_team("dr-ahmed", "patient-001")
        from .security.store import User
        agent.set_consent(User("patient-001", "patient"), True)
        if not agent.s.model_path.exists():
            _train(agent)
        print("\nDemo API keys (shown once, store them safely):")
        for uid, k in keys.items():
            print(f"  {uid:14s} {k}")
    elif args.cmd == "add-user":
        print(agent.store.create_user(args.user_id, args.role))
    elif args.cmd == "care-team":
        agent.store.assign_care_team(args.clinician_id, args.patient_id)
    elif args.cmd == "ask":
        user = agent.store.authenticate(args.key)
        default_purpose = {"clinician": "treatment", "researcher": "research"}.get(user.role if user else "", "self_care")
        out = agent.ask(user, args.question, args.purpose or default_purpose, args.patient,
                        bool(args.break_glass), args.break_glass)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "verify-ledger":
        print(json.dumps({"local_chain": agent.ledger.verify(), "multichain": agent.ledger.verify_anchor()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
