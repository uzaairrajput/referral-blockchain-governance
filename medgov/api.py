"""HTTP API. Run with:  python -m medgov.cli serve   (binds to 127.0.0.1)

Put it behind TLS (reverse proxy) before exposing it beyond localhost:
HIPAA 45 CFR 164.312(e)(1) transmission security."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent.orchestrator import GovernedAgent, ModelIntegrityError
from .security.store import User

app = FastAPI(title="MedGov Agent", version="1.0",
              description="HIPAA/GDPR-governed symptom triage agent with blockchain audit")
_agent: GovernedAgent | None = None


def agent() -> GovernedAgent:
    global _agent
    if _agent is None:
        _agent = GovernedAgent()
    return _agent


def current_user(x_api_key: str | None = Header(default=None)) -> User | None:
    return agent().store.authenticate(x_api_key)


def require_user(user: User | None = Depends(current_user)) -> User:
    if not user:
        raise HTTPException(401, "invalid or missing X-API-Key")
    return user


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    purpose: Literal["self_care", "treatment", "research"] = "self_care"
    patient_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    break_glass: bool = False
    break_glass_reason: str = Field(default="", max_length=500)


@app.post("/ask")
def ask(body: AskBody, user: User | None = Depends(current_user)):
    # Unauthenticated calls still go through the policy engine so they are audited.
    try:
        return agent().ask(user, body.question, body.purpose, body.patient_id, body.break_glass, body.break_glass_reason)
    except ModelIntegrityError as exc:
        raise HTTPException(503, str(exc))


@app.post("/consent")
def grant_consent(user: User = Depends(require_user)):
    return agent().set_consent(user, True)


@app.delete("/consent")
def withdraw_consent(user: User = Depends(require_user)):
    return agent().set_consent(user, False)


@app.get("/me/data")
def my_data(user: User = Depends(require_user)):
    return agent().export_my_data(user)


@app.delete("/me/data")
def erase(user: User = Depends(require_user)):
    return agent().erase_my_data(user)


AUDIT_ROLES = {"admin", "auditor"}
REVIEW_ROLES = {"admin", "auditor", "researcher"}


def require_role(roles: set[str]):
    def dep(user: User = Depends(require_user)) -> User:
        if user.role not in roles:
            raise HTTPException(403, f"requires one of: {', '.join(sorted(roles))}")
        return user
    return dep


@app.get("/me")
def me(user: User = Depends(require_user)):
    return {"user_id": user.user_id, "role": user.role}


@app.get("/eval/report")
def eval_report(user: User = Depends(require_role(REVIEW_ROLES))):
    import json
    path = agent().s.data_dir / "models" / "evaluation.json"
    if not path.exists():
        raise HTTPException(404, "No evaluation yet. Run: python -m medgov.cli evaluate")
    rep = json.loads(path.read_text())
    reg = agent().ledger.latest("model_evaluated")
    from .security.crypto import sha256_file
    rep["integrity"] = {"ledger_block": reg["index"] if reg else None,
                        "matches_ledger": bool(reg and reg["event"]["report_sha256"] == sha256_file(path))}
    return rep


@app.post("/eval/vignettes")
def eval_vignettes(which: Literal["blind", "tuning"] = "blind", user: User = Depends(require_role(REVIEW_ROLES))):
    from .ml import evaluate
    try:
        res = evaluate.run_vignettes(agent().extractor, agent().predictor, evaluate.VIGNETTE_SETS[which])
        res["note"] = evaluate.VIGNETTE_SET_NOTES[which]
    except ModelIntegrityError as exc:
        raise HTTPException(503, str(exc))
    agent().ledger.append({"type": "vignette_run", "set": which, "actor_ref": agent().store.ledger_ref(user.user_id),
                           "top1": res["top1_accuracy"], "extraction": res["extraction_accuracy"]})
    return res


@app.get("/eval/governance")
def eval_governance(user: User = Depends(require_role(REVIEW_ROLES))):
    from .governance.selftest import run_suite
    res = run_suite()
    blk = agent().ledger.append({"type": "governance_selftest", "actor_ref": agent().store.ledger_ref(user.user_id),
                                 "passed": res["passed"], "total": res["total"]})
    return {**res, "audit_block": blk["index"]}


class PolicyCheckBody(BaseModel):
    role: Literal["patient", "patient-no-consent", "clinician", "researcher", "admin", ""] = "patient"
    purpose: Literal["self_care", "treatment", "research"] = "self_care"
    question: str = Field(..., min_length=1, max_length=2000)
    patient_id: Literal["", "p1", "p2", "p3"] = ""
    break_glass: bool = False
    break_glass_reason: str = Field(default="", max_length=500)


@app.post("/eval/policy-check")
def eval_policy_check(body: PolicyCheckBody, user: User = Depends(require_role(REVIEW_ROLES))):
    """Dry run against FICTIONAL users (p1 consented + on care team, p2 no consent, p3 withdrew)."""
    from .governance.selftest import check_one
    res = check_one(body.role, body.purpose, body.question, body.patient_id, body.break_glass, body.break_glass_reason)
    agent().ledger.append({"type": "policy_dry_run", "actor_ref": agent().store.ledger_ref(user.user_id),
                           "question_hmac": agent().crypto.content_hash(body.question),
                           "allowed": res["allowed"], "rules": [res["rule"]] if res["rule"] else []})
    return res


@app.get("/audit/verify")
def verify(user: User = Depends(require_role(AUDIT_ROLES))):
    return {"local_chain": agent().ledger.verify(), "multichain": agent().ledger.verify_anchor()}


@app.get("/audit/blocks")
def blocks(limit: int = 50, user: User = Depends(require_role(AUDIT_ROLES))):
    all_blocks = list(agent().ledger.blocks())
    agent().ledger.append({"type": "audit_review", "actor_ref": agent().store.ledger_ref(user.user_id)})
    return all_blocks[-max(1, min(limit, 500)):]


@app.on_event("startup")
def _warm_up():
    # load keys, ledger, BioBERT and the ensemble once, so the first user request isn't slow
    a = agent()
    try:
        _ = a.predictor
    except ModelIntegrityError as exc:
        print(f"[medgov] model not loaded: {exc}")


@app.get("/health")
def health():
    return {"status": "ok"}


_STATIC = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(_STATIC / "index.html")


@app.middleware("http")
async def security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"            # never cache PHI responses
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(("/docs", "/openapi", "/redoc")):
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'")
    return resp
