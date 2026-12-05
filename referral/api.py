"""Web demo for the referral governance design.   python -m referral.api   ->  http://127.0.0.1:8100/"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .platform import AGENTS, build
from .schema import FIELDS

DATA = Path("data")
app = FastAPI(title="Referral Governance", version="1.0")
_lock = threading.Lock()
_platform = None


def plat():
    global _platform
    if _platform is None:
        _platform = build(DATA, use_multichain=True)
    return _platform


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/state")
def state():
    p = plat()
    pol = p.policy.current()
    audit = p.chain.items("audit_log")[-40:]
    return {
        "chain": p.chain.label,
        "agents": [{"role": r, "did": d, "provider": prov, **{k: (p.registry.get(d) or {}).get(k)
                    for k in ("status", "status_reason", "sign_pub", "model_sha256")}} for r, (d, prov) in AGENTS.items()],
        "policy": {"version": pol["version"], "edges": pol["edges"], "txid": pol.get("_txid")},
        "fields": {n: f.classification for n, f in FIELDS.items()},
        "audit": [{k: v for k, v in a.items() if k != "_keys"} for a in reversed(audit)],
    }


@app.get("/api/trace")
def trace():
    f = DATA / "traces" / "latest.json"
    if not f.exists():
        raise HTTPException(404, "No run yet. Click 'Run both workflows'.")
    return json.loads(f.read_text())


@app.post("/api/run")
def run():
    from .demo import run as run_demo
    with _lock:
        global _platform
        _platform = None                    # demo builds its own platform objects
        out = run_demo(memory=False, data_dir=str(DATA))
        return out


class StatusBody(BaseModel):
    status: Literal["active", "suspended", "revoked"]


@app.post("/api/agents/{role}/status")
def set_status(role: Literal["triage", "specialist", "scheduling"], body: StatusBody):
    p = plat()
    rec = p.registry.set_status(AGENTS[role][0], body.status, "changed from the governance console")
    return {"did": rec["did"], "status": rec["status"], "txid": rec["_txid"]}


@app.middleware("http")
async def headers(request, call_next):
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


def main():
    import uvicorn
    uvicorn.run("referral.api:app", host="127.0.0.1", port=8100)


if __name__ == "__main__":
    main()
