"""Blockchain access for the governance contracts.

Four MultiChain streams hold the contract state:
  agent_registry   agent DIDs, public keys, role, status (active / suspended / revoked)
  access_policy    versioned field-level access policy
  referral_state   referral lifecycle (stage transitions)
  audit_log        one record per gateway decision (hashes and field NAMES only)

Each stream has an approved JavaScript Smart Filter (see onchain_filters/) that
every node runs before accepting an item: it is the on-chain part of the smart
contract and rejects malformed or PHI-bearing items even if an off-chain
component is buggy or compromised.

`MemoryChain` implements the same interface in memory for unit tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

STREAMS = ("agent_registry", "access_policy", "referral_state", "audit_log")


class ChainError(RuntimeError):
    pass


class MultiChain:
    def __init__(self, url: str, user: str, password: str, chain_name: str = "referral-gov"):
        self.url, self.auth, self.name = url, (user, password), chain_name

    @classmethod
    def from_datadir(cls, datadir: str | Path, chain: str = "referral-gov", port: int = 6830) -> "MultiChain":
        conf = Path(datadir) / chain / "multichain.conf"
        kv = dict(l.strip().split("=", 1) for l in conf.read_text().splitlines() if "=" in l)
        return cls(f"http://127.0.0.1:{port}", kv["rpcuser"], kv["rpcpassword"], chain)

    def rpc(self, method: str, *params):
        try:
            r = requests.post(self.url, json={"method": method, "params": list(params), "id": 1},
                              auth=self.auth, timeout=15)
        except requests.RequestException as exc:
            raise ChainError(f"MultiChain node unreachable: {exc}") from exc
        body = r.json() if r.content else {}
        if body.get("error"):
            raise ChainError(body["error"].get("message", str(body["error"])))
        return body["result"]

    def publish(self, stream: str, keys: list[str], data: dict) -> str:
        return self.rpc("publish", stream, keys, {"json": data})

    def items(self, stream: str, key: str | None = None) -> list[dict]:
        raw = (self.rpc("liststreamkeyitems", stream, key, False, 100000) if key
               else self.rpc("liststreamitems", stream, False, 100000))
        out = []
        for it in raw:
            d = it.get("data")
            if isinstance(d, dict) and "json" in d:
                out.append({**d["json"], "_txid": it.get("txid"), "_keys": it.get("keys")})
        return out

    @property
    def label(self) -> str:
        return f"multichain:{self.name}"


class MemoryChain:
    """Same interface, in memory; runs the same validation rules in Python."""

    def __init__(self, validators: dict | None = None):
        self.store: dict[str, list[dict]] = {s: [] for s in STREAMS}
        self.validators = validators or {}
        self._n = 0

    def publish(self, stream: str, keys: list[str], data: dict) -> str:
        v = self.validators.get(stream)
        if v:
            reason = v(data)
            if reason:
                raise ChainError(f"Rejected by stream filter: {reason}")
        self._n += 1
        txid = f"mem{self._n:06d}"
        self.store[stream].append({**json.loads(json.dumps(data)), "_txid": txid, "_keys": keys})
        return txid

    def items(self, stream: str, key: str | None = None) -> list[dict]:
        return [i for i in self.store[stream] if key is None or key in i["_keys"]]

    label = "memory (tests)"
