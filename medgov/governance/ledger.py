"""Blockchain audit ledger.

A permissioned, append-only chain of Ed25519-signed blocks. Each block holds
ONE governance event and never contains PHI: only pseudonymous references,
keyed hashes of content, rule ids and model hashes.

If MULTICHAIN_RPC_URL is set, every block is also published to a MultiChain
stream so that other nodes hold a replica (the local chain stays the source for
verification). Hyperledger Fabric can be plugged in the same way by writing a
new `Anchor` class.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import requests
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives import serialization

GENESIS_PREV = "0" * 64
_FORBIDDEN_KEYS = {"question", "text", "answer", "reply", "name", "email", "user_id", "patient_id"}


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class MultiChainAnchor:
    def __init__(self, url: str, user: str, password: str, stream: str):
        self.url, self.auth, self.stream = url, (user, password), stream

    def _rpc(self, method: str, params: list):
        r = requests.post(self.url, json={"method": method, "params": params, "id": 1},
                          auth=self.auth, timeout=10)
        r.raise_for_status()
        body = r.json()
        if body.get("error"):
            raise RuntimeError(body["error"])
        return body["result"]

    def publish(self, block: dict) -> str:
        return self._rpc("publish", [self.stream, block["event"]["type"], {"json": block}])


class Ledger:
    def __init__(self, path: Path, signing_seed: bytes, anchor: MultiChainAnchor | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._key = Ed25519PrivateKey.from_private_bytes(signing_seed[:32])
        self.public_key_hex = self._key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
        self.anchor = anchor
        self._lock = threading.Lock()
        self._tip = self._load_tip()

    def _load_tip(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return -1, GENESIS_PREV
        last = None
        with open(self.path, "rb") as f:
            for line in f:
                if line.strip():
                    last = line
        b = json.loads(last)
        return b["index"], b["hash"]

    def append(self, event: dict) -> dict:
        bad = _FORBIDDEN_KEYS & set(event)
        if bad:  # defence in depth: raw PHI fields never go on-chain
            raise ValueError(f"refusing to write PHI-bearing fields to ledger: {sorted(bad)}")
        with self._lock:
            index, prev = self._tip
            header = {"index": index + 1, "ts": time.time(), "prev_hash": prev,
                      "event": event, "signer": self.public_key_hex}
            digest = hashlib.sha256(_canonical(header)).hexdigest()
            block = {**header, "hash": digest, "signature": self._key.sign(digest.encode()).hex()}
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(block, sort_keys=True) + "\n")
                f.flush()
            self._tip = (block["index"], digest)
        if self.anchor:
            try:
                block["anchor_txid"] = self.anchor.publish(block)
            except Exception as exc:  # local chain is authoritative; record the miss
                block["anchor_error"] = str(exc)[:200]
        return block

    def blocks(self):
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def verify(self) -> dict:
        """Recompute every hash, link and signature. Any edit is detected."""
        prev, count = GENESIS_PREV, 0
        for b in self.blocks():
            header = {k: b[k] for k in ("index", "ts", "prev_hash", "event", "signer")}
            digest = hashlib.sha256(_canonical(header)).hexdigest()
            if b["index"] != count:
                return {"valid": False, "blocks": count, "error": f"bad index at block {count}"}
            if b["prev_hash"] != prev:
                return {"valid": False, "blocks": count, "error": f"broken link at block {count}"}
            if digest != b["hash"]:
                return {"valid": False, "blocks": count, "error": f"hash mismatch at block {count}"}
            try:
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(b["signer"])).verify(
                    bytes.fromhex(b["signature"]), digest.encode())
            except (InvalidSignature, ValueError):
                return {"valid": False, "blocks": count, "error": f"bad signature at block {count}"}
            prev, count = digest, count + 1
        return {"valid": True, "blocks": count, "tip": prev}

    def verify_anchor(self) -> dict:
        """Compare the local chain with the copies held on MultiChain. Catches a
        local chain that was rebuilt or truncated, which `verify()` alone cannot."""
        if not self.anchor:
            return {"anchored": False}
        remote = {}
        for it in self.anchor._rpc("liststreamitems", [self.anchor.stream, False, 1_000_000]):
            data = it.get("data") or {}
            blk = data.get("json") if isinstance(data, dict) else None
            if blk and blk.get("signer") == self.public_key_hex:
                remote[blk["index"]] = blk["hash"]
        local = {b["index"]: b["hash"] for b in self.blocks()}
        mismatched = sorted(i for i in remote if i in local and local[i] != remote[i])
        missing_locally = sorted(i for i in remote if i not in local)
        first = min(remote) if remote else None
        not_anchored = sorted(i for i in local if i not in remote and (first is None or i >= first))
        return {"anchored": True, "remote_blocks": len(remote), "mismatched": mismatched,
                "missing_locally": missing_locally, "not_anchored_since_first": not_anchored,
                "valid": not mismatched and not missing_locally}

    def latest(self, event_type: str) -> dict | None:
        found = None
        for b in self.blocks():
            if b["event"].get("type") == event_type:
                found = b
        return found
