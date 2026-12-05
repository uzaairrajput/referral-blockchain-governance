"""Agent identity and message cryptography.

Each agent has two key pairs, both registered on-chain:
* Ed25519 signing key  -> proves who SENT a message (signature over the envelope)
* X25519 encryption key -> proves who can READ it (payload sealed to that key)

Sealing: ephemeral X25519 + HKDF-SHA256 + AES-256-GCM (ECIES-style). The
associated data binds the ciphertext to message id, sender, recipient and task,
so a sealed payload cannot be replayed into another message.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_RAW = dict(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
_RAW_PRIV = dict(encoding=serialization.Encoding.Raw, format=serialization.PrivateFormat.Raw,
                 encryption_algorithm=serialization.NoEncryption())


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def unb64(s: str) -> bytes:
    return base64.b64decode(s.encode())


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class AgentKeys:
    did: str
    sign_priv: Ed25519PrivateKey
    enc_priv: X25519PrivateKey

    @classmethod
    def generate(cls, did: str) -> "AgentKeys":
        return cls(did, Ed25519PrivateKey.generate(), X25519PrivateKey.generate())

    @property
    def sign_pub_hex(self) -> str:
        return self.sign_priv.public_key().public_bytes(**_RAW).hex()

    @property
    def enc_pub_hex(self) -> str:
        return self.enc_priv.public_key().public_bytes(**_RAW).hex()

    def sign(self, data: bytes) -> str:
        return self.sign_priv.sign(data).hex()

    def to_json(self) -> dict:
        return {"did": self.did, "sign": self.sign_priv.private_bytes(**_RAW_PRIV).hex(),
                "enc": self.enc_priv.private_bytes(**_RAW_PRIV).hex()}

    @classmethod
    def from_json(cls, d: dict) -> "AgentKeys":
        return cls(d["did"], Ed25519PrivateKey.from_private_bytes(bytes.fromhex(d["sign"])),
                   X25519PrivateKey.from_private_bytes(bytes.fromhex(d["enc"])))


def verify_signature(pub_hex: str, sig_hex: str, data: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(bytes.fromhex(sig_hex), data)
        return True
    except (InvalidSignature, ValueError):
        return False


def _kdf(shared: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)


def seal(recipient_enc_pub_hex: str, plaintext: bytes, aad: bytes) -> dict:
    eph = X25519PrivateKey.generate()
    shared = eph.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(recipient_enc_pub_hex)))
    key = _kdf(shared, b"referral-seal-v1")
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return {"epk": eph.public_key().public_bytes(**_RAW).hex(), "nonce": b64(nonce), "ct": b64(ct)}


def open_sealed(enc_priv: X25519PrivateKey, box: dict, aad: bytes) -> bytes:
    shared = enc_priv.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(box["epk"])))
    return AESGCM(_kdf(shared, b"referral-seal-v1")).decrypt(unb64(box["nonce"]), unb64(box["ct"]), aad)


def new_message_id() -> str:
    return "msg_" + secrets.token_hex(8)


def envelope_header(msg_id: str, sender: str, recipient: str, task: str, referral_id: str) -> dict:
    return {"msg_id": msg_id, "sender": sender, "recipient": recipient, "task": task,
            "referral_id": referral_id, "ts": int(time.time()), "nonce": secrets.token_hex(12)}


def aad_for(header: dict) -> bytes:
    return canonical({k: header[k] for k in ("msg_id", "sender", "recipient", "task", "referral_id")})
