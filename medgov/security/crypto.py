"""Encryption at rest and pseudonymisation.

* Every data subject gets their own data key (envelope encryption). The key is
  wrapped with the master key. Deleting the subject key makes all their
  ciphertext and all their ledger references unreadable/unlinkable
  ("crypto-shredding"), which is how GDPR Art. 17 erasure coexists with an
  append-only blockchain.
* Pseudonyms are keyed HMACs, so they cannot be reversed by brute-forcing IDs.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets

from cryptography.fernet import Fernet
import base64


def _fernet(key32: bytes) -> Fernet:
    return Fernet(base64.urlsafe_b64encode(key32))


class Crypto:
    def __init__(self, master_key: bytes, pepper: bytes):
        if len(master_key) != 32 or len(pepper) < 16:
            raise ValueError("master key must be 32 bytes and pepper >= 16 bytes")
        self._master = _fernet(master_key)
        self._pepper = pepper

    # --- pseudonymisation -------------------------------------------------
    def db_ref(self, user_id: str) -> str:
        """Internal lookup key. Never written to the ledger."""
        return hmac.new(self._pepper, f"db:{user_id}".encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def ledger_ref(subject_salt: bytes, user_id: str) -> str:
        """Reference written on-chain. Unlinkable once the subject salt is erased."""
        return hmac.new(subject_salt, f"ledger:{user_id}".encode(), hashlib.sha256).hexdigest()[:32]

    def content_hash(self, text: str) -> str:
        """Keyed hash of content, so the ledger can prove integrity without
        storing (or allowing dictionary attacks on) the content."""
        return hmac.new(self._pepper, text.encode(), hashlib.sha256).hexdigest()

    # --- envelope encryption --------------------------------------------
    @staticmethod
    def new_subject_material() -> tuple[bytes, bytes]:
        return secrets.token_bytes(32), secrets.token_bytes(32)  # data key, ledger salt

    def wrap(self, raw: bytes) -> bytes:
        return self._master.encrypt(raw)

    def unwrap(self, wrapped: bytes) -> bytes:
        return self._master.decrypt(wrapped)

    @staticmethod
    def encrypt_json(data_key: bytes, obj) -> bytes:
        return _fernet(data_key).encrypt(json.dumps(obj).encode())

    @staticmethod
    def decrypt_json(data_key: bytes, blob: bytes):
        return json.loads(_fernet(data_key).decrypt(blob))


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
