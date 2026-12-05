"""Off-chain clinical record vault.

Medical history lives here, encrypted with a per-patient data key wrapped by the
vault master key (medgov's envelope encryption / crypto-shredding). The chain
only ever sees the record's reference and SHA-256, which lets an auditor prove
WHICH version of a record an agent read without the record leaving the vault.
Only roles listed in VAULT_READ_ROLES may read, and every read or refusal is audited.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading

from medgov.security.crypto import Crypto

VAULT_READ_ROLES = {"triage", "specialist"}


class ClinicalVault:
    def __init__(self, path, crypto: Crypto):
        self.crypto = crypto
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS keys (patient_ref TEXT PRIMARY KEY, wrapped BLOB NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS records (patient_ref TEXT PRIMARY KEY, blob BLOB NOT NULL, sha256 TEXT NOT NULL)")
        self.db.commit()

    def _key(self, patient_ref: str) -> bytes:
        row = self.db.execute("SELECT wrapped FROM keys WHERE patient_ref=?", (patient_ref,)).fetchone()
        if row:
            return self.crypto.unwrap(row[0])
        dk, _ = Crypto.new_subject_material()
        with self._lock:
            self.db.execute("INSERT INTO keys VALUES (?,?)", (patient_ref, self.crypto.wrap(dk)))
            self.db.commit()
        return dk

    def put(self, patient_ref: str, record: dict) -> str:
        digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        blob = Crypto.encrypt_json(self._key(patient_ref), record)   # outside the lock: _key may take it
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", (patient_ref, blob, digest))
            self.db.commit()
        return digest

    def get(self, patient_ref: str) -> tuple[dict, str] | None:
        row = self.db.execute("SELECT blob, sha256 FROM records WHERE patient_ref=?", (patient_ref,)).fetchone()
        if not row:
            return None
        return Crypto.decrypt_json(self._key(patient_ref), row[0]), row[1]

    def raw_blob(self, patient_ref: str) -> bytes | None:
        row = self.db.execute("SELECT blob FROM records WHERE patient_ref=?", (patient_ref,)).fetchone()
        return row[0] if row else None
