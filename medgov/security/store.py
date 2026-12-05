"""Encrypted SQLite store: users, care-team relationships, consent, and
per-subject encrypted interaction history."""
from __future__ import annotations

import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass

from .crypto import Crypto, hash_api_key

ROLES = {"patient", "clinician", "researcher", "admin", "auditor"}  # auditor = read-only reviewer

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    api_key_hash TEXT UNIQUE NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS care_team (
    clinician_id TEXT NOT NULL,
    patient_id TEXT NOT NULL,
    PRIMARY KEY (clinician_id, patient_id)
);
CREATE TABLE IF NOT EXISTS subject_keys (
    db_ref TEXT PRIMARY KEY,
    wrapped_data_key BLOB NOT NULL,
    wrapped_ledger_salt BLOB NOT NULL,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS consents (
    db_ref TEXT NOT NULL,
    purpose TEXT NOT NULL,
    granted INTEGER NOT NULL,
    policy_version TEXT NOT NULL,
    ts REAL NOT NULL,
    PRIMARY KEY (db_ref, purpose)
);
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    db_ref TEXT NOT NULL,
    ts REAL NOT NULL,
    blob BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_interactions_ref ON interactions(db_ref);
"""


@dataclass(frozen=True)
class User:
    user_id: str
    role: str


class Store:
    def __init__(self, path, crypto: Crypto):
        self.crypto = crypto
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._db.commit()

    # --- identity --------------------------------------------------------
    def create_user(self, user_id: str, role: str) -> str:
        if role not in ROLES:
            raise ValueError(f"role must be one of {sorted(ROLES)}")
        api_key = "mg_" + secrets.token_urlsafe(32)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO users(user_id, role, api_key_hash, active) VALUES (?,?,?,1)",
                (user_id, role, hash_api_key(api_key)),
            )
            self._db.commit()
        return api_key  # shown once, only the hash is stored

    def authenticate(self, api_key: str | None) -> User | None:
        if not api_key:
            return None
        row = self._db.execute(
            "SELECT user_id, role FROM users WHERE api_key_hash=? AND active=1",
            (hash_api_key(api_key),),
        ).fetchone()
        return User(*row) if row else None

    def user_exists(self, user_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone() is not None

    def assign_care_team(self, clinician_id: str, patient_id: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO care_team VALUES (?,?)", (clinician_id, patient_id))
            self._db.commit()

    def in_care_team(self, clinician_id: str, patient_id: str) -> bool:
        return self._db.execute(
            "SELECT 1 FROM care_team WHERE clinician_id=? AND patient_id=?", (clinician_id, patient_id)
        ).fetchone() is not None

    # --- subject keys ----------------------------------------------------
    def _subject_material(self, user_id: str, create: bool = True) -> tuple[bytes, bytes] | None:
        ref = self.crypto.db_ref(user_id)
        row = self._db.execute(
            "SELECT wrapped_data_key, wrapped_ledger_salt FROM subject_keys WHERE db_ref=?", (ref,)
        ).fetchone()
        if row:
            return self.crypto.unwrap(row[0]), self.crypto.unwrap(row[1])
        if not create:
            return None
        dk, salt = Crypto.new_subject_material()
        with self._lock:
            self._db.execute(
                "INSERT INTO subject_keys VALUES (?,?,?,?)",
                (ref, self.crypto.wrap(dk), self.crypto.wrap(salt), time.time()),
            )
            self._db.commit()
        return dk, salt

    def ledger_ref(self, user_id: str) -> str:
        _, salt = self._subject_material(user_id)
        return Crypto.ledger_ref(salt, user_id)

    # --- consent (GDPR Art. 7 / 9(2)(a)) ------------------------------
    def set_consent(self, user_id: str, purpose: str, granted: bool, policy_version: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO consents VALUES (?,?,?,?,?)",
                (self.crypto.db_ref(user_id), purpose, int(granted), policy_version, time.time()),
            )
            self._db.commit()

    def consent_status(self, user_id: str, purpose: str) -> bool | None:
        """True = granted, False = withdrawn, None = never asked."""
        row = self._db.execute(
            "SELECT granted FROM consents WHERE db_ref=? AND purpose=?", (self.crypto.db_ref(user_id), purpose)
        ).fetchone()
        return None if row is None else bool(row[0])

    # --- encrypted interactions -----------------------------------------
    def save_interaction(self, user_id: str, record: dict) -> None:
        dk, _ = self._subject_material(user_id)
        with self._lock:
            self._db.execute(
                "INSERT INTO interactions(db_ref, ts, blob) VALUES (?,?,?)",
                (self.crypto.db_ref(user_id), time.time(), Crypto.encrypt_json(dk, record)),
            )
            self._db.commit()

    def export_subject(self, user_id: str) -> dict:
        """GDPR Art. 15 / 20 and HIPAA 164.524 right of access."""
        ref = self.crypto.db_ref(user_id)
        material = self._subject_material(user_id, create=False)
        records = []
        if material:
            for ts, blob in self._db.execute(
                "SELECT ts, blob FROM interactions WHERE db_ref=? ORDER BY ts", (ref,)
            ):
                records.append({"ts": ts, **Crypto.decrypt_json(material[0], blob)})
        consents = [
            {"purpose": p, "granted": bool(g), "policy_version": v, "ts": t}
            for p, g, v, t in self._db.execute(
                "SELECT purpose, granted, policy_version, ts FROM consents WHERE db_ref=?", (ref,)
            )
        ]
        return {"user_id": user_id, "consents": consents, "interactions": records}

    def erase_subject(self, user_id: str) -> int:
        """GDPR Art. 17. Deletes data and the subject keys (crypto-shredding)."""
        ref = self.crypto.db_ref(user_id)
        with self._lock:
            n = self._db.execute("DELETE FROM interactions WHERE db_ref=?", (ref,)).rowcount
            self._db.execute("DELETE FROM subject_keys WHERE db_ref=?", (ref,))
            self._db.execute("DELETE FROM consents WHERE db_ref=?", (ref,))
            self._db.commit()
        return n

    def purge_expired(self, retention_days: int) -> int:
        cutoff = time.time() - retention_days * 86400
        with self._lock:
            n = self._db.execute("DELETE FROM interactions WHERE ts < ?", (cutoff,)).rowcount
            self._db.commit()
        return n
