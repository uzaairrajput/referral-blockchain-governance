"""Runtime configuration. Everything comes from environment variables so that
secrets never live in source code (HIPAA 45 CFR 164.312(a)(2)(iv))."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("MEDGOV_DATA_DIR", "data")).resolve())

    # Local LLM (Ollama). Remote endpoints are refused unless explicitly allowed,
    # because sending PHI to a third party needs a Business Associate Agreement.
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:3b"))
    allow_remote_llm: bool = field(default_factory=lambda: _env_bool("ALLOW_REMOTE_LLM", False))
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "180")))

    # Optional Hugging Face token-classification model (BioBERT-family NER).
    # Empty = use the built-in clinical lexicon (fully offline).
    ner_model: str = field(default_factory=lambda: os.getenv("NER_MODEL", ""))
    # Optional sentence-embedding model for meaning-based symptom matching (lay language).
    semantic_model: str = field(default_factory=lambda: os.getenv("SEMANTIC_MODEL", ""))

    # Optional MultiChain node. Empty = local signed hash-chain only.
    multichain_rpc_url: str = field(default_factory=lambda: os.getenv("MULTICHAIN_RPC_URL", ""))
    multichain_rpc_user: str = field(default_factory=lambda: os.getenv("MULTICHAIN_RPC_USER", ""))
    multichain_rpc_password: str = field(default_factory=lambda: os.getenv("MULTICHAIN_RPC_PASSWORD", ""))
    multichain_stream: str = field(default_factory=lambda: os.getenv("MULTICHAIN_STREAM", "audit"))

    # Shown in every emergency / self-harm reply. Set to your country's numbers, e.g.
    # CRISIS_LINE="Pakistan: emergency 1122 / 15. Mental-health support: Umang 0311-7786264".
    crisis_line: str = field(default_factory=lambda: os.getenv(
        "CRISIS_LINE", "your local emergency number, or go to the nearest emergency department"))

    # GDPR Art. 5(1)(e) storage limitation.
    retention_days: int = field(default_factory=lambda: int(os.getenv("RETENTION_DAYS", "30")))

    @property
    def keys_dir(self) -> Path:
        return self.data_dir / "keys"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "store.db"

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "ledger" / "chain.jsonl"

    @property
    def model_path(self) -> Path:
        return self.data_dir / "models" / "ensemble.joblib"

    def secret(self, name: str, nbytes: int = 32) -> bytes:
        """Load a secret from the env (hex) or, for development, from data/keys.

        In production put these in a KMS / HSM and inject them via env vars."""
        env_val = os.getenv(name)
        if env_val:
            return bytes.fromhex(env_val)
        self.keys_dir.mkdir(parents=True, exist_ok=True)
        path = self.keys_dir / f"{name.lower()}.hex"
        if not path.exists():
            path.write_text(secrets.token_hex(nbytes))
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        return bytes.fromhex(path.read_text().strip())


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings(s: Settings | None = None) -> None:
    global _settings
    _settings = s
