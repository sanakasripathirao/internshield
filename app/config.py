"""Configuration. Values come from environment variables or a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(ROOT / ".env")


def _csv(name: str, default: str = "") -> list[str]:
    raw = os.environ.get(name, default)
    return [part.strip() for part in raw.split(",") if part.strip()]


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(
        default_factory=lambda: Path(os.environ.get("INTERNSHIELD_DB", ROOT / "data" / "internshield.db"))
    )
    artifacts_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("INTERNSHIELD_ARTIFACTS", ROOT / "artifacts"))
    )
    sync_interval_minutes: int = field(
        default_factory=lambda: max(5, int(os.environ.get("SYNC_INTERVAL_MINUTES", "15")))
    )
    scheduler_enabled: bool = field(
        default_factory=lambda: os.environ.get("INTERNSHIELD_SCHEDULER", "1") != "0"
    )
    startup_sync: bool = field(
        default_factory=lambda: os.environ.get("INTERNSHIELD_STARTUP_SYNC", "1") != "0"
    )
    manual_cooldown_seconds: int = field(
        default_factory=lambda: int(os.environ.get("MANUAL_SYNC_COOLDOWN", "60"))
    )
    greenhouse_boards: list[str] = field(
        default_factory=lambda: _csv(
            "GREENHOUSE_BOARDS",
            "stripe,airbnb,datadog,figma,reddit,dropbox,robinhood,coinbase,affirm,samsara,asana,pinterest,lyft",
        )
    )
    ashby_orgs: list[str] = field(
        default_factory=lambda: _csv(
            "ASHBY_ORGS", "openai,notion,vanta,elevenlabs,perplexity"
        )
    )
    lever_sites: list[str] = field(default_factory=lambda: _csv("LEVER_SITES", ""))
    adzuna_app_id: str = field(default_factory=lambda: os.environ.get("ADZUNA_APP_ID", ""))
    adzuna_app_key: str = field(default_factory=lambda: os.environ.get("ADZUNA_APP_KEY", ""))
    adzuna_country: str = field(default_factory=lambda: os.environ.get("ADZUNA_COUNTRY", "in"))
    adzuna_query: str = field(default_factory=lambda: os.environ.get("ADZUNA_QUERY", "internship"))
    # --- Safety Copilot (RAG + optional local Hugging Face LLM) --------------
    # The base install is BM25-only and extractive. Dense retrieval needs
    # sentence-transformers/torch; local LLM planning+synthesis additionally
    # needs transformers and is off by default so small hosts stay responsive.
    copilot_dense: bool = field(
        default_factory=lambda: os.environ.get("INTERNSHIELD_COPILOT_DENSE", "1") != "0"
    )
    copilot_embed_model: str = field(
        default_factory=lambda: os.environ.get(
            "INTERNSHIELD_COPILOT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    copilot_llm_enabled: bool = field(
        default_factory=lambda: os.environ.get("INTERNSHIELD_COPILOT_LLM", "0") == "1"
    )
    copilot_model: str = field(
        default_factory=lambda: os.environ.get(
            "INTERNSHIELD_COPILOT_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"
        )
    )
    copilot_dtype: str = field(
        default_factory=lambda: os.environ.get("INTERNSHIELD_COPILOT_LLM_DTYPE", "float32")
    )
    copilot_max_new_tokens: int = field(
        default_factory=lambda: max(64, int(os.environ.get("INTERNSHIELD_COPILOT_MAX_NEW_TOKENS", "220")))
    )


settings = Settings()
