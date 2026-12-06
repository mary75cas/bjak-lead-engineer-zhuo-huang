"""Environment-based settings. Every variable is listed in .env.example."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")  # no-op if the file does not exist; real env vars win


def _str(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default  # empty value in .env => default


def _int(name: str, default: int) -> int:
    return int(_str(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(_str(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # LLM (optional). Without a key the system runs in deterministic extractive mode.
    openai_api_key: str = field(default_factory=lambda: _str("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: _str("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"))
    openai_model: str = field(default_factory=lambda: _str("OPENAI_MODEL", "gpt-4o-mini"))
    llm_timeout_seconds: float = field(default_factory=lambda: _float("LLM_TIMEOUT_SECONDS", 15.0))
    llm_max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 2))
    # auto = LLM if a key is set, else extractive; llm = prefer LLM; extractive = never call a model
    # After an error retrying cannot fix (no credit, rejected key) the LLM is skipped for this many seconds
    llm_cooldown_seconds: float = field(default_factory=lambda: _float("LLM_COOLDOWN_SECONDS", 60.0))
    answer_mode: str = field(default_factory=lambda: _str("ANSWER_MODE", "auto").lower())

    # Knowledge + retrieval
    # The subject's own name appears in many chunks and carries no information in a one-person corpus,
    # so its tokens are ignored at query time (found as a bug in eval run 1, see docs/evaluation-results.md).
    subject_name: str = field(default_factory=lambda: _str("SUBJECT_NAME", "Zhuo Huang"))
    data_dir: Path = field(default_factory=lambda: Path(_str("DATA_DIR", str(REPO_ROOT / "data" / "sources"))))
    eval_path: Path = field(default_factory=lambda: Path(_str("EVAL_QUESTIONS_PATH", str(REPO_ROOT / "data" / "eval_questions.jsonl"))))
    retrieval_top_k: int = field(default_factory=lambda: _int("RETRIEVAL_TOP_K", 5))
    retrieval_min_score: float = field(default_factory=lambda: _float("RETRIEVAL_MIN_SCORE", 1.5))
    claim_support_threshold: float = field(default_factory=lambda: _float("CLAIM_SUPPORT_THRESHOLD", 0.6))

    # HTTP
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in _str("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()
        )
    )
    log_level: str = field(default_factory=lambda: _str("LOG_LEVEL", "INFO"))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key) and self.answer_mode != "extractive"


def get_settings() -> Settings:
    return Settings()
