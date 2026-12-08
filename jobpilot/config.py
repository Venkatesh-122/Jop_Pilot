"""Application settings, loaded once from environment variables (and `.env` in local dev).

Every tunable lives here so there is exactly one place to look for configuration,
and every value has a type that is validated at start-up rather than at first use.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed view of the process environment."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["local", "test", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Database. asyncpg is the driver for both the app and Alembic.
    database_url: str = "postgresql+asyncpg://jobpilot:jobpilot@localhost:5432/jobpilot"
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    db_pool_timeout_seconds: float = Field(default=10.0, gt=0)
    # Server-side cap on any one SQL statement (0 disables). Search runs in milliseconds;
    # a statement this slow is a bug or a lock wait, and should fail rather than hang.
    db_statement_timeout_ms: int = Field(default=5000, ge=0)
    db_echo: bool = False

    # API. Hard deadline for a whole chat turn: every LLM call, retry and tool call.
    chat_turn_timeout_seconds: float = Field(default=120.0, gt=0)

    # Search. One backend today; hybrid vector search will be added as a second value.
    search_backend: Literal["postgres_fts"] = "postgres_fts"

    # LLM. The agent reaches the model only through jobpilot.llm.llm_client.LLMClient.
    # "offline" is a deterministic stand-in that needs no network or key (demos, local dev).
    llm_provider: Literal["anthropic", "offline"] = "anthropic"
    # Unset: the SDK finds credentials itself (ANTHROPIC_API_KEY in the process
    # environment, or an `ant auth login` profile). Set it to pass a key from .env.
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    # Thinking is always on for Opus 5.5; effort sets how much. "low" because a turn can
    # make several sequential calls and a chat user is waiting on all of them.
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_tokens: int = Field(default=16000, ge=1024, le=32000)  # thinking + reply
    llm_structured_output: bool = True  # constrain the final reply to the JSON schema
    llm_refusal_fallbacks: bool = True  # server-side retry on another model after a policy decline
    llm_timeout_seconds: float = Field(default=60.0, gt=0)  # per attempt
    llm_max_attempts: int = Field(default=3, ge=1, le=6)  # first try + retries
    llm_retry_base_delay_seconds: float = Field(default=0.5, gt=0)
    llm_retry_max_delay_seconds: float = Field(default=8.0, gt=0)

    # Agent loop.
    agent_max_steps: int = Field(default=6, ge=2, le=12)  # LLM calls per turn, repair included
    agent_memory_messages: int = Field(default=10, ge=0, le=50)  # short-term memory window


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (cached so `.env` is read once)."""
    return Settings()
