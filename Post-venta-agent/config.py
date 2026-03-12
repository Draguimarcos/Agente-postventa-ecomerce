"""
Application Configuration
==========================
Single source of truth for all settings.
Loaded from environment variables / .env file via pydantic-settings.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM
    anthropic_api_key: str = Field(..., description="Anthropic API key")
    llm_model_id: str = Field(default="claude-sonnet-4-6", description="Claude model to use")
    agent_timeout_seconds: int = Field(default=30, ge=5, le=120)

    # Database
    database_url: str = Field(..., description="PostgreSQL DSN")

    # LangSmith
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="postventa-agent")
    langsmith_tracing: bool = Field(default=False)

    # Application
    env: Literal["development", "production"] = Field(default="development")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    api_secret_key: str = Field(default="change_me_in_production")

    # Business Rules
    max_auto_refund_usd: float = Field(default=150.0, gt=0)
    max_tool_retries: int = Field(default=2, ge=1, le=5)
    triage_confidence_threshold: float = Field(default=0.75, ge=0.5, le=1.0)

    # Mock API URLs
    shopify_mock_base_url: str = Field(default="http://localhost:8001")
    aftership_mock_base_url: str = Field(default="http://localhost:8002")

    @field_validator("database_url")
    @classmethod
    def validate_db_url(cls, v: str) -> str:
        if not v.startswith("postgresql"):
            raise ValueError("DATABASE_URL must be a PostgreSQL connection string.")
        return v

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @property
    def langsmith_enabled(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Module-level singleton for easy import
settings = get_settings()
