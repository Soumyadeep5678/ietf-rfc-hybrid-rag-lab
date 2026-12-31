"""Application settings validated via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration with strict production boot guards."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    APP_ENV: Literal["dev", "test", "prod"] = "dev"
    LLM_MODE: Literal["mock", "gemini"] = "mock"
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:8080", "http://127.0.0.1:8080"]
    )
    RATE_LIMIT_RPM: int = Field(default=60, ge=1, le=10000)
    MAX_REQUEST_BYTES: int = Field(default=65536, ge=1024, le=1048576)
    LANGGRAPH_RECURSION_LIMIT: int = Field(default=12, ge=4, le=50)
    INTERNAL_MCP_TOKEN: SecretStr = Field(
        default_factory=lambda: SecretStr("internal-dev-mcp-token")
    )
    LOG_LEVEL: str = "INFO"

    @model_validator(mode="after")
    def validate_production_invariants(self) -> Settings:
        """Refuse to boot in production with unsafe defaults."""
        if self.APP_ENV == "prod":
            if self.LLM_MODE == "mock":
                raise ValueError("APP_ENV=prod cannot run with LLM_MODE=mock")
            api_key = self.GEMINI_API_KEY.get_secret_value().strip() if self.GEMINI_API_KEY else ""
            if not api_key:
                raise ValueError("APP_ENV=prod requires a non-empty GEMINI_API_KEY")
            if any("*" in origin for origin in self.CORS_ORIGINS):
                raise ValueError("APP_ENV=prod cannot include wildcard '*' in CORS_ORIGINS")
            if not self.CORS_ORIGINS:
                raise ValueError("APP_ENV=prod requires at least one explicit CORS origin")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
