"""Unit tests for config.settings and config.logging."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from config.logging import (
    bind_request_id,
    clear_request_id,
    configure_logging,
    get_request_id,
    inject_request_id,
    scrub_secrets_processor,
)
from config.settings import Settings


def test_default_dev_settings() -> None:
    settings = Settings(_env_file=None)
    assert settings.APP_ENV == "dev"
    assert settings.LLM_MODE == "mock"
    assert settings.LANGGRAPH_RECURSION_LIMIT == 12
    assert settings.MAX_REQUEST_BYTES == 65536


def test_prod_rejects_mock_llm_mode() -> None:
    with pytest.raises(ValidationError, match="LLM_MODE=mock"):
        Settings(
            _env_file=None,
            APP_ENV="prod",
            LLM_MODE="mock",
            GEMINI_API_KEY=SecretStr("test-key"),
            CORS_ORIGINS=["https://lab.example.org"],
        )


def test_prod_rejects_wildcard_cors() -> None:
    with pytest.raises(ValidationError, match="wildcard"):
        Settings(
            _env_file=None,
            APP_ENV="prod",
            LLM_MODE="gemini",
            GEMINI_API_KEY=SecretStr("test-key"),
            CORS_ORIGINS=["https://lab.example.org", "*"],
        )


def test_prod_rejects_missing_api_key() -> None:
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(
            _env_file=None,
            APP_ENV="prod",
            LLM_MODE="gemini",
            GEMINI_API_KEY=None,
            CORS_ORIGINS=["https://lab.example.org"],
        )


def test_prod_accepts_valid_config() -> None:
    settings = Settings(
        _env_file=None,
        APP_ENV="prod",
        LLM_MODE="gemini",
        GEMINI_API_KEY=SecretStr("valid-prod-key"),
        CORS_ORIGINS=["https://lab.example.org"],
    )
    assert settings.APP_ENV == "prod"
    assert settings.LLM_MODE == "gemini"


def test_scrub_secrets_processor_redacts_nested_fields() -> None:
    fake_google_key = "AIza" + ("B" * 35)
    event: dict[str, Any] = {
        "event": "outgoing_call",
        "api_key": "super-secret",
        "authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "cookie": "session=abc123",
        "nested": {
            "access_token": "tok-xyz",
            "note": f"header Bearer mytoken123 and key {fake_google_key}",
            "safe": "rfc9700",
        },
        "items": [{"client_secret": "s3cr3t", "rfc": 9700}],
    }
    cleaned = scrub_secrets_processor(None, "info", event)
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["authorization"] == "[REDACTED]"
    assert cleaned["cookie"] == "[REDACTED]"
    assert cleaned["nested"]["access_token"] == "[REDACTED]"
    assert cleaned["nested"]["safe"] == "rfc9700"
    assert "mytoken123" not in cleaned["nested"]["note"]
    assert fake_google_key not in cleaned["nested"]["note"]
    assert cleaned["items"][0]["client_secret"] == "[REDACTED]"
    assert cleaned["items"][0]["rfc"] == 9700


def test_request_id_context_and_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    import structlog

    configure_logging("INFO")
    clear_request_id()
    assert get_request_id() is None

    bind_request_id("req-abc-123")
    assert get_request_id() == "req-abc-123"
    event = inject_request_id(None, "info", {"event": "check"})
    assert event["request_id"] == "req-abc-123"

    logger = structlog.get_logger("test")
    logger.info("compliance_query", api_key="never-leak-this")
    captured = capsys.readouterr().out.strip()
    parsed = json.loads(captured)
    assert parsed["request_id"] == "req-abc-123"
    assert parsed["api_key"] == "[REDACTED]"
    clear_request_id()
