"""Structured JSON logging with request_id context propagation and secret scrubbing."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, MutableMapping
from contextvars import ContextVar
from typing import Any

import structlog

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)

_SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "authorization",
    "token",
    "cookie",
    "secret",
    "password",
)

_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_GOOGLE_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
_REDACTED = "[REDACTED]"


def bind_request_id(request_id: str) -> None:
    """Bind the active request identifier to the current async context."""
    request_id_ctx.set(request_id)
    structlog.contextvars.bind_contextvars(request_id=request_id)


def clear_request_id() -> None:
    """Clear the active request identifier from the current async context."""
    request_id_ctx.set(None)
    structlog.contextvars.unbind_contextvars("request_id")


def get_request_id() -> str | None:
    """Return the active request identifier if bound."""
    return request_id_ctx.get()


def _is_sensitive_key(key: object) -> bool:
    lowered = str(key).lower()
    return any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS)


def _scrub_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            k: (_REDACTED if _is_sensitive_key(k) else _scrub_value(v)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_value(item) for item in value)
    if isinstance(value, str):
        scrubbed = _BEARER_PATTERN.sub("Bearer [REDACTED]", value)
        return _GOOGLE_API_KEY_PATTERN.sub(_REDACTED, scrubbed)
    return value


def inject_request_id(
    logger: Any,
    method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Attach request_id from contextvars when present."""
    del logger, method_name
    req_id = request_id_ctx.get()
    if req_id is not None and "request_id" not in event_dict:
        event_dict["request_id"] = req_id
    return event_dict


def scrub_secrets_processor(
    logger: Any,
    method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Recursively redact sensitive keys and credential patterns from log events."""
    del logger, method_name
    for key in list(event_dict.keys()):
        if _is_sensitive_key(key):
            event_dict[key] = _REDACTED
        else:
            event_dict[key] = _scrub_value(event_dict[key])
    return event_dict


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog to emit scrubbed JSON log records."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=level)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            inject_request_id,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            scrub_secrets_processor,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )
