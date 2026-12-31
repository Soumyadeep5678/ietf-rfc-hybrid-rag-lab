"""Internal-only authentication guard for in-process FastMCP calls."""

from __future__ import annotations

import hmac

from config.settings import get_settings


def verify_internal_token(token: str) -> bool:
    """Validate internal service token using constant-time comparison."""
    expected = get_settings().INTERNAL_MCP_TOKEN.get_secret_value()
    return bool(token) and hmac.compare_digest(token, expected)
