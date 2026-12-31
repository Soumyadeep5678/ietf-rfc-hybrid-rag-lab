"""SSRF-safe HTTP client, circuit breaker, retry backoff, and typed ToolError."""

from __future__ import annotations

import asyncio
import ipaddress
import secrets
import socket
import time
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, ConfigDict

ALLOWED_HOSTS: frozenset[str] = frozenset({"datatracker.ietf.org", "www.rfc-editor.org"})
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 2.0


class ToolError(BaseModel):
    """Typed, structured error returned by MCP tools."""

    model_config = ConfigDict(frozen=True)

    code: str
    retryable: bool
    source: str
    detail: str


class ToolExecutionError(Exception):
    """Exception wrapper carrying a typed ToolError payload."""

    def __init__(self, error: ToolError) -> None:
        super().__init__(f"[{error.code}] {error.source}: {error.detail}")
        self.error = error


def _is_forbidden_ip(ip_str: str) -> bool:
    """Reject loopback, private RFC1918, link-local (169.254.169.254), and reserved IPs."""
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def assert_safe_url(url: str) -> str:
    """Enforce HTTPS, strict host allowlist, no userinfo, and public-only DNS resolution."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ToolExecutionError(
            ToolError(
                code="SSRF_BLOCKED",
                retryable=False,
                source="assert_safe_url",
                detail=f"Disallowed scheme '{parsed.scheme}'; only https is permitted.",
            )
        )
    if parsed.username or parsed.password:
        raise ToolExecutionError(
            ToolError(
                code="SSRF_BLOCKED",
                retryable=False,
                source="assert_safe_url",
                detail="Embedded URL credentials (userinfo) are forbidden.",
            )
        )

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if hostname not in ALLOWED_HOSTS:
        raise ToolExecutionError(
            ToolError(
                code="SSRF_BLOCKED",
                retryable=False,
                source="assert_safe_url",
                detail=f"Host '{hostname}' is not in the IETF allowlist.",
            )
        )

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolExecutionError(
            ToolError(
                code="DNS_RESOLUTION_FAILED",
                retryable=True,
                source="assert_safe_url",
                detail=f"Could not resolve '{hostname}': {exc}",
            )
        ) from exc

    resolved_ips = {str(entry[4][0]) for entry in addr_info if entry[4]}
    if not resolved_ips:
        raise ToolExecutionError(
            ToolError(
                code="SSRF_BLOCKED",
                retryable=False,
                source="assert_safe_url",
                detail=f"Hostname '{hostname}' resolved to zero IP addresses.",
            )
        )
    for ip_str in resolved_ips:
        if _is_forbidden_ip(ip_str):
            raise ToolExecutionError(
                ToolError(
                    code="SSRF_BLOCKED",
                    retryable=False,
                    source="assert_safe_url",
                    detail=f"Hostname '{hostname}' resolved to forbidden IP {ip_str}.",
                )
            )
    return url


class CircuitBreaker:
    """Three-strike circuit breaker protecting external IETF upstream calls."""

    def __init__(self, failure_threshold: int = 3, reset_timeout: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.failure_count = 0
        self.opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "CLOSED"
        if (time.monotonic() - self.opened_at) >= self.reset_timeout:
            return "HALF_OPEN"
        return "OPEN"

    def allow_request(self) -> bool:
        return self.state in {"CLOSED", "HALF_OPEN"}

    def record_success(self) -> None:
        self.failure_count = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failure_count += 1
        if self.failure_count >= self.failure_threshold:
            self.opened_at = time.monotonic()


_shared_client: httpx.AsyncClient | None = None
_shared_breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)


def get_shared_http_client() -> httpx.AsyncClient:
    """Return process-wide shared AsyncClient with redirects disabled and 5s timeout."""
    global _shared_client
    if _shared_client is None or _shared_client.is_closed:
        _shared_client = httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(5.0),
            headers={"User-Agent": "ietf-rfc-hybrid-rag-lab/0.1"},
        )
    return _shared_client


async def close_shared_http_client() -> None:
    """Close shared AsyncClient during graceful FastAPI shutdown."""
    global _shared_client
    if _shared_client is not None and not _shared_client.is_closed:
        await _shared_client.aclose()
    _shared_client = None


def get_shared_circuit_breaker() -> CircuitBreaker:
    return _shared_breaker


def _parse_retry_after(header_value: str | None) -> float:
    if not header_value:
        return 0.05
    try:
        parsed = float(header_value.strip())
        return max(0.0, min(parsed, MAX_RETRY_AFTER_SECONDS))
    except ValueError:
        return 0.1


async def fetch_json_with_resilience(
    url: str,
    *,
    client: httpx.AsyncClient | None = None,
    breaker: CircuitBreaker | None = None,
    max_retries: int = 2,
    base_backoff: float = 0.05,
    source: str = "ietf_http",
) -> dict[str, Any]:
    """Fetch JSON over HTTPS with SSRF validation, 3-strike breaker, and jittered retry."""
    active_breaker = breaker or get_shared_circuit_breaker()
    if not active_breaker.allow_request():
        raise ToolExecutionError(
            ToolError(
                code="CIRCUIT_OPEN",
                retryable=True,
                source=source,
                detail="Circuit breaker is OPEN after consecutive upstream failures.",
            )
        )

    assert_safe_url(url)
    http = client or get_shared_http_client()

    attempt = 0
    while True:
        try:
            response = await http.get(url)
        except httpx.TimeoutException as exc:
            active_breaker.record_failure()
            if attempt >= max_retries or not active_breaker.allow_request():
                raise ToolExecutionError(
                    ToolError(
                        code="UPSTREAM_TIMEOUT",
                        retryable=True,
                        source=source,
                        detail=f"Request to {url} timed out: {exc}",
                    )
                ) from exc
            attempt += 1
            jitter = secrets.randbelow(31) / 1000.0
            await asyncio.sleep(base_backoff * (2**attempt) + jitter)
            continue
        except httpx.RequestError as exc:
            active_breaker.record_failure()
            raise ToolExecutionError(
                ToolError(
                    code="UPSTREAM_NETWORK_ERROR",
                    retryable=True,
                    source=source,
                    detail=str(exc),
                )
            ) from exc

        # Strictly block unsafe 3xx redirects before following.
        if 300 <= response.status_code < 400:
            location = response.headers.get("location", "")
            resolved = urljoin(url, location)
            assert_safe_url(resolved)
            raise ToolExecutionError(
                ToolError(
                    code="REDIRECT_BLOCKED",
                    retryable=False,
                    source=source,
                    detail=f"Unexpected redirect ({response.status_code}) to {resolved} was not followed.",
                )
            )

        if response.status_code in RETRYABLE_STATUS_CODES:
            if response.status_code != 429:
                active_breaker.record_failure()
            if attempt < max_retries and (
                response.status_code == 429 or active_breaker.allow_request()
            ):
                if response.status_code == 429:
                    delay = _parse_retry_after(response.headers.get("retry-after"))
                else:
                    delay = base_backoff * (2**attempt) + (secrets.randbelow(31) / 1000.0)
                attempt += 1
                await asyncio.sleep(delay)
                continue

            code = "RATE_LIMITED" if response.status_code == 429 else "UPSTREAM_UNAVAILABLE"
            raise ToolExecutionError(
                ToolError(
                    code=code,
                    retryable=True,
                    source=source,
                    detail=f"Upstream returned HTTP {response.status_code}.",
                )
            )

        if response.status_code >= 400:
            raise ToolExecutionError(
                ToolError(
                    code="UPSTREAM_HTTP_ERROR",
                    retryable=False,
                    source=source,
                    detail=f"Upstream returned HTTP {response.status_code}.",
                )
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ToolExecutionError(
                ToolError(
                    code="MALFORMED_UPSTREAM_JSON",
                    retryable=False,
                    source=source,
                    detail=f"Invalid JSON payload from upstream: {exc}",
                )
            ) from exc

        if not isinstance(payload, dict):
            raise ToolExecutionError(
                ToolError(
                    code="MALFORMED_UPSTREAM_JSON",
                    retryable=False,
                    source=source,
                    detail="Expected JSON object from upstream endpoint.",
                )
            )

        active_breaker.record_success()
        return payload
