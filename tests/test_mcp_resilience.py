"""Offline chaos and SSRF resilience tests for the internal FastMCP server."""

from __future__ import annotations

import socket
from typing import Any

import httpx
import pytest
import respx

from mcp_server.auth import verify_internal_token
from mcp_server.resilience import (
    CircuitBreaker,
    ToolExecutionError,
    assert_safe_url,
    fetch_json_with_resilience,
)
from mcp_server.server import fetch_ietf_datatracker_doc


def _mock_public_dns(monkeypatch: pytest.MonkeyPatch, ip: str = "104.16.45.100") -> None:
    def fake_getaddrinfo(host: str, port: int, type: int = 0) -> list[Any]:  # noqa: A002
        del host, type
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


@pytest.mark.asyncio
@respx.mock
async def test_retry_after_429_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_public_dns(monkeypatch)
    url = "https://datatracker.ietf.org/doc/rfc9700/doc.json"
    route = respx.get(url).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0.01"}),
            httpx.Response(200, json={"name": "rfc9700", "title": "OAuth 2.0 Security BCP"}),
        ]
    )
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)
    async with httpx.AsyncClient(follow_redirects=False, timeout=5.0) as client:
        data = await fetch_json_with_resilience(
            url, client=client, breaker=breaker, max_retries=2, base_backoff=0.01
        )
    assert data["name"] == "rfc9700"
    assert route.call_count == 2
    assert breaker.state == "CLOSED"


@pytest.mark.asyncio
@respx.mock
async def test_sustained_503_trips_three_strike_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    url = "https://datatracker.ietf.org/doc/rfc6749/doc.json"
    route = respx.get(url).mock(return_value=httpx.Response(503))
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout=60.0)

    async with httpx.AsyncClient(follow_redirects=False, timeout=5.0) as client:
        with pytest.raises(ToolExecutionError) as exc_info:
            await fetch_json_with_resilience(
                url, client=client, breaker=breaker, max_retries=4, base_backoff=0.01
            )
        assert exc_info.value.error.code == "UPSTREAM_UNAVAILABLE"
        assert breaker.state == "OPEN"
        assert route.call_count == 3

        # Next call fast-fails without hitting upstream.
        with pytest.raises(ToolExecutionError) as exc_open:
            await fetch_json_with_resilience(url, client=client, breaker=breaker)
        assert exc_open.value.error.code == "CIRCUIT_OPEN"
        assert route.call_count == 3


@pytest.mark.asyncio
@respx.mock
async def test_timeout_returns_typed_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_public_dns(monkeypatch)
    url = "https://datatracker.ietf.org/doc/rfc8252/doc.json"
    respx.get(url).mock(side_effect=httpx.ReadTimeout("simulated 6s timeout"))
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)

    async with httpx.AsyncClient(follow_redirects=False, timeout=5.0) as client:
        with pytest.raises(ToolExecutionError) as exc_info:
            await fetch_json_with_resilience(url, client=client, breaker=breaker, max_retries=0)
    assert exc_info.value.error.code == "UPSTREAM_TIMEOUT"
    assert exc_info.value.error.retryable is True


@pytest.mark.asyncio
@respx.mock
async def test_malformed_json_returns_non_retryable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    url = "https://datatracker.ietf.org/doc/rfc7636/doc.json"
    respx.get(url).mock(return_value=httpx.Response(200, text="{not valid json"))
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)

    async with httpx.AsyncClient(follow_redirects=False, timeout=5.0) as client:
        with pytest.raises(ToolExecutionError) as exc_info:
            await fetch_json_with_resilience(url, client=client, breaker=breaker)
    assert exc_info.value.error.code == "MALFORMED_UPSTREAM_JSON"
    assert exc_info.value.error.retryable is False


@pytest.mark.asyncio
@respx.mock
async def test_redirect_302_to_metadata_endpoint_blocked_as_ssrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    url = "https://datatracker.ietf.org/doc/rfc6750/doc.json"
    respx.get(url).mock(
        return_value=httpx.Response(
            302,
            headers={"Location": "http://169.254.169.254/computeMetadata/v1/"},
        )
    )
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)

    async with httpx.AsyncClient(follow_redirects=False, timeout=5.0) as client:
        with pytest.raises(ToolExecutionError) as exc_info:
            await fetch_json_with_resilience(url, client=client, breaker=breaker)
    assert exc_info.value.error.code == "SSRF_BLOCKED"
    assert exc_info.value.error.retryable is False


def test_assert_safe_url_blocks_private_dns_and_bad_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ToolExecutionError) as exc_host:
        assert_safe_url("https://evil.example.org/doc.json")
    assert exc_host.value.error.code == "SSRF_BLOCKED"

    _mock_public_dns(monkeypatch, ip="169.254.169.254")
    with pytest.raises(ToolExecutionError) as exc_meta:
        assert_safe_url("https://datatracker.ietf.org/doc/rfc6749/doc.json")
    assert exc_meta.value.error.code == "SSRF_BLOCKED"

    _mock_public_dns(monkeypatch, ip="127.0.0.1")
    with pytest.raises(ToolExecutionError) as exc_loop:
        assert_safe_url("https://www.rfc-editor.org/rfc/rfc6749.json")
    assert exc_loop.value.error.code == "SSRF_BLOCKED"


@pytest.mark.asyncio
async def test_fetch_ietf_validates_rfc_number_bounds() -> None:
    with pytest.raises(ToolExecutionError) as exc_info:
        await fetch_ietf_datatracker_doc(0)
    assert exc_info.value.error.code == "INVALID_RFC_NUMBER"

    with pytest.raises(ToolExecutionError) as exc_hi:
        await fetch_ietf_datatracker_doc(100000)
    assert exc_hi.value.error.code == "INVALID_RFC_NUMBER"


def test_internal_mcp_token_constant_time_check() -> None:
    assert verify_internal_token("internal-dev-mcp-token") is True
    assert verify_internal_token("wrong-token") is False
    assert verify_internal_token("") is False
