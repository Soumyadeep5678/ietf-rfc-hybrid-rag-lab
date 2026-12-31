"""Hardened ASGI security middleware: 64 KB streaming cap, CSP/HSTS, rate limit, request ID."""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config.logging import bind_request_id, clear_request_id

SECURITY_HEADERS: list[tuple[str, str]] = [
    (
        "Content-Security-Policy",
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
    ),
    ("Strict-Transport-Security", "max-age=63072000; includeSubDomains; preload"),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Permissions-Policy", "geolocation=(), microphone=(), camera=()"),
]


class BodySizeLimitMiddleware:
    """Streaming ASGI middleware aborting requests exceeding max_bytes (handles chunked encoding)."""

    def __init__(self, app: ASGIApp, max_bytes: int = 65536) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds {self.max_bytes} byte limit."},
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                pass

        chunks: list[bytes] = []
        received_bytes = 0
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received_bytes += len(body)
                if received_bytes > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": f"Streamed request body exceeds {self.max_bytes} byte limit."},
                    )
                    await response(scope, receive, send)
                    return
                if body:
                    chunks.append(body)
                more_body = bool(message.get("more_body", False))

        full_body = b"".join(chunks)
        body_replayed = False

        async def replay_receive() -> Message:
            nonlocal body_replayed
            if not body_replayed:
                body_replayed = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


class SecurityAndContextMiddleware:
    """Attach security headers, propagate X-Request-ID, and enforce strict CORS rejection."""

    def __init__(self, app: ASGIApp, allowed_origins: list[str]) -> None:
        self.app = app
        self.allowed_origins = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        raw_req_id = headers.get("x-request-id", "").strip()
        if raw_req_id and len(raw_req_id) <= 64 and raw_req_id.replace("-", "").isalnum():
            request_id = raw_req_id
        else:
            request_id = str(uuid.uuid4())

        bind_request_id(request_id)
        origin = headers.get("origin")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                mut = MutableHeaders(scope=message)
                mut["X-Request-ID"] = request_id
                for k, v in SECURITY_HEADERS:
                    mut[k] = v
                if origin and origin in self.allowed_origins:
                    mut["Access-Control-Allow-Origin"] = origin
                    mut["Vary"] = "Origin"
                elif "access-control-allow-origin" in mut:
                    del mut["access-control-allow-origin"]
            await send(message)

        try:
            # Handle CORS preflight explicitly against strict allowlist.
            if scope["method"] == "OPTIONS" and origin:
                if origin not in self.allowed_origins:
                    response = JSONResponse(
                        status_code=403,
                        content={"detail": "Origin not allowed by CORS policy."},
                    )
                    await response(scope, receive, send_with_headers)
                    return
                preflight_headers = {
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, X-Request-ID",
                    "Access-Control-Max-Age": "600",
                    "Vary": "Origin",
                }
                response = JSONResponse(status_code=204, content=None, headers=preflight_headers)
                await response(scope, receive, send_with_headers)
                return

            await self.app(scope, receive, send_with_headers)
        finally:
            clear_request_id()


class RateLimitMiddleware:
    """In-memory per-IP sliding-window rate limiter on /api/ routes."""

    def __init__(
        self,
        app: ASGIApp,
        rpm: int = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app = app
        self.rpm = rpm
        self.window = 60.0
        self.clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        self._hits.clear()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not path.startswith("/api/"):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_ip = str(client[0]) if client else "unknown"
        now = self.clock()
        bucket = self._hits[client_ip]
        while bucket and (now - bucket[0]) >= self.window:
            bucket.popleft()

        if len(bucket) >= self.rpm:
            retry_after = max(1, int(self.window - (now - bucket[0])))
            payload = json.dumps(
                {"detail": "Rate limit exceeded. Try again shortly.", "retry_after_s": retry_after}
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 429,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"retry-after", str(retry_after).encode("ascii")),
                        (b"content-length", str(len(payload)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": payload})
            return

        bucket.append(now)
        await self.app(scope, receive, send)


def create_rate_limiter_state() -> dict[str, Any]:
    return {"window_seconds": 60}
