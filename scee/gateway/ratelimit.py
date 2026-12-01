"""Gateway middleware: request IDs, access logging, rate limiting, API version."""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..infrastructure.logging import get_logger

log = get_logger("scee.gateway")


class SlidingWindowRateLimiter:
    """Per-identity sliding window counter."""

    def __init__(self, limit_per_minute: int) -> None:
        self.limit = max(1, limit_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, identity: str) -> tuple[bool, int, float]:
        """Return (allowed, remaining, retry_after_seconds)."""
        now = time.time()
        window_start = now - 60.0
        with self._lock:
            hits = self._hits[identity]
            while hits and hits[0] < window_start:
                hits.popleft()
            if len(hits) >= self.limit:
                retry_after = max(0.0, 60.0 - (now - hits[0]))
                return False, 0, retry_after
            hits.append(now)
            return True, self.limit - len(hits), 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Throttles API traffic. Static assets and health checks are exempt."""

    EXEMPT_PREFIXES = ("/static", "/health", "/docs", "/openapi.json", "/redoc")

    def __init__(self, app, limit_per_minute: int = 240) -> None:
        super().__init__(app)
        self.limiter = SlidingWindowRateLimiter(limit_per_minute)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if path.startswith(self.EXEMPT_PREFIXES):
            return await call_next(request)

        identity = request.headers.get("authorization") or (
            request.client.host if request.client else "anonymous"
        )
        allowed, remaining, retry_after = self.limiter.check(identity[-64:])
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Slow down and retry shortly.",
                    "retry_after_seconds": round(retry_after, 1),
                },
                headers={"Retry-After": str(int(retry_after) + 1)},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.limiter.limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id, times the request and stamps the API version."""

    def __init__(self, app, api_version: str = "v1") -> None:
        super().__init__(app)
        self.api_version = api_version

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()

        response = await call_next(request)

        duration_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-API-Version"] = self.api_version
        response.headers["X-Response-Time-ms"] = f"{duration_ms:.1f}"
        if duration_ms > 750:
            log.warning("slow request %s %s %.0fms", request.method, request.url.path, duration_ms)
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Baseline hardening headers for the browser-facing presentation layer."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'",
        )
        return response
