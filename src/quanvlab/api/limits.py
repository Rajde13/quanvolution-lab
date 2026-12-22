"""Request limits: a per-client sliding window and a cap on body size."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from threading import Lock

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse


class RateLimiter:
    """At most ``limit`` requests per client in any ``window`` seconds. Kept in memory: one process, one server."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check(self, client: str) -> None:
        now = self.clock()
        with self._lock:
            if len(self._hits) > 1000:  # forget clients whose window has passed
                self._hits = {k: h for k, h in self._hits.items() if h[-1] > now - self.window}
            hits = self._hits.setdefault(client, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                wait = math.ceil(hits[0] + self.window - now)
                raise HTTPException(
                    429,
                    f"Too many requests. Try again in {wait} s.",
                    headers={"Retry-After": str(wait)},
                )
            hits.append(now)


def client_ip(request: Request, trusted_proxies: int) -> str:
    """The caller's address.

    Behind ``trusted_proxies`` proxies, each one appends the address it saw to ``X-Forwarded-For``, so only the
    last that many entries can be believed; anything further left may be made up by the caller.
    """
    if trusted_proxies > 0:
        header = ",".join(request.headers.getlist("x-forwarded-for"))
        hops = [h.strip() for h in header.split(",") if h.strip()]
        if len(hops) >= trusted_proxies:
            return hops[-trusted_proxies]
    return request.client.host if request.client else "unknown"


class BodySizeLimit:
    """ASGI middleware that refuses large bodies before they are read."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            length = dict(scope["headers"]).get(b"content-length", b"")
            if not length.isdigit():
                error = JSONResponse({"detail": "Content-Length is required."}, 411)
                return await error(scope, receive, send)
            if int(length) > self.max_bytes:
                error = JSONResponse({"detail": "Request body is too large."}, 413)
                return await error(scope, receive, send)
        await self.app(scope, receive, send)
