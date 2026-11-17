"""HTTP fetching for the optional data modules: rate limited, cached in SQLite, retried.

Contract for every module built on this: **a module never raises into the pipeline.** Catch
:class:`FetchError` (and any other exception) at the module boundary, log a warning, store
nothing partial and return :func:`unavailable`. A missing API key disables the module with
one warning (:func:`require_key`).

Tests inject an ``httpx.Client`` built on ``httpx.MockTransport``, so no socket is opened.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ..config import Secrets
from ..redact import redact
from ..timeutil import iso, parse_iso, utcnow
from .ratelimit import RateLimiter

log = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


class FetchError(Exception):
    """A request failed for good (retries used up, or a non-retryable status).

    ``status`` is the HTTP status of the last answer, None when there was none (timeout, connection error)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def unavailable(reason: str) -> dict[str, Any]:
    """The section a module returns when it has no data. Never put partial data next to it."""
    return {"_status": "unavailable", "reason": reason}


_warned: set[tuple[str, str]] = set()


def require_key(secrets: Secrets, name: str, module: str) -> str | None:
    """The API key ``name`` from .env, or None after ONE warning per (module, key) per process."""
    key = secrets.get(name)
    if key is None and (module, name) not in _warned:
        _warned.add((module, name))
        log.warning("%s is disabled: %s is not set in .env", module, name)
    return key


class CachedHttp:
    """GET with a SQLite cache (``http_cache``), a rate limit and retries.

    Retries on timeouts, connection errors, 429 and 5xx with exponential backoff plus jitter
    (``backoff * 2**attempt``, plus up to ``backoff`` of random jitter), or the server's
    ``Retry-After`` when given. Waits are capped at ``max_wait`` so a hostile header cannot
    stall a decide job. Only 200 responses are cached. ``sleep``, ``clock`` and ``jitter``
    are injectable for tests.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        client: httpx.Client,
        limiter: RateLimiter,
        *,
        retries: int = 3,
        backoff: float = 1.0,
        max_wait: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = utcnow,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.conn, self.client, self.limiter = conn, client, limiter
        self.retries, self.backoff, self.max_wait = retries, backoff, max_wait
        self._sleep, self._clock, self._jitter = sleep, clock, jitter

    def get(
        self, url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, ttl: float,
        max_bytes: int | None = None, timeout: float | None = None,
    ) -> str:  # fmt: skip
        """Body of ``GET url`` from the cache if younger than ``ttl`` seconds, else fetched.

        ``ttl=0`` stores nothing. ``max_bytes`` fails a larger body (FetchError) while it is being
        read; ``timeout`` replaces the client's default for this request."""
        opts = {} if timeout is None else {"timeout": timeout}
        request = self.client.build_request("GET", url, params=params, headers=headers, **opts)
        key = hashlib.sha256(str(request.url).encode("utf-8")).hexdigest()  # headers (keys) are not part of it
        now = self._clock()
        row = self.conn.execute("SELECT body, expires_at FROM http_cache WHERE key = ?", (key,)).fetchone()
        if row is not None and parse_iso(row["expires_at"]) > now:
            return row["body"]

        response = self._send(request, max_bytes)
        if ttl > 0:
            self.conn.execute(
                "INSERT OR REPLACE INTO http_cache (key, url, fetched_at, status, body, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                (key, redact(str(request.url)), iso(now), response.status_code, response.text, iso(now + timedelta(seconds=ttl))),
            )
        return response.text

    def post(self, url: str, *, body: Any, headers: dict[str, str] | None = None, timeout: float | None = None) -> str:
        """Body of ``POST url`` with a JSON body: rate limited and retried like ``get``, never cached."""
        opts = {} if timeout is None else {"timeout": timeout}
        return self._send(self.client.build_request("POST", url, json=body, headers=headers, **opts)).text

    def get_json(self, url: str, **kwargs: Any) -> Any:
        try:
            return json.loads(self.get(url, **kwargs))
        except ValueError as exc:
            raise FetchError(f"invalid JSON from {redact(url)}") from exc

    def _send(self, request: httpx.Request, max_bytes: int | None = None) -> httpx.Response:
        where = redact(str(request.url))
        for attempt in range(self.retries + 1):
            wait = self.backoff * 2**attempt + self.backoff * self._jitter()
            try:
                self.limiter.acquire()
                response = self.client.send(request, stream=max_bytes is not None)
                if response.status_code == 200 and max_bytes is not None:
                    response = self._capped(response, max_bytes, where)
            except httpx.TransportError as exc:  # timeouts and connection errors
                problem, status = type(exc).__name__, None
            else:
                if response.status_code == 200:
                    return response
                response.close()  # a streamed body that is not read must still be released
                if response.status_code not in RETRY_STATUSES:
                    raise FetchError(f"GET {where}: HTTP {response.status_code}", response.status_code)
                problem, status = f"HTTP {response.status_code}", response.status_code
                wait = self._retry_after(response) or wait
            if attempt == self.retries:
                raise FetchError(f"GET {where}: {problem} after {attempt + 1} attempts", status)
            log.warning("GET %s: %s, retrying in %.1fs", where, problem, min(wait, self.max_wait))
            self._sleep(min(wait, self.max_wait))
        raise AssertionError("unreachable")

    @staticmethod
    def _capped(response: httpx.Response, max_bytes: int, where: str) -> httpx.Response:
        """Read a streamed body, failing as soon as it is over ``max_bytes``."""
        body = bytearray()
        try:
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > max_bytes:
                    raise FetchError(f"GET {where}: body over {max_bytes} bytes")
        finally:
            response.close()
        return httpx.Response(200, content=bytes(body), headers={"content-type": response.headers.get("content-type", "")})

    def _retry_after(self, response: httpx.Response) -> float | None:
        value = response.headers.get("Retry-After")
        if not value:
            return None
        try:
            return max(float(value), 0.0)
        except ValueError:
            try:
                return max((parsedate_to_datetime(value) - self._clock()).total_seconds(), 0.0)
            except (TypeError, ValueError):
                return None


# One limiter for the whole process, shared by every module: SEC asks for well under 10 requests
# a second and FRED allows 120 a minute, so 4 a second suits both.
_LIMITER = RateLimiter(4, 1.0)


def default_http(conn: sqlite3.Connection, transport: httpx.BaseTransport | None = None) -> CachedHttp:
    """The CachedHttp the jobs use. ``transport`` is for tests (``httpx.MockTransport``)."""
    return CachedHttp(conn, httpx.Client(timeout=30.0, transport=transport), _LIMITER)
