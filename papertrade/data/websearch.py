"""Search engines for the web-search research step (flag ``enable_web_search``).

A :class:`SearchProvider` turns a query into a few results. The research step itself (the model's plan,
the limits, the budget, the prompt text) is :mod:`papertrade.research`. Calls go through
:class:`CachedHttp` with no cache, so they are rate limited and retried; the API key travels in a
header only and is never part of a URL, a stored request or a log line.

Response shapes below are written from the providers' public documentation and were not run against
the live services (see README, "Not verified against live services").
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..config import Secrets, WebSearchConfig
from ..redact import redact
from .http import CachedHttp, FetchError, require_key

TAVILY_URL = "https://api.tavily.com/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
KEY_NAMES = {"tavily": Secrets.TAVILY_API_KEY, "brave": Secrets.BRAVE_API_KEY}


class SearchError(Exception):
    """A search failed (network, HTTP status, unusable body). The research step records it and goes on."""


@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str
    content: str  # the engine's text for the page: a snippet or an extract; may be short or empty
    published_at: str | None = None


class SearchProvider(ABC):
    name = ""

    @abstractmethod
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """At most ``max_results`` results, best first. Raises :class:`SearchError`."""


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


class TavilySearch(SearchProvider):
    """POST https://api.tavily.com/search, ``Authorization: Bearer <key>``."""

    name = "tavily"

    def __init__(self, http: CachedHttp, key: str, timeout: float = 15.0) -> None:
        self._http, self._key, self._timeout = http, key, timeout

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        body = {"query": query, "max_results": max_results, "search_depth": "basic", "topic": "news", "include_answer": False}
        try:
            data = json.loads(self._http.post(TAVILY_URL, body=body, headers={"Authorization": f"Bearer {self._key}"}, timeout=self._timeout))
            return [
                SearchResult(r["url"], _text(r.get("title")), _text(r.get("content")), _text(r.get("published_date")) or None)
                for r in data["results"][:max_results] if isinstance(r.get("url"), str)
            ]  # fmt: skip
        except (FetchError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SearchError(redact(f"tavily: {type(exc).__name__}: {exc}")) from exc


class BraveSearch(SearchProvider):
    """GET https://api.search.brave.com/res/v1/web/search, ``X-Subscription-Token: <key>``."""

    name = "brave"

    def __init__(self, http: CachedHttp, key: str, timeout: float = 15.0) -> None:
        self._http, self._key, self._timeout = http, key, timeout

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            data = self._http.get_json(
                BRAVE_URL, params={"q": query, "count": max_results}, ttl=0, timeout=self._timeout,
                headers={"X-Subscription-Token": self._key, "Accept": "application/json"},
            )  # fmt: skip
            return [
                SearchResult(r["url"], _text(r.get("title")), _text(r.get("description")), _text(r.get("page_age")) or None)
                for r in data["web"]["results"][:max_results] if isinstance(r.get("url"), str)
            ]  # fmt: skip
        except (FetchError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SearchError(redact(f"brave: {type(exc).__name__}: {exc}")) from exc


def build_search_provider(cfg: WebSearchConfig, secrets: Secrets | None, http: CachedHttp | None) -> tuple[SearchProvider | None, str | None]:
    """(provider, None), or (None, reason) when search cannot run. A missing key logs ONE warning."""
    if http is None or secrets is None:
        return None, "no HTTP client or secrets available"
    key = require_key(secrets, KEY_NAMES[cfg.provider], "web_search")
    if key is None:
        return None, f"{KEY_NAMES[cfg.provider]} is not set"
    return {"tavily": TavilySearch, "brave": BraveSearch}[cfg.provider](http, key, cfg.timeout_seconds), None
