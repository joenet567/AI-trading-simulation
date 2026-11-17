"""The web-search research step (flag ``enable_web_search``), run by LLM strategies before the decision call.

1. The model gets a small summary of the snapshot and proposes search queries (JSON, validated; one
   retry; an unusable plan means no research, never a hold).
2. Code runs the queries through a :class:`SearchProvider` inside hard limits: at most ``max_queries``
   queries (a longer plan is cut to its first ones), ``results_per_query`` results each, a character cap
   per result and in total, the section token cap (lowest-ranked results dropped first) and a daily USD
   budget summed over the ``searches`` table (a query that would exceed it is skipped, status 'budget').
3. Every result is cleaned and wrapped as untrusted content. The assembled text goes into the decision
   prompt; it is NOT part of the snapshot (the snapshot hash is pre-decision data) and is stored in
   ``searches`` and in the stored request.

Search returns today's web, so it is live only: in a dry run (``meta.mode = 'dry_run'``) the step raises
:class:`WebSearchNotLive`. Replay never searches: it serves the stored rows (:class:`StoredSearch`).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from .config import Secrets, Settings, WebSearchConfig, WebSearchNotLive
from .data import article_text
from .data.budget import Section, fit_extras
from .data.calendar import _is_dry_run
from .data.http import CachedHttp, unavailable
from .data.ratelimit import RateLimiter
from .data.untrusted import UNTRUSTED_NOTICE, strip_html, wrap_untrusted
from .data.websearch import SearchError, SearchProvider, SearchResult, build_search_provider
from .features import Snapshot
from .llm.prompts import Prompt, snapshot_view
from .llm.providers import LLMError
from .llm.schemas import OutputError, extract_json
from .redact import redact
from .timeutil import iso, utcnow

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # the first call plus one retry, as for the decision
PREVIOUS_RESPONSE_LIMIT = 4000  # characters of a rejected reply echoed back on the retry
MAX_QUERY_CHARS = 200
HEADER = "Web search research (results of the queries you proposed, retrieved just before this decision). " + UNTRUSTED_NOTICE


class ReplayError(RuntimeError):
    """A replay asked for something that was not stored (a query nobody ran). Never swallowed."""


@dataclass
class SearchRecord:
    """One row of the ``searches`` table: a research plan attempt, or one query."""

    kind: str  # 'plan' | 'query'
    request: dict[str, Any]
    created_at: str
    query: str | None = None
    response: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)  # {url, title, source, published_at, text}
    status: str = "ok"  # 'ok' | 'error' | 'budget' | 'invalid'
    error: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None


# --------------------------------------------------------------------------- the plan


class _Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[str]

    @field_validator("queries")
    @classmethod
    def _each(cls, value: list[str]) -> list[str]:
        for query in value:
            if not query.strip():
                raise ValueError("a query is empty")
            if len(query) > MAX_QUERY_CHARS:
                raise ValueError(f"a query is longer than {MAX_QUERY_CHARS} characters")
            if not all(ch.isprintable() for ch in query):  # newlines, tabs and other control characters
                raise ValueError("a query must be one line of plain text")
        return value


def plan_json_schema(max_queries: int) -> dict[str, Any]:
    return {
        "title": "research_plan", "type": "object", "additionalProperties": False, "required": ["queries"],
        "properties": {"queries": {"type": "array", "maxItems": max_queries, "items": {"type": "string", "maxLength": MAX_QUERY_CHARS}}},
    }  # fmt: skip


def parse_plan(text: str, max_queries: int) -> list[str]:
    """The queries of a reply: validated, stripped, without duplicates, cut to the first ``max_queries``."""
    try:
        plan = _Plan.model_validate(extract_json(text))
    except ValidationError as exc:
        raise OutputError("; ".join(f"{'.'.join(map(str, e['loc'])) or '(top level)'}: {e['msg']}" for e in exc.errors()[:8])) from exc
    return list(dict.fromkeys(q.strip() for q in plan.queries))[:max_queries]


def research_view(snapshot: Snapshot) -> str:
    """The small summary the research prompt gets: held tickers, short returns and headlines."""
    view = snapshot_view(snapshot)
    keep = ("ret_1d_pct", "ret_5d_pct", "headlines")
    small = {
        "trading_date": view["trading_date"], "universe": view["universe"], "held": sorted(view["portfolio"]["weights"]),
        "market": {k: v for k, v in view["market"].items() if k in keep},
        "tickers": {s: {k: v for k, v in t.items() if k in keep} for s, t in view["tickers"].items()},
    }  # fmt: skip
    return json.dumps(small, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------- text helpers


def clean(raw: str, limit: int) -> str:
    """Plain text of ``raw``, at most ``limit`` characters, that cleaning again leaves unchanged
    (so a stored result renders exactly like the live one)."""
    text = raw or ""
    for _ in range(10):
        again = strip_html(text)[:limit].rstrip()
        if again == text:
            break
        text = again
    return text


def render_unavailable(reason: str) -> str:
    return f"{HEADER}\n{json.dumps(unavailable(reason), separators=(',', ':'))}"


# --------------------------------------------------------------------------- replay stand-in


class StoredSearch(SearchProvider):
    """Stands in for a search engine on replay: serves the rows stored with the decision, never searches."""

    name = "stored"

    def __init__(self, rows: list[sqlite3.Row] | list[dict[str, Any]]) -> None:
        self._rows = {r["query"]: r for r in rows if r["kind"] == "query"}

    def _row(self, query: str) -> Any:
        if query not in self._rows:
            raise ReplayError(f"replay: the strategy ran the query {query!r}, which was not stored with this decision")
        return self._rows[query]

    def status(self, query: str) -> str:
        return self._row(query)["status"]

    def at(self, query: str) -> str:
        return self._row(query)["created_at"]

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        row = self._row(query)
        if row["status"] != "ok":
            raise SearchError(row["error"] or "stored search error")
        return [SearchResult(r["url"], r["title"], r["text"], r["published_at"]) for r in json.loads(row["results"] or "[]")]


# --------------------------------------------------------------------------- the step


@dataclass
class ResearchStep:
    prompt: Prompt  # the research prompt (research_v1)
    cfg: WebSearchConfig
    token_cap: int  # extras.token_caps.web_search
    search: SearchProvider | None = None
    skip_reason: str | None = None  # why search cannot run (e.g. a missing key)
    conn: sqlite3.Connection | None = None  # for the budget and the dry-run guard; None on replay
    fetch: Callable[[str], str | None] | None = None  # page text for thin results; None on replay
    plan_provider: Any = None  # replay: answers the plan from the stored rows (even with --call-llm)
    clock: Callable[[], datetime] = utcnow

    def describe(self) -> dict[str, Any]:
        """Stored with the decision so a replay rebuilds the step with the limits that were in force."""
        return {"prompt": self.prompt.version, "prompt_hash": self.prompt.sha256, "token_cap": self.token_cap, "config": self.cfg.model_dump()}

    @classmethod
    def for_replay(cls, prompt: Prompt, cfg: WebSearchConfig, token_cap: int, rows: list[Any], plan_provider: Any) -> ResearchStep:
        skipped = next((r["error"] for r in rows if r["kind"] == "plan" and r["request"] == "{}"), None)
        return cls(prompt, cfg, token_cap, search=StoredSearch(rows), skip_reason=skipped, plan_provider=plan_provider)

    def bind(self, conn: sqlite3.Connection, settings: Settings, secrets: Secrets | None, http: CachedHttp | None) -> None:
        """Called by the decide job: the database, and the search engine and page fetcher built from .env."""
        self.conn = conn
        if self.search is None and self.skip_reason is None:
            self.search, self.skip_reason = build_search_provider(self.cfg, secrets, http)
        if self.fetch is None and http is not None:
            limiter, robots = RateLimiter(1, 1.0 / settings.extras.article_text.calls_per_second), {}
            page_cfg = settings.extras.article_text
            self.fetch = lambda url: article_text._fetch_page(http, page_cfg, url, limiter, robots)

    # ---- running

    def run(self, snapshot: Snapshot, provider: Any, trace: Any) -> str:
        """The research text for the decision prompt. Records every call in ``trace.searches``.

        Raises :class:`WebSearchNotLive` in a dry run; everything else that goes wrong gives an
        'unavailable' text, never a hold."""
        if self.conn is not None and _is_dry_run(self.conn):
            raise WebSearchNotLive(
                "web search must not run in a dry run or backtest (it returns today's web, which is information "
                "from after a past decision date): switch enable_web_search off for dry runs"
            )
        reason = self.skip_reason or (None if self.search is not None else "no search provider is set up")
        if reason:
            trace.searches.append(SearchRecord("plan", {}, self._stamp(None), status="error", error=reason))
            return render_unavailable(reason)
        queries = self._plan(snapshot, self.plan_provider or provider, trace)
        if queries is None:
            return render_unavailable("the research plan was not usable")
        if not queries:
            return render_unavailable("the model asked for no searches")

        spent = self._spent(snapshot.trading_date) + sum(r.cost_usd or 0.0 for r in trace.searches)
        records = []
        for query in queries:
            record = SearchRecord(
                "query", {"provider": self.search.name, "params": {"query": query, "max_results": self.cfg.results_per_query}},
                self._stamp(query), query=query,
            )  # fmt: skip
            records.append(record)
            trace.searches.append(record)
            if self._over_budget(query, spent):
                record.status, record.error = "budget", f"the daily budget of ${self.cfg.daily_budget_usd:.2f} would be exceeded"
                continue
            try:
                found = self.search.search(query, self.cfg.results_per_query)[: self.cfg.results_per_query]
            except SearchError as exc:
                record.status, record.error = "error", redact(str(exc))[:500]
                continue
            record.cost_usd = self.cfg.cost_per_query_usd
            spent += record.cost_usd
            record.results = [r for r in (self._result(f) for f in found) if r["text"]]
        return self._assemble(records)

    def _stamp(self, query: str | None) -> str:
        return self.search.at(query) if isinstance(self.search, StoredSearch) and query else iso(self.clock())

    def _spent(self, day: date) -> float:
        if self.conn is None:
            return 0.0
        row = self.conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM searches WHERE trading_date = ?", (day.isoformat(),)).fetchone()
        return float(row[0])

    def _over_budget(self, query: str, spent: float) -> bool:
        if isinstance(self.search, StoredSearch):  # replay repeats what happened then
            return self.search.status(query) == "budget"
        return spent + self.cfg.cost_per_query_usd > self.cfg.daily_budget_usd + 1e-9

    def _plan(self, snapshot: Snapshot, provider: Any, trace: Any) -> list[str] | None:
        """The model's queries, or None when it gave no usable plan after the retry."""
        cfg = self.cfg
        prompt = replace(self.prompt, user_template=self.prompt.user_template.replace("{{max_queries}}", str(cfg.max_queries)))
        schema = plan_json_schema(cfg.max_queries)
        first_user = user = prompt.render_user(research_view(snapshot))
        for _ in range(MAX_ATTEMPTS):
            record = SearchRecord(
                "plan", {"system": prompt.system, "user": user, "json_schema": schema, "model": provider.model,
                         "temperature": provider.temperature, "max_tokens": provider.max_tokens},
                iso(self.clock()),
            )  # fmt: skip
            trace.searches.append(record)
            try:
                response = provider.complete(prompt.system, user, schema)
            except LLMError as exc:
                record.status, record.error = "error", redact(str(exc))[:2000]
                user = first_user
                continue
            record.response, record.tokens_in, record.tokens_out, record.cost_usd = (
                response.text, response.tokens_in, response.tokens_out, response.cost_usd,
            )  # fmt: skip
            try:
                return parse_plan(response.text, cfg.max_queries)
            except OutputError as exc:
                record.status, record.error = "invalid", str(exc)[:2000]
                user = prompt.render_retry(first_user, response.text[:PREVIOUS_RESPONSE_LIMIT], record.error)
        return None

    def _result(self, found: SearchResult) -> dict[str, Any]:
        text = found.content
        if self.fetch is not None and len(strip_html(text)) < self.cfg.min_content_chars:
            text = self.fetch(found.url) or text  # a thin snippet: read the page itself (SSRF guard, robots)
        return {
            "url": found.url, "title": clean(found.title, MAX_QUERY_CHARS), "source": urlsplit(found.url).hostname or "",
            "published_at": found.published_at, "text": clean(text, self.cfg.max_chars_per_result),
        }  # fmt: skip

    def _assemble(self, records: list[SearchRecord]) -> str:
        """Results in rank order (every query's best, then every second best, ...), each wrapped as untrusted
        content, cut to the total character cap and then to the token cap, lowest-ranked first."""
        cfg, items, used = self.cfg, [], 0
        for rank in range(cfg.results_per_query):
            for record in records:
                if record.status != "ok" or rank >= len(record.results):
                    continue
                r = record.results[rank]
                body = (f"{r['title']}: {r['text']}" if r["title"] else r["text"])[: max(cfg.max_chars_total - used, 0)]
                if not body:
                    continue
                used += len(body)
                item = {"query": record.query, "source": r["source"], "time": record.created_at,
                        "text": wrap_untrusted(body, r["source"], record.created_at)}  # fmt: skip
                if r["published_at"]:
                    item["published_at"] = r["published_at"]
                items.append((("results", str(len(items) + 1)), item))
        if not items:
            return render_unavailable("no results")
        status = "ok" if all(r.status == "ok" for r in records) else "partial"
        section = fit_extras([Section("web_search", items, status=status)], {"web_search": self.token_cap}, self.token_cap)["web_search"]
        if "results" not in section:
            return render_unavailable("the results did not fit the token cap")
        return f"{HEADER}\n{json.dumps(section, separators=(',', ':'), ensure_ascii=False)}"
