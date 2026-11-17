"""Earnings and market-event calendar (flag ``include_calendar``, section ``calendar``).

Decisions on when a datum becomes visible (``available_at``; the builder reads only rows with
``available_at < data_cutoff``):

* D1 scheduled (future) earnings dates: ``available_at = fetched_at``, the moment we first saw
  them, and only live. The refresher stores a new row only when the date or the time of day
  changed, so a rescheduled date coexists as a newer row and the newest visible set wins.
  Past scheduled dates cannot be rebuilt without lookahead, so a dry run or backtest skips
  these fetches (``meta.mode = 'dry_run'``) and ``next_earnings`` is ``unavailable`` unless a
  row seen before the cutoff exists. A next date is never inferred from last year's date. A
  date first seen during a decide job is used from the NEXT decide on (strict ``<``).
* D2 reported results (actual and estimate EPS): report date + 1 day 00:00 UTC, the
  conservative choice for BMO and AMC alike. Finnhub rows are stored only for report dates
  before today, and only once the actual is known, so a late actual can still be added.
* D3 8-K Item 2.02 filings (EDGAR, date only, ``when`` unknown, no surprise): filing date + 1
  day 00:00 UTC, as for fundamentals. Used for the last earnings date and the reaction when
  Finnhub has no history for the ticker, or no key is set.
* D4 the 1-day reaction is computed when the section is built from the stored daily bars
  (adjusted, so splits do not matter) whose ``available_at < cutoff``; nothing is stored.
  BMO: close(report day) / close(previous session) - 1. AMC and unknown: close(next session) /
  close(report day) - 1 (for "unknown" this understates a report made before the open).
* D5 scheduled market events (FOMC, CPI, NFP, GDP, PCE): static list from config and FRED rows
  backfilled or fetched in a dry run are known ``schedule_lead_days`` before their date (the
  agencies publish months ahead). Live FRED rows for dates not yet reached use ``fetched_at``.
  The first row seen for an (event, date) wins; a date that is later moved leaves the old row.
* D6 history comes from Finnhub's ``calendar/earnings`` over the past 400 days, which carries
  the report date, the hour and both EPS values. ``stock/earnings`` is not used: it is keyed
  by fiscal period end, not by report date.

Section items, highest priority first: per ticker ``next_earnings`` and
``earnings_within_n_days``; ``market_events``; per ticker ``last_earnings`` (date, days_since,
eps_surprise_pct); per ticker ``last_reaction_1d_pct``; funds: ``{"_status": "n/a", "reason": "etf"}``.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Protocol

from ..config import CalendarConfig, Secrets, Settings, SnapshotFlags
from ..db import transaction
from ..redact import redact
from ..timeutil import day_start_utc, iso, ny_date, utcnow
from . import fundamentals
from .budget import Section
from .http import CachedHttp, require_key, unavailable
from .ingest import DAILY
from .ratelimit import RateLimiter

log = logging.getLogger(__name__)

FINNHUB_URL = "https://finnhub.io/api/v1/calendar/earnings"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FRED_DATES_URL = "https://api.stlouisfed.org/fred/release/dates"
FRED_RELEASES = {"CPI": 10, "NFP": 50, "GDP": 53, "PCE": 54}  # FOMC is not a FRED release: always the static list
HISTORY_DAYS = 400
UPCOMING_DAYS = 30
MAX_BAR_GAP = 5  # calendar days: a weekend plus a holiday; a larger gap means a missing bar
# Finnhub's free tier allows 60 calls a minute; stay under it (on top of the shared limiter).
_FINNHUB_LIMITER = RateLimiter(50, 60.0)

COLS = "(symbol, event_date, when_, source, eps_actual, eps_estimate, status, available_at, fetched_at)"


# ------------------------------------------------------------------ sources


@dataclass(frozen=True)
class EarningsEvent:
    symbol: str
    date: date
    when: str  # "BMO" | "AMC" | "unknown"


@dataclass(frozen=True)
class EarningsResult:
    symbol: str
    date: date
    when: str
    eps_actual: float | None
    eps_estimate: float | None


class EarningsSource(Protocol):
    """Where earnings dates come from; ``extras.calendar.source`` picks the implementation."""

    def upcoming(self, symbols: Sequence[str], start: date, end: date) -> list[EarningsEvent]:
        """Scheduled reports in ``[start, end]``. A symbol that fails is skipped (logged)."""

    def history(self, symbol: str) -> list[EarningsResult]:
        """Past reports with their EPS. Raises on failure."""


class FinnhubSource:
    """Finnhub ``calendar/earnings``; the key goes in a header so it is never in a URL."""

    def __init__(self, http: CachedHttp, key: str, today: date, ttl: float, limiter: RateLimiter | None = None) -> None:
        self.http, self.key, self.today, self.ttl = http, key, today, ttl
        self.limiter = limiter or _FINNHUB_LIMITER

    def _calendar(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        self.limiter.acquire()
        params = {"from": start.isoformat(), "to": end.isoformat(), "symbol": symbol}
        data = self.http.get_json(FINNHUB_URL, params=params, headers={"X-Finnhub-Token": self.key}, ttl=self.ttl)
        return [r for r in data.get("earningsCalendar") or [] if r.get("date")]

    @staticmethod
    def _when(row: Mapping[str, Any]) -> str:
        return {"bmo": "BMO", "amc": "AMC"}.get(str(row.get("hour") or "").lower(), "unknown")  # dmh = during market hours

    def upcoming(self, symbols: Sequence[str], start: date, end: date) -> list[EarningsEvent]:
        out = []
        for symbol in symbols:
            try:
                rows = self._calendar(symbol, start, end)
            except Exception as exc:  # one bad ticker must not stop the others
                log.warning("calendar: %s upcoming: %s", symbol, redact(f"{type(exc).__name__}: {exc}"))
                continue
            out += [EarningsEvent(symbol, date.fromisoformat(r["date"]), self._when(r)) for r in rows]
        return out

    def history(self, symbol: str) -> list[EarningsResult]:
        rows = self._calendar(symbol, self.today - timedelta(days=HISTORY_DAYS), self.today)
        num = lambda v: None if v is None else float(v)  # noqa: E731
        return [
            EarningsResult(symbol, date.fromisoformat(r["date"]), self._when(r), num(r.get("epsActual")), num(r.get("epsEstimate")))
            for r in rows
        ]  # fmt: skip


# ------------------------------------------------------------------ refresh


def _is_dry_run(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT value FROM meta WHERE key = 'mode'").fetchone()
    return row is not None and row["value"] == "dry_run"


def _insert(conn: sqlite3.Connection, table: str, rows: list[tuple[Any, ...]]) -> None:
    if rows:
        marks = ",".join("?" * len(rows[0]))
        with transaction(conn):
            conn.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({marks})", rows)


def _store_scheduled(conn: sqlite3.Connection, symbol: str, events: list[EarningsEvent], fetched: str) -> None:
    """A new set of rows (available_at = now) only when the dates or hours differ from the newest set."""
    known = {
        (r["event_date"], r["when_"])
        for r in conn.execute(
            "SELECT event_date, when_ FROM earnings_events WHERE symbol = ? AND status = 'scheduled' AND available_at = "
            "(SELECT MAX(available_at) FROM earnings_events WHERE symbol = ? AND status = 'scheduled')",
            (symbol, symbol),
        )
    }  # fmt: skip
    new = {(e.date.isoformat(), e.when) for e in events}
    if new != known:
        _insert(conn, "earnings_events", [(symbol, d, w, "finnhub", None, None, "scheduled", fetched, fetched) for d, w in sorted(new)])


def _refresh_finnhub(conn: sqlite3.Connection, src: FinnhubSource, stocks: list[str], now: datetime, live: bool) -> None:
    fetched = iso(now)
    if live:
        start = ny_date(now)
        events = src.upcoming(stocks, start, start + timedelta(days=UPCOMING_DAYS))
        for symbol in stocks:
            if mine := [e for e in events if e.symbol == symbol]:
                _store_scheduled(conn, symbol, mine, fetched)
    for symbol in stocks:
        try:
            results = src.history(symbol)
        except Exception as exc:
            log.warning("calendar: %s history: %s", symbol, redact(f"{type(exc).__name__}: {exc}"))
            continue
        _insert(conn, "earnings_events", [
            (symbol, r.date.isoformat(), r.when, "finnhub", r.eps_actual, r.eps_estimate, "reported", day_start_utc(r.date.isoformat(), 1), fetched)
            for r in results if r.date < src.today and r.eps_actual is not None
        ])  # fmt: skip


def _refresh_edgar(conn: sqlite3.Connection, http: CachedHttp, ua: str, stocks: list[str], now: datetime, ttl: float) -> None:
    try:
        ciks = fundamentals._cik_map(http, ua)
    except Exception as exc:
        log.warning("calendar: SEC ticker list unavailable: %s", redact(str(exc)))
        return
    for symbol in stocks:
        cik = ciks.get(symbol.replace(".", "-"))
        if cik is None:
            continue
        try:
            recent = http.get_json(SUBMISSIONS_URL.format(cik=cik), headers={"User-Agent": ua}, ttl=ttl)["filings"]["recent"]
            rows = [
                (symbol, filed, "unknown", "edgar", None, None, "reported", day_start_utc(filed, 1), iso(now))
                for form, filed, items in zip(recent["form"], recent["filingDate"], recent.get("items", []), strict=False)
                if form == "8-K" and "2.02" in items.split(",")
            ]  # fmt: skip
        except Exception as exc:
            log.warning("calendar: %s 8-K list: %s", symbol, redact(f"{type(exc).__name__}: {exc}"))
            continue
        _insert(conn, "earnings_events", rows)


def _refresh_market(
    conn: sqlite3.Connection, http: CachedHttp | None, secrets: Secrets | None, cal: CalendarConfig, now: datetime, live: bool
) -> None:
    fetched, lead, fred = iso(now), cal.schedule_lead_days, cal.market_events == "fred"
    rows = [
        (e.event, e.date.isoformat(), "static", day_start_utc(e.date.isoformat(), -lead), fetched)
        for e in cal.static_events if not fred or e.event == "FOMC"
    ]  # fmt: skip
    key = require_key(secrets, Secrets.FRED_API_KEY, "calendar") if fred and secrets is not None else None
    if key and http is not None:
        today = ny_date(now)
        for event, release in FRED_RELEASES.items():
            params = {
                "release_id": release, "api_key": key, "file_type": "json", "sort_order": "asc",
                "realtime_start": today.isoformat(), "realtime_end": "9999-12-31", "include_release_dates_with_no_data": "true",
            }  # fmt: skip
            try:
                data = http.get_json(FRED_DATES_URL, params=params, ttl=cal.refresh_hours * 3600)
                for r in data["release_dates"]:
                    day = r["date"]
                    if today.isoformat() <= day <= (today + timedelta(days=UPCOMING_DAYS * 2)).isoformat():
                        known = fetched if live else day_start_utc(day, -lead)  # D5
                        rows.append((event, day, "fred", known, fetched))
            except Exception as exc:
                log.warning("calendar: FRED %s dates: %s", event, redact(f"{type(exc).__name__}: {exc}"))
    _insert(conn, "macro_events", rows)


def refresh(conn: sqlite3.Connection, settings: Settings, secrets: Secrets | None, http: CachedHttp | None, now: datetime) -> None:
    cfg = settings.extras
    cal, live = cfg.calendar, not _is_dry_run(conn)
    _refresh_market(conn, http, secrets, cal, now, live)  # the static list needs no network
    if http is None:
        return
    stocks = [s for s in settings.data_symbols if s not in cfg.etf_symbols]
    ttl = cal.refresh_hours * 3600  # the http cache keeps each ticker to one call per refresh_hours
    key = require_key(secrets, Secrets.FINNHUB_API_KEY, "calendar") if secrets is not None else None
    if key:  # no key: Finnhub is off and only the 8-K dates below remain
        _refresh_finnhub(conn, FinnhubSource(http, key, ny_date(utcnow()), ttl), stocks, now, live)
    _refresh_edgar(conn, http, cfg.sec_user_agent, stocks, now, ttl)


# ------------------------------------------------------------------ point-in-time read


def _next(conn: sqlite3.Connection, symbol: str, cutoff: datetime, today: date) -> tuple[str, str] | None:
    """(date, when) of the next report: the earliest upcoming date of the newest visible set."""
    rows = conn.execute(
        "SELECT event_date, when_, available_at FROM earnings_events WHERE symbol = ? AND status = 'scheduled' AND available_at < ?",
        (symbol, iso(cutoff)),
    ).fetchall()
    newest = max((r["available_at"] for r in rows), default=None)
    upcoming = sorted((r["event_date"], r["when_"]) for r in rows if r["available_at"] == newest and r["event_date"] >= today.isoformat())
    return upcoming[0] if upcoming else None


def _last(conn: sqlite3.Connection, symbol: str, cutoff: datetime) -> sqlite3.Row | None:
    """Newest reported result visible at ``cutoff``: Finnhub's (it has EPS), unless an 8-K is more than 3 days newer."""
    rows = conn.execute(
        "SELECT event_date, when_, source, eps_actual, eps_estimate FROM earnings_events "
        "WHERE symbol = ? AND status = 'reported' AND available_at < ? ORDER BY available_at",
        (symbol, iso(cutoff)),
    ).fetchall()
    latest = {(r["source"], r["event_date"]): r for r in rows}.values()  # latest row wins per (source, report date)
    best = {s: max((r for r in latest if r["source"] == s), key=lambda r: r["event_date"], default=None) for s in ("finnhub", "edgar")}
    fin, edgar = best["finnhub"], best["edgar"]
    if fin is None or (edgar is not None and date.fromisoformat(edgar["event_date"]) > date.fromisoformat(fin["event_date"]) + timedelta(days=3)):
        return edgar
    return fin


def _reaction(conn: sqlite3.Connection, symbol: str, day: date, when: str, cutoff: datetime) -> float | None:
    """D4. None while the reaction bar is not yet available, or when a bar is missing."""
    closes = {
        date.fromisoformat(r["session_date"]): r["close"]
        for r in conn.execute(
            "SELECT session_date, close FROM bars WHERE symbol = ? AND timeframe = ? AND adjustment = 'all' AND available_at < ? "
            "AND session_date BETWEEN ? AND ?",
            (symbol, DAILY, iso(cutoff), (day - timedelta(days=10)).isoformat(), (day + timedelta(days=10)).isoformat()),
        )
    }  # fmt: skip
    if day not in closes:
        return None
    if when == "BMO":
        pair = (max((d for d in closes if d < day), default=None), day)
    else:
        pair = (day, min((d for d in closes if d > day), default=None))
    if pair[0] is None or pair[1] is None or (pair[1] - pair[0]).days > MAX_BAR_GAP:
        return None
    return round((closes[pair[1]] / closes[pair[0]] - 1) * 100, 2)


def _surprise(actual: float | None, estimate: float | None) -> float | None:
    return round((actual - estimate) / abs(estimate) * 100, 2) if actual is not None and estimate else None


def _market_events(conn: sqlite3.Connection, cal: CalendarConfig, cutoff: datetime, today: date) -> Any:
    rows = conn.execute(
        "SELECT event, event_date FROM macro_events WHERE available_at < ? AND event_date >= ? "
        "AND (source = ? OR (source = 'static' AND event = 'FOMC')) GROUP BY event, event_date ORDER BY event_date, event",
        (iso(cutoff), today.isoformat(), cal.market_events),
    ).fetchall()  # fmt: skip
    if not rows:
        return unavailable("no schedule")
    last = today + timedelta(days=cal.market_window_days)
    days = [(date.fromisoformat(r["event_date"]), r["event"]) for r in rows]
    return [{"event": e, "date": d.isoformat(), "days_until": (d - today).days} for d, e in days if d <= last]


# ------------------------------------------------------------------ builder


def build(
    conn: sqlite3.Connection, settings: Settings, flags: SnapshotFlags, cutoff: datetime,
    symbols: list[str], market_block: Mapping[str, Any], secrets: Secrets | None, http: CachedHttp | None,
) -> Section | dict[str, Any]:  # fmt: skip
    """Reads the database only; ``http`` is used by :func:`refresh`."""
    cal, etfs, today = settings.extras.calendar, set(settings.extras.etf_symbols), ny_date(cutoff)
    no_key = secrets is None or require_key(secrets, Secrets.FINNHUB_API_KEY, "calendar") is None
    stocks = [s for s in symbols if s not in etfs]
    nxt: list[tuple[tuple[str, ...], Any]] = []
    last: list[tuple[tuple[str, ...], Any]] = []
    reaction: list[tuple[tuple[str, ...], Any]] = []
    for symbol in stocks:
        upcoming = _next(conn, symbol, cutoff, today)
        if upcoming is None:
            nxt.append((("tickers", symbol, "next_earnings"), unavailable("no FINNHUB_API_KEY" if no_key else "no scheduled date")))
        else:
            days = (date.fromisoformat(upcoming[0]) - today).days
            nxt.append((("tickers", symbol, "next_earnings"), {"date": upcoming[0], "when": upcoming[1], "days_until": days}))
            nxt.append((("tickers", symbol, "earnings_within_n_days"), days <= cal.earnings_window_days))
        row = _last(conn, symbol, cutoff)
        if row is None:
            last.append((("tickers", symbol, "last_earnings"), unavailable("no earnings history")))
            continue
        day = date.fromisoformat(row["event_date"])
        last.append((("tickers", symbol, "last_earnings"), {
            "date": row["event_date"], "days_since": (today - day).days,
            "eps_surprise_pct": _surprise(row["eps_actual"], row["eps_estimate"]),
        }))  # fmt: skip
        reaction.append((("tickers", symbol, "last_reaction_1d_pct"), _reaction(conn, symbol, day, row["when_"], cutoff)))

    market = _market_events(conn, cal, cutoff, today)
    items = [*nxt, (("market_events",), market), *last, *reaction]
    items += [(("tickers", s), {"_status": "n/a", "reason": "etf"}) for s in symbols if s in etfs]
    flagged = [v for _, v in items if isinstance(v, dict) and v.get("_status") == "unavailable"]
    checked = [v for p, v in items if not (len(p) == 2 and p[0] == "tickers")]
    if checked and len(flagged) == len(checked):
        return unavailable("no data")
    return Section("calendar", items, status="partial" if flagged else "ok")
