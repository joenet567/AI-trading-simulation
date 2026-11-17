"""Pull market data from a :class:`MarketDataSource` into SQLite.

Rules that protect against lookahead at the storage layer:

* A bar is stored only once it is complete as of ``now`` (daily: the session has closed;
  minute: the minute has ended). ``available_at`` records that instant, and the feature
  builder filters on it.
* News is first-seen-wins: an article already stored is never overwritten by a later edit.

Every function is idempotent: running it again with the same inputs changes nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..config import Settings
from ..db import placeholders, transaction
from ..timeutil import iso, ny_date, ny_datetime, to_utc
from .source import BarRecord, MarketDataSource
from .untrusted import strip_html

log = logging.getLogger(__name__)

DAILY = "1Day"
MINUTE = "1Min"


@dataclass
class IngestSummary:
    calendar_days: int = 0
    daily_bars_raw: int = 0
    daily_bars_adjusted: int = 0
    minute_bars: int = 0
    news: int = 0
    corporate_actions: int = 0

    def __str__(self) -> str:
        return (
            f"calendar={self.calendar_days} daily_raw={self.daily_bars_raw} "
            f"daily_adj={self.daily_bars_adjusted} minute={self.minute_bars} "
            f"news={self.news} corporate_actions={self.corporate_actions}"
        )


def sync_calendar(
    conn: sqlite3.Connection, source: MarketDataSource, start: date, end: date, now: datetime
) -> int:
    days = source.get_calendar(start, end)
    with transaction(conn):
        conn.executemany(
            "INSERT OR REPLACE INTO calendar (date, open_utc, close_utc, ingested_at) VALUES (?, ?, ?, ?)",
            [(d.date.isoformat(), iso(d.open), iso(d.close), iso(now)) for d in days],
        )
    return len(days)


def _session_closes(conn: sqlite3.Connection, start: date, end: date) -> dict[str, str]:
    rows = conn.execute(
        "SELECT date, close_utc FROM calendar WHERE date >= ? AND date <= ?",
        (start.isoformat(), end.isoformat()),
    ).fetchall()
    return {row["date"]: row["close_utc"] for row in rows}


def _bar_row(bar: BarRecord, timeframe: str, adjustment: str, session: str, available_at: str, now: datetime) -> tuple:
    return (
        bar.symbol, timeframe, adjustment, iso(bar.ts), session, available_at,
        bar.open, bar.high, bar.low, bar.close, bar.volume, bar.vwap, bar.trade_count, iso(now),
    )  # fmt: skip


_INSERT_BAR = (
    "INSERT OR REPLACE INTO bars (symbol, timeframe, adjustment, ts, session_date, available_at, "
    "open, high, low, close, volume, vwap, trade_count, ingested_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def ingest_daily_bars(
    conn: sqlite3.Connection,
    source: MarketDataSource,
    symbols: list[str],
    start: date,
    end: date,
    now: datetime,
) -> tuple[int, int]:
    """Store raw and fully adjusted daily bars. Returns (raw_count, adjusted_count).

    Adjusted bars are replaced wholesale per symbol, because a new split or dividend
    rescales the whole adjusted history; mixing two vintages would fake a price jump.
    """
    closes = _session_closes(conn, start, end)
    now_iso = iso(now)
    counts: dict[str, int] = {}
    for adjustment in ("raw", "all"):
        rows: list[tuple] = []
        for bar in source.get_daily_bars(symbols, start, end, adjustment):  # type: ignore[arg-type]
            session = ny_date(bar.ts).isoformat()
            available_at = closes.get(session)
            if available_at is None:
                log.warning("daily bar for %s on %s has no calendar session; assuming a 16:00 ET close", bar.symbol, session)
                available_at = iso(ny_datetime(date.fromisoformat(session), "16:00"))
            if available_at > now_iso:
                continue  # session still open: the bar is partial, never store it
            rows.append(_bar_row(bar, DAILY, adjustment, session, available_at, now))
        with transaction(conn):
            if adjustment == "all":
                fetched = sorted({row[0] for row in rows})
                if fetched:
                    conn.execute(
                        f"DELETE FROM bars WHERE timeframe = ? AND adjustment = 'all' AND symbol IN ({placeholders(len(fetched))})",
                        (DAILY, *fetched),
                    )
            conn.executemany(_INSERT_BAR, rows)
        counts[adjustment] = len(rows)
    return counts["raw"], counts["all"]


def ingest_minute_bars(
    conn: sqlite3.Connection,
    source: MarketDataSource,
    symbols: list[str],
    start: datetime,
    end: datetime,
    now: datetime,
) -> int:
    """Store unadjusted 1-minute bars that have fully ended as of ``now``."""
    rows = []
    for bar in source.get_minute_bars(symbols, start, end):
        available_at = to_utc(bar.ts) + timedelta(minutes=1)
        if available_at > to_utc(now):
            continue
        rows.append(_bar_row(bar, MINUTE, "raw", ny_date(bar.ts).isoformat(), iso(available_at), now))
    with transaction(conn):
        conn.executemany(_INSERT_BAR, rows)
    return len(rows)


ARTICLE_MAX_CHARS = 20_000  # stored per article; the snapshot shows far less


def canonical_url(url: str) -> str:
    """Lowercase host, no fragment, no ``utm_*`` parameters: syndicated copies compare equal."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not k.lower().startswith("utm_")]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, urlencode(query), ""))


def url_hash(url: str) -> str:
    return hashlib.sha256(canonical_url(url).encode("utf-8")).hexdigest()


def store_article(
    conn: sqlite3.Connection, url: str, news_id: int | None, source: str | None, title: str,
    created_at: str, updated_at: str, text: str, text_source: str, now: datetime,
) -> bool:  # fmt: skip
    """First seen wins per URL hash. ``available_at`` is the article's own created/updated time, never ``now``."""
    cursor = conn.execute(
        "INSERT OR IGNORE INTO article_texts (url_hash, url, news_id, source, title, created_at, updated_at, text, "
        "text_source, fetched_at, available_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (url_hash(url), url, news_id, source, title, created_at, updated_at, text[:ARTICLE_MAX_CHARS], text_source,
         iso(now), max(created_at, updated_at)),
    )  # fmt: skip
    return bool(cursor.rowcount)


def ingest_news(
    conn: sqlite3.Connection,
    source: MarketDataSource,
    symbols: list[str],
    start: datetime,
    end: datetime,
    limit: int,
    now: datetime,
    include_content: bool = False,
) -> int:
    """Store news for ``symbols``. Returns the number of newly stored articles.

    ``include_content`` asks the source for full articles and keeps their text in ``article_texts``."""
    tracked = set(symbols)
    new = 0
    with transaction(conn):
        for item in source.get_news(symbols, start, end, limit, **({"include_content": True} if include_content else {})):
            if to_utc(item.created_at) > to_utc(now):
                continue
            cursor = conn.execute(
                "INSERT OR IGNORE INTO news (id, created_at, updated_at, headline, source, author, summary, url, symbols, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    item.id, iso(item.created_at), iso(max(item.updated_at, item.created_at)),
                    item.headline, item.source, item.author, item.summary, item.url,
                    json.dumps(sorted(item.symbols)), iso(now),
                ),  # fmt: skip
            )
            new += cursor.rowcount
            if include_content and item.url and item.content.strip():
                store_article(
                    conn, item.url, item.id, item.source, item.headline, iso(item.created_at),
                    iso(max(item.updated_at, item.created_at)), strip_html(item.content), "alpaca", now,
                )  # fmt: skip
            conn.executemany(
                "INSERT OR IGNORE INTO news_symbols (news_id, symbol) VALUES (?, ?)",
                [(item.id, symbol) for symbol in item.symbols if symbol in tracked],
            )
    return new


def ingest_corporate_actions(
    conn: sqlite3.Connection,
    source: MarketDataSource,
    symbols: list[str],
    start: date,
    end: date,
    now: datetime,
) -> int:
    actions = source.get_corporate_actions(symbols, start, end)
    with transaction(conn):
        conn.executemany(
            "INSERT OR REPLACE INTO corporate_actions (ca_id, symbol, type, ex_date, split_ratio, cash_rate, raw_json, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (a.ca_id, a.symbol, a.type, a.ex_date.isoformat(), a.split_ratio, a.cash_rate,
                 json.dumps(a.raw, sort_keys=True, default=str), iso(now))
                for a in actions
            ],  # fmt: skip
        )
    return len(actions)


def refresh_market_data(
    conn: sqlite3.Connection,
    source: MarketDataSource,
    settings: Settings,
    now: datetime,
    *,
    backfill_days: int | None = None,
    include_news: bool = True,
) -> IngestSummary:
    """Calendar, ~1 year of daily bars, recent news and corporate actions, as of ``now``.

    Cheap enough to run before every decision: with the default universe it is a handful of
    API calls, far below the free tier's 200 per minute.
    """
    today = ny_date(now)
    days = backfill_days if backfill_days is not None else settings.data.backfill_days
    start = today - timedelta(days=days)
    symbols = settings.data_symbols
    summary = IngestSummary()

    summary.calendar_days = sync_calendar(conn, source, start - timedelta(days=10), today + timedelta(days=30), now)
    summary.daily_bars_raw, summary.daily_bars_adjusted = ingest_daily_bars(conn, source, symbols, start, today, now)
    if include_news:
        summary.news = ingest_news(
            conn, source, symbols,
            now - timedelta(hours=settings.data.news_backfill_hours), now,
            settings.data.news_max_items, now,
            include_content=any(s.enabled and s.flags.include_article_text for s in settings.strategies),
        )  # fmt: skip
    summary.corporate_actions = ingest_corporate_actions(
        conn, source, symbols, today - timedelta(days=35), today + timedelta(days=7), now
    )
    log.info("market data refreshed: %s", summary)
    return summary
