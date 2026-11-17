"""dry-run: push the last N historical sessions through the real jobs with a simulated clock.

This tests the plumbing. It is NOT a valid evaluation of any strategy: an LLM may have seen
that period in training, and N days is far too short to mean anything. It always writes to
its own database file, never to the experiment's.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx

from .config import Secrets, Settings, WebSearchNotLive
from .data.http import default_http
from .data.ingest import sync_calendar
from .data.market_calendar import Session
from .data.source import MarketDataSource
from .db import open_db
from .jobs import Context, JobResult, run_decide, run_mark, run_settle
from .reporting import account_summary, format_summary
from .strategies import Strategy, build_strategies
from .timeutil import iso, ny_date, ny_datetime

log = logging.getLogger(__name__)

BANNER = (
    "=" * 78 + "\n"
    "DRY RUN - NOT A VALID EVALUATION\n"
    "This replays recent history to test the plumbing. The numbers below say nothing about\n"
    "any strategy: the period is short and an LLM may have seen it during training.\n" + "=" * 78
)


def run_dry_run(
    settings: Settings,
    source: MarketDataSource,
    db_path: Path,
    days: int,
    now: datetime,
    *,
    strategies: list[Strategy] | None = None,
    out: Callable[[str], None] = print,
    secrets: Secrets | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[JobResult]:
    """Run decide/settle/mark for the last ``days`` completed sessions before ``now``."""
    if days < 1:
        raise ValueError("days must be at least 1")
    strategies = strategies if strategies is not None else build_strategies(settings)
    searching = [s.name for s in strategies if s.flags.enable_web_search]
    if searching:  # before anything is deleted, printed or opened
        raise WebSearchNotLive(
            f"the dry run refuses to start: {', '.join(searching)} has enable_web_search on. Web search returns today's "
            "web, which is post-decision information for a past date; turn the flag off for dry runs "
            "(or use --baselines-only to leave the LLM strategies out)."
        )
    for suffix in ("", "-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)

    out(BANNER)
    conn = open_db(db_path)
    http = default_http(conn, transport)
    try:
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('mode', 'dry_run')")
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('dry_run_started_at', ?)", (iso(now),))
        today = ny_date(now)
        sync_calendar(conn, source, today - timedelta(days=days * 2 + 30), today, now)
        rows = conn.execute(
            "SELECT date FROM calendar WHERE close_utc < ? ORDER BY date DESC LIMIT ?", (iso(now), days)
        ).fetchall()
        sessions = [date.fromisoformat(row["date"]) for row in rows][::-1]
        if not sessions:
            raise RuntimeError("the calendar has no completed sessions to replay")

        ctx = Context(
            settings, conn, source, strategies, secrets=secrets, http=http,
        )
        if any(s.flags.include_options_sentiment for s in ctx.strategies):
            out("options/sentiment: chain-derived fields are live-only and unavailable in dry-run")
        results: list[JobResult] = []
        schedule = settings.schedule
        for day in sessions:
            session = _session(conn, day)
            steps = (
                (run_decide, ny_datetime(day, schedule.decide_time)),
                (run_settle, max(ny_datetime(day, schedule.settle_time), session.open + timedelta(minutes=5))),
                (run_mark, max(ny_datetime(day, schedule.mark_time), session.close + timedelta(minutes=1))),
            )
            for job, at in steps:
                result = job(ctx, at, day)
                results.append(result)
                out(f"  {result}")

        errors = conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        out("")
        out(format_summary(account_summary(conn)))
        out("")
        out(f"sessions replayed: {len(sessions)} ({sessions[0]} to {sessions[-1]}), errors logged: {errors}")
        out(f"dry-run database: {db_path}")
        out(BANNER)
        return results
    finally:
        http.client.close()
        conn.close()


def _session(conn, day: date) -> Session:
    from .data.market_calendar import get_session

    session = get_session(conn, day)
    assert session is not None
    return session
