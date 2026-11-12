"""Trading-session lookups against the ``calendar`` table (filled from Alpaca's calendar).

Holidays are simply absent from the table; early closes show up as an earlier ``close``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

from ..timeutil import iso, parse_iso


@dataclass(frozen=True)
class Session:
    date: date
    open: datetime  # UTC
    close: datetime  # UTC


class CalendarError(RuntimeError):
    """The calendar table does not cover the requested date."""


def _row(row: sqlite3.Row | None) -> Session | None:
    if row is None:
        return None
    return Session(date.fromisoformat(row["date"]), parse_iso(row["open_utc"]), parse_iso(row["close_utc"]))


def get_session(conn: sqlite3.Connection, day: date) -> Session | None:
    """The session on ``day``, or None if the market is closed that day."""
    return _row(conn.execute("SELECT * FROM calendar WHERE date = ?", (day.isoformat(),)).fetchone())


def calendar_covers(conn: sqlite3.Connection, day: date) -> bool:
    """True if ``day`` lies inside the stored calendar range (so absence means 'closed')."""
    row = conn.execute("SELECT MIN(date) AS lo, MAX(date) AS hi FROM calendar").fetchone()
    return row["lo"] is not None and row["lo"] <= day.isoformat() <= row["hi"]


def previous_session(conn: sqlite3.Connection, day: date, n: int = 1) -> Session | None:
    """The n-th session strictly before ``day``."""
    rows = conn.execute(
        "SELECT * FROM calendar WHERE date < ? ORDER BY date DESC LIMIT ?", (day.isoformat(), n)
    ).fetchall()
    return _row(rows[n - 1]) if len(rows) >= n else None


def next_session(conn: sqlite3.Connection, day: date) -> Session | None:
    """The first session strictly after ``day``."""
    return _row(
        conn.execute("SELECT * FROM calendar WHERE date > ? ORDER BY date LIMIT 1", (day.isoformat(),)).fetchone()
    )


def sessions_between(conn: sqlite3.Connection, start: date, end: date) -> list[Session]:
    rows = conn.execute(
        "SELECT * FROM calendar WHERE date >= ? AND date <= ? ORDER BY date",
        (start.isoformat(), end.isoformat()),
    ).fetchall()
    return [s for s in map(_row, rows) if s is not None]


def last_closed_session(conn: sqlite3.Connection, before: datetime) -> Session | None:
    """The most recent session whose close is strictly before ``before``."""
    return _row(
        conn.execute(
            "SELECT * FROM calendar WHERE close_utc < ? ORDER BY date DESC LIMIT 1", (iso(before),)
        ).fetchone()
    )
