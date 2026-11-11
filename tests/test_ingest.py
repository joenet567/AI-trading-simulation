"""Ingestion into SQLite from a fake source: completeness rules, idempotency, UTC storage."""

from __future__ import annotations

import json
from datetime import date, timedelta

from papertrade.data import market_calendar as mc
from papertrade.data.ingest import (
    ingest_corporate_actions,
    ingest_daily_bars,
    ingest_minute_bars,
    ingest_news,
    refresh_market_data,
    sync_calendar,
)
from papertrade.data.source import CorporateActionRecord
from tests.helpers import FakeSource, daily_bar, make_calendar, minute_bar, news_item, ny, weekdays

MON = date(2026, 11, 23)  # Thanksgiving week: Thu 26th closed, Fri 27th closes at 13:00 ET
WEEK = [date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 27)]
EARLY = {date(2026, 11, 27): "13:00"}


def source_with_week() -> FakeSource:
    src = FakeSource()
    src.calendar = make_calendar(WEEK, EARLY)
    for i, day in enumerate(WEEK):
        src.add_daily(daily_bar("AAA", day, 100.0 + i), daily_bar("AAA", day, 50.0 + i))
    return src


def rows(conn, sql, *params):
    return [dict(r) for r in conn.execute(sql, params)]


def test_calendar_holidays_and_early_closes(conn):
    src = source_with_week()
    assert sync_calendar(conn, src, MON, MON + timedelta(days=6), ny(MON, "08:00")) == 4

    assert mc.get_session(conn, date(2026, 11, 26)) is None  # Thanksgiving
    assert mc.calendar_covers(conn, date(2026, 11, 26))  # ...and we know it, rather than lacking data
    assert not mc.calendar_covers(conn, date(2027, 1, 4))
    friday = mc.get_session(conn, date(2026, 11, 27))
    assert friday.close == ny(date(2026, 11, 27), "13:00")
    assert rows(conn, "SELECT open_utc, close_utc FROM calendar WHERE date = '2026-11-27'") == [
        {"open_utc": "2026-11-27T14:30:00Z", "close_utc": "2026-11-27T18:00:00Z"}
    ]
    assert mc.previous_session(conn, date(2026, 11, 27)).date == date(2026, 11, 25)  # skips the holiday
    assert mc.previous_session(conn, date(2026, 11, 27), 3).date == date(2026, 11, 23)
    assert mc.previous_session(conn, date(2026, 11, 23)) is None
    assert mc.next_session(conn, date(2026, 11, 25)).date == date(2026, 11, 27)
    assert mc.last_closed_session(conn, ny(date(2026, 11, 27), "13:00")).date == date(2026, 11, 25)
    assert mc.last_closed_session(conn, ny(date(2026, 11, 27), "13:01")).date == date(2026, 11, 27)
    assert [s.date for s in mc.sessions_between(conn, MON, date(2026, 11, 27))] == WEEK


def test_daily_bars_are_available_at_the_session_close_not_at_their_timestamp(conn):
    src = source_with_week()
    now = ny(date(2026, 11, 28), "10:00")
    sync_calendar(conn, src, MON, MON + timedelta(days=6), now)
    assert ingest_daily_bars(conn, src, ["AAA"], MON, date(2026, 11, 27), now) == (4, 4)

    got = rows(conn, "SELECT ts, session_date, available_at, close FROM bars WHERE adjustment = 'raw' ORDER BY ts")
    assert got[0] == {
        "ts": "2026-11-23T05:00:00Z",  # midnight New York
        "session_date": "2026-11-23",
        "available_at": "2026-11-23T21:00:00Z",  # 16:00 New York
        "close": 100.0,
    }
    assert got[-1]["available_at"] == "2026-11-27T18:00:00Z"  # early close
    adjusted = rows(conn, "SELECT close FROM bars WHERE adjustment = 'all' ORDER BY ts")
    assert [r["close"] for r in adjusted] == [50.0, 51.0, 52.0, 53.0]


def test_bar_for_an_unfinished_session_is_never_stored(conn):
    src = source_with_week()
    sync_calendar(conn, src, MON, MON + timedelta(days=6), ny(MON, "08:00"))

    # 09:00 on Wednesday: the source already returns a (partial) bar for Wednesday.
    ingest_daily_bars(conn, src, ["AAA"], MON, date(2026, 11, 25), ny(date(2026, 11, 25), "09:00"))
    stored = [r["session_date"] for r in rows(conn, "SELECT DISTINCT session_date FROM bars ORDER BY 1")]
    assert stored == ["2026-11-23", "2026-11-24"]

    # One second before the close it is still partial; at the close it is complete.
    ingest_daily_bars(conn, src, ["AAA"], MON, date(2026, 11, 25), ny(date(2026, 11, 25), "16:00") - timedelta(seconds=1))
    assert conn.execute("SELECT COUNT(*) FROM bars WHERE session_date = '2026-11-25'").fetchone()[0] == 0
    ingest_daily_bars(conn, src, ["AAA"], MON, date(2026, 11, 25), ny(date(2026, 11, 25), "16:00"))
    assert conn.execute("SELECT COUNT(*) FROM bars WHERE session_date = '2026-11-25'").fetchone()[0] == 2


def test_reingesting_is_idempotent(conn):
    src = source_with_week()
    src.news = [news_item(1, ny(MON, "08:00"), "h", ("AAA",))]
    src.actions = [CorporateActionRecord("c1", "AAA", "cash_dividend", MON, cash_rate=0.5)]
    now = ny(date(2026, 11, 28), "10:00")
    for _ in range(3):
        sync_calendar(conn, src, MON, MON + timedelta(days=6), now)
        ingest_daily_bars(conn, src, ["AAA"], MON, date(2026, 11, 27), now)
        ingest_news(conn, src, ["AAA"], ny(MON, "00:00"), now, 100, now)
        ingest_corporate_actions(conn, src, ["AAA"], MON, date(2026, 11, 27), now)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("calendar", "bars", "news", "news_symbols", "corporate_actions")}
    assert counts == {"calendar": 4, "bars": 8, "news": 1, "news_symbols": 1, "corporate_actions": 1}


def test_adjusted_history_is_replaced_as_one_vintage(conn):
    src = source_with_week()
    now = ny(date(2026, 11, 28), "10:00")
    sync_calendar(conn, src, MON, MON + timedelta(days=6), now)
    ingest_daily_bars(conn, src, ["AAA"], MON, date(2026, 11, 27), now)

    # A dividend rescales the adjusted history; the next fetch covers a shorter window.
    src.daily["all"] = [daily_bar("AAA", day, 40.0 + i) for i, day in enumerate(WEEK)]
    ingest_daily_bars(conn, src, ["AAA"], date(2026, 11, 24), date(2026, 11, 27), now)

    adjusted = rows(conn, "SELECT session_date, close FROM bars WHERE adjustment = 'all' ORDER BY ts")
    assert adjusted == [  # the old-vintage Monday row is gone rather than mixed in
        {"session_date": "2026-11-24", "close": 41.0},
        {"session_date": "2026-11-25", "close": 42.0},
        {"session_date": "2026-11-27", "close": 43.0},
    ]
    assert conn.execute("SELECT COUNT(*) FROM bars WHERE adjustment = 'raw'").fetchone()[0] == 4  # raw history is kept


def test_a_failed_fetch_for_one_symbol_keeps_its_old_adjusted_bars(conn):
    src = source_with_week()
    src.add_daily(daily_bar("BBB", MON, 10.0))
    now = ny(date(2026, 11, 28), "10:00")
    sync_calendar(conn, src, MON, MON + timedelta(days=6), now)
    ingest_daily_bars(conn, src, ["AAA", "BBB"], MON, date(2026, 11, 27), now)
    src.daily["all"] = [b for b in src.daily["all"] if b.symbol != "BBB"]  # BBB comes back empty
    ingest_daily_bars(conn, src, ["AAA", "BBB"], MON, date(2026, 11, 27), now)
    assert conn.execute("SELECT COUNT(*) FROM bars WHERE adjustment = 'all' AND symbol = 'BBB'").fetchone()[0] == 1


def test_minute_bars_are_stored_only_once_the_minute_has_ended(conn):
    src = FakeSource()
    open_ = ny(MON, "09:30")
    src.minute = [minute_bar("AAA", open_ + timedelta(minutes=i), 100.0 + i) for i in range(5)]
    now = open_ + timedelta(minutes=3, seconds=30)  # the 09:33 bar is still forming
    assert ingest_minute_bars(conn, src, ["AAA"], open_, open_ + timedelta(minutes=30), now) == 3
    got = rows(conn, "SELECT ts, available_at, timeframe, adjustment, session_date FROM bars ORDER BY ts")
    assert got[0] == {
        "ts": "2026-11-23T14:30:00Z", "available_at": "2026-11-23T14:31:00Z",
        "timeframe": "1Min", "adjustment": "raw", "session_date": "2026-11-23",
    }  # fmt: skip
    assert [r["ts"][11:16] for r in got] == ["14:30", "14:31", "14:32"]


def test_news_is_first_seen_wins_and_mapped_to_tracked_symbols(conn):
    src = FakeSource()
    created = ny(MON, "08:00")
    src.news = [news_item(1, created, "Original headline", ("AAA", "ZZZ", "BBB"))]
    assert ingest_news(conn, src, ["AAA", "BBB"], created - timedelta(hours=1), created + timedelta(hours=1), 50, created + timedelta(minutes=5)) == 1

    # The publisher edits the article later; the stored version must not change.
    src.news = [news_item(1, created, "Edited after the fact", ("AAA", "ZZZ", "BBB"), updated=created + timedelta(hours=6))]
    assert ingest_news(conn, src, ["AAA", "BBB"], created - timedelta(hours=1), created + timedelta(hours=7), 50, created + timedelta(hours=7)) == 0

    stored = rows(conn, "SELECT headline, created_at, updated_at, symbols, source FROM news")
    assert stored == [{
        "headline": "Original headline", "created_at": "2026-11-23T13:00:00Z",
        "updated_at": "2026-11-23T13:00:00Z", "symbols": json.dumps(["AAA", "BBB", "ZZZ"]), "source": "testwire",
    }]  # fmt: skip
    mapped = [r["symbol"] for r in rows(conn, "SELECT symbol FROM news_symbols ORDER BY symbol")]
    assert mapped == ["AAA", "BBB"]  # ZZZ is not in the universe


def test_refresh_market_data_end_to_end(conn, settings):
    src = FakeSource()
    days = weekdays(date(2026, 1, 5), 30)
    src.calendar = make_calendar(days)
    for symbol in settings.data_symbols:
        for i, day in enumerate(days):
            src.add_daily(daily_bar(symbol, day, 100.0 + i))
    now = ny(days[-1], "09:00")  # pre-open on the last day
    src.news = [
        news_item(1, now - timedelta(hours=2), "recent", ("AAA",)),
        news_item(2, now - timedelta(hours=500), "too old to fetch", ("AAA",)),
    ]
    src.actions = [CorporateActionRecord("c1", "SPY", "cash_dividend", days[-1], cash_rate=1.5)]

    summary = refresh_market_data(conn, src, settings, now)

    assert summary.calendar_days == 30
    assert summary.daily_bars_raw == summary.daily_bars_adjusted == 3 * 29  # the last day has not closed
    assert (summary.news, summary.corporate_actions) == (1, 1)
    # One request per data type: far below the free tier's 200 calls per minute.
    assert sorted(src.calls) == ["calendar", "corporate_actions", "daily:all", "daily:raw", "news"]
    assert "daily_raw=87" in str(summary)
