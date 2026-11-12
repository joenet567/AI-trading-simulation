"""No lookahead: a decision at time T may only use data timestamped before T.

The checks here do not trust the ``available_at`` column they are testing. Visibility is
recomputed independently from session close times and article timestamps.
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta

import pytest

from papertrade.data.ingest import (
    ingest_daily_bars,
    ingest_minute_bars,
    ingest_news,
    refresh_market_data,
    sync_calendar,
)
from papertrade.db import open_db
from papertrade.features import SnapshotFlags, all_cash_portfolio, build_snapshot
from papertrade.timeutil import NY
from tests.helpers import FakeSource, daily_bar, make_calendar, minute_bar, news_item, ny, weekdays

SYMBOLS = ["AAA", "BBB", "SPY"]
DAYS = weekdays(date(2026, 1, 5), 240)
EARLY = {DAYS[-10]: "13:00"}
FAR_FUTURE = ny(DAYS[-1], "23:00") + timedelta(days=365)


def close_time(day: date) -> datetime:
    return ny(day, EARLY.get(day, "16:00"))


def full_source() -> FakeSource:
    rng = random.Random(7)
    src = FakeSource()
    src.calendar = make_calendar(DAYS, EARLY)
    for symbol in SYMBOLS:
        price = 100.0
        for day in DAYS:
            price *= 1.0 + rng.uniform(-0.03, 0.03)
            src.add_daily(daily_bar(symbol, day, round(price, 2), rng.randint(500_000, 2_000_000)))
    news_id = 0
    for day in DAYS[-30:]:
        for hhmm in ("07:30", "09:00", "12:15", "16:00", "20:45"):
            news_id += 1
            created = ny(day, hhmm)
            # Every third article is edited two hours after it was published.
            updated = created + timedelta(hours=2) if news_id % 3 == 0 else created
            src.news.append(news_item(news_id, created, f"headline {news_id}", (rng.choice(SYMBOLS),), updated=updated))
    return src


def load(src: FakeSource):
    conn = open_db(":memory:")
    sync_calendar(conn, src, DAYS[0], DAYS[-1], FAR_FUTURE)
    ingest_daily_bars(conn, src, SYMBOLS, DAYS[0], DAYS[-1], FAR_FUTURE)
    ingest_news(conn, src, SYMBOLS, ny(DAYS[0], "00:00"), FAR_FUTURE, 10_000, FAR_FUTURE)
    return conn


def visible_only(src: FakeSource, t: datetime) -> FakeSource:
    """An independent oracle: the world as it was strictly before ``t``."""
    past = FakeSource()
    past.calendar = src.calendar  # the calendar is known in advance
    for adjustment in ("raw", "all"):
        past.daily[adjustment] = [b for b in src.daily[adjustment] if close_time(_session(b)) < t]
    past.news = [n for n in src.news if n.created_at < t and n.updated_at < t]
    return past


def _session(bar) -> date:
    return bar.ts.astimezone(NY).date()


def snapshot_at(conn, settings, day: date, t: datetime, **flags):
    return build_snapshot(
        conn, settings, trading_date=day, decision_time=t,
        portfolio=all_cash_portfolio(100_000.0), flags=SnapshotFlags(**flags),
    )  # fmt: skip


DECISION_TIMES = [
    (DAYS[-1], "09:00"),  # the normal pre-open decision
    (DAYS[-1], "09:35"),
    (DAYS[-1], "16:00"),  # exactly at the close: that session's bar is not "before T"
    (DAYS[-1], "16:01"),
    (DAYS[-5], "09:00"),
    (DAYS[-5], "12:15"),  # exactly when an article is published
    (DAYS[-5], "14:15"),  # exactly when an article is edited
    (DAYS[-10], "12:59"),  # early-close day, before the 13:00 close
    (DAYS[-10], "13:00"),
    (DAYS[-10], "13:01"),
    (DAYS[-20], "00:01"),
    (DAYS[-20], "23:59"),
]


@pytest.mark.parametrize("day,hhmm", DECISION_TIMES, ids=lambda v: str(v))
def test_snapshot_equals_one_built_from_a_database_without_the_future(settings, day, hhmm):
    t = ny(day, hhmm)
    src = full_source()
    with_future = snapshot_at(load(src), settings, day, t)
    without_future = snapshot_at(load(visible_only(src, t)), settings, day, t)
    assert with_future.canonical_json() == without_future.canonical_json()
    assert with_future.sha256() == without_future.sha256()


@pytest.mark.parametrize("delay", [1, 3])
def test_delayed_snapshot_equals_one_built_without_data_after_its_cutoff(settings, delay):
    day = DAYS[-1]
    t = ny(day, "09:00")
    cutoff = ny(DAYS[-1 - delay], "09:00")
    src = full_source()
    with_future = snapshot_at(load(src), settings, day, t, data_delay_days=delay)
    without_future = snapshot_at(load(visible_only(src, cutoff)), settings, day, t, data_delay_days=delay)
    assert with_future.data_cutoff == cutoff
    assert with_future.sha256() == without_future.sha256()


def test_the_decision_days_own_bar_is_ignored_despite_its_midnight_timestamp(settings):
    day, t = DAYS[-1], ny(DAYS[-1], "09:00")
    conn = load(full_source())
    todays_bar = conn.execute("SELECT ts FROM bars WHERE session_date = ? LIMIT 1", (day.isoformat(),)).fetchone()
    assert todays_bar["ts"] < t.strftime("%Y-%m-%dT%H:%M:%SZ")  # stamped before T, yet not knowable at T

    snapshot = snapshot_at(conn, settings, day, t)
    for features in [*snapshot.tickers.values(), snapshot.market]:
        assert features.bar_date == DAYS[-2]

    conn.execute("DELETE FROM bars WHERE session_date >= ?", (day.isoformat(),))
    assert snapshot_at(conn, settings, day, t).sha256() == snapshot.sha256()


def test_bar_boundary_is_strict(settings):
    day = DAYS[-1]
    conn = load(full_source())
    at_close = snapshot_at(conn, settings, day, close_time(day))
    just_after = snapshot_at(conn, settings, day, close_time(day) + timedelta(seconds=1))
    assert at_close.tickers["AAA"].bar_date == DAYS[-2]
    assert just_after.tickers["AAA"].bar_date == day
    # Sub-second decision times are floored, never rounded up past a boundary.
    almost = snapshot_at(conn, settings, day, close_time(day) + timedelta(microseconds=999_999))
    assert almost.tickers["AAA"].bar_date == DAYS[-2]


def test_news_boundaries_are_strict_and_edits_after_t_are_excluded(settings):
    day, t = DAYS[-1], ny(DAYS[-1], "09:00")
    src = FakeSource()
    src.calendar = make_calendar(DAYS)
    for d in DAYS:
        for symbol in SYMBOLS:
            src.add_daily(daily_bar(symbol, d, 100.0))
    src.news = [
        news_item(1, t - timedelta(seconds=1), "one second before", ("AAA",)),
        news_item(2, t, "exactly at T", ("AAA",)),
        news_item(3, t + timedelta(seconds=1), "one second after", ("AAA",)),
        news_item(4, t - timedelta(hours=3), "published before, edited after", ("AAA",), updated=t + timedelta(minutes=5)),
        news_item(5, t - timedelta(hours=4), "published and edited before", ("AAA",), updated=t - timedelta(hours=1)),
    ]
    titles = [h.title for h in snapshot_at(load(src), settings, day, t).tickers["AAA"].headlines]
    assert titles == ["one second before", "published and edited before"]


def test_snapshot_does_not_change_when_later_data_arrives(conn, settings):
    """The replay property, through the real ingestion path with a moving clock."""
    src = full_source()
    day, t = DAYS[-3], ny(DAYS[-3], "09:00")

    refresh_market_data(conn, src, settings, t, backfill_days=400)
    assert conn.execute("SELECT MAX(session_date) FROM bars").fetchone()[0] == DAYS[-4].isoformat()
    before = snapshot_at(conn, settings, day, t)

    # Time passes: the session's minute bars, its close, two more sessions and more news arrive.
    src.minute = [minute_bar(s, ny(day, "09:30") + timedelta(minutes=i), 1.0) for s in SYMBOLS for i in range(10)]
    ingest_minute_bars(conn, src, SYMBOLS, ny(day, "09:30"), ny(day, "10:00"), ny(day, "09:45"))
    refresh_market_data(conn, src, settings, ny(day, "16:15"), backfill_days=400)
    refresh_market_data(conn, src, settings, ny(DAYS[-1], "16:15"), backfill_days=400)
    assert conn.execute("SELECT MAX(session_date) FROM bars").fetchone()[0] == DAYS[-1].isoformat()

    after = snapshot_at(conn, settings, day, t)
    assert after.canonical_json() == before.canonical_json()


def test_minute_bars_never_feed_the_snapshot(conn, settings):
    src = full_source()
    day, t = DAYS[-1], ny(DAYS[-1], "09:00")
    refresh_market_data(conn, src, settings, t, backfill_days=400)
    before = snapshot_at(conn, settings, day, t)
    src.minute = [minute_bar("AAA", ny(DAYS[-2], "09:30"), 9_999.0)]
    ingest_minute_bars(conn, src, SYMBOLS, ny(DAYS[-2], "09:30"), ny(DAYS[-2], "10:00"), t)
    assert snapshot_at(conn, settings, day, t).sha256() == before.sha256()


def test_data_just_before_t_is_used(settings):
    """Guard against a vacuous pass: the builder must react to data that is legitimately visible."""
    day, t = DAYS[-1], ny(DAYS[-1], "09:00")
    src = full_source()
    baseline = snapshot_at(load(src), settings, day, t)

    src.news.append(news_item(9_999, t - timedelta(seconds=1), "late but legitimate", ("AAA",)))
    assert snapshot_at(load(src), settings, day, t).sha256() != baseline.sha256()

    trimmed = full_source()
    for adjustment in ("raw", "all"):
        trimmed.daily[adjustment] = [b for b in trimmed.daily[adjustment] if _session(b) != DAYS[-2]]
    assert snapshot_at(load(trimmed), settings, day, t).tickers["AAA"].bar_date == DAYS[-3]
