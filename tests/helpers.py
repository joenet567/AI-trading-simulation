"""Shared test fixtures: a fake market-data source and synthetic data builders. No network."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

from papertrade.data.source import BarRecord, CalendarDay, CorporateActionRecord, NewsRecord
from papertrade.timeutil import NY


def ny(day: date, hhmm: str) -> datetime:
    """New York wall-clock time on ``day`` as a UTC instant."""
    hour, minute = map(int, hhmm.split(":"))
    return datetime.combine(day, time(hour, minute), tzinfo=NY).astimezone(UTC)


def weekdays(start: date, count: int) -> list[date]:
    days, day = [], start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def make_calendar(days: list[date], early_closes: dict[date, str] | None = None) -> list[CalendarDay]:
    early_closes = early_closes or {}
    return [CalendarDay(d, ny(d, "09:30"), ny(d, early_closes.get(d, "16:00"))) for d in days]


def daily_bar(symbol: str, day: date, close: float, volume: float = 1_000_000.0) -> BarRecord:
    """A daily bar stamped the way Alpaca stamps them: midnight New York time."""
    return BarRecord(symbol, ny(day, "00:00"), close, close, close, close, volume, close, 100.0)


def minute_bar(symbol: str, ts: datetime, price: float, volume: float = 1_000.0) -> BarRecord:
    return BarRecord(symbol, ts, price, price, price, price, volume, price, 10.0)


def news_item(
    news_id: int, created: datetime, headline: str, symbols: tuple[str, ...],
    updated: datetime | None = None, source: str = "testwire",
) -> NewsRecord:  # fmt: skip
    return NewsRecord(
        id=news_id, created_at=created, updated_at=updated or created, headline=headline,
        source=source, symbols=symbols,
    )  # fmt: skip


class FakeSource:
    """In-memory MarketDataSource. Like the real API, it returns whatever it has for the
    requested range, including bars for a session that has not finished."""

    def __init__(self) -> None:
        self.calendar: list[CalendarDay] = []
        self.daily: dict[str, list[BarRecord]] = {"raw": [], "all": []}
        self.minute: list[BarRecord] = []
        self.news: list[NewsRecord] = []
        self.actions: list[CorporateActionRecord] = []
        self.calls: list[str] = []

    def add_daily(self, bar: BarRecord, adjusted: BarRecord | None = None) -> None:
        self.daily["raw"].append(bar)
        self.daily["all"].append(adjusted or bar)

    def get_calendar(self, start: date, end: date) -> list[CalendarDay]:
        self.calls.append("calendar")
        return [d for d in self.calendar if start <= d.date <= end]

    def get_daily_bars(self, symbols, start, end, adjustment):
        self.calls.append(f"daily:{adjustment}")
        wanted = set(symbols)
        return [
            b for b in self.daily[adjustment]
            if b.symbol in wanted and start <= b.ts.astimezone(NY).date() <= end
        ]  # fmt: skip

    def get_minute_bars(self, symbols, start, end):
        self.calls.append("minute")
        wanted = set(symbols)
        return [b for b in self.minute if b.symbol in wanted and start <= b.ts < end]

    def get_news(self, symbols, start, end, limit):
        self.calls.append("news")
        wanted = set(symbols)
        items = [n for n in self.news if wanted & set(n.symbols) and start <= n.created_at <= end]
        return sorted(items, key=lambda n: n.created_at, reverse=True)[:limit]

    def get_corporate_actions(self, symbols, start, end):
        self.calls.append("corporate_actions")
        wanted = set(symbols)
        return [a for a in self.actions if a.symbol in wanted and start <= a.ex_date <= end]


def seed_daily(conn, symbols, days, price_fn, volume_fn=lambda symbol, i: 1_000_000.0, early_closes=None):
    """Load a calendar and daily bars through the real ingestion path.

    ``price_fn(symbol, i)`` gives the close of session ``i``. Raw and adjusted are equal.
    """
    from papertrade.data.ingest import ingest_daily_bars, sync_calendar

    src = FakeSource()
    src.calendar = make_calendar(days, early_closes)
    for symbol in symbols:
        for i, day in enumerate(days):
            src.add_daily(daily_bar(symbol, day, price_fn(symbol, i), volume_fn(symbol, i)))
    far_future = ny(days[-1], "23:00") + timedelta(days=30)
    sync_calendar(conn, src, days[0], days[-1], far_future)
    ingest_daily_bars(conn, src, list(symbols), days[0], days[-1], far_future)
    return src
