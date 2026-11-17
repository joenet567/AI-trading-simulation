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

    def get_news(self, symbols, start, end, limit, include_content=False):
        self.calls.append("news+content" if include_content else "news")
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


def make_snapshot(
    trading_date,
    universe=("AAA", "BBB", "CCC", "SPY"),
    returns=None,
    weights=None,
    last=None,
    no_data=(),
):
    """A hand-built snapshot for strategy tests. ``returns`` maps symbol -> 60-day return (%)."""
    from papertrade.config import CostConfig, RiskConfig, SnapshotFlags
    from papertrade.features import Constraints, PortfolioState, Snapshot, TickerFeatures

    returns = returns or {}
    weights = dict(weights or {})

    def features(symbol):
        if symbol in no_data:
            return TickerFeatures(symbol=symbol)
        value = returns.get(symbol, 0.0)
        return TickerFeatures(symbol=symbol, bar_date=trading_date, last_close=100.0, ret_20d_pct=-value if value is not None else None, ret_60d_pct=value)

    decision_time = ny(trading_date, "09:00")
    return Snapshot(
        trading_date=trading_date,
        decision_time=decision_time,
        data_cutoff=decision_time,
        flags=SnapshotFlags(),
        universe=list(universe),
        market=features("SPY"),
        tickers={s: features(s) for s in universe},
        portfolio=PortfolioState(
            cash=0.0, equity=100_000.0, weights=weights, cash_weight=round(1.0 - sum(weights.values()), 4),
            pnl_since_start=0.0, pnl_since_start_pct=0.0, drawdown_from_peak_pct=0.0,
        ),
        constraints=Constraints.from_config(RiskConfig(), CostConfig()),
        last_decision=last,
    )


# ---------------------------------------------------------------- direct database fixtures


def put_calendar(conn, days, early_closes=None):
    early_closes = early_closes or {}
    for d in days:
        conn.execute(
            "INSERT OR REPLACE INTO calendar VALUES (?, ?, ?, 'test')",
            (d.isoformat(), _iso(ny(d, "09:30")), _iso(ny(d, early_closes.get(d, "16:00")))),
        )


def _iso(dt):
    from papertrade.timeutil import iso

    return iso(dt)


def put_daily(conn, symbol, day, close, adjusted=None, close_time="16:00"):
    """Insert a completed daily bar (raw and adjusted) for ``day``."""
    for adjustment, price in (("raw", close), ("all", close if adjusted is None else adjusted)):
        conn.execute(
            "INSERT OR REPLACE INTO bars (symbol, timeframe, adjustment, ts, session_date, available_at, open, high, low, "
            "close, volume, vwap, trade_count, ingested_at) VALUES (?, '1Day', ?, ?, ?, ?, ?, ?, ?, ?, 1000000, ?, 100, 'test')",
            (symbol, adjustment, _iso(ny(day, "00:00")), day.isoformat(), _iso(ny(day, close_time)), price, price, price, price, price),
        )


def put_minute(conn, symbol, ts, price):
    """Insert a completed 1-minute bar starting at ``ts`` whose open is ``price``."""
    from papertrade.timeutil import NY

    conn.execute(
        "INSERT OR REPLACE INTO bars (symbol, timeframe, adjustment, ts, session_date, available_at, open, high, low, "
        "close, volume, vwap, trade_count, ingested_at) VALUES (?, '1Min', 'raw', ?, ?, ?, ?, ?, ?, ?, 1000, ?, 10, 'test')",
        (symbol, _iso(ts), ts.astimezone(NY).date().isoformat(), _iso(ts + timedelta(minutes=1)), price, price, price, price, price),
    )


def put_order(conn, strategy, day, symbol, side, qty, ref_price=100.0, eligible_at=None, target_weight=0.1):
    """Queue an order (with the decision row it must hang off). Returns the order id."""
    conn.execute("INSERT OR IGNORE INTO snapshots VALUES ('testhash', ?, 'x', '{}', 'test')", (day.isoformat(),))
    row = conn.execute("SELECT id FROM decisions WHERE strategy = ? AND trading_date = ?", (strategy, day.isoformat())).fetchone()
    if row is None:
        decision_id = conn.execute(
            "INSERT INTO decisions (strategy, strategy_type, trading_date, decision_time, snapshot_hash, strategy_config, "
            "valid, status, proposal, risk_state, approved, equity, created_at) "
            "VALUES (?, 'test', ?, 'x', 'testhash', '{}', 1, 'ok', '{}', '{}', '{}', 0, 'test')",
            (strategy, day.isoformat()),
        ).lastrowid
    else:
        decision_id = row["id"]
    eligible = _iso(eligible_at or ny(day, "09:30"))
    return conn.execute(
        "INSERT INTO orders (decision_id, strategy, trading_date, symbol, side, qty, ref_price, notional, target_weight, "
        "eligible_at, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'test', 'test')",
        (decision_id, strategy, day.isoformat(), symbol, side, qty, ref_price, qty * ref_price, target_weight, eligible),
    ).lastrowid


class Market:
    """A scripted market behind a FakeSource: daily closes from ``close_fn(symbol, i)`` and five
    1-minute bars after each open, priced at the previous close unless ``open_fn`` says otherwise."""

    def __init__(self, symbols, days, close_fn, open_fn=None, early_closes=None):
        self.symbols, self.days, self.close_fn = list(symbols), list(days), close_fn
        self.open_fn = open_fn or (lambda symbol, i: close_fn(symbol, max(i - 1, 0)))
        self.source = FakeSource()
        self.source.calendar = make_calendar(self.days, early_closes)
        for symbol in self.symbols:
            for i, day in enumerate(self.days):
                self.source.add_daily(daily_bar(symbol, day, close_fn(symbol, i)))
                for minute in range(5):
                    self.source.minute.append(minute_bar(symbol, ny(day, "09:30") + timedelta(minutes=minute), self.open_fn(symbol, i)))

    def index(self, day) -> int:
        return self.days.index(day)

    def drop_daily(self, symbol, day):
        for adjustment in ("raw", "all"):
            self.source.daily[adjustment] = [
                b for b in self.source.daily[adjustment] if not (b.symbol == symbol and b.ts.astimezone(NY).date() == day)
            ]

    def drop_minutes(self, day):
        self.source.minute = [b for b in self.source.minute if b.ts.astimezone(NY).date() != day]


class ScriptedProvider:
    """A fake LLM provider: returns the scripted replies in order. An Exception in the script
    is raised instead. Records every call."""

    type = "fake"

    def __init__(self, replies, name="fake", model="fake-model", temperature=0.2, max_tokens=500, thinking=None):
        self.name, self.model, self.temperature, self.max_tokens = name, model, temperature, max_tokens
        self.thinking = thinking  # attached to every reply
        self.replies = list(replies)
        self.calls: list[dict] = []

    def describe(self):
        return {
            "provider": self.name, "provider_type": self.type, "base_url": "http://fake.invalid",
            "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
        }  # fmt: skip

    def complete(self, system, user, json_schema):
        from papertrade.llm.providers import LLMResponse

        self.calls.append({"system": system, "user": user, "json_schema": json_schema})
        if not self.replies:
            raise AssertionError("the provider was called more often than scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, tokens_in=1200, tokens_out=80, latency_ms=250.0, cost_usd=0.0005, thinking=self.thinking)
