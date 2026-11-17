"""A made-up market for testing the plumbing without Alpaca keys.

Prices are seeded random walks. Nothing here resembles real data and results from it mean
nothing; it exists so ``dry-run --synthetic`` can exercise every job end to end offline.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime, time, timedelta

import numpy as np

from ..timeutil import NY
from .source import Adjustment, BarRecord, CalendarDay, CorporateActionRecord, NewsRecord


def _ny(day: date, hour: int, minute: int) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=NY).astimezone(UTC)


class SyntheticSource:
    """Deterministic :class:`MarketDataSource`: weekdays only, no holidays, 30 minutes of
    1-minute bars after each open, one headline per symbol per day, one cash dividend."""

    OPEN_MINUTES = 30

    def __init__(self, symbols: list[str], end: date, sessions: int = 520, seed: int = 0) -> None:
        self.symbols = list(symbols)
        days: list[date] = []
        day = end
        while len(days) < sessions:
            if day.weekday() < 5:
                days.append(day)
            day -= timedelta(days=1)
        self.days = days[::-1]
        self._index = {d: i for i, d in enumerate(self.days)}
        self._close: dict[str, np.ndarray] = {}
        self._open: dict[str, np.ndarray] = {}
        self._volume: dict[str, np.ndarray] = {}
        for symbol in self.symbols:
            digest = hashlib.sha256(f"{seed}:{symbol}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            daily_vol = rng.uniform(0.008, 0.025)
            returns = rng.normal(0.0003, daily_vol, sessions)
            close = rng.uniform(40.0, 400.0) * np.exp(np.cumsum(returns))
            previous = np.concatenate(([close[0]], close[:-1]))
            self._close[symbol] = np.round(close, 2)
            self._open[symbol] = np.round(previous * (1.0 + rng.normal(0.0, daily_vol / 3, sessions)), 2)
            self._volume[symbol] = np.round(rng.uniform(5e5, 5e6, sessions))
        # One dividend, on the first symbol, ten sessions before the end.
        self._dividend = (self.symbols[0], self.days[-10], 0.5) if len(self.days) > 10 and self.symbols else None

    def get_calendar(self, start: date, end: date) -> list[CalendarDay]:
        return [CalendarDay(d, _ny(d, 9, 30), _ny(d, 16, 0)) for d in self.days if start <= d <= end]

    def get_daily_bars(self, symbols: list[str], start: date, end: date, adjustment: Adjustment) -> list[BarRecord]:
        bars = []
        for symbol in symbols:
            if symbol not in self._close:
                continue
            for day in self.days:
                if not start <= day <= end:
                    continue
                i = self._index[day]
                open_, close = float(self._open[symbol][i]), float(self._close[symbol][i])
                factor = self._adjustment_factor(symbol, day) if adjustment == "all" else 1.0
                bars.append(
                    BarRecord(
                        symbol, _ny(day, 0, 0), open_ * factor, max(open_, close) * factor, min(open_, close) * factor,
                        close * factor, float(self._volume[symbol][i]), close * factor, 1000.0,
                    )  # fmt: skip
                )
        return bars

    def _adjustment_factor(self, symbol: str, day: date) -> float:
        """Back-adjust prices before the dividend's ex-date, as a real adjusted series would."""
        if self._dividend is None or symbol != self._dividend[0] or day >= self._dividend[1]:
            return 1.0
        ex_index = self._index[self._dividend[1]]
        prior_close = float(self._close[symbol][ex_index - 1])
        return 1.0 - self._dividend[2] / prior_close

    def get_minute_bars(self, symbols: list[str], start: datetime, end: datetime) -> list[BarRecord]:
        bars = []
        for symbol in symbols:
            if symbol not in self._close:
                continue
            for day in self.days:
                open_time = _ny(day, 9, 30)
                if open_time >= end or open_time + timedelta(minutes=self.OPEN_MINUTES) <= start:
                    continue
                i = self._index[day]
                first, last = float(self._open[symbol][i]), float(self._close[symbol][i])
                for minute in range(self.OPEN_MINUTES):
                    ts = open_time + timedelta(minutes=minute)
                    if start <= ts < end:
                        # Drift a little of the way from the open towards the close.
                        price = round(first + (last - first) * 0.1 * minute / self.OPEN_MINUTES, 2)
                        bars.append(BarRecord(symbol, ts, price, price, price, price, 5_000.0, price, 50.0))
        return bars

    def get_news(
        self, symbols: list[str], start: datetime, end: datetime, limit: int, include_content: bool = False
    ) -> list[NewsRecord]:
        items = []
        for day in self.days:
            created = _ny(day, 7, 0)
            if not start <= created <= end:
                continue
            for symbol in symbols:
                if symbol in self._close:
                    news_id = self._index[day] * 1000 + self.symbols.index(symbol)
                    items.append(
                        NewsRecord(
                            id=news_id, created_at=created, updated_at=created,
                            headline=f"[synthetic] placeholder headline for {symbol} on {day}",
                            source="synthetic", symbols=(symbol,),
                        )  # fmt: skip
                    )
        return sorted(items, key=lambda n: (n.created_at, n.id), reverse=True)[:limit]

    def get_corporate_actions(self, symbols: list[str], start: date, end: date) -> list[CorporateActionRecord]:
        if self._dividend is None:
            return []
        symbol, ex_date, rate = self._dividend
        if symbol not in symbols or not start <= ex_date <= end:
            return []
        return [CorporateActionRecord(f"synthetic-div-{symbol}-{ex_date}", symbol, "cash_dividend", ex_date, cash_rate=rate)]
