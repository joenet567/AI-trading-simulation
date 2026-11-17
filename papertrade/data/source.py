"""The market-data interface the rest of the harness depends on.

Ingestion is written against :class:`MarketDataSource`, so tests (and the dry run's fake
clock) can supply data without any network access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal, Protocol

Adjustment = Literal["raw", "all"]


@dataclass(frozen=True)
class CalendarDay:
    date: date
    open: datetime  # UTC
    close: datetime  # UTC


@dataclass(frozen=True)
class BarRecord:
    symbol: str
    ts: datetime  # bar start, UTC
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None
    trade_count: float | None = None


@dataclass(frozen=True)
class NewsRecord:
    id: int
    created_at: datetime
    updated_at: datetime
    headline: str
    source: str = ""
    author: str = ""
    summary: str = ""
    url: str | None = None
    symbols: tuple[str, ...] = ()
    content: str = ""  # the full article (HTML), only when asked for with include_content


@dataclass(frozen=True)
class CorporateActionRecord:
    ca_id: str
    symbol: str
    type: Literal["split", "cash_dividend", "other"]
    ex_date: date
    split_ratio: float | None = None  # new shares per old share
    cash_rate: float | None = None  # USD per share
    raw: dict[str, Any] = field(default_factory=dict)


class MarketDataSource(Protocol):
    def get_calendar(self, start: date, end: date) -> list[CalendarDay]:
        """Trading sessions with open/close instants (early closes included)."""

    def get_daily_bars(
        self, symbols: list[str], start: date, end: date, adjustment: Adjustment
    ) -> list[BarRecord]:
        """Daily bars for sessions in [start, end]."""

    def get_minute_bars(
        self, symbols: list[str], start: datetime, end: datetime
    ) -> list[BarRecord]:
        """Unadjusted 1-minute bars with start time in [start, end)."""

    def get_news(
        self, symbols: list[str], start: datetime, end: datetime, limit: int, include_content: bool = False
    ) -> list[NewsRecord]:
        """News tagged with any of ``symbols`` created in [start, end], newest first.
        ``include_content`` also fills ``NewsRecord.content`` (callers pass it only when True)."""

    def get_corporate_actions(
        self, symbols: list[str], start: date, end: date
    ) -> list[CorporateActionRecord]:
        """Splits and dividends with ex-date in [start, end]."""
