"""Alpaca adapter (alpaca-py): market data, news, corporate actions and the market calendar.

This module only ever reads. The trading client is created for the calendar/clock and is
pinned to the paper endpoint; there is no code path that can point it anywhere else.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from alpaca.data.enums import Adjustment as AlpacaAdjustment
from alpaca.data.enums import DataFeed
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import CorporateActionsRequest, NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetCalendarRequest

from ..config import PAPER_URL, Runtime, Secrets, check_paper_url, enforce_paper_only
from ..timeutil import NY, ny_naive_to_utc, to_utc
from .ratelimit import RateLimiter
from .source import Adjustment, BarRecord, CalendarDay, CorporateActionRecord, NewsRecord

log = logging.getLogger(__name__)

_SPLIT_KEYS = ("forward_splits", "reverse_splits")


def make_trading_client(runtime: Runtime) -> TradingClient:
    """The one place a TradingClient is built: always paper, verified twice."""
    enforce_paper_only(runtime.settings, runtime.secrets)
    client = TradingClient(
        api_key=runtime.secrets.require(Secrets.ALPACA_API_KEY),
        secret_key=runtime.secrets.require(Secrets.ALPACA_SECRET_KEY),
        paper=True,
        url_override=PAPER_URL,
    )
    check_paper_url(str(getattr(client._base_url, "value", client._base_url)), "TradingClient base URL")
    return client


# ----------------------------------------------------------------- pure conversions


def bar_from_alpaca(bar: Any) -> BarRecord:
    return BarRecord(
        symbol=bar.symbol,
        ts=to_utc(bar.timestamp),
        open=float(bar.open),
        high=float(bar.high),
        low=float(bar.low),
        close=float(bar.close),
        volume=float(bar.volume),
        vwap=None if bar.vwap is None else float(bar.vwap),
        trade_count=None if bar.trade_count is None else float(bar.trade_count),
    )


def news_from_alpaca(item: Any) -> NewsRecord:
    return NewsRecord(
        id=int(item.id),
        created_at=to_utc(item.created_at),
        updated_at=to_utc(item.updated_at),
        headline=item.headline or "",
        source=item.source or "",
        author=item.author or "",
        summary=item.summary or "",
        url=item.url,
        symbols=tuple(item.symbols or ()),
        content=getattr(item, "content", None) or "",
    )


def calendar_from_alpaca(day: Any) -> CalendarDay:
    # Alpaca returns open/close as naive New York wall-clock times.
    return CalendarDay(date=day.date, open=ny_naive_to_utc(day.open), close=ny_naive_to_utc(day.close))


def corporate_actions_from_raw(raw: dict[str, list[dict[str, Any]]]) -> list[CorporateActionRecord]:
    """Convert the raw ``/v1/corporate-actions`` payload (a dict keyed by action type).

    Splits and cash dividends are understood. Everything else is kept as ``other`` so the
    ledger can raise an alert instead of silently mis-pricing a position.
    """
    records: list[CorporateActionRecord] = []
    for kind, items in (raw or {}).items():
        for item in items or []:
            symbol = item.get("symbol") or item.get("source_symbol") or item.get("old_symbol")
            ex = item.get("ex_date") or item.get("effective_date") or item.get("process_date")
            if not symbol or not ex:
                log.warning("skipping corporate action without symbol/date: %s", kind)
                continue
            ex_date = date.fromisoformat(str(ex)[:10])
            ca_id = str(item.get("id") or f"{kind}:{symbol}:{ex_date}:{item.get('rate', '')}"
                        f":{item.get('new_rate', '')}:{item.get('old_rate', '')}")
            if kind in _SPLIT_KEYS:
                ratio = float(item["new_rate"]) / float(item["old_rate"])
                records.append(CorporateActionRecord(ca_id, symbol, "split", ex_date, split_ratio=ratio, raw=item))
            elif kind == "stock_dividends":
                ratio = 1.0 + float(item["rate"])
                records.append(CorporateActionRecord(ca_id, symbol, "split", ex_date, split_ratio=ratio, raw=item))
            elif kind == "cash_dividends":
                records.append(
                    CorporateActionRecord(ca_id, symbol, "cash_dividend", ex_date, cash_rate=float(item["rate"]), raw=item)
                )
            else:
                records.append(CorporateActionRecord(ca_id, symbol, "other", ex_date, raw={"kind": kind, **item}))
    return records


# ----------------------------------------------------------------- adapter


class AlpacaSource:
    """:class:`MarketDataSource` backed by Alpaca's REST API (free tier: IEX feed)."""

    def __init__(self, runtime: Runtime, limiter: RateLimiter | None = None) -> None:
        enforce_paper_only(runtime.settings, runtime.secrets)
        cfg = runtime.settings.alpaca
        key = runtime.secrets.require(Secrets.ALPACA_API_KEY)
        secret = runtime.secrets.require(Secrets.ALPACA_SECRET_KEY)

        self._feed = DataFeed(cfg.feed)
        self.limiter = limiter or RateLimiter(cfg.max_calls_per_minute, 60.0)
        self._stock = StockHistoricalDataClient(key, secret)
        self._news = NewsClient(key, secret)
        self._corporate = CorporateActionsClient(key, secret, raw_data=True)
        self._trading = make_trading_client(runtime)
        # alpaca-py paginates internally through ``client.get``. Wrapping it means every
        # HTTP request, including each page, counts against the rate limit.
        for client in (self._stock, self._news, self._corporate, self._trading):
            client.get = self.limiter.wrap(client.get)  # type: ignore[method-assign]

    def get_calendar(self, start: date, end: date) -> list[CalendarDay]:
        days = self._trading.get_calendar(GetCalendarRequest(start=start, end=end))
        return [calendar_from_alpaca(day) for day in days]

    def get_daily_bars(
        self, symbols: list[str], start: date, end: date, adjustment: Adjustment
    ) -> list[BarRecord]:
        request = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            timeframe=TimeFrame.Day,
            start=datetime.combine(start, time(0, 0), tzinfo=NY).astimezone(UTC),
            end=min(
                datetime.combine(end + timedelta(days=1), time(0, 0), tzinfo=NY).astimezone(UTC),
                datetime.now(UTC),
            ),
            adjustment=AlpacaAdjustment(adjustment),
            feed=self._feed,
        )
        return self._bars(request)

    def get_minute_bars(self, symbols: list[str], start: datetime, end: datetime) -> list[BarRecord]:
        request = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            timeframe=TimeFrame.Minute,
            start=to_utc(start),
            end=min(to_utc(end), datetime.now(UTC)),
            adjustment=AlpacaAdjustment.RAW,
            feed=self._feed,
        )
        return [bar for bar in self._bars(request) if to_utc(start) <= bar.ts < to_utc(end)]

    def _bars(self, request: StockBarsRequest) -> list[BarRecord]:
        barset = self._stock.get_stock_bars(request)
        return [bar_from_alpaca(bar) for bars in barset.data.values() for bar in bars]

    def get_news(
        self, symbols: list[str], start: datetime, end: datetime, limit: int, include_content: bool = False
    ) -> list[NewsRecord]:
        request = NewsRequest(
            symbols=",".join(symbols),
            start=to_utc(start),
            end=to_utc(end),
            sort="desc",
            limit=limit,
            include_content=include_content,
        )
        newsset = self._news.get_news(request)
        return [news_from_alpaca(item) for item in newsset.data.get("news", [])]

    def get_corporate_actions(self, symbols: list[str], start: date, end: date) -> list[CorporateActionRecord]:
        request = CorporateActionsRequest(symbols=list(symbols), start=start, end=end)
        raw = self._corporate.get_corporate_actions(request)
        return corporate_actions_from_raw(raw)  # type: ignore[arg-type]
