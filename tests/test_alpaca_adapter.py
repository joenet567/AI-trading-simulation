"""Conversions from alpaca-py objects, built from raw API-shaped dicts. No network."""

from __future__ import annotations

from datetime import UTC, date, datetime

from alpaca.data.models.bars import BarSet
from alpaca.data.models.news import NewsSet
from alpaca.trading.models import Calendar

from papertrade.config import Runtime, Secrets, Settings
from papertrade.data import alpaca_source
from papertrade.data.alpaca_source import (
    bar_from_alpaca,
    calendar_from_alpaca,
    corporate_actions_from_raw,
    news_from_alpaca,
)
from papertrade.data.ratelimit import RateLimiter
from papertrade.timeutil import ny_date


def test_bar_conversion_and_session_date():
    barset = BarSet({"AAPL": [{"t": "2026-11-10T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100, "n": 10, "vw": 1.2}]})
    bar = bar_from_alpaca(barset.data["AAPL"][0])
    assert (bar.symbol, bar.close, bar.volume, bar.vwap, bar.trade_count) == ("AAPL", 1.5, 100.0, 1.2, 10.0)
    assert bar.ts == datetime(2026, 11, 10, 5, tzinfo=UTC)
    assert ny_date(bar.ts) == date(2026, 11, 10)  # midnight New York stamp maps to its session


def test_news_conversion():
    newsset = NewsSet({"news": [{
        "id": 7, "headline": "Apple does a thing", "source": "benzinga", "url": None, "summary": "",
        "created_at": "2026-11-10T12:00:00Z", "updated_at": "2026-11-10T12:05:00Z",
        "symbols": ["AAPL", "MSFT"], "author": "a", "content": "", "images": [],
    }]})  # fmt: skip
    item = news_from_alpaca(newsset.data["news"][0])
    assert (item.id, item.headline, item.source, item.symbols) == (7, "Apple does a thing", "benzinga", ("AAPL", "MSFT"))
    assert item.updated_at == datetime(2026, 11, 10, 12, 5, tzinfo=UTC)


def test_calendar_times_are_new_york_wall_clock_including_early_close():
    winter = calendar_from_alpaca(Calendar(date="2026-11-27", open="09:30", close="13:00"))  # day after Thanksgiving
    assert winter.open == datetime(2026, 11, 27, 14, 30, tzinfo=UTC)
    assert winter.close == datetime(2026, 11, 27, 18, 0, tzinfo=UTC)
    summer = calendar_from_alpaca(Calendar(date="2026-07-01", open="09:30", close="16:00"))
    assert summer.open == datetime(2026, 7, 1, 13, 30, tzinfo=UTC)


def test_corporate_action_conversion():
    records = corporate_actions_from_raw({
        "forward_splits": [{"id": "a1", "symbol": "NVDA", "new_rate": 10, "old_rate": 1, "ex_date": "2024-06-10", "process_date": "2024-06-10"}],
        "reverse_splits": [{"id": "a2", "symbol": "XYZ", "new_rate": 1, "old_rate": 8, "ex_date": "2025-01-02", "process_date": "2025-01-02"}],
        "cash_dividends": [{"id": "a3", "symbol": "SPY", "rate": 1.75, "special": False, "ex_date": "2024-06-21", "process_date": "2024-06-21"}],
        "stock_dividends": [{"symbol": "ABC", "rate": 0.05, "ex_date": "2025-03-03", "process_date": "2025-03-03"}],
        "spin_offs": [{"id": "a5", "source_symbol": "GE", "new_symbol": "GEV", "ex_date": "2024-04-02", "process_date": "2024-04-02"}],
    })  # fmt: skip
    by_symbol = {r.symbol: r for r in records}
    assert (by_symbol["NVDA"].type, by_symbol["NVDA"].split_ratio, by_symbol["NVDA"].ca_id) == ("split", 10.0, "a1")
    assert by_symbol["XYZ"].split_ratio == 0.125
    assert (by_symbol["SPY"].type, by_symbol["SPY"].cash_rate, by_symbol["SPY"].ex_date) == ("cash_dividend", 1.75, date(2024, 6, 21))
    assert (by_symbol["ABC"].type, by_symbol["ABC"].split_ratio) == ("split", 1.05)
    assert by_symbol["ABC"].ca_id  # synthesised when the API gives no id
    assert by_symbol["GE"].type == "other"  # kept so the ledger can alert on it
    assert corporate_actions_from_raw({}) == []


def test_every_http_request_goes_through_the_rate_limiter(tmp_path):
    secrets = Secrets({"ALPACA_API_KEY": "PKTESTKEY000000001", "ALPACA_SECRET_KEY": "testsecret0001"})
    limiter = RateLimiter(100, 60.0)
    source = alpaca_source.AlpacaSource(Runtime(Settings(), secrets, tmp_path), limiter)

    pages = iter([
        {"bars": {"AAPL": [{"t": "2026-11-09T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1, "n": 1, "vw": 1}]}, "next_page_token": "p2"},
        {"bars": {"AAPL": [{"t": "2026-11-10T05:00:00Z", "o": 2, "h": 2, "l": 2, "c": 2, "v": 2, "n": 1, "vw": 2}]}, "next_page_token": None},
    ])  # fmt: skip
    # Replace the transport below the limiter: pagination must cost one token per page.
    source._stock._request = lambda method, path, data=None, **kw: next(pages)

    bars = source.get_daily_bars(["AAPL"], date(2026, 11, 9), date(2026, 11, 10), "raw")
    assert [b.close for b in bars] == [1.0, 2.0]
    assert limiter.total_calls == 2
