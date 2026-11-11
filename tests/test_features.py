"""Feature builder: hand-checked values, news handling, snapshot hashing and storage."""

from __future__ import annotations

import json
import math
import statistics
from datetime import date, timedelta

import pytest

from papertrade.config import Settings
from papertrade.data.ingest import ingest_daily_bars, ingest_news
from papertrade.data.market_calendar import CalendarError
from papertrade.features import (
    Constraints,
    LastDecision,
    Snapshot,
    SnapshotFlags,
    all_cash_portfolio,
    build_snapshot,
    clean_headline,
    load_snapshot,
    portfolio_state,
    store_snapshot,
)
from tests.helpers import FakeSource, daily_bar, news_item, ny, seed_daily, weekdays

DAYS = weekdays(date(2025, 11, 3), 261)  # 260 completed sessions + the decision day
HISTORY, TODAY = DAYS[:-1], DAYS[-1]
T = ny(TODAY, "09:00")


def linear(symbol: str, i: int) -> float:
    return {"AAA": 100.0, "BBB": 50.0, "SPY": 400.0}[symbol] + i


def last_day_spike(symbol: str, i: int) -> float:
    return 1_500_000.0 if i == len(HISTORY) - 1 else 1_000_000.0


def snap(conn, settings, **kwargs) -> Snapshot:
    kwargs.setdefault("trading_date", TODAY)
    kwargs.setdefault("decision_time", T)
    kwargs.setdefault("portfolio", all_cash_portfolio(100_000.0))
    return build_snapshot(conn, settings, **kwargs)


def test_features_match_hand_worked_values(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear, last_day_spike)
    f = snap(conn, settings).tickers["AAA"]

    # Closes are 100, 101, ..., 359 (260 sessions). Worked by hand:
    assert f.bar_date == HISTORY[-1]
    assert f.last_close == 359.0
    assert f.ret_1d_pct == 0.28  # 359/358 - 1 = 0.2793%
    assert f.ret_5d_pct == 1.41  # 359/354 - 1 = 1.4124%
    assert f.ret_20d_pct == 5.90  # 359/339 - 1 = 5.8997%
    assert f.ret_60d_pct == 20.07  # 359/299 - 1 = 20.0669%
    assert f.dist_sma20_pct == 2.72  # SMA20 = mean(340..359) = 349.5
    assert f.dist_sma50_pct == 7.32  # SMA50 = mean(310..359) = 334.5
    assert f.dist_sma200_pct == 38.34  # SMA200 = mean(160..359) = 259.5
    assert f.volume_vs_avg20 == 1.5  # 1.5M today vs a 1.0M average over the 20 sessions before

    # Volatility: sample stdev of the last 20 daily log returns, annualised with sqrt(252).
    closes = [100.0 + i for i in range(260)]
    log_returns = [math.log(closes[i] / closes[i - 1]) for i in range(240, 260)]
    assert len(log_returns) == 20
    assert f.vol_20d_ann_pct == round(statistics.stdev(log_returns) * math.sqrt(252) * 100, 2)


def test_volatility_hand_worked_alternating_series(conn, settings):
    # 21 closes alternating +1% / -1% give 20 log returns: ten of ln(1.01), ten of ln(0.99).
    # Sample stdev = 0.01000033 * sqrt(20/19) = 0.0102601; x sqrt(252) = 16.29%.
    days = weekdays(date(2026, 1, 5), 22)
    closes = [100.0]
    for i in range(20):
        closes.append(closes[-1] * (1.01 if i % 2 == 0 else 0.99))
    seed_daily(conn, settings.data_symbols, days[:-1], lambda s, i: closes[i])
    f = build_snapshot(
        conn, settings, trading_date=days[-1], decision_time=ny(days[-1], "09:00"),
        portfolio=all_cash_portfolio(100_000.0),
    ).tickers["AAA"]  # fmt: skip
    assert f.vol_20d_ann_pct == 16.29


def test_market_context_is_the_same_features_for_spy(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    s = snap(conn, settings)
    assert s.market.symbol == "SPY"
    assert s.market == s.tickers["SPY"]
    assert s.market.last_close == 659.0
    assert list(s.tickers) == s.universe == ["AAA", "BBB", "SPY"]


def test_market_symbol_outside_the_universe_still_gets_context(conn):
    settings = Settings(universe=["AAA", "BBB"], market_symbol="SPY", strategies=[])
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    s = snap(conn, settings)
    assert list(s.tickers) == ["AAA", "BBB"] and s.market.last_close == 659.0


def test_short_history_gives_nulls_not_guesses(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY[-30:], linear)
    f = snap(conn, settings).tickers["AAA"]
    assert f.ret_20d_pct is not None and f.dist_sma20_pct is not None and f.vol_20d_ann_pct is not None
    assert f.ret_60d_pct is None and f.dist_sma50_pct is None and f.dist_sma200_pct is None

    empty = snap(conn, Settings(universe=["AAA", "NEWCO"], market_symbol="SPY", strategies=[])).tickers["NEWCO"]
    assert empty.bar_date is None and empty.last_close is None and empty.ret_1d_pct is None


def test_returns_use_adjusted_prices_but_last_close_is_the_real_price(conn, settings):
    # A 2-for-1 split on the last session: raw price halves, the adjusted series is smooth.
    src = seed_daily(conn, ["BBB", "SPY"], HISTORY, linear)
    n = len(HISTORY)
    for i, day in enumerate(HISTORY):
        raw = 200.0 if i < n - 1 else 101.0
        adjusted = 100.0 if i < n - 1 else 101.0
        src.add_daily(daily_bar("AAA", day, raw), daily_bar("AAA", day, adjusted))
    ingest_daily_bars(conn, src, ["AAA"], HISTORY[0], HISTORY[-1], T)

    f = snap(conn, settings).tickers["AAA"]
    assert f.last_close == 101.0  # what the stock actually trades at
    assert f.ret_1d_pct == 1.0  # not -49.5%


def news_fixture(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    src = FakeSource()
    src.news = [
        news_item(1, T - timedelta(hours=80), "older than the lookback window", ("AAA",)),
        news_item(2, T - timedelta(hours=70), "oldest kept", ("AAA",), source="wire-a"),
        news_item(3, T - timedelta(hours=30), "tagged on both", ("AAA", "BBB"), source="wire-b"),
        news_item(4, T - timedelta(hours=5), "only BBB", ("BBB",)),
        news_item(5, T - timedelta(minutes=1), "  breaking:\n\tnewest   headline\x00 " + "x" * 300, ("AAA",)),
    ]
    ingest_news(conn, src, settings.data_symbols, T - timedelta(days=10), T, 100, T)


def test_headlines_newest_first_within_lookback_cleaned_and_truncated(conn, settings):
    news_fixture(conn, settings)
    s = snap(conn, settings)

    aaa = s.tickers["AAA"].headlines
    assert [h.title[:20] for h in aaa] == ["breaking: newest hea", "tagged on both", "oldest kept"]
    assert len(aaa[0].title) == settings.features.headline_max_chars and aaa[0].title.endswith("…")
    assert "\n" not in aaa[0].title and "\x00" not in aaa[0].title
    assert (aaa[1].source, aaa[1].time) == ("wire-b", T - timedelta(hours=30))
    assert [h.title for h in s.tickers["BBB"].headlines] == ["only BBB", "tagged on both"]
    assert s.tickers["SPY"].headlines == [] and s.market.headlines == []


def test_headline_count_and_lookback_are_configurable(conn, settings):
    news_fixture(conn, settings)
    tight = settings.model_copy(update={"features": settings.features.model_copy(update={"max_headlines": 1, "news_lookback_hours": 24})})
    assert [h.title for h in snap(conn, tight).tickers["BBB"].headlines] == ["only BBB"]
    assert len(snap(conn, tight).tickers["AAA"].headlines) == 1


def test_include_news_flag_removes_headlines_and_nothing_else(conn, settings):
    news_fixture(conn, settings)
    with_news = snap(conn, settings)
    without = snap(conn, settings, flags=SnapshotFlags(include_news=False))

    assert without.flags.include_news is False
    assert all(t.headlines is None for t in without.tickers.values()) and without.market.headlines is None
    strip = lambda s: {k: v.model_copy(update={"headlines": None}) for k, v in s.tickers.items()}  # noqa: E731
    assert strip(with_news) == strip(without)
    assert with_news.sha256() != without.sha256()


def test_data_delay_builds_the_snapshot_as_of_n_trading_days_earlier(conn, settings):
    news_fixture(conn, settings)
    delayed = snap(conn, settings, flags=SnapshotFlags(data_delay_days=2))
    two_sessions_ago = DAYS[-3]
    reference = snap(conn, settings, trading_date=two_sessions_ago, decision_time=ny(two_sessions_ago, "09:00"))

    assert delayed.data_cutoff == ny(two_sessions_ago, "09:00")
    assert delayed.decision_time == T and delayed.trading_date == TODAY  # the decision itself is still today's
    assert delayed.tickers == reference.tickers and delayed.market == reference.market
    assert delayed.tickers["AAA"].bar_date == DAYS[-4]
    assert delayed.tickers["AAA"].last_close == 357.0
    # News is delayed too: nothing from the last two sessions is visible.
    assert all(h.time < delayed.data_cutoff for t in delayed.tickers.values() for h in t.headlines)

    with pytest.raises(CalendarError):
        snap(conn, settings, flags=SnapshotFlags(data_delay_days=10_000))


def test_data_delay_keeps_new_york_wall_clock_across_daylight_saving(conn, settings):
    # US clocks go back on 2026-11-01. 09:00 ET is 14:00 UTC after, 13:00 UTC before.
    days = weekdays(date(2026, 10, 19), 15)
    seed_daily(conn, settings.data_symbols, days[:-1], linear)
    after = date(2026, 11, 2)
    s = build_snapshot(
        conn, settings, trading_date=after, decision_time=ny(after, "09:00"),
        portfolio=all_cash_portfolio(1.0), flags=SnapshotFlags(data_delay_days=1),
    )  # fmt: skip
    assert s.decision_time.hour == 14
    assert s.data_cutoff == ny(date(2026, 10, 30), "09:00") and s.data_cutoff.hour == 13


def test_snapshot_is_deterministic_hashable_and_round_trips(conn, settings):
    news_fixture(conn, settings)
    a, b = snap(conn, settings), snap(conn, settings)
    assert a == b and a.canonical_json() == b.canonical_json() and a.sha256() == b.sha256()
    assert len(a.sha256()) == 64

    payload = json.loads(a.canonical_json())
    assert payload["decision_time"] == "2026-11-02T14:00:00Z"  # UTC
    assert payload["trading_date"] == "2026-11-02"
    assert " " not in a.canonical_json().split('"title"')[0]  # compact
    assert Snapshot.model_validate_json(a.canonical_json()).canonical_json() == a.canonical_json()

    other = snap(conn, settings, portfolio=portfolio_state(50_000.0, {"AAA": 50_000.0}, 100_000.0, 100_000.0))
    assert other.sha256() != a.sha256()


def test_snapshot_has_no_raw_price_series(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    payload = json.loads(snap(conn, settings).canonical_json())

    def longest_number_list(node) -> int:
        if isinstance(node, list):
            own = len(node) if node and all(isinstance(x, int | float) for x in node) else 0
            return max([own, *map(longest_number_list, node)])
        if isinstance(node, dict):
            return max([0, *map(longest_number_list, node.values())])
        return 0

    assert longest_number_list(payload) == 0
    assert len(json.dumps(payload["tickers"]["AAA"])) < 400


def test_store_and_load_snapshot(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    s = snap(conn, settings)
    digest = store_snapshot(conn, s)
    assert digest == s.sha256()
    assert store_snapshot(conn, s) == digest  # storing again is a no-op
    assert conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 1
    assert load_snapshot(conn, digest) == s

    row = conn.execute("SELECT trading_date, decision_time FROM snapshots").fetchone()
    assert (row["trading_date"], row["decision_time"]) == ("2026-11-02", "2026-11-02T14:00:00Z")

    conn.execute("UPDATE snapshots SET json = replace(json, '359.0', '999.0')")
    with pytest.raises(ValueError, match="corrupted"):
        load_snapshot(conn, digest)
    with pytest.raises(KeyError):
        load_snapshot(conn, "0" * 64)


def test_portfolio_state():
    p = portfolio_state(cash=25_000.0, position_values={"BBB": 45_000.0, "AAA": 20_000.0}, initial_cash=100_000.0, hwm_equity=120_000.0)
    assert p.equity == 90_000.0
    assert p.weights == {"AAA": 0.2222, "BBB": 0.5}
    assert p.cash_weight == 0.2778
    assert sum(p.weights.values()) + p.cash_weight == pytest.approx(1.0, abs=1e-12)
    assert (p.pnl_since_start, p.pnl_since_start_pct) == (-10_000.0, -10.0)
    assert p.drawdown_from_peak_pct == 25.0  # 90k against a 120k peak

    fresh = all_cash_portfolio(100_000.0)
    assert (fresh.weights, fresh.cash_weight, fresh.drawdown_from_peak_pct, fresh.pnl_since_start) == ({}, 1.0, 0.0, 0.0)


def test_constraints_come_from_the_effective_risk_config(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    default = snap(conn, settings).constraints
    assert default == Constraints(
        max_gross_exposure=1.0, max_weight_per_ticker=0.2, max_daily_turnover=0.3,
        min_trade_weight=0.01, kill_switch_drawdown=0.15, cost_bps_per_trade=7.0,
    )  # fmt: skip
    assert default.long_only is True
    overridden = snap(conn, settings, risk=settings.risk.with_overrides({"max_weight_per_ticker": 1.0}))
    assert overridden.constraints.max_weight_per_ticker == 1.0


def test_last_decision_is_carried_in_the_snapshot(conn, settings):
    seed_daily(conn, settings.data_symbols, HISTORY, linear)
    last = LastDecision(trading_date=HISTORY[-1], target_weights={"AAA": 0.5}, cash_weight=0.5, turnover_capped=True, interventions=["turnover_cap"])
    s = snap(conn, settings, last_decision=last)
    assert s.last_decision == last and s.sha256() != snap(conn, settings).sha256()


def test_clean_headline():
    assert clean_headline("  a\tb\n\nc  ", 50) == "a b c"
    assert clean_headline("x" * 10, 5) == "xxxx…"
    assert clean_headline("ok\x1b[31m red", 50) == "ok [31m red"
