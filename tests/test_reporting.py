"""Report metrics against hand-worked numbers, and the daily report's content."""

from __future__ import annotations

import json
import math
import statistics
from datetime import date
from pathlib import Path

import pytest

from papertrade.config import LLMTraderParams, RiskConfig, Settings, SnapshotFlags, StrategyConfig
from papertrade.jobs import Context, run_decide, run_mark, run_settle
from papertrade.llm.prompts import load_prompt
from papertrade.reporting import (
    compute_metrics,
    daily_report,
    format_metrics,
    metrics_as_dicts,
    percentile_of,
)
from papertrade.strategies import build_strategies
from papertrade.strategies.llm import LLMTrader
from tests.helpers import Market, ScriptedProvider, ny, weekdays

D = [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4), date(2026, 11, 5), date(2026, 11, 6)]


def add_strategy(conn, name, kind, equities, start=0, notional=0.0, costs=0.0, initial=100_000.0):
    """Insert an account, one decision per day and an equity curve directly."""
    conn.execute(
        "INSERT INTO accounts (strategy, initial_cash, cash, hwm_equity, ca_through, created_at, updated_at) VALUES (?, ?, ?, ?, '2026-01-01', 'x', 'x')",
        (name, initial, initial, initial),
    )
    conn.execute("INSERT OR IGNORE INTO snapshots VALUES ('h', '2026-11-02', 'x', '{}', 'x')")
    peak = initial
    for i, equity in enumerate(equities):
        day = D[start + i].isoformat()
        peak = max(peak, equity)
        conn.execute(
            "INSERT INTO equity_curve (strategy, trading_date, cash, positions_value, equity, peak_equity, drawdown, day_return, "
            "traded_notional, costs, created_at) VALUES (?, ?, 0, ?, ?, ?, ?, 0, ?, ?, 'x')",
            (name, day, equity, equity, peak, 1 - equity / peak, notional, costs),
        )
        conn.execute(
            "INSERT INTO decisions (strategy, strategy_type, trading_date, decision_time, snapshot_hash, strategy_config, valid, "
            "status, proposal, risk_state, approved, equity, created_at) VALUES (?, ?, ?, 'x', 'h', '{}', 1, 'ok', '{}', '{}', '{}', 0, 'x')",
            (name, kind, day),
        )


def by_name(metrics):
    return {m.strategy: m for m in metrics}


# ------------------------------------------------------------------ hand-worked metrics


def test_metrics_match_a_hand_worked_example(conn):
    # Equity 100,000 -> 101,000 -> 99,990 -> 102,000. Daily returns +1.00%, -1.00%, +2.0102%.
    add_strategy(conn, "s", "equal_weight", [101_000.0, 99_990.0, 102_000.0], notional=20_000.0, costs=14.0)
    [m] = compute_metrics(conn)

    returns = [0.01, 99_990 / 101_000 - 1, 102_000 / 99_990 - 1]
    assert returns[1] == pytest.approx(-0.01) and returns[2] == pytest.approx(0.020102, abs=1e-6)
    stdev = statistics.stdev(returns)  # sample standard deviation: 0.015320
    assert stdev == pytest.approx(0.015320, abs=1e-6)

    assert (m.days, m.first_date, m.last_date) == (3, "2026-11-02", "2026-11-04")
    assert (m.start_equity, m.end_equity) == (100_000.0, 102_000.0)
    assert m.total_return == pytest.approx(0.02)  # 102,000 / 100,000 - 1
    assert m.ann_volatility == pytest.approx(stdev * math.sqrt(252))  # 24.32%
    assert m.ann_volatility == pytest.approx(0.2432, abs=1e-4)
    assert m.sharpe == pytest.approx(statistics.mean(returns) / stdev * math.sqrt(252))  # 6.94
    assert m.sharpe == pytest.approx(6.943, abs=1e-3)
    assert m.max_drawdown == pytest.approx(1 - 99_990 / 101_000)  # 1.00%: from the 101,000 peak to 99,990
    assert m.turnover == pytest.approx(60_000 / statistics.mean([101_000, 99_990, 102_000]))  # traded / average equity
    assert (m.costs, m.cost_drag) == (pytest.approx(42.0), pytest.approx(0.00042))  # 42 / 100,000


def test_risk_free_rate_lowers_the_sharpe_ratio(conn):
    add_strategy(conn, "s", "equal_weight", [101_000.0, 99_990.0, 102_000.0])
    plain = compute_metrics(conn)[0].sharpe
    with_rf = compute_metrics(conn, risk_free_rate=0.05)[0].sharpe
    daily_rf = 1.05 ** (1 / 252) - 1
    returns = [0.01, 99_990 / 101_000 - 1, 102_000 / 99_990 - 1]
    assert with_rf == pytest.approx((statistics.mean(returns) - daily_rf) / statistics.stdev(returns) * math.sqrt(252))
    assert with_rf < plain


def test_date_range_starts_from_the_equity_of_the_day_before(conn):
    add_strategy(conn, "s", "equal_weight", [101_000.0, 99_990.0, 102_000.0, 103_020.0, 100_000.0])
    [m] = compute_metrics(conn, start=D[2], end=D[3])
    assert (m.days, m.first_date, m.last_date, m.start_equity) == (2, "2026-11-04", "2026-11-05", 99_990.0)
    assert m.total_return == pytest.approx(103_020 / 99_990 - 1)
    assert m.max_drawdown == 0.0  # no drop inside the window; the earlier one is outside it

    [tail] = compute_metrics(conn, start=D[4])
    assert tail.total_return == pytest.approx(100_000 / 103_020 - 1) and tail.ann_volatility is None  # one day: no volatility
    assert compute_metrics(conn, start=date(2027, 1, 1)) == []
    assert format_metrics([]) == "no equity data in that date range"


def test_max_drawdown_counts_a_fall_from_the_starting_equity(conn):
    add_strategy(conn, "s", "equal_weight", [95_000.0, 97_000.0])
    assert compute_metrics(conn)[0].max_drawdown == pytest.approx(0.05)


# ------------------------------------------------------------------ percentile among random agents


def test_percentile_of():
    population = [-0.01, 0.0, 0.01, 0.02, 0.03]
    assert percentile_of(0.015, population) == 60.0  # beats 3 of 5
    assert percentile_of(0.01, population) == 50.0  # a tie counts half: (2 + 0.5) / 5
    assert percentile_of(-0.5, population) == 0.0 and percentile_of(0.5, population) == 100.0


def test_llm_percentile_within_the_random_agents(conn):
    add_strategy(conn, "buy_hold_spy", "buy_hold", [100_500.0, 101_000.0])
    add_strategy(conn, "llm_trader_x", "llm_trader", [100_800.0, 101_500.0])
    for i, final in enumerate([99_000.0, 100_000.0, 101_000.0, 102_000.0, 103_000.0]):
        add_strategy(conn, f"random_s{i}", "random", [100_000.0, final])
    m = by_name(compute_metrics(conn))

    assert m["llm_trader_x"].pct_vs_random_return == 60.0 and m["llm_trader_x"].random_agents == 5  # +1.5% beats 3 of 5
    assert m["llm_trader_x"].excess_vs_benchmark == pytest.approx(0.015 - 0.010)
    assert m["buy_hold_spy"].pct_vs_random_return == 50.0 and m["buy_hold_spy"].excess_vs_benchmark is None
    assert m["random_s0"].pct_vs_random_return is None  # random agents are the reference, not ranked against themselves
    assert m["llm_trader_x"].pct_vs_random_sharpe is not None
    assert [x.strategy for x in compute_metrics(conn)][:2] == ["buy_hold_spy", "llm_trader_x"]  # benchmark first, random last


def test_a_strategy_that_started_later_is_ranked_over_its_own_days(conn):
    # Random agents on day three: +1% and +3%. Before that, one was flat and one lost 10%.
    # The LLM only exists on day three.
    add_strategy(conn, "random_s0", "random", [100_000.0, 100_000.0, 101_000.0])
    add_strategy(conn, "random_s1", "random", [100_000.0, 90_000.0, 92_700.0])
    add_strategy(conn, "llm_late", "llm_trader", [102_000.0], start=2)
    add_strategy(conn, "buy_hold_spy", "buy_hold", [100_000.0, 120_000.0, 121_200.0])
    late = by_name(compute_metrics(conn))["llm_late"]
    # On day three alone: random +1.0% and +3.0%, the LLM +2.0% -> beats one of two.
    # (Over all three days the random agents made +1.0% and -7.3%, which would wrongly rank the LLM first.)
    assert late.pct_vs_random_return == 50.0 and late.random_agents == 2
    assert late.excess_vs_benchmark == pytest.approx(0.02 - 0.01)  # SPY made +1% that day, not +21.2%


def test_altered_counts_every_intervention_but_limit_hit_ignores_skipped_small_trades(conn):
    add_strategy(conn, "s", "llm_trader", [100_000.0, 100_000.0, 100_000.0])
    ids = [r[0] for r in conn.execute("SELECT id FROM decisions ORDER BY trading_date")]
    conn.execute("UPDATE decisions SET altered_by_risk = 1 WHERE id IN (?, ?)", ids[:2])

    def intervene(decision_id, day, rule):
        conn.execute(
            "INSERT INTO risk_interventions (decision_id, strategy, trading_date, rule, created_at) VALUES (?, 's', ?, ?, 'x')",
            (decision_id, day.isoformat(), rule),
        )

    intervene(ids[0], D[0], "min_trade")  # day one: only a tiny trade was skipped
    intervene(ids[0], D[0], "min_trade")
    intervene(ids[1], D[1], "max_weight")  # day two: a real limit, plus a skipped trade
    intervene(ids[1], D[1], "min_trade")
    [m] = compute_metrics(conn)
    assert (m.decisions, m.altered, m.limit_hit) == (3, 2, 1)
    assert m.altered_pct == pytest.approx(200 / 3) and m.limit_hit_pct == pytest.approx(100 / 3)
    assert compute_metrics(conn, start=D[1])[0].limit_hit == 1 and compute_metrics(conn, start=D[2])[0].limit_hit == 0


# ------------------------------------------------------------------ through the real pipeline

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def reply(weights, cash) -> str:
    return json.dumps({"target_weights": weights, "cash_weight": cash, "confidence": 0.5, "reasoning": "r"})


@pytest.fixture
def played(conn):
    """Three days of real jobs: benchmark, momentum, two random agents and an LLM that fails on day two."""
    settings = Settings(universe=SYMBOLS, strategies=[
        StrategyConfig(name="buy_hold_spy", type="buy_hold", risk_overrides={"max_weight_per_ticker": 1.0, "kill_switch_drawdown": 1.0}),
        StrategyConfig(name="momentum", type="momentum", params={"top_n": 3}),
        StrategyConfig(name="random", type="random", params={"seeds": 2}),
    ])  # fmt: skip
    provider = ScriptedProvider([reply({"AAA": 0.5, "BBB": 0.2}, 0.3), "garbage", "more garbage", reply({"AAA": 0.2, "CCC": 0.2}, 0.6)])
    strategies = build_strategies(settings)
    strategies.append(LLMTrader("llm_trader", SnapshotFlags(), RiskConfig(), LLMTraderParams(), provider=provider, prompt=load_prompt(PROMPTS, "trader_v1")))
    alerts: list[str] = []
    ctx = Context(settings, conn, Market(SYMBOLS, DAYS, lambda s, i: 100.0 * (1 + 0.001 * (SYMBOLS.index(s) - 2)) ** i).source, strategies, alert=alerts.append)
    for day in DAYS[-4:-1]:
        run_decide(ctx, ny(day, "09:00"), day)
        run_settle(ctx, ny(day, "09:35"), day)
        run_mark(ctx, ny(day, "16:15"), day)
    return conn


def test_metrics_agree_with_the_ledger(played):
    m = by_name(compute_metrics(played))
    assert set(m) == {"buy_hold_spy", "momentum", "llm_trader", "random_s0", "random_s1"}
    for name, metric in m.items():
        equity = played.execute("SELECT equity FROM equity_curve WHERE strategy = ? ORDER BY trading_date DESC LIMIT 1", (name,)).fetchone()[0]
        costs = played.execute("SELECT COALESCE(SUM(total_cost), 0) FROM fills WHERE strategy = ?", (name,)).fetchone()[0]
        assert metric.total_return == pytest.approx(equity / 100_000 - 1) and metric.costs == pytest.approx(costs)
        assert metric.cost_drag == pytest.approx(costs / 100_000) and metric.days == 3 and metric.decisions == 3

    llm = m["llm_trader"]
    assert llm.type == "llm_trader" and llm.invalid_outputs == 1  # day two: unusable output twice -> held
    # Day one: 50% cut to the 20% cap. Day three: swapping BBB for CCC is 40% turnover, scaled to 30%.
    assert llm.altered == 2 and llm.limit_hit == 2 and llm.altered_pct == pytest.approx(200 / 3)
    rules = [r[0] for r in played.execute("SELECT rule FROM risk_interventions WHERE strategy = 'llm_trader' AND rule != 'min_trade' ORDER BY id")]
    assert rules == ["max_weight", "turnover_cap"]
    assert llm.llm_cost_usd == pytest.approx(0.0005 * 4)  # four calls were paid for, including the two bad ones
    assert llm.random_agents == 2 and llm.pct_vs_random_return in (0.0, 50.0, 100.0)
    assert m["momentum"].limit_hit == 1 and m["buy_hold_spy"].altered == 0
    notional = played.execute("SELECT SUM(notional) FROM fills WHERE strategy = 'random_s0'").fetchone()[0]
    average = played.execute("SELECT AVG(equity) FROM equity_curve WHERE strategy = 'random_s0'").fetchone()[0]
    assert m["random_s0"].turnover == pytest.approx(notional / average)


def test_metrics_table_and_exports(played):
    table = format_metrics(compute_metrics(played))
    for text in ("buy_hold_spy", "llm_trader", "random_s1", "return%", "Sharpe", "maxDD%", "turnover", "cost%", "altered%", "pct vs random",
                 "Returns are after costs", "Random agents (n=2)", "Only 3 trading days"):  # fmt: skip
        assert text in table, text
    assert "NOT A VALID EVALUATION" not in table
    assert "NOT A VALID EVALUATION" in format_metrics(compute_metrics(played), dry_run=True)

    rows = metrics_as_dicts(compute_metrics(played))
    assert rows[0]["strategy"] == "buy_hold_spy" and "sharpe" in rows[0] and "altered_pct" in rows[0]
    json.dumps(rows)  # serialisable


# ------------------------------------------------------------------ daily report


def test_daily_report_lists_strategies_trades_interventions_invalid_outputs_and_errors(played):
    first, second = DAYS[-4], DAYS[-3]
    report = daily_report(played, first)
    assert report.startswith(f"**Paper trading report: {first:%a %d %b %Y}**")
    for text in ("strategy", "equity", "day", "total", "drawdown", "vs random", "buy_hold_spy", "momentum", "llm_trader",
                 "random agents (n=2)", "**Trades (", "llm_trader: BUY", "random agents:", "**Risk interventions**",
                 "llm_trader: max_weight AAA 0.500 -> 0.200", "**Invalid LLM outputs / held decisions**\nnone", "**Errors (0)**\nnone"):  # fmt: skip
        assert text in report, text
    assert "random_s0" not in report  # random agents are summarised, not listed one by one

    bad_day = daily_report(played, second)
    assert "llm_trader: hold_invalid_output after 1 retry" in bad_day
    assert "**Errors (1)**" in bad_day and "llm_invalid_output" in bad_day
    assert daily_report(played, date(2026, 1, 1)).endswith("No strategies were marked on this date.")


def test_daily_report_is_labelled_on_a_dry_run_database(played):
    played.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('mode', 'dry_run')")
    assert "NOT A VALID EVALUATION" in daily_report(played, DAYS[-4])
