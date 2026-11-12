"""decide / settle / mark: the full daily flow, idempotency, failure isolation, kill switch."""

from __future__ import annotations

import json
from datetime import date

import pytest

from papertrade import ledger
from papertrade.config import RiskConfig, Settings, SnapshotFlags, StrategyConfig
from papertrade.data.source import CorporateActionRecord
from papertrade.features import load_snapshot
from papertrade.jobs import Context, record_error, run_decide, run_mark, run_settle
from papertrade.redact import MASK, register_secrets
from papertrade.replay import replay_decision
from papertrade.strategies import Proposal, Strategy, build_strategies
from tests.helpers import Market, minute_bar, ny, weekdays

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)  # 6 Jul .. 13 Nov 2026
DRIFT = {"AAA": 0.003, "BBB": 0.002, "CCC": 0.001, "DDD": 0.0, "EEE": -0.001, "SPY": 0.0005}
T0, T1, T2, T3 = DAYS[-5], DAYS[-4], DAYS[-3], DAYS[-2]  # Mon 9 .. Thu 12 Nov


def steady(symbol: str, i: int) -> float:
    return round(100.0 * (1.0 + DRIFT[symbol]) ** i, 4)


def make_settings(**kwargs) -> Settings:
    defaults = dict(
        universe=SYMBOLS,
        strategies=[
            StrategyConfig(name="buy_hold_spy", type="buy_hold", risk_overrides={"max_weight_per_ticker": 1.0, "kill_switch_drawdown": 1.0}),
            StrategyConfig(name="equal_weight", type="equal_weight"),
            StrategyConfig(name="momentum", type="momentum", params={"top_n": 3}),
            StrategyConfig(name="random", type="random", params={"seeds": 2}),
        ],
    )
    return Settings(**{**defaults, **kwargs})


@pytest.fixture
def world(conn):
    market = Market(SYMBOLS, DAYS, steady)
    settings = make_settings()
    alerts: list[str] = []
    ctx = Context(settings, conn, market.source, build_strategies(settings), alert=alerts.append)
    ctx.market, ctx.alerts = market, alerts  # type: ignore[attr-defined]
    return ctx


def run_day(ctx, day, decide="09:00", settle="09:35", mark="16:15"):
    return (
        run_decide(ctx, ny(day, decide), day),
        run_settle(ctx, ny(day, settle), day),
        run_mark(ctx, ny(day, mark), day),
    )


def count(conn, table, where="1=1", *params) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]


def weights(conn, strategy, day) -> dict[str, float]:
    return {
        r["symbol"]: r["weight"]
        for r in conn.execute("SELECT symbol, weight FROM position_marks WHERE strategy = ? AND trading_date = ?", (strategy, day.isoformat()))
    }


# ------------------------------------------------------------------ the daily flow


def test_full_day_decide_settle_mark(world):
    conn = world.conn
    decide = run_decide(world, ny(T0, "09:00"), T0)
    assert decide.status == "done" and decide.counts["decided"] == 5 and decide.counts["failed"] == 0
    assert count(conn, "decisions") == 5 and count(conn, "fills") == 0
    assert count(conn, "orders", "status = 'queued'") == count(conn, "orders") > 0
    # Nothing is bought at decide time: the ledgers are untouched until the open.
    assert all(a.cash == 100_000.0 for a in ledger.list_accounts(conn))

    settle = run_settle(world, ny(T0, "09:35"), T0)
    assert settle.counts["filled"] == count(conn, "orders") and settle.counts["still_queued"] == 0
    assert count(conn, "orders", "status = 'queued'") == 0

    mark = run_mark(world, ny(T0, "16:15"), T0)
    assert mark.counts["marked"] == 5 and count(conn, "equity_curve") == 5
    assert count(conn, "errors") == 0 and world.alerts == []

    assert weights(conn, "buy_hold_spy", T0) == {"SPY": pytest.approx(1.0, abs=1e-6)}
    equal = weights(conn, "equal_weight", T0)
    assert set(equal) == set(SYMBOLS) and all(w == pytest.approx(1 / 6, abs=0.003) for w in equal.values())
    momentum = weights(conn, "momentum", T0)
    assert set(momentum) == {"AAA", "BBB", "CCC"}  # the three best 60-day returns
    assert all(w == pytest.approx(0.20, abs=0.003) for w in momentum.values())  # 1/3 each, cut to the 20% cap

    capped = [dict(r) for r in conn.execute("SELECT symbol, before, after FROM risk_interventions WHERE strategy = 'momentum' ORDER BY symbol")]
    assert [(r["symbol"], round(r["before"], 4), r["after"]) for r in capped] == [("AAA", 0.3333, 0.2), ("BBB", 0.3333, 0.2), ("CCC", 0.3333, 0.2)]
    jobs = {r["job"]: r["status"] for r in conn.execute("SELECT job, status FROM job_runs WHERE trading_date = ?", (T0.isoformat(),))}
    assert jobs == {"decide": "done", "settle": "done", "mark": "done"}


def test_decisions_are_fully_logged(world):
    conn = world.conn
    run_decide(world, ny(T0, "09:00"), T0)
    row = dict(conn.execute("SELECT * FROM decisions WHERE strategy = 'momentum'").fetchone())
    assert (row["strategy_type"], row["trading_date"], row["decision_time"]) == ("momentum", T0.isoformat(), "2026-11-09T14:00:00Z")
    assert (row["status"], row["valid"], row["altered_by_risk"], row["equity"]) == ("ok", 1, 1, 100_000.0)
    config = json.loads(row["strategy_config"])
    assert config["params"]["top_n"] == 3 and config["risk"]["max_weight_per_ticker"] == 0.2 and config["flags"]["include_news"] is True
    assert json.loads(row["risk_state"])["universe"] == SYMBOLS
    assert json.loads(row["approved"])["approved_weights"] == {"AAA": 0.2, "BBB": 0.2, "CCC": 0.2}

    snapshot = load_snapshot(conn, row["snapshot_hash"])  # the exact input, hash-verified
    assert snapshot.trading_date == T0 and snapshot.tickers["AAA"].bar_date == DAYS[-6]
    order = dict(conn.execute("SELECT * FROM orders WHERE strategy = 'momentum' AND symbol = 'AAA'").fetchone())
    assert (order["side"], order["status"], order["eligible_at"]) == ("buy", "queued", "2026-11-09T14:30:00Z")
    assert order["qty"] == pytest.approx(20_000 / order["ref_price"]) and order["decision_id"] == row["id"]


def test_every_strategy_goes_through_the_same_risk_engine_and_cost_model(world):
    conn = world.conn
    for day in (T0, T1, T2):
        run_day(world, day)
    # Cost model: every fill of every strategy pays exactly 7 bps of notional.
    fills = conn.execute("SELECT strategy, notional, total_cost, raw_price, fill_price, side FROM fills").fetchall()
    assert {f["strategy"] for f in fills} == {"buy_hold_spy", "equal_weight", "momentum", "random_s0", "random_s1"}
    for f in fills:
        assert f["total_cost"] == pytest.approx(f["notional"] * 0.0007)
        assert f["fill_price"] == pytest.approx(f["raw_price"] * (1.0007 if f["side"] == "buy" else 0.9993))
    # Risk engine: every stored decision is reproduced by re-running strategy + engine from stored inputs.
    ids = [r["id"] for r in conn.execute("SELECT id FROM decisions ORDER BY id")]
    assert len(ids) == 15
    for decision_id in ids:
        replayed = replay_decision(conn, decision_id)
        assert replayed.proposal_matches and replayed.risk_matches, replayed.render()


# ------------------------------------------------------------------ idempotency


def test_running_decide_twice_does_not_double_trade(world):
    conn = world.conn
    first = run_decide(world, ny(T0, "09:00"), T0)
    before = [tuple(r) for r in conn.execute("SELECT id, strategy, symbol, side, qty, status FROM orders ORDER BY id")]
    snapshots = count(conn, "snapshots")

    second = run_decide(world, ny(T0, "09:10"), T0)
    assert second.counts == {"decided": 0, "already_decided": 5, "failed": 0, "orders": 0, "altered_by_risk": 0}
    assert [tuple(r) for r in conn.execute("SELECT id, strategy, symbol, side, qty, status FROM orders ORDER BY id")] == before
    assert count(conn, "decisions") == first.counts["decided"] == 5 and count(conn, "snapshots") == snapshots

    run_settle(world, ny(T0, "09:35"), T0)
    fills = count(conn, "fills")
    run_decide(world, ny(T0, "09:40"), T0)  # after the fills: still nothing new
    run_settle(world, ny(T0, "09:45"), T0)
    assert count(conn, "fills") == fills == len(before)


def test_settle_and_mark_are_idempotent(world):
    conn = world.conn
    run_day(world, T0)
    state = lambda: (  # noqa: E731
        [tuple(r) for r in conn.execute("SELECT strategy, cash, hwm_equity FROM accounts ORDER BY strategy")],
        [tuple(r) for r in conn.execute("SELECT strategy, symbol, qty, last_price FROM positions ORDER BY 1, 2")],
        [tuple(r)[:-1] for r in conn.execute("SELECT * FROM equity_curve ORDER BY 1, 2")],
        count(conn, "fills"), count(conn, "position_marks"),
    )  # fmt: skip
    before = state()
    assert run_settle(world, ny(T0, "11:00"), T0).counts["filled"] == 0
    run_mark(world, ny(T0, "16:30"), T0)
    run_mark(world, ny(T0, "17:00"), T0)
    assert state() == before


def test_one_decision_per_day_even_when_run_out_of_order(world):
    run_day(world, T0)
    run_day(world, T1)
    again = run_decide(world, ny(T1, "15:00"), T1)
    assert again.counts["already_decided"] == 5 and count(world.conn, "decisions") == 10


# ------------------------------------------------------------------ when jobs refuse to act


def test_jobs_skip_holidays_weekends_and_wrong_times(world):
    conn = world.conn
    saturday = date(2026, 11, 7)
    assert run_decide(world, ny(saturday, "09:00"), saturday).detail == "market closed"
    assert run_settle(world, ny(saturday, "09:35"), saturday).status == "skipped"
    assert run_mark(world, ny(saturday, "16:15"), saturday).detail == "market closed"

    assert run_decide(world, ny(T0, "16:00"), T0).detail == "session already closed"
    assert run_decide(world, ny(T1, "09:00"), T0).detail == "session already closed"  # no back-dated decisions
    assert run_settle(world, ny(T0, "09:29"), T0).detail == "market not open yet"
    assert run_mark(world, ny(T0, "15:59"), T0).detail == "session not closed yet"
    assert count(conn, "decisions") == 0 and count(conn, "equity_curve") == 0 and count(conn, "accounts") == 0


def test_early_close_day_is_marked_after_its_own_close(conn):
    market = Market(SYMBOLS, DAYS, steady, early_closes={T0: "13:00"})
    settings = make_settings()
    ctx = Context(settings, conn, market.source, build_strategies(settings))
    run_decide(ctx, ny(T0, "09:00"), T0)
    run_settle(ctx, ny(T0, "09:35"), T0)
    assert run_mark(ctx, ny(T0, "12:59"), T0).detail == "session not closed yet"
    assert run_mark(ctx, ny(T0, "13:05"), T0).counts["marked"] == 5
    assert run_decide(ctx, ny(T0, "13:30"), T0).detail == "session already closed"


# ------------------------------------------------------------------ fills and timing


def test_a_late_decision_only_fills_from_bars_after_it(world):
    conn, market = world.conn, world.market
    run_decide(world, ny(T0, "10:15"), T0)
    assert {r[0] for r in conn.execute("SELECT eligible_at FROM orders")} == {"2026-11-09T15:15:00Z"}
    run_settle(world, ny(T0, "10:30"), T0)
    assert count(conn, "fills") == 0  # the 09:30-09:34 bars are from before the decision

    for symbol in SYMBOLS:
        market.source.minute.append(minute_bar(symbol, ny(T0, "10:40"), 123.0))
    run_settle(world, ny(T0, "10:45"), T0)
    assert {r[0] for r in conn.execute("SELECT bar_ts FROM fills")} == {"2026-11-09T15:40:00Z"}
    assert count(conn, "orders", "status = 'queued'") == 0


def test_orders_with_no_bars_expire_at_mark_and_are_reported(world):
    conn, market = world.conn, world.market
    run_decide(world, ny(T0, "09:00"), T0)
    queued = count(conn, "orders")
    market.drop_minutes(T0)
    assert run_settle(world, ny(T0, "09:35"), T0).counts == {"filled": 0, "still_queued": queued, "expired": 0}
    mark = run_mark(world, ny(T0, "16:15"), T0)
    assert mark.counts["expired"] == queued and count(conn, "orders", "status = 'expired'") == queued
    assert count(conn, "errors", "kind = 'order_expired'") == queued and len(world.alerts) == queued
    assert all(r["equity"] == 100_000.0 for r in conn.execute("SELECT equity FROM equity_curve"))


def test_mark_does_a_final_fill_pass_if_settle_never_ran(world):
    run_decide(world, ny(T0, "09:00"), T0)
    mark = run_mark(world, ny(T0, "16:15"), T0)  # settle was missed entirely
    assert mark.counts["filled"] == count(world.conn, "orders") and mark.counts["expired"] == 0
    assert weights(world.conn, "buy_hold_spy", T0) == {"SPY": pytest.approx(1.0, abs=1e-6)}


# ------------------------------------------------------------------ rebalancing through the real pipeline


def test_weekly_strategies_hold_between_rebalances(world):
    conn = world.conn
    for day in DAYS[-5:]:  # Monday to Friday of one week
        run_day(world, day)
    for name in ("buy_hold_spy", "equal_weight", "momentum"):
        fill_days = {r[0] for r in conn.execute("SELECT DISTINCT trading_date FROM fills WHERE strategy = ?", (name,))}
        assert fill_days == {T0.isoformat()}, name
        notes = [r[0] for r in conn.execute("SELECT note FROM decisions WHERE strategy = ? ORDER BY trading_date", (name,))]
        assert notes[1:] == ["hold"] * 4
    # Holding a position that sits at the cap is not reported as a risk intervention.
    assert count(conn, "decisions", "strategy = 'momentum' AND altered_by_risk = 1") == 1
    assert count(conn, "fills", "strategy = 'random_s0' AND trading_date > ?", T0.isoformat()) > 0  # random trades daily


def test_turnover_cap_spreads_a_rebalance_over_several_days(conn):
    strict = make_settings(
        risk=RiskConfig(turnover_exempt_when_all_cash=False),
        strategies=[StrategyConfig(name="equal_weight", type="equal_weight")],
    )
    ctx = Context(strict, conn, Market(SYMBOLS, DAYS, lambda s, i: 100.0).source, build_strategies(strict))
    invested = []
    for day in (T0, T1, T2, T3, DAYS[-1]):
        run_day(ctx, day)
        invested.append(round(sum(weights(conn, "equal_weight", day).values()), 3))
    assert invested == [0.3, 0.6, 0.9, 1.0, 1.0]  # 30% a day until the target is reached, then hold
    notes = [r[0] for r in conn.execute("SELECT note FROM decisions ORDER BY trading_date")]
    assert notes == ["equal-weight rebalance", "catch-up after turnover cap", "catch-up after turnover cap", "catch-up after turnover cap", "hold"]
    capped = [r[0] for r in conn.execute("SELECT trading_date FROM risk_interventions WHERE rule = 'turnover_cap' ORDER BY 1")]
    assert capped == [T0.isoformat(), T1.isoformat(), T2.isoformat()]


# ------------------------------------------------------------------ failures


class Broken(Strategy):
    type = "broken"

    def __init__(self, name, error):
        super().__init__(name, SnapshotFlags(), RiskConfig(), SnapshotFlags())
        self.error, self.calls = error, 0

    def decide(self, snapshot):
        self.calls += 1
        if isinstance(self.error, Exception):
            raise self.error
        return self.error


def test_one_failing_strategy_holds_and_the_rest_carry_on(world):
    conn = world.conn
    crash = Broken("crashy", RuntimeError("model server exploded"))
    rogue = Broken("rogue", Proposal.from_weights({"TSLA": 0.5, "AAA": 0.2}))  # TSLA is not in the universe
    world.strategies = [crash, rogue, *world.strategies]

    result = run_decide(world, ny(T0, "09:00"), T0)
    assert result.counts["decided"] == 7 and result.counts["failed"] == 0

    statuses = {r["strategy"]: (r["status"], r["valid"]) for r in conn.execute("SELECT strategy, status, valid FROM decisions")}
    assert statuses["crashy"] == ("hold_error", 0) and statuses["rogue"] == ("hold_invalid_output", 0)
    assert statuses["equal_weight"] == ("ok", 1)
    assert count(conn, "orders", "strategy IN ('crashy', 'rogue')") == 0  # held: no trades
    assert count(conn, "orders", "strategy = 'equal_weight'") == 6
    kinds = sorted(r[0] for r in conn.execute("SELECT kind FROM errors"))
    assert kinds == ["invalid_proposal", "strategy_error"]
    assert len(world.alerts) == 2 and "model server exploded" in world.alerts[0] and "TSLA" in world.alerts[1]
    assert "RuntimeError" in conn.execute("SELECT traceback FROM errors WHERE kind = 'strategy_error'").fetchone()[0]

    # The hold is final for the day: a second run does not call the strategy again.
    run_decide(world, ny(T0, "09:05"), T0)
    assert crash.calls == 1 and count(conn, "decisions") == 7


def test_stale_data_makes_every_strategy_hold(world):
    conn, market = world.conn, world.market
    run_day(world, T0)
    market.drop_daily("CCC", T0)  # the latest close is missing for one symbol
    conn.execute("DELETE FROM bars WHERE symbol = 'CCC' AND session_date = ?", (T0.isoformat(),))
    run_decide(world, ny(T1, "09:00"), T1)

    assert count(conn, "orders", "trading_date = ?", T1.isoformat()) == 0
    rows = conn.execute("SELECT rule, detail FROM risk_interventions WHERE trading_date = ?", (T1.isoformat(),)).fetchall()
    assert len(rows) == 5 and {r["rule"] for r in rows} == {"stale_data"} and "CCC" in rows[0]["detail"]

    # With one session of slack configured, the same situation trades normally.
    relaxed = make_settings(risk=RiskConfig(max_stale_sessions=1))
    world.settings, world.strategies = relaxed, build_strategies(relaxed)
    conn.execute("DELETE FROM risk_interventions WHERE trading_date = ?", (T1.isoformat(),))
    conn.execute("DELETE FROM decisions WHERE trading_date = ?", (T1.isoformat(),))
    run_decide(world, ny(T1, "09:10"), T1)
    assert count(conn, "risk_interventions", "rule = 'stale_data'") == 0
    assert count(conn, "orders", "trading_date = ?", T1.isoformat()) > 0


def test_a_data_outage_is_reported_and_positions_are_held(world):
    conn, market = world.conn, world.market
    run_decide(world, ny(T0, "09:00"), T0)
    run_settle(world, ny(T0, "09:35"), T0)  # the mark job (which stores T0's close) never ran

    def outage(*args, **kwargs):
        raise ConnectionError("alpaca unreachable")

    market.source.get_daily_bars = outage
    result = run_decide(world, ny(T1, "09:00"), T1)
    assert result.status == "done" and result.counts["decided"] == 5
    assert count(conn, "errors", "kind = 'data_refresh_failed'") == 1 and "alpaca unreachable" in world.alerts[0]
    assert count(conn, "risk_interventions", "rule = 'stale_data' AND trading_date = ?", T1.isoformat()) == 5
    assert count(conn, "orders", "trading_date = ?", T1.isoformat()) == 0


def test_errors_are_stored_with_secrets_masked(world):
    register_secrets(["hunter2-very-secret"])
    try:
        raise RuntimeError("POST https://example.invalid/hook?token=hunter2-very-secret failed")
    except RuntimeError as exc:
        record_error(world, "mark", "boom", str(exc), strategy="x", trading_date=T0, exc=exc, now=ny(T0, "16:15"))
    row = world.conn.execute("SELECT * FROM errors").fetchone()
    assert "hunter2-very-secret" not in row["message"] + row["traceback"] + world.alerts[0]
    assert MASK in row["message"] and MASK in row["traceback"] and MASK in world.alerts[0]
    assert (row["job"], row["strategy"], row["trading_date"], row["ts"]) == ("mark", "x", T0.isoformat(), "2026-11-09T21:15:00Z")


def test_a_failing_alert_channel_never_breaks_a_job(world):
    def broken_alert(message):
        raise OSError("discord is down")

    world.alert = broken_alert
    world.strategies = [Broken("crashy", RuntimeError("x")), *world.strategies]
    assert run_decide(world, ny(T0, "09:00"), T0).counts["decided"] == 6


# ------------------------------------------------------------------ kill switch, end to end


def test_kill_switch_liquidates_halts_and_resumes_only_after_a_manual_reset(conn):
    crash_at = DAYS.index(T1)

    def crashing(symbol: str, i: int) -> float:
        return 100.0 if i < crash_at else 80.0  # everything falls 20% on T1

    settings = make_settings(strategies=[
        StrategyConfig(name="equal_weight", type="equal_weight"),
        StrategyConfig(name="buy_hold_spy", type="buy_hold", risk_overrides={"max_weight_per_ticker": 1.0, "kill_switch_drawdown": 1.0}),
    ])  # fmt: skip
    alerts: list[str] = []
    ctx = Context(settings, conn, Market(SYMBOLS, DAYS, crashing).source, build_strategies(settings), alert=alerts.append)

    run_day(ctx, T0)
    run_day(ctx, T1)  # the crash happens during T1; equity is marked about 20% lower at the close
    assert not ledger.get_account(conn, "equal_weight").halted
    assert conn.execute("SELECT drawdown FROM equity_curve WHERE strategy = 'equal_weight' AND trading_date = ?", (T1.isoformat(),)).fetchone()[0] > 0.19

    # T2 pre-open: drawdown is past 15% -> sell everything and halt.
    run_decide(ctx, ny(T2, "09:00"), T2)
    halted = ledger.get_account(conn, "equal_weight")
    assert halted.halted and "reached the 15% limit" in halted.halt_reason
    assert [r["rule"] for r in conn.execute("SELECT rule FROM risk_interventions WHERE trading_date = ?", (T2.isoformat(),))] == ["kill_switch"]
    orders = conn.execute("SELECT side FROM orders WHERE strategy = 'equal_weight' AND trading_date = ?", (T2.isoformat(),)).fetchall()
    assert len(orders) == 6 and {o["side"] for o in orders} == {"sell"}
    assert any("kill switch fired" in a and "reset-killswitch equal_weight" in a for a in alerts)
    run_settle(ctx, ny(T2, "09:35"), T2)
    run_mark(ctx, ny(T2, "16:15"), T2)
    assert ledger.get_positions(conn, "equal_weight") == {}

    # The benchmark has the kill switch switched off and simply rides it out.
    assert not ledger.get_account(conn, "buy_hold_spy").halted
    assert "SPY" in ledger.get_positions(conn, "buy_hold_spy")

    # T3: still halted. The strategy is not consulted and nothing is traded.
    run_day(ctx, T3)
    row = conn.execute("SELECT status, note FROM decisions WHERE strategy = 'equal_weight' AND trading_date = ?", (T3.isoformat(),)).fetchone()
    assert row["status"] == "halted"
    assert count(conn, "orders", "strategy = 'equal_weight' AND trading_date = ?", T3.isoformat()) == 0

    # Manual reset: trades again at the next decide, measured against a fresh high-water mark.
    equity = ledger.reset_killswitch(conn, "equal_weight", ny(T3, "18:00"))
    assert equity < 85_000 and ledger.get_account(conn, "equal_weight").hwm_equity == pytest.approx(equity)
    last = DAYS[-1]
    run_day(ctx, last)
    assert conn.execute("SELECT status FROM decisions WHERE strategy = 'equal_weight' AND trading_date = ?", (last.isoformat(),)).fetchone()[0] == "ok"
    assert len(ledger.get_positions(conn, "equal_weight")) == 6
    assert not ledger.get_account(conn, "equal_weight").halted


# ------------------------------------------------------------------ corporate actions through the jobs


def test_dividend_and_unhandled_action_flow_through_decide(world):
    conn, market = world.conn, world.market
    run_day(world, T0)
    shares = ledger.get_positions(conn, "buy_hold_spy")["SPY"][0]
    cash_before = ledger.get_account(conn, "buy_hold_spy").cash
    market.source.actions = [
        CorporateActionRecord("div-spy", "SPY", "cash_dividend", T1, cash_rate=1.5),
        CorporateActionRecord("spin-aaa", "AAA", "other", T1, raw={"kind": "spin_offs"}),
    ]
    run_decide(world, ny(T1, "09:00"), T1)

    assert ledger.get_account(conn, "buy_hold_spy").cash == pytest.approx(cash_before + shares * 1.5)
    assert count(conn, "ca_applied", "ca_id = 'div-spy'") >= 1
    # Equity used for the decision is unchanged by the dividend bookkeeping.
    equity = conn.execute("SELECT equity FROM decisions WHERE strategy = 'buy_hold_spy' AND trading_date = ?", (T1.isoformat(),)).fetchone()[0]
    marked = conn.execute("SELECT equity FROM equity_curve WHERE strategy = 'buy_hold_spy' AND trading_date = ?", (T0.isoformat(),)).fetchone()[0]
    assert equity == pytest.approx(marked, rel=1e-9)
    holders = {r[0] for r in conn.execute("SELECT strategy FROM errors WHERE kind = 'unhandled_corporate_action'")}
    assert {"equal_weight", "momentum"} <= holders and "buy_hold_spy" not in holders
    run_decide(world, ny(T1, "09:05"), T1)
    assert ledger.get_account(conn, "buy_hold_spy").cash == pytest.approx(cash_before + shares * 1.5)  # credited once


def test_data_delay_flag_gives_a_strategy_older_market_data(conn):
    settings = make_settings(strategies=[
        StrategyConfig(name="fresh", type="momentum", params={"top_n": 1}),
        StrategyConfig(name="lagged", type="momentum", params={"top_n": 1}, flags={"data_delay_days": 3, "include_news": False}),
    ])  # fmt: skip
    ctx = Context(settings, conn, Market(SYMBOLS, DAYS, steady).source, build_strategies(settings))
    run_decide(ctx, ny(T0, "09:00"), T0)
    snapshots = {
        r["strategy"]: load_snapshot(conn, r["snapshot_hash"])
        for r in conn.execute("SELECT strategy, snapshot_hash FROM decisions")
    }
    assert snapshots["fresh"].tickers["AAA"].bar_date == DAYS[-6]
    assert snapshots["lagged"].tickers["AAA"].bar_date == DAYS[-9] and snapshots["lagged"].flags.data_delay_days == 3
    assert snapshots["lagged"].tickers["AAA"].headlines is None
    # Orders are still sized from the real latest close, whatever the snapshot was allowed to see.
    prices = {r["strategy"]: r["ref_price"] for r in conn.execute("SELECT strategy, ref_price FROM orders WHERE symbol = 'AAA'")}
    assert prices["fresh"] == prices["lagged"] == steady("AAA", DAYS.index(T0) - 1)


def test_an_order_dropped_at_fill_time_is_reported(world):
    conn = world.conn
    run_day(world, T0)
    # buy_hold_spy is fully invested: a further buy cannot be funded and is dropped, not silently ignored.
    from tests.helpers import put_minute, put_order

    put_order(conn, "buy_hold_spy", T1, "AAA", "buy", 10.0)
    put_minute(conn, "AAA", ny(T1, "09:30"), 100.0)
    result = run_settle(world, ny(T1, "09:35"), T1)
    assert result.counts["expired"] == 1
    error = conn.execute("SELECT kind, strategy, message FROM errors").fetchone()
    assert (error["kind"], error["strategy"]) == ("order_expired", "buy_hold_spy") and "not enough cash" in error["message"]
    assert ledger.get_account(conn, "buy_hold_spy").cash >= 0
