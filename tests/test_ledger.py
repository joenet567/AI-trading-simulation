"""Shadow ledger: cost math against hand-worked numbers, fills, corporate actions, marks."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from papertrade import ledger
from papertrade.config import CostConfig
from papertrade.risk import RiskDecision
from tests.helpers import ny, put_calendar, put_daily, put_minute, put_order, weekdays

COSTS = CostConfig()  # 2 bps half-spread + 5 bps slippage, no fees
DAYS = weekdays(date(2026, 11, 2), 10)  # Mon 2 Nov .. Fri 13 Nov
D1, D2, D3 = DAYS[0], DAYS[1], DAYS[2]
NOW = ny(D1, "09:35")
S = "strat"


@pytest.fixture
def book(conn):
    put_calendar(conn, DAYS)
    ledger.ensure_account(conn, S, 100_000.0, D1, ny(D1, "09:00"))
    return conn


def open_at(day, minute=0):
    return ny(day, "09:30") + timedelta(minutes=minute)


def cash(conn) -> float:
    return ledger.get_account(conn, S).cash


def qty(conn, symbol) -> float:
    return ledger.get_positions(conn, S).get(symbol, (0.0, 0.0))[0]


# ------------------------------------------------------------------ cost model, by hand


def test_buy_cost_math_matches_the_hand_worked_example():
    # Buy 100 shares, bar opens at $50.00, costs 2 + 5 = 7 bps.
    #   notional       = 100 x 50.00            = 5,000.00
    #   spread cost    = 5,000 x 0.0002         =     1.00
    #   slippage cost  = 5,000 x 0.0005         =     2.50
    #   fill price     = 50.00 x 1.0007         =    50.035
    #   cash paid      = 5,000 + 1.00 + 2.50    = 5,003.50
    fill = ledger.compute_fill("buy", 100.0, 50.0, COSTS)
    assert fill.notional == pytest.approx(5_000.00)
    assert fill.spread_cost == pytest.approx(1.00)
    assert fill.slippage_cost == pytest.approx(2.50)
    assert fill.fees == 0.0
    assert fill.total_cost == pytest.approx(3.50)
    assert fill.fill_price == pytest.approx(50.035)
    assert fill.cash_delta == pytest.approx(-5_003.50)
    assert fill.qty * fill.fill_price == pytest.approx(-fill.cash_delta)


def test_sell_cost_math_matches_the_hand_worked_example():
    # Sell 40 shares at an open of $55.00.
    #   notional = 2,200.00; costs = 2,200 x 0.0007 = 1.54
    #   fill price = 55.00 x 0.9993 = 54.9615; cash received = 2,198.46
    fill = ledger.compute_fill("sell", 40.0, 55.0, COSTS)
    assert (fill.spread_cost, fill.slippage_cost) == (pytest.approx(0.44), pytest.approx(1.10))
    assert fill.total_cost == pytest.approx(1.54)
    assert fill.fill_price == pytest.approx(54.9615)
    assert fill.cash_delta == pytest.approx(2_198.46)


def test_fees_are_per_order_plus_per_share():
    costs = CostConfig(half_spread_bps=0, slippage_bps=0, fee_per_order=1.0, fee_per_share=0.005)
    fill = ledger.compute_fill("buy", 200.0, 10.0, costs)
    assert fill.fees == pytest.approx(2.00)  # 1.00 + 200 x 0.005
    assert fill.fill_price == 10.0 and fill.cash_delta == pytest.approx(-2_002.00)
    assert ledger.compute_fill("sell", 200.0, 10.0, costs).cash_delta == pytest.approx(1_998.00)


def test_ledger_end_to_end_matches_the_hand_worked_example(book):
    # Day 1: buy 100 AAA at the 09:30 open of 50.00 -> cash 100,000 - 5,003.50 = 94,996.50
    put_order(book, S, D1, "AAA", "buy", 100.0, ref_price=49.0)
    put_minute(book, "AAA", open_at(D1), 50.0)
    result = ledger.fill_orders(book, S, D1, COSTS, NOW)
    assert (result.filled, result.still_queued) == (1, 0)
    assert cash(book) == pytest.approx(94_996.50) and qty(book, "AAA") == 100.0

    put_daily(book, "AAA", D1, 52.0)
    day1 = ledger.mark_account(book, S, D1, ny(D1, "16:15"))
    assert day1.equity == pytest.approx(94_996.50 + 100 * 52.0)  # 100,196.50
    assert day1.day_return == pytest.approx(0.001965)

    # Day 2: sell 40 at an open of 55.00 -> cash + 2,198.46 = 97,194.96; mark 60 shares at 56.00
    put_order(book, S, D2, "AAA", "sell", 40.0, ref_price=52.0)
    put_minute(book, "AAA", open_at(D2), 55.0)
    ledger.fill_orders(book, S, D2, COSTS, ny(D2, "09:35"))
    assert cash(book) == pytest.approx(97_194.96) and qty(book, "AAA") == 60.0

    put_daily(book, "AAA", D2, 56.0)
    day2 = ledger.mark_account(book, S, D2, ny(D2, "16:15"))
    assert day2.equity == pytest.approx(97_194.96 + 60 * 56.0)  # 100,554.96
    assert day2.day_return == pytest.approx(100_554.96 / 100_196.50 - 1)

    rows = [dict(r) for r in book.execute("SELECT * FROM equity_curve WHERE strategy = ? ORDER BY trading_date", (S,))]
    assert [r["trading_date"] for r in rows] == [D1.isoformat(), D2.isoformat()]
    assert rows[1]["cash"] == pytest.approx(97_194.96) and rows[1]["positions_value"] == pytest.approx(3_360.00)
    assert rows[1]["traded_notional"] == pytest.approx(2_200.00) and rows[1]["costs"] == pytest.approx(1.54)
    assert rows[1]["peak_equity"] == pytest.approx(100_554.96) and rows[1]["drawdown"] == 0.0
    total_costs = book.execute("SELECT SUM(total_cost) FROM fills").fetchone()[0]
    assert total_costs == pytest.approx(3.50 + 1.54)
    assert ledger.get_account(book, S).hwm_equity == pytest.approx(100_554.96)


# ------------------------------------------------------------------ which bar fills


def test_fill_uses_the_open_of_the_first_minute_bar_after_the_open(book):
    put_order(book, S, D1, "AAA", "buy", 10.0)
    put_minute(book, "AAA", open_at(D1, -1), 48.0)  # pre-market print: not eligible
    put_minute(book, "AAA", open_at(D1, 0), 50.0)
    put_minute(book, "AAA", open_at(D1, 1), 51.0)
    ledger.fill_orders(book, S, D1, COSTS, NOW)
    fill = book.execute("SELECT bar_ts, raw_price, fill_price FROM fills").fetchone()
    assert (fill["bar_ts"], fill["raw_price"]) == ("2026-11-02T14:30:00Z", 50.0)
    assert fill["fill_price"] == pytest.approx(50.035)


def test_missing_first_bar_falls_through_to_the_next_available_one(book):
    put_order(book, S, D1, "AAA", "buy", 10.0)
    put_minute(book, "AAA", open_at(D1, 3), 50.6)  # IEX had no trade until 09:33
    put_minute(book, "AAA", open_at(D1, 4), 50.9)
    ledger.fill_orders(book, S, D1, COSTS, NOW)
    fill = book.execute("SELECT bar_ts, raw_price FROM fills").fetchone()
    assert (fill["bar_ts"][11:16], fill["raw_price"]) == ("14:33", 50.6)


def test_order_waits_when_there_is_no_bar_and_fills_exactly_once_later(book):
    put_order(book, S, D1, "AAA", "buy", 10.0)
    put_minute(book, "AAA", open_at(D1 - timedelta(days=3)), 40.0)  # an old session's bar is never used
    first = ledger.fill_orders(book, S, D1, COSTS, NOW)
    assert (first.filled, first.still_queued) == (0, 1) and cash(book) == 100_000.0

    put_minute(book, "AAA", open_at(D1, 20), 50.0)
    assert ledger.fill_orders(book, S, D1, COSTS, ny(D1, "09:55")).filled == 1
    again = ledger.fill_orders(book, S, D1, COSTS, ny(D1, "10:30"))
    assert (again.filled, again.still_queued) == (0, 0)
    assert book.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 1
    assert cash(book) == pytest.approx(100_000 - 10 * 50.035)


def test_a_late_decision_cannot_fill_at_a_bar_from_before_it_was_made(book):
    decided_at = ny(D1, "10:15") + timedelta(seconds=20)
    put_order(book, S, D1, "AAA", "buy", 10.0, eligible_at=decided_at)
    for minute, price in ((0, 50.0), (45, 60.0), (46, 61.0)):  # 09:30, 10:15, 10:16
        put_minute(book, "AAA", open_at(D1, minute), price)
    ledger.fill_orders(book, S, D1, COSTS, ny(D1, "10:30"))
    fill = book.execute("SELECT bar_ts, raw_price FROM fills").fetchone()
    assert (fill["bar_ts"][11:16], fill["raw_price"]) == ("15:16", 61.0)  # 10:16 New York


def test_unfilled_orders_expire(book):
    order_id = put_order(book, S, D1, "AAA", "buy", 10.0)
    expired = ledger.expire_queued_orders(book, D1, ny(D1, "16:15"))
    assert [row["id"] for row in expired] == [order_id]
    status = book.execute("SELECT status, note FROM orders WHERE id = ?", (order_id,)).fetchone()
    assert status["status"] == "expired" and "no 1-minute bar" in status["note"]
    assert ledger.expire_queued_orders(book, D1, ny(D1, "16:20")) == []


# ------------------------------------------------------------------ cash discipline


def hold(conn, symbol, shares, price):
    put_order(conn, S, D1, symbol, "buy", shares)
    put_minute(conn, symbol, open_at(D1), price)
    ledger.fill_orders(conn, S, D1, CostConfig(half_spread_bps=0, slippage_bps=0), NOW)


def test_sells_fill_before_buys_so_the_proceeds_fund_them(book):
    hold(book, "AAA", 1_000.0, 100.0)  # all 100,000 in AAA, no cash left
    assert cash(book) == pytest.approx(0.0)
    put_order(book, S, D2, "BBB", "buy", 500.0)  # queued first, filled second
    put_order(book, S, D2, "AAA", "sell", 600.0)
    put_minute(book, "AAA", open_at(D2), 100.0)
    put_minute(book, "BBB", open_at(D2), 100.0)
    result = ledger.fill_orders(book, S, D2, COSTS, ny(D2, "09:35"))
    assert result.filled == 2 and result.notes == []
    assert qty(book, "AAA") == 400.0 and qty(book, "BBB") == 500.0
    assert cash(book) == pytest.approx(600 * 99.93 - 500 * 100.07)


def test_buys_are_scaled_down_together_when_prices_gap_up_and_cash_never_goes_negative(book):
    # Orders sized for 100,000 at a reference price of 100; both names open 2% higher.
    put_order(book, S, D1, "AAA", "buy", 500.0)
    put_order(book, S, D1, "BBB", "buy", 500.0)
    put_minute(book, "AAA", open_at(D1), 102.0)
    put_minute(book, "BBB", open_at(D1), 102.0)
    result = ledger.fill_orders(book, S, D1, COSTS, NOW)
    assert result.filled == 2 and len(result.notes) == 2 and "not enough cash" in result.notes[0]
    assert cash(book) == pytest.approx(0.0, abs=1e-6) and cash(book) >= 0.0
    expected = 100_000 / (2 * 102.0 * 1.0007)
    assert qty(book, "AAA") == pytest.approx(expected) and qty(book, "BBB") == pytest.approx(expected)
    notes = [r["note"] for r in book.execute("SELECT note FROM orders")]
    assert all("scaled to" in note for note in notes)


def test_a_sell_never_exceeds_the_holding_and_a_full_exit_removes_the_position(book):
    hold(book, "AAA", 100.0, 100.0)
    put_order(book, S, D2, "AAA", "sell", 150.0)  # more than is held
    put_order(book, S, D2, "BBB", "sell", 10.0)  # not held at all
    put_minute(book, "AAA", open_at(D2), 100.0)
    put_minute(book, "BBB", open_at(D2), 100.0)
    result = ledger.fill_orders(book, S, D2, COSTS, ny(D2, "09:35"))
    assert (result.filled, result.expired) == (1, 1)
    assert "AAA" not in ledger.get_positions(book, S)
    assert book.execute("SELECT qty FROM fills WHERE symbol = 'AAA' AND side = 'sell'").fetchone()[0] == 100.0


# ------------------------------------------------------------------ orders from weights


def decision(trades, approved):
    return RiskDecision(approved_weights=approved, approved_cash_weight=1 - sum(approved.values()), trades=trades, turnover=sum(map(abs, trades.values())), interventions=[])


def test_orders_are_sized_from_weights_equity_and_reference_prices(book):
    hold(book, "AAA", 300.0, 100.0)  # 30,000 of 100,000
    prices = {"AAA": 100.0, "BBB": 50.0}
    valuation = ledger.value_account(book, S, prices)
    assert valuation.equity == pytest.approx(100_000.0) and valuation.weights == {"AAA": pytest.approx(0.3)}

    orders, problems = ledger.build_orders(
        decision({"AAA": -0.1, "BBB": 0.2, "CCC": 0.05}, {"AAA": 0.2, "BBB": 0.2, "CCC": 0.05}), valuation, prices
    )
    by_symbol = {o.symbol: o for o in orders}
    assert (by_symbol["AAA"].side, by_symbol["AAA"].qty) == ("sell", pytest.approx(100.0))  # 10% of 100k at $100
    assert (by_symbol["BBB"].side, by_symbol["BBB"].qty) == ("buy", pytest.approx(400.0))  # 20% of 100k at $50
    assert by_symbol["BBB"].notional == pytest.approx(20_000.0)
    assert problems == ["no reference price for CCC; trade of +0.0500 skipped"]

    # Approved weight of zero sells the whole position, whatever the arithmetic says.
    exit_all, _ = ledger.build_orders(decision({"AAA": -0.2999}, {}), valuation, prices)
    assert exit_all[0].qty == 300.0


# ------------------------------------------------------------------ marks


def test_mark_is_idempotent_and_tracks_peak_and_drawdown(book):
    hold(book, "AAA", 500.0, 100.0)
    for day, close in ((D1, 110.0), (D2, 99.0), (D3, 104.5)):
        put_daily(book, "AAA", day, close)
        first = ledger.mark_account(book, S, day, ny(day, "16:15"))
        second = ledger.mark_account(book, S, day, ny(day, "16:20"))
        assert (first.equity, first.day_return, first.drawdown) == (second.equity, second.day_return, second.drawdown)
    rows = [dict(r) for r in book.execute("SELECT * FROM equity_curve ORDER BY trading_date")]
    assert len(rows) == 3
    assert [r["equity"] for r in rows] == [pytest.approx(105_000.0), pytest.approx(99_500.0), pytest.approx(102_250.0)]
    assert [r["peak_equity"] for r in rows] == [pytest.approx(105_000.0)] * 3
    assert rows[1]["drawdown"] == pytest.approx(1 - 99_500 / 105_000)
    assert rows[1]["day_return"] == pytest.approx(99_500 / 105_000 - 1)
    assert ledger.get_account(book, S).hwm_equity == pytest.approx(105_000.0)
    marks = [dict(r) for r in book.execute("SELECT * FROM position_marks WHERE trading_date = ?", (D3.isoformat(),))]
    assert len(marks) == 1 and marks[0]["value"] == pytest.approx(52_250.0) and marks[0]["weight"] == pytest.approx(52_250 / 102_250)


def test_mark_falls_back_to_the_last_minute_bar_then_to_the_previous_price(book):
    hold(book, "AAA", 100.0, 100.0)
    hold_b = put_order(book, S, D1, "BBB", "buy", 100.0)
    put_minute(book, "BBB", open_at(D1), 20.0)
    ledger.fill_orders(book, S, D1, CostConfig(half_spread_bps=0, slippage_bps=0), NOW)
    assert hold_b

    put_minute(book, "AAA", open_at(D1, 5), 101.0)  # no daily bar for AAA: use its last minute bar
    result = ledger.mark_account(book, S, D1, ny(D1, "16:15"))  # BBB has nothing newer than its fill
    assert result.missing_prices == []  # BBB's own fill bar is a minute bar of this session
    assert result.equity == pytest.approx(88_000 + 100 * 101.0 + 100 * 20.0)

    quiet = ledger.mark_account(book, S, D2, ny(D2, "16:15"))  # no data at all on day 2
    assert quiet.missing_prices == ["AAA", "BBB"] and quiet.equity == pytest.approx(result.equity)


def test_mark_flags_a_price_move_that_looks_like_a_missed_split(book):
    hold(book, "AAA", 100.0, 100.0)
    put_daily(book, "AAA", D1, 100.0)
    ledger.mark_account(book, S, D1, ny(D1, "16:15"))
    put_daily(book, "AAA", D2, 10.0)
    assert ledger.mark_account(book, S, D2, ny(D2, "16:15")).suspicious_moves == ["AAA: 100.0000 -> 10.0000"]


# ------------------------------------------------------------------ corporate actions


def put_action(conn, ca_id, symbol, kind, ex_date, ratio=None, rate=None):
    conn.execute(
        "INSERT INTO corporate_actions VALUES (?, ?, ?, ?, ?, ?, '{}', 'test')",
        (ca_id, symbol, kind, ex_date.isoformat(), ratio, rate),
    )


def test_split_changes_share_count_not_value(book):
    hold(book, "AAA", 100.0, 100.0)
    put_daily(book, "AAA", D1, 100.0)
    ledger.mark_account(book, S, D1, ny(D1, "16:15"))
    put_action(book, "split1", "AAA", "split", D2, ratio=10.0)

    applied, unhandled = ledger.apply_corporate_actions(book, S, D2, ny(D2, "09:00"))
    assert (applied, unhandled) == (1, [])
    assert ledger.get_positions(book, S)["AAA"] == (pytest.approx(1_000.0), pytest.approx(10.0))

    # Before the open on the ex-date the last close is still the pre-split 100: it must be carried over.
    prices = ledger.reference_prices(book, ["AAA"], D2, ny(D2, "09:00"))
    assert prices == {"AAA": pytest.approx(10.0)}
    assert ledger.value_account(book, S, prices).equity == pytest.approx(100_000.0)

    assert ledger.apply_corporate_actions(book, S, D2, ny(D2, "09:05")) == (0, [])  # once only
    assert qty(book, "AAA") == pytest.approx(1_000.0)
    audit = dict(book.execute("SELECT * FROM ca_applied").fetchone())
    assert (audit["qty_before"], audit["qty_after"], audit["cash_delta"]) == (100.0, 1_000.0, 0.0)


def test_cash_dividend_is_credited_once_and_not_double_counted_on_the_ex_date(book):
    hold(book, "AAA", 100.0, 100.0)
    put_daily(book, "AAA", D1, 100.0)
    put_action(book, "div1", "AAA", "cash_dividend", D2, rate=1.25)

    ledger.apply_corporate_actions(book, S, D2, ny(D2, "09:00"))
    assert cash(book) == pytest.approx(90_000 + 125.0)
    # The reference price drops by the dividend, so equity is unchanged by the bookkeeping.
    prices = ledger.reference_prices(book, ["AAA"], D2, ny(D2, "09:00"))
    assert prices["AAA"] == pytest.approx(98.75)
    assert ledger.value_account(book, S, prices).equity == pytest.approx(100_000.0)

    ledger.apply_corporate_actions(book, S, D3, ny(D3, "09:00"))
    assert cash(book) == pytest.approx(90_125.0)
    # Once the ex-date close is in, the reference price is that close, with no further adjustment.
    put_daily(book, "AAA", D2, 99.0)
    assert ledger.reference_prices(book, ["AAA"], D3, ny(D3, "09:00")) == {"AAA": 99.0}


def test_shares_bought_after_the_ex_date_get_no_dividend(book):
    put_action(book, "div1", "AAA", "cash_dividend", D2, rate=1.25)
    ledger.apply_corporate_actions(book, S, D2, ny(D2, "09:00"))  # nothing held on the ex-date
    put_order(book, S, D3, "AAA", "buy", 100.0)
    put_minute(book, "AAA", open_at(D3), 100.0)
    ledger.fill_orders(book, S, D3, CostConfig(half_spread_bps=0, slippage_bps=0), ny(D3, "09:35"))
    ledger.apply_corporate_actions(book, S, DAYS[3], ny(DAYS[3], "09:00"))
    assert cash(book) == pytest.approx(90_000.0)
    assert book.execute("SELECT COUNT(*) FROM ca_applied").fetchone()[0] == 0


def test_unhandled_corporate_action_on_a_held_symbol_is_reported(book):
    hold(book, "AAA", 100.0, 100.0)
    put_action(book, "spin1", "AAA", "other", D2)
    put_action(book, "spin2", "ZZZ", "other", D2)  # not held: irrelevant
    applied, unhandled = ledger.apply_corporate_actions(book, S, D2, ny(D2, "09:00"))
    assert applied == 0 and len(unhandled) == 1 and unhandled[0].startswith("AAA 2026-11-03")


# ------------------------------------------------------------------ data age


def test_reference_price_is_the_last_close_strictly_before_the_decision(book):
    put_daily(book, "AAA", D1, 100.0)
    put_daily(book, "AAA", D2, 105.0)
    assert ledger.reference_prices(book, ["AAA", "BBB"], D2, ny(D2, "09:00")) == {"AAA": 100.0}
    assert ledger.reference_prices(book, ["AAA"], D2, ny(D2, "16:00")) == {"AAA": 100.0}  # the close is not before 16:00
    assert ledger.reference_prices(book, ["AAA"], D3, ny(D3, "09:00")) == {"AAA": 105.0}
    assert ledger.reference_prices(book, [], D3, ny(D3, "09:00")) == {}


def test_stale_symbols(book):
    for symbol in ("AAA", "BBB"):
        put_daily(book, symbol, D1, 100.0)
    put_daily(book, "AAA", D2, 100.0)  # BBB has no bar for D2
    at = ny(D3, "09:00")
    assert ledger.stale_symbols(book, ["AAA", "BBB"], D3, at, 0) == ["BBB"]
    assert ledger.stale_symbols(book, ["AAA", "BBB"], D3, at, 1) == []  # one session of slack
    assert ledger.stale_symbols(book, ["AAA", "CCC"], D3, at, 1) == ["CCC"]  # no data at all
    assert ledger.stale_symbols(book, ["AAA"], D2, ny(D2, "09:00"), 0) == []
    # The adjusted series matters too: features are built from it.
    book.execute("DELETE FROM bars WHERE symbol = 'AAA' AND adjustment = 'all' AND session_date = ?", (D2.isoformat(),))
    assert ledger.stale_symbols(book, ["AAA"], D3, at, 0) == ["AAA"]
    # Without a calendar there is no way to know what "fresh" means: everything is stale.
    book.execute("DELETE FROM calendar")
    assert ledger.stale_symbols(book, ["AAA", "BBB"], D3, at, 0) == ["AAA", "BBB"]


# ------------------------------------------------------------------ accounts


def test_account_starts_all_cash_and_is_created_once(book):
    account = ledger.get_account(book, S)
    assert (account.cash, account.initial_cash, account.hwm_equity, account.halted) == (100_000.0, 100_000.0, 100_000.0, False)
    assert ledger.ensure_account(book, S, 5.0, D2, NOW).cash == 100_000.0  # a second call changes nothing
    assert book.execute("SELECT COUNT(*) FROM account_events WHERE event = 'created'").fetchone()[0] == 1
    assert [a.strategy for a in ledger.list_accounts(book)] == [S]


def test_reset_killswitch_restarts_the_high_water_mark(book):
    with pytest.raises(ValueError, match="not halted"):
        ledger.reset_killswitch(book, S, NOW)
    with pytest.raises(KeyError):
        ledger.reset_killswitch(book, "nobody", NOW)

    book.execute("UPDATE accounts SET cash = 84000, hwm_equity = 100000 WHERE strategy = ?", (S,))
    ledger.halt_account(book, S, "drawdown 16%", NOW)
    assert ledger.get_account(book, S).halted and ledger.get_account(book, S).halt_reason == "drawdown 16%"

    assert ledger.reset_killswitch(book, S, NOW) == pytest.approx(84_000.0)
    account = ledger.get_account(book, S)
    assert (account.halted, account.halt_reason, account.hwm_equity) == (False, None, 84_000.0)
    events = [r["event"] for r in book.execute("SELECT event FROM account_events ORDER BY id")]
    assert events == ["created", "kill_switch", "kill_switch_reset"]
