"""The shadow ledger: the source of truth for every strategy's simulated account.

No real orders are involved. Orders are sized before the open from the last close, filled
at the open of the first 1-minute bar at or after they became eligible, and positions are
marked at the close. Every fill pays half-spread + slippage + fees.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from math import fsum

from .config import CostConfig
from .data.ingest import DAILY, MINUTE
from .data.market_calendar import previous_session
from .db import placeholders, transaction
from .risk import RiskDecision
from .timeutil import iso

QTY_EPS = 1e-9
SUSPICIOUS_MOVE = 0.40  # a one-day move this large on a held symbol suggests a missed split


@dataclass(frozen=True)
class Account:
    strategy: str
    initial_cash: float
    cash: float
    hwm_equity: float
    halted: bool
    halted_at: str | None
    halt_reason: str | None
    ca_through: date


@dataclass(frozen=True)
class Valuation:
    cash: float
    quantities: dict[str, float]
    prices: dict[str, float]
    values: dict[str, float]
    equity: float
    weights: dict[str, float]  # exact, unrounded


@dataclass(frozen=True)
class OrderDraft:
    symbol: str
    side: str
    qty: float
    ref_price: float
    notional: float
    target_weight: float


@dataclass(frozen=True)
class FillCalc:
    """The money side of one fill. See :func:`compute_fill`."""

    side: str
    qty: float
    raw_price: float
    fill_price: float
    notional: float
    spread_cost: float
    slippage_cost: float
    fees: float
    total_cost: float
    cash_delta: float


@dataclass
class SettleResult:
    filled: int = 0
    still_queued: int = 0
    expired: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class MarkResult:
    strategy: str
    equity: float
    day_return: float
    drawdown: float
    missing_prices: list[str] = field(default_factory=list)
    suspicious_moves: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- accounts


def _account(row: sqlite3.Row) -> Account:
    return Account(
        strategy=row["strategy"],
        initial_cash=row["initial_cash"],
        cash=row["cash"],
        hwm_equity=row["hwm_equity"],
        halted=bool(row["halted"]),
        halted_at=row["halted_at"],
        halt_reason=row["halt_reason"],
        ca_through=date.fromisoformat(row["ca_through"]),
    )


def get_account(conn: sqlite3.Connection, strategy: str) -> Account | None:
    row = conn.execute("SELECT * FROM accounts WHERE strategy = ?", (strategy,)).fetchone()
    return _account(row) if row else None


def ensure_account(
    conn: sqlite3.Connection, strategy: str, initial_cash: float, trading_date: date, now: datetime
) -> Account:
    """Create the account on first use: all cash, high-water mark at the starting balance."""
    existing = get_account(conn, strategy)
    if existing:
        return existing
    with transaction(conn):
        conn.execute(
            "INSERT OR IGNORE INTO accounts (strategy, initial_cash, cash, hwm_equity, ca_through, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (strategy, initial_cash, initial_cash, initial_cash, (trading_date - timedelta(days=1)).isoformat(), iso(now), iso(now)),
        )
        conn.execute(
            "INSERT INTO account_events (ts, strategy, event, detail) VALUES (?, ?, 'created', ?)",
            (iso(now), strategy, f"initial cash {initial_cash:.2f}"),
        )
    account = get_account(conn, strategy)
    assert account is not None
    return account


def list_accounts(conn: sqlite3.Connection) -> list[Account]:
    return [_account(row) for row in conn.execute("SELECT * FROM accounts ORDER BY strategy")]


def get_positions(conn: sqlite3.Connection, strategy: str) -> dict[str, tuple[float, float]]:
    """symbol -> (quantity, last mark price)."""
    rows = conn.execute("SELECT symbol, qty, last_price FROM positions WHERE strategy = ? ORDER BY symbol", (strategy,))
    return {row["symbol"]: (row["qty"], row["last_price"]) for row in rows}


def value_account(conn: sqlite3.Connection, strategy: str, prices: dict[str, float]) -> Valuation:
    """Value the account at ``prices``, falling back to the last mark for a missing price."""
    account = get_account(conn, strategy)
    if account is None:
        raise KeyError(f"no account for strategy {strategy!r}")
    quantities, used, values = {}, {}, {}
    for symbol, (qty, last_price) in get_positions(conn, strategy).items():
        price = prices.get(symbol) or last_price
        quantities[symbol], used[symbol], values[symbol] = qty, price, qty * price
    equity = account.cash + fsum(values.values())
    weights = {s: v / equity for s, v in values.items()} if equity > 0 else {}
    return Valuation(account.cash, quantities, used, values, equity, weights)


def reset_killswitch(conn: sqlite3.Connection, strategy: str, now: datetime) -> float:
    """Un-halt a strategy. The high-water mark restarts at current equity, otherwise the
    kill switch would fire again immediately. Returns that equity."""
    account = get_account(conn, strategy)
    if account is None:
        raise KeyError(f"no account for strategy {strategy!r}")
    if not account.halted:
        raise ValueError(f"strategy {strategy!r} is not halted")
    equity = value_account(conn, strategy, {}).equity
    with transaction(conn):
        conn.execute(
            "UPDATE accounts SET halted = 0, halted_at = NULL, halt_reason = NULL, hwm_equity = ?, updated_at = ? WHERE strategy = ?",
            (equity, iso(now), strategy),
        )
        conn.execute(
            "INSERT INTO account_events (ts, strategy, event, detail) VALUES (?, ?, 'kill_switch_reset', ?)",
            (iso(now), strategy, f"manual reset; high-water mark restarted at {equity:.2f}"),
        )
    return equity


def halt_account(conn: sqlite3.Connection, strategy: str, reason: str, now: datetime) -> None:
    conn.execute(
        "UPDATE accounts SET halted = 1, halted_at = ?, halt_reason = ?, updated_at = ? WHERE strategy = ?",
        (iso(now), reason, iso(now), strategy),
    )
    conn.execute(
        "INSERT INTO account_events (ts, strategy, event, detail) VALUES (?, ?, 'kill_switch', ?)",
        (iso(now), strategy, reason),
    )


# --------------------------------------------------------------------------- prices and data age


def _actions_between(conn: sqlite3.Connection, symbol: str, after: str, through: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM corporate_actions WHERE symbol = ? AND ex_date > ? AND ex_date <= ? ORDER BY ex_date, ca_id",
        (symbol, after, through),
    ).fetchall()


def reference_prices(
    conn: sqlite3.Connection, symbols: list[str], trading_date: date, cutoff: datetime
) -> dict[str, float]:
    """Price used to value positions and size orders before the open of ``trading_date``.

    It is the newest unadjusted close available strictly before ``cutoff``, carried over
    any split or cash dividend going ex between that close and ``trading_date`` (so a
    10-for-1 split does not look like a 90% loss, and a dividend credited to cash is not
    counted twice).
    """
    if not symbols:
        return {}
    marks = placeholders(len(symbols))
    rows = conn.execute(
        f"""
        SELECT b.symbol, b.session_date, b.close
        FROM bars b
        JOIN (
            SELECT symbol, MAX(session_date) AS session_date FROM bars
            WHERE timeframe = ? AND adjustment = 'raw' AND available_at < ? AND symbol IN ({marks})
            GROUP BY symbol
        ) latest ON latest.symbol = b.symbol AND latest.session_date = b.session_date
        WHERE b.timeframe = ? AND b.adjustment = 'raw'
        """,
        (DAILY, iso(cutoff), *symbols, DAILY),
    ).fetchall()
    prices = {}
    for row in rows:
        price = row["close"]
        for action in _actions_between(conn, row["symbol"], row["session_date"], trading_date.isoformat()):
            if action["type"] == "cash_dividend" and action["cash_rate"]:
                price -= action["cash_rate"]
            elif action["type"] == "split" and action["split_ratio"]:
                price /= action["split_ratio"]
        if price > 0:
            prices[row["symbol"]] = price
    return prices


def stale_symbols(
    conn: sqlite3.Connection, symbols: list[str], trading_date: date, cutoff: datetime, max_stale_sessions: int
) -> list[str]:
    """Symbols whose newest daily bar (raw or adjusted) is older than it should be.

    Before the open of ``trading_date`` the newest bar should be the previous session's.
    If the calendar cannot say what the previous session was, everything counts as stale.
    """
    oldest_ok = previous_session(conn, trading_date, 1 + max_stale_sessions)
    if oldest_ok is None:
        return sorted(symbols)
    newest: dict[tuple[str, str], str] = {}
    for row in conn.execute(
        f"SELECT symbol, adjustment, MAX(session_date) AS newest FROM bars "
        f"WHERE timeframe = ? AND available_at < ? AND symbol IN ({placeholders(len(symbols))}) "
        f"GROUP BY symbol, adjustment",
        (DAILY, iso(cutoff), *symbols),
    ):
        newest[(row["symbol"], row["adjustment"])] = row["newest"]
    limit = oldest_ok.date.isoformat()
    return sorted(
        symbol for symbol in symbols
        if any(newest.get((symbol, adjustment), "") < limit for adjustment in ("raw", "all"))
    )  # fmt: skip


# --------------------------------------------------------------------------- corporate actions


def apply_corporate_actions(
    conn: sqlite3.Connection, strategy: str, through: date, now: datetime
) -> tuple[int, list[str]]:
    """Apply splits and cash dividends with ex-date in (account.ca_through, through].

    Splits multiply the share count and divide the mark price. Cash dividends are credited
    on the ex-date for the shares held coming into it. Each ex-date is processed once per
    account. Returns (number applied, descriptions of actions this ledger cannot handle).
    """
    account = get_account(conn, strategy)
    if account is None or through <= account.ca_through:
        return 0, []
    applied, unhandled = 0, []
    with transaction(conn):
        actions = conn.execute(
            "SELECT * FROM corporate_actions WHERE ex_date > ? AND ex_date <= ? ORDER BY ex_date, ca_id",
            (account.ca_through.isoformat(), through.isoformat()),
        ).fetchall()
        for action in actions:
            row = conn.execute(
                "SELECT qty, last_price FROM positions WHERE strategy = ? AND symbol = ?", (strategy, action["symbol"])
            ).fetchone()
            if row is None or row["qty"] <= QTY_EPS:
                continue
            qty_before, qty_after, cash_delta = row["qty"], row["qty"], 0.0
            if action["type"] == "split" and action["split_ratio"]:
                qty_after = qty_before * action["split_ratio"]
                conn.execute(
                    "UPDATE positions SET qty = ?, last_price = ?, updated_at = ? WHERE strategy = ? AND symbol = ?",
                    (qty_after, row["last_price"] / action["split_ratio"], iso(now), strategy, action["symbol"]),
                )
            elif action["type"] == "cash_dividend" and action["cash_rate"]:
                cash_delta = qty_before * action["cash_rate"]
                conn.execute(
                    "UPDATE accounts SET cash = cash + ?, updated_at = ? WHERE strategy = ?", (cash_delta, iso(now), strategy)
                )
            else:
                unhandled.append(f"{action['symbol']} {action['ex_date']}: {action['raw_json'][:200]}")
                continue
            conn.execute(
                "INSERT OR IGNORE INTO ca_applied (strategy, ca_id, trading_date, qty_before, qty_after, cash_delta, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (strategy, action["ca_id"], action["ex_date"], qty_before, qty_after, cash_delta, iso(now)),
            )
            applied += 1
        conn.execute("UPDATE accounts SET ca_through = ?, updated_at = ? WHERE strategy = ?", (through.isoformat(), iso(now), strategy))
    return applied, unhandled


# --------------------------------------------------------------------------- orders


def build_orders(
    decision: RiskDecision, valuation: Valuation, prices: dict[str, float]
) -> tuple[list[OrderDraft], list[str]]:
    """Turn approved weight changes into share quantities at the reference prices.

    A position whose approved weight is zero is sold in full, so no dust is left behind.
    Returns (orders, problems); a symbol with no usable price gets no order.
    """
    drafts, problems = [], []
    for symbol, delta in sorted(decision.trades.items()):
        price = prices.get(symbol) or valuation.prices.get(symbol)
        if not price or price <= 0:
            problems.append(f"no reference price for {symbol}; trade of {delta:+.4f} skipped")
            continue
        target = decision.approved_weights.get(symbol, 0.0)
        if delta < 0:
            held = valuation.quantities.get(symbol, 0.0)
            qty = held if target <= QTY_EPS else min(held, -delta * valuation.equity / price)
            side = "sell"
        else:
            qty = delta * valuation.equity / price
            side = "buy"
        if qty > QTY_EPS:
            drafts.append(OrderDraft(symbol, side, qty, price, qty * price, target))
    return drafts, problems


def compute_fill(side: str, qty: float, raw_price: float, costs: CostConfig) -> FillCalc:
    """Cost model for one fill.

    The bar's open is moved against the trader by half-spread + slippage: buys pay more,
    sells receive less. Fees are a flat amount per order plus an amount per share.
    """
    notional = qty * raw_price
    spread_cost = notional * costs.half_spread_bps / 10_000
    slippage_cost = notional * costs.slippage_bps / 10_000
    fees = costs.fee_per_order + costs.fee_per_share * qty
    total_cost = spread_cost + slippage_cost + fees
    direction = 1.0 if side == "buy" else -1.0
    return FillCalc(
        side=side,
        qty=qty,
        raw_price=raw_price,
        fill_price=raw_price * (1.0 + direction * costs.price_impact_bps / 10_000),
        notional=notional,
        spread_cost=spread_cost,
        slippage_cost=slippage_cost,
        fees=fees,
        total_cost=total_cost,
        cash_delta=-(notional + total_cost) if side == "buy" else notional - total_cost,
    )


def _fill_bar(conn: sqlite3.Connection, symbol: str, trading_date: str, eligible_at: str) -> sqlite3.Row | None:
    """The first stored 1-minute bar of the session starting at or after ``eligible_at``."""
    return conn.execute(
        "SELECT ts, open FROM bars WHERE symbol = ? AND timeframe = ? AND adjustment = 'raw' "
        "AND session_date = ? AND ts >= ? ORDER BY ts LIMIT 1",
        (symbol, MINUTE, trading_date, eligible_at),
    ).fetchone()


def fill_orders(
    conn: sqlite3.Connection, strategy: str, trading_date: date, costs: CostConfig, now: datetime
) -> SettleResult:
    """Fill this strategy's queued orders for ``trading_date`` from stored 1-minute bars.

    Sells are filled first. If the buys then cost more than the cash available (prices moved
    since the orders were sized), all buys are scaled down by the same factor: the account
    never goes below zero cash. Orders with no bar yet stay queued. Safe to call repeatedly.
    """
    result = SettleResult()
    day = trading_date.isoformat()
    with transaction(conn):
        orders = conn.execute(
            "SELECT * FROM orders WHERE strategy = ? AND trading_date = ? AND status = 'queued' ORDER BY id",
            (strategy, day),
        ).fetchall()
        if not orders:
            return result
        account = get_account(conn, strategy)
        assert account is not None
        cash = account.cash
        held = {symbol: qty for symbol, (qty, _) in get_positions(conn, strategy).items()}

        ready = []
        for order in orders:
            bar = _fill_bar(conn, order["symbol"], day, order["eligible_at"])
            if bar is None or bar["open"] <= 0:
                result.still_queued += 1
            else:
                ready.append((order, bar))

        def record(order: sqlite3.Row, bar: sqlite3.Row, calc: FillCalc, note: str | None) -> None:
            conn.execute(
                "INSERT INTO fills (order_id, strategy, trading_date, symbol, side, qty, bar_ts, raw_price, fill_price, "
                "notional, spread_cost, slippage_cost, fees, total_cost, cash_delta, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (order["id"], strategy, day, order["symbol"], calc.side, calc.qty, bar["ts"], calc.raw_price,
                 calc.fill_price, calc.notional, calc.spread_cost, calc.slippage_cost, calc.fees, calc.total_cost,
                 calc.cash_delta, iso(now)),
            )  # fmt: skip
            conn.execute(
                "UPDATE orders SET status = 'filled', note = ?, updated_at = ? WHERE id = ?", (note, iso(now), order["id"])
            )
            result.filled += 1

        def expire(order: sqlite3.Row, note: str) -> None:
            conn.execute(
                "UPDATE orders SET status = 'expired', note = ?, updated_at = ? WHERE id = ?", (note, iso(now), order["id"])
            )
            result.expired += 1
            result.notes.append(f"{order['symbol']} {order['side']} expired: {note}")

        touched: dict[str, float] = {}
        for order, bar in ready:
            if order["side"] != "sell":
                continue
            symbol = order["symbol"]
            qty = min(order["qty"], held.get(symbol, 0.0))
            if qty <= QTY_EPS:
                expire(order, "nothing to sell")
                continue
            calc = compute_fill("sell", qty, bar["open"], costs)
            cash += calc.cash_delta
            held[symbol] = held.get(symbol, 0.0) - qty
            touched[symbol] = bar["open"]
            record(order, bar, calc, None)

        buys = [(order, bar) for order, bar in ready if order["side"] == "buy"]
        needed = fsum(-compute_fill("buy", order["qty"], bar["open"], costs).cash_delta for order, bar in buys)
        scale = 1.0
        if needed > cash + 1e-9:
            fixed = costs.fee_per_order * len(buys)
            scale = max(0.0, (cash - fixed) / (needed - fixed)) if needed > fixed else 0.0
        for order, bar in buys:
            symbol = order["symbol"]
            qty = order["qty"] * scale
            if qty <= QTY_EPS:
                expire(order, "not enough cash")
                continue
            calc = compute_fill("buy", qty, bar["open"], costs)
            cash += calc.cash_delta
            held[symbol] = held.get(symbol, 0.0) + qty
            touched[symbol] = bar["open"]
            note = None
            if scale < 1.0:
                note = f"scaled to {scale:.6f} of the ordered quantity: not enough cash at the fill price"
                result.notes.append(f"{symbol} buy {note}")
            record(order, bar, calc, note)

        if -1e-6 < cash < 0:
            cash = 0.0  # float dust from scaling buys to exactly the cash available
        conn.execute("UPDATE accounts SET cash = ?, updated_at = ? WHERE strategy = ?", (cash, iso(now), strategy))
        for symbol, price in touched.items():
            qty = held[symbol]
            if qty <= QTY_EPS:
                conn.execute("DELETE FROM positions WHERE strategy = ? AND symbol = ?", (strategy, symbol))
            else:
                conn.execute(
                    "INSERT INTO positions (strategy, symbol, qty, last_price, updated_at) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (strategy, symbol) DO UPDATE SET qty = excluded.qty, updated_at = excluded.updated_at",
                    (strategy, symbol, qty, price, iso(now)),
                )
    return result


def expire_queued_orders(conn: sqlite3.Connection, through: date, now: datetime) -> list[sqlite3.Row]:
    """Expire orders still queued for sessions up to ``through`` (no bar ever arrived)."""
    with transaction(conn):
        rows = conn.execute(
            "SELECT * FROM orders WHERE status = 'queued' AND trading_date <= ? ORDER BY id", (through.isoformat(),)
        ).fetchall()
        conn.execute(
            "UPDATE orders SET status = 'expired', note = 'no 1-minute bar before the close', updated_at = ? "
            "WHERE status = 'queued' AND trading_date <= ?",
            (iso(now), through.isoformat()),
        )
    return rows


# --------------------------------------------------------------------------- mark to market


def close_prices(conn: sqlite3.Connection, symbols: list[str], trading_date: date) -> dict[str, float]:
    """Unadjusted closes for the session; a symbol with no daily bar falls back to its last
    1-minute bar of that session."""
    if not symbols:
        return {}
    day, marks = trading_date.isoformat(), placeholders(len(symbols))
    prices = {
        row["symbol"]: row["close"]
        for row in conn.execute(
            f"SELECT symbol, close FROM bars WHERE timeframe = ? AND adjustment = 'raw' AND session_date = ? AND symbol IN ({marks})",
            (DAILY, day, *symbols),
        )
    }
    for symbol in symbols:
        if symbol not in prices:
            row = conn.execute(
                "SELECT close FROM bars WHERE symbol = ? AND timeframe = ? AND adjustment = 'raw' AND session_date = ? "
                "ORDER BY ts DESC LIMIT 1",
                (symbol, MINUTE, day),
            ).fetchone()
            if row:
                prices[symbol] = row["close"]
    return prices


def mark_account(conn: sqlite3.Connection, strategy: str, trading_date: date, now: datetime) -> MarkResult:
    """Mark positions at the session close and write the equity-curve row. Idempotent."""
    day = trading_date.isoformat()
    with transaction(conn):
        account = get_account(conn, strategy)
        if account is None:
            raise KeyError(f"no account for strategy {strategy!r}")
        positions = get_positions(conn, strategy)
        closes = close_prices(conn, list(positions), trading_date)

        missing, suspicious, marks = [], [], []
        for symbol, (qty, last_price) in positions.items():
            price = closes.get(symbol)
            if price is None:
                missing.append(symbol)
                price = last_price
            elif last_price > 0 and abs(price / last_price - 1.0) > SUSPICIOUS_MOVE:
                suspicious.append(f"{symbol}: {last_price:.4f} -> {price:.4f}")
            marks.append((symbol, qty, price, qty * price))

        positions_value = fsum(value for *_, value in marks)
        equity = account.cash + positions_value
        previous = conn.execute(
            "SELECT equity, peak_equity FROM equity_curve WHERE strategy = ? AND trading_date < ? ORDER BY trading_date DESC LIMIT 1",
            (strategy, day),
        ).fetchone()
        previous_equity = previous["equity"] if previous else account.initial_cash
        peak = max(previous["peak_equity"] if previous else account.initial_cash, equity)
        day_return = equity / previous_equity - 1.0 if previous_equity > 0 else 0.0
        drawdown = 1.0 - equity / peak if peak > 0 else 0.0
        traded = conn.execute(
            "SELECT COALESCE(SUM(notional), 0) AS notional, COALESCE(SUM(total_cost), 0) AS costs FROM fills "
            "WHERE strategy = ? AND trading_date = ?",
            (strategy, day),
        ).fetchone()

        conn.execute(
            "INSERT OR REPLACE INTO equity_curve (strategy, trading_date, cash, positions_value, equity, peak_equity, "
            "drawdown, day_return, traded_notional, costs, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (strategy, day, account.cash, positions_value, equity, peak, drawdown, day_return,
             traded["notional"], traded["costs"], iso(now)),
        )  # fmt: skip
        conn.execute("DELETE FROM position_marks WHERE strategy = ? AND trading_date = ?", (strategy, day))
        conn.executemany(
            "INSERT INTO position_marks (strategy, trading_date, symbol, qty, price, value, weight) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(strategy, day, s, qty, price, value, value / equity if equity > 0 else 0.0) for s, qty, price, value in marks],
        )
        conn.executemany(
            "UPDATE positions SET last_price = ?, updated_at = ? WHERE strategy = ? AND symbol = ?",
            [(price, iso(now), strategy, s) for s, _, price, _ in marks],
        )
        conn.execute(
            "UPDATE accounts SET hwm_equity = MAX(hwm_equity, ?), updated_at = ? WHERE strategy = ?",
            (equity, iso(now), strategy),
        )
    return MarkResult(strategy, equity, day_return, drawdown, missing, suspicious)


def dump_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
