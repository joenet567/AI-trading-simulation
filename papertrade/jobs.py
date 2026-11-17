"""The three daily jobs: decide (pre-open), settle (after the open), mark (after the close).

Each job is idempotent per trading date:

* decide writes at most one decision per (strategy, date); running it again skips the
  strategies that already decided, so nothing is traded twice;
* settle only touches orders that are still queued;
* mark overwrites the same equity-curve row with the same numbers.

``now`` is always passed in, never read from the system clock here, so the dry run can
drive the same code with a simulated clock.
"""

from __future__ import annotations

import logging
import sqlite3
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from . import ledger
from .config import Secrets, Settings, WebSearchNotLive
from .data.extras import build_extras, refresh_extras
from .data.ingest import ingest_minute_bars, refresh_market_data
from .data.market_calendar import Session, get_session
from .data.source import MarketDataSource
from .db import transaction
from .features import (
    LastDecision,
    build_market_block,
    build_snapshot,
    data_cutoff_for,
    portfolio_state,
    store_snapshot,
)
from .ledger import dump_json
from .redact import redact
from .reporting import daily_report
from .risk import RiskDecision, RiskState, apply_risk
from .strategies import Proposal, ProposalError, Strategy, validate_proposal
from .timeutil import floor_seconds, iso, ny_date, parse_iso

log = logging.getLogger(__name__)


def _no_alert(message: str) -> None:
    return None


@dataclass
class Context:
    """Everything a job needs.

    ``alert`` is called for every recorded error. ``send_report`` delivers the daily report
    after the mark job (it returns True once delivered). ``mirror`` copies one strategy's
    fills to the Alpaca paper account. All three are optional and are left unset in the
    dry run, which must not notify anyone or place paper orders.
    """

    settings: Settings
    conn: sqlite3.Connection
    source: MarketDataSource
    strategies: list[Strategy]
    alert: Callable[[str], None] = _no_alert
    send_report: Callable[[str], bool] | None = None
    mirror: Any = None
    # For the optional data modules (None in tests and until a module needs them).
    secrets: Secrets | None = None
    http: Any = None  # a papertrade.data.http.CachedHttp


@dataclass
class JobResult:
    job: str
    trading_date: date
    status: str  # 'done' | 'skipped'
    detail: str = ""
    counts: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        counts = " ".join(f"{k}={v}" for k, v in self.counts.items())
        return f"{self.job} {self.trading_date}: {self.status}" + (f" ({self.detail})" if self.detail else "") + (f" {counts}" if counts else "")


# --------------------------------------------------------------------------- bookkeeping


def record_error(
    ctx: Context,
    job: str,
    kind: str,
    message: str,
    *,
    strategy: str | None = None,
    trading_date: date | None = None,
    exc: BaseException | None = None,
    now: datetime,
) -> None:
    """Store an error (secrets masked), log it and raise an alert. Never raises itself."""
    text = redact(message)
    trace = redact("".join(traceback.format_exception(exc))) if exc is not None else None
    log.error("%s%s %s: %s", job, f" [{strategy}]" if strategy else "", kind, text)
    try:
        ctx.conn.execute(
            "INSERT INTO errors (ts, job, strategy, trading_date, kind, message, traceback) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (iso(now), job, strategy, trading_date.isoformat() if trading_date else None, kind, text, trace),
        )
    except sqlite3.Error:
        log.exception("could not store the error above")
    try:
        ctx.alert(f"{job}{f' [{strategy}]' if strategy else ''} {kind}: {text}")
    except Exception:
        log.exception("alert failed")


def _finish(ctx: Context, result: JobResult, started: datetime, now: datetime) -> JobResult:
    ctx.conn.execute(
        "INSERT OR REPLACE INTO job_runs (job, trading_date, status, started_at, finished_at, detail) VALUES (?, ?, ?, ?, ?, ?)",
        (result.job, result.trading_date.isoformat(), result.status, iso(started), iso(now), str(result)),
    )
    log.info("%s", result)
    return result


def _refresh(ctx: Context, job: str, trading_date: date, now: datetime) -> None:
    """Refresh market data. A failure is recorded; the stale-data guard then holds positions."""
    try:
        refresh_market_data(ctx.conn, ctx.source, ctx.settings, now)
    except Exception as exc:
        record_error(ctx, job, "data_refresh_failed", str(exc), trading_date=trading_date, exc=exc, now=now)
    # Best effort: never records an error or stops the job; a missing section shows up as unavailable.
    sections = {name for strategy in ctx.strategies for name in strategy.flags.extras_sections()}
    refresh_extras(ctx.conn, ctx.settings, sections, ctx.secrets, ctx.http, now, job)


def load_last_decision(conn: sqlite3.Connection, strategy: str, before: date) -> LastDecision | None:
    row = conn.execute(
        "SELECT id, trading_date, proposal FROM decisions WHERE strategy = ? AND trading_date < ? "
        "ORDER BY trading_date DESC LIMIT 1",
        (strategy, before.isoformat()),
    ).fetchone()
    if row is None:
        return None
    proposal = Proposal.model_validate_json(row["proposal"])
    rules = [
        r["rule"]
        for r in conn.execute(
            "SELECT DISTINCT rule FROM risk_interventions WHERE decision_id = ? ORDER BY rule", (row["id"],)
        )
    ]
    return LastDecision(
        trading_date=date.fromisoformat(row["trading_date"]),
        target_weights=proposal.target_weights,
        cash_weight=proposal.cash_weight,
        turnover_capped="turnover_cap" in rules,
        interventions=rules,
    )


# --------------------------------------------------------------------------- decide


def _decide_one(
    ctx: Context,
    strategy: Strategy,
    trading_date: date,
    now: datetime,
    session: Session,
    blocks: dict[tuple[Any, ...], Any],
) -> RiskDecision:
    conn, settings = ctx.conn, ctx.settings
    ledger.ensure_account(conn, strategy.name, settings.experiment.initial_cash, trading_date, now)
    _, unhandled = ledger.apply_corporate_actions(conn, strategy.name, trading_date, now)
    for item in unhandled:
        record_error(ctx, "decide", "unhandled_corporate_action", item, strategy=strategy.name, trading_date=trading_date, now=now)

    account = ledger.get_account(conn, strategy.name)
    assert account is not None
    held = list(ledger.get_positions(conn, strategy.name))
    symbols = sorted({*settings.data_symbols, *held})
    prices = ledger.reference_prices(conn, symbols, trading_date, now)
    valuation = ledger.value_account(conn, strategy.name, prices)
    peak = max(account.hwm_equity, valuation.equity)
    state = RiskState(
        equity=valuation.equity,
        weights=valuation.weights,
        drawdown=1.0 - valuation.equity / peak if peak > 0 else 0.0,
        halted=account.halted,
        stale_symbols=ledger.stale_symbols(conn, settings.data_symbols, trading_date, now, strategy.risk.max_stale_sessions),
        universe=list(settings.universe),
    )

    # The market part of the snapshot is the same for every strategy with the same flags.
    cutoff = data_cutoff_for(conn, trading_date, now, strategy.flags.data_delay_days)
    key = (iso(cutoff), strategy.flags.include_news)
    if key not in blocks:
        blocks[key] = build_market_block(conn, settings.data_symbols, cutoff, settings.features, strategy.flags.include_news)
    # Likewise the optional sections: shared by strategies with the same cutoff, news flag and sections.
    sections = strategy.flags.extras_sections()
    extras_key = ("extras", key, sections)
    if extras_key not in blocks:
        blocks[extras_key] = build_extras(
            conn, settings, strategy.flags, cutoff, settings.data_symbols, blocks[key], ctx.secrets, ctx.http
        )
    snapshot = build_snapshot(
        conn,
        settings,
        trading_date=trading_date,
        decision_time=now,
        portfolio=portfolio_state(account.cash, valuation.values, account.initial_cash, account.hwm_equity),
        flags=strategy.flags,
        risk=strategy.risk,
        last_decision=load_last_decision(conn, strategy.name, trading_date),
        market_block=blocks[key],
        extras=blocks[extras_key],
    )

    status, trace = "ok", None
    if account.halted:
        status, proposal = "halted", Proposal.all_cash(note="halted by the kill switch")
    else:
        try:
            research = getattr(strategy, "research", None)  # LLM strategies with enable_web_search
            if research is not None:
                research.bind(conn, settings, ctx.secrets, ctx.http)
            proposal = strategy.decide(snapshot)
            validate_proposal(proposal, settings.universe)
        except WebSearchNotLive:
            raise  # search in a dry run is a hard error, not a hold
        except (ProposalError, ValueError) as exc:
            status, proposal = "hold_invalid_output", Proposal.hold(snapshot.portfolio, note=f"invalid proposal: {exc}"[:500])
            record_error(ctx, "decide", "invalid_proposal", str(exc), strategy=strategy.name, trading_date=trading_date, exc=exc, now=now)
        except Exception as exc:
            status, proposal = "hold_error", Proposal.hold(snapshot.portfolio, note=f"strategy error: {exc}"[:500])
            record_error(ctx, "decide", "strategy_error", str(exc), strategy=strategy.name, trading_date=trading_date, exc=exc, now=now)
        finally:
            trace = strategy.pop_trace()  # LLM strategies: every prompt and reply of this decision
        if trace is not None and trace.status != "ok" and status == "ok":
            # The model's output stayed unusable after the retry: positions are held.
            status = trace.status
            kind = "llm_invalid_output" if status == "hold_invalid_output" else "llm_error"
            record_error(ctx, "decide", kind, trace.failure or status, strategy=strategy.name, trading_date=trading_date, now=now)

    decision = apply_risk(proposal, state, strategy.risk)
    orders, problems = ledger.build_orders(decision, valuation, prices)
    eligible_at = iso(max(session.open, now))

    with transaction(conn):
        snapshot_hash = store_snapshot(conn, snapshot, now)
        final = trace.attempts[-1] if trace is not None and trace.attempts else None
        cursor = conn.execute(
            "INSERT INTO decisions (strategy, strategy_type, trading_date, decision_time, snapshot_hash, strategy_config, "
            "provider, model, temperature, prompt_file, prompt_version, prompt_hash, raw_prompt, raw_response, parsed_output, "
            "valid, retries, tokens_in, tokens_out, latency_ms, cost_usd, "
            "status, note, proposal, risk_state, approved, altered_by_risk, equity, turnover, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (strategy.name, strategy.type, trading_date.isoformat(), iso(now), snapshot_hash, dump_json(strategy.describe()),
             trace.provider if trace else None, trace.model if trace else None, trace.temperature if trace else None,
             trace.prompt_file if trace else None, trace.prompt_version if trace else None, trace.prompt_hash if trace else None,
             dump_json(final.request) if final else None, final.response if final else None,
             dump_json(trace.parsed_output) if trace and trace.parsed_output is not None else None,
             int(status in ("ok", "halted")), trace.retries if trace else 0,
             trace.tokens_in if trace else None, trace.tokens_out if trace else None,
             trace.latency_ms if trace else None, trace.cost_usd if trace else None,
             status, proposal.note, proposal.model_dump_json(), state.model_dump_json(),
             decision.model_dump_json(), int(decision.altered), valuation.equity, decision.turnover, iso(now)),
        )  # fmt: skip
        decision_id = cursor.lastrowid
        if trace is not None:
            conn.executemany(
                "INSERT INTO llm_calls (decision_id, strategy, trading_date, attempt, provider, model, request, response, thinking, error, "
                "valid, validation_error, tokens_in, tokens_out, latency_ms, cost_usd, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(decision_id, strategy.name, trading_date.isoformat(), a.number, trace.provider, trace.model,
                  dump_json(a.request), a.response, a.thinking, a.error, int(a.valid), a.validation_error, a.tokens_in, a.tokens_out,
                  a.latency_ms, a.cost_usd, iso(now)) for a in trace.attempts],
            )  # fmt: skip
        conn.executemany(
            "INSERT INTO risk_interventions (decision_id, strategy, trading_date, rule, symbol, before, after, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(decision_id, strategy.name, trading_date.isoformat(), i.rule, i.symbol, i.before, i.after, i.detail, iso(now))
             for i in decision.interventions],
        )  # fmt: skip
        conn.executemany(
            "INSERT INTO orders (decision_id, strategy, trading_date, symbol, side, qty, ref_price, notional, target_weight, "
            "eligible_at, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)",
            [(decision_id, strategy.name, trading_date.isoformat(), o.symbol, o.side, o.qty, o.ref_price, o.notional,
              o.target_weight, eligible_at, iso(now), iso(now)) for o in orders],
        )  # fmt: skip
        if trace is not None and trace.searches:
            conn.executemany(
                "INSERT INTO searches (decision_id, strategy, trading_date, kind, query, request, response, results, status, error, "
                "tokens_in, tokens_out, cost_usd, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(decision_id, strategy.name, trading_date.isoformat(), s.kind, s.query, dump_json(s.request), s.response,
                  dump_json(s.results), s.status, s.error, s.tokens_in, s.tokens_out, s.cost_usd, s.created_at)
                 for s in trace.searches],
            )  # fmt: skip
        if decision.halt:
            reason = f"drawdown {state.drawdown:.2%} reached the {strategy.risk.kill_switch_drawdown:.0%} limit on {trading_date}"
            ledger.halt_account(conn, strategy.name, reason, now)

    for problem in problems:
        record_error(ctx, "decide", "order_not_created", problem, strategy=strategy.name, trading_date=trading_date, now=now)
    if decision.halt:
        record_error(
            ctx, "decide", "kill_switch",
            f"kill switch fired at {state.drawdown:.2%} drawdown: moving to cash; halted until `reset-killswitch {strategy.name}`",
            strategy=strategy.name, trading_date=trading_date, now=now,
        )  # fmt: skip
    return decision


def run_decide(ctx: Context, now: datetime, trading_date: date | None = None) -> JobResult:
    """Pre-open: build snapshots, run every strategy, apply the risk engine, queue orders."""
    now = floor_seconds(now)
    day = trading_date or ny_date(now)
    _refresh(ctx, "decide", day, now)

    session = get_session(ctx.conn, day)
    if session is None:
        return _finish(ctx, JobResult("decide", day, "skipped", "market closed"), now, now)
    if now >= session.close:
        return _finish(ctx, JobResult("decide", day, "skipped", "session already closed"), now, now)

    counts = {"decided": 0, "already_decided": 0, "failed": 0, "orders": 0, "altered_by_risk": 0}
    blocks: dict[tuple[Any, ...], Any] = {}
    for strategy in ctx.strategies:
        done = ctx.conn.execute(
            "SELECT 1 FROM decisions WHERE strategy = ? AND trading_date = ?", (strategy.name, day.isoformat())
        ).fetchone()
        if done:
            counts["already_decided"] += 1
            continue
        try:
            decision = _decide_one(ctx, strategy, day, now, session, blocks)
        except WebSearchNotLive:
            raise  # the one error that stops the whole job: search must never run in a dry run
        except Exception as exc:  # one strategy failing must not stop the others
            counts["failed"] += 1
            record_error(ctx, "decide", "decide_failed", str(exc), strategy=strategy.name, trading_date=day, exc=exc, now=now)
            continue
        counts["decided"] += 1
        counts["orders"] += len(decision.trades)
        counts["altered_by_risk"] += int(decision.altered)
    return _finish(ctx, JobResult("decide", day, "done", counts=counts), now, now)


# --------------------------------------------------------------------------- settle


def _fill_queued(ctx: Context, day: date, session: Session, now: datetime, job: str) -> dict[str, int]:
    conn = ctx.conn
    queued = conn.execute(
        "SELECT DISTINCT strategy, symbol, eligible_at FROM orders WHERE trading_date = ? AND status = 'queued'",
        (day.isoformat(),),
    ).fetchall()
    counts = {"filled": 0, "still_queued": 0, "expired": 0}
    if not queued:
        return counts

    symbols = sorted({row["symbol"] for row in queued})
    start = max(session.open, min(parse_iso(row["eligible_at"]) for row in queued))
    end = min(now, session.close)
    if end > start:
        try:
            ingest_minute_bars(conn, ctx.source, symbols, start, end, now)
        except Exception as exc:
            record_error(ctx, job, "minute_bars_failed", str(exc), trading_date=day, exc=exc, now=now)

    for name in sorted({row["strategy"] for row in queued}):
        try:
            result = ledger.fill_orders(conn, name, day, ctx.settings.costs, now)
        except Exception as exc:
            record_error(ctx, job, "fill_failed", str(exc), strategy=name, trading_date=day, exc=exc, now=now)
            continue
        counts["filled"] += result.filled
        counts["still_queued"] += result.still_queued
        counts["expired"] += result.expired
        for note in result.notes:
            if " expired: " in note:
                # An order dropped at fill time (no cash, nothing to sell) changes the outcome: report it.
                record_error(ctx, job, "order_expired", note, strategy=name, trading_date=day, now=now)
            else:
                log.warning("%s %s: %s", name, day, note)
    return counts


def run_settle(ctx: Context, now: datetime, trading_date: date | None = None) -> JobResult:
    """After the open: fill queued orders at the open of the first available 1-minute bar."""
    now = floor_seconds(now)
    day = trading_date or ny_date(now)
    session = get_session(ctx.conn, day)
    if session is None:
        return _finish(ctx, JobResult("settle", day, "skipped", "market closed"), now, now)
    if now < session.open:
        return _finish(ctx, JobResult("settle", day, "skipped", "market not open yet"), now, now)
    counts = _fill_queued(ctx, day, session, now, "settle")
    _mirror_fills(ctx, day, now, "settle")
    return _finish(ctx, JobResult("settle", day, "done", counts=counts), now, now)


def _mirror_fills(ctx: Context, day: date, now: datetime, job: str) -> None:
    """Copy the mirrored strategy's new fills to the paper account. Never affects the ledger."""
    if ctx.mirror is None:
        return
    try:
        problems = ctx.mirror.sync(ctx.conn, day, now)
    except Exception as exc:
        record_error(ctx, job, "mirror_failed", str(exc), trading_date=day, exc=exc, now=now)
        return
    for problem in problems:
        record_error(ctx, job, "mirror_order_failed", problem, strategy=ctx.mirror.strategy, trading_date=day, now=now)


def _send_daily_report(ctx: Context, day: date, now: datetime) -> None:
    """Send the daily report once per trading date (re-running mark does not send it again)."""
    if ctx.send_report is None:
        return
    key = f"daily_report_sent:{day.isoformat()}"
    if ctx.conn.execute("SELECT 1 FROM meta WHERE key = ?", (key,)).fetchone():
        return
    try:
        delivered = ctx.send_report(daily_report(ctx.conn, day))
    except Exception as exc:
        record_error(ctx, "mark", "report_failed", str(exc), trading_date=day, exc=exc, now=now)
        return
    if delivered:
        ctx.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, iso(now)))
    else:
        record_error(ctx, "mark", "report_not_delivered", "the daily report could not be delivered", trading_date=day, now=now)


# --------------------------------------------------------------------------- mark


def run_mark(ctx: Context, now: datetime, trading_date: date | None = None) -> JobResult:
    """After the close: last fill pass, mark to market, update equity curves."""
    now = floor_seconds(now)
    day = trading_date or ny_date(now)
    session = get_session(ctx.conn, day)
    if session is None:
        # The calendar may simply not be loaded yet; refresh once before concluding.
        _refresh(ctx, "mark", day, now)
        session = get_session(ctx.conn, day)
        if session is None:
            return _finish(ctx, JobResult("mark", day, "skipped", "market closed"), now, now)
    if now < session.close:
        return _finish(ctx, JobResult("mark", day, "skipped", "session not closed yet"), now, now)

    _refresh(ctx, "mark", day, now)
    counts = _fill_queued(ctx, day, session, now, "mark")
    _mirror_fills(ctx, day, now, "mark")
    for order in ledger.expire_queued_orders(ctx.conn, day, now):
        counts["expired"] += 1
        record_error(
            ctx, "mark", "order_expired",
            f"{order['side']} {order['qty']:.6f} {order['symbol']} for {order['trading_date']} never filled: no 1-minute bar",
            strategy=order["strategy"], trading_date=day, now=now,
        )  # fmt: skip

    counts["marked"] = 0
    for account in ledger.list_accounts(ctx.conn):
        name = account.strategy
        try:
            _, unhandled = ledger.apply_corporate_actions(ctx.conn, name, day, now)
            result = ledger.mark_account(ctx.conn, name, day, now)
        except Exception as exc:
            record_error(ctx, "mark", "mark_failed", str(exc), strategy=name, trading_date=day, exc=exc, now=now)
            continue
        counts["marked"] += 1
        for item in unhandled:
            record_error(ctx, "mark", "unhandled_corporate_action", item, strategy=name, trading_date=day, now=now)
        if result.missing_prices:
            record_error(
                ctx, "mark", "missing_close",
                "no closing price for " + ", ".join(result.missing_prices) + "; marked at the previous price",
                strategy=name, trading_date=day, now=now,
            )  # fmt: skip
        if result.suspicious_moves:
            record_error(
                ctx, "mark", "suspicious_price_move",
                "possible unhandled split or bad data: " + "; ".join(result.suspicious_moves),
                strategy=name, trading_date=day, now=now,
            )  # fmt: skip
    _send_daily_report(ctx, day, now)
    return _finish(ctx, JobResult("mark", day, "done", counts=counts), now, now)
