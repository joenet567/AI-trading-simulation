"""Reports from the shadow ledgers: the metrics table and the daily summary.

Everything here reads the database only. Returns are after costs by construction: the
equity curve is built from fills that already paid half-spread, slippage and fees.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import asdict, dataclass
from datetime import date
from statistics import median
from typing import Any

import pandas as pd

TRADING_DAYS = 252
NOT_VALID_BANNER = (
    "*** DRY RUN DATABASE - NOT A VALID EVALUATION ***\n"
    "These numbers come from replaying recent history to test the plumbing."
)


# --------------------------------------------------------------------------- quick summary (status, dry-run)


def account_summary(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """One row per strategy account from the latest mark."""
    rows = []
    for account in conn.execute("SELECT * FROM accounts ORDER BY strategy"):
        name = account["strategy"]
        latest = conn.execute(
            "SELECT trading_date, equity FROM equity_curve WHERE strategy = ? ORDER BY trading_date DESC LIMIT 1", (name,)
        ).fetchone()
        stats = conn.execute(
            "SELECT COUNT(*) AS days, COALESCE(MAX(drawdown), 0) AS max_drawdown FROM equity_curve WHERE strategy = ?", (name,)
        ).fetchone()
        fills = conn.execute(
            "SELECT COUNT(*) AS fills, COALESCE(SUM(total_cost), 0) AS costs, COALESCE(SUM(notional), 0) AS notional "
            "FROM fills WHERE strategy = ?",
            (name,),
        ).fetchone()
        decisions = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(altered_by_risk), 0) AS altered FROM decisions WHERE strategy = ?", (name,)
        ).fetchone()
        # Decisions where a real limit applied, as opposed to only skipping a sub-minimum trade.
        limits = conn.execute(
            "SELECT COUNT(DISTINCT decision_id) FROM risk_interventions WHERE strategy = ? AND rule != 'min_trade'", (name,)
        ).fetchone()[0]
        equity = latest["equity"] if latest else account["initial_cash"]
        rows.append({
            "strategy": name,
            "as_of": latest["trading_date"] if latest else "-",
            "equity": equity,
            "total_return_pct": (equity / account["initial_cash"] - 1.0) * 100,
            "max_drawdown_pct": stats["max_drawdown"] * 100,
            "days": stats["days"],
            "fills": fills["fills"],
            "costs": fills["costs"],
            "turnover_x": fills["notional"] / account["initial_cash"],
            "decisions": decisions["n"],
            "altered_by_risk": decisions["altered"],
            "limit_hit": limits,
            "halted": bool(account["halted"]),
        })  # fmt: skip
    return rows


def format_summary(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(no accounts yet)"
    header = f"{'strategy':<22}{'as of':<12}{'equity':>12}{'return %':>10}{'max DD %':>10}{'fills':>7}{'costs $':>10}{'turnover':>10}{'altered':>9}{'limit hit':>10}{'days':>6}  state"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['strategy']:<22}{r['as_of']:<12}{r['equity']:>12,.2f}{r['total_return_pct']:>10.2f}{r['max_drawdown_pct']:>10.2f}"
            f"{r['fills']:>7}{r['costs']:>10.2f}{r['turnover_x']:>9.2f}x{r['altered_by_risk']:>9}{r['limit_hit']:>10}{r['decisions']:>6}"
            f"  {'HALTED' if r['halted'] else 'active'}"
        )
    return "\n".join(lines)


def is_dry_run(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT value FROM meta WHERE key = 'mode'").fetchone()
    return bool(row and row["value"] == "dry_run")


# --------------------------------------------------------------------------- metrics


@dataclass
class StrategyMetrics:
    strategy: str
    type: str
    first_date: str
    last_date: str
    days: int
    start_equity: float
    end_equity: float
    total_return: float  # after costs
    ann_volatility: float | None
    sharpe: float | None
    max_drawdown: float
    turnover: float  # traded notional / average equity over the period
    costs: float
    cost_drag: float  # costs / starting equity
    decisions: int = 0
    altered: int = 0  # decisions with any risk intervention
    limit_hit: int = 0  # decisions where a limit other than the minimum trade size applied
    invalid_outputs: int = 0  # LLM decisions held after invalid output or a provider error
    llm_cost_usd: float | None = None
    excess_vs_benchmark: float | None = None
    random_agents: int = 0
    pct_vs_random_return: float | None = None  # percentile within the random agents, same dates
    pct_vs_random_sharpe: float | None = None
    halted: bool = False

    @property
    def altered_pct(self) -> float | None:
        return 100.0 * self.altered / self.decisions if self.decisions else None

    @property
    def limit_hit_pct(self) -> float | None:
        return 100.0 * self.limit_hit / self.decisions if self.decisions else None


def _series_metrics(equity: list[float], start_equity: float, risk_free_rate: float) -> tuple[float, float | None, float | None, float]:
    """(total return, annualised volatility, Sharpe, max drawdown) for an equity path."""
    path = pd.Series([start_equity, *equity], dtype=float)
    returns = path.pct_change().dropna()
    total_return = path.iloc[-1] / start_equity - 1.0
    volatility = sharpe = None
    if len(returns) >= 2:
        std = float(returns.std(ddof=1))
        volatility = std * math.sqrt(TRADING_DAYS)
        if std > 1e-12:
            daily_rf = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS) - 1.0
            sharpe = (float(returns.mean()) - daily_rf) / std * math.sqrt(TRADING_DAYS)
    drawdown = float((1.0 - path / path.cummax()).max())
    return float(total_return), volatility, sharpe, drawdown


def percentile_of(value: float, population: list[float]) -> float:
    """Percentile rank of ``value`` within ``population`` (ties count half)."""
    below = sum(1 for x in population if x < value)
    equal = sum(1 for x in population if x == value)
    return 100.0 * (below + 0.5 * equal) / len(population)


def compute_metrics(
    conn: sqlite3.Connection,
    start: date | None = None,
    end: date | None = None,
    risk_free_rate: float = 0.0,
) -> list[StrategyMetrics]:
    """Metrics per strategy over [start, end] (inclusive; open-ended if None).

    The percentile against random agents is computed over each strategy's own dates, so a
    strategy that started later is compared with what the random agents did over the same
    days, not over a longer period.
    """
    lo = start.isoformat() if start else "0000-00-00"
    hi = end.isoformat() if end else "9999-99-99"
    curve = pd.DataFrame(
        [tuple(r) for r in conn.execute(
            "SELECT strategy, trading_date, equity, traded_notional, costs FROM equity_curve "
            "WHERE trading_date >= ? AND trading_date <= ? ORDER BY strategy, trading_date", (lo, hi))],
        columns=["strategy", "trading_date", "equity", "traded_notional", "costs"],
    )  # fmt: skip
    if curve.empty:
        return []

    accounts = {r["strategy"]: r for r in conn.execute("SELECT * FROM accounts")}
    types = {
        r["strategy"]: r["strategy_type"]
        for r in conn.execute("SELECT strategy, strategy_type FROM decisions GROUP BY strategy HAVING id = MAX(id)")
    }

    def equity_before(strategy: str, day: str) -> float:
        row = conn.execute(
            "SELECT equity FROM equity_curve WHERE strategy = ? AND trading_date < ? ORDER BY trading_date DESC LIMIT 1",
            (strategy, day),
        ).fetchone()
        if row:
            return float(row["equity"])
        return float(accounts[strategy]["initial_cash"]) if strategy in accounts else float("nan")

    groups = {name: frame.reset_index(drop=True) for name, frame in curve.groupby("strategy")}
    metrics: dict[str, StrategyMetrics] = {}
    for name, frame in groups.items():
        first, last = frame["trading_date"].iloc[0], frame["trading_date"].iloc[-1]
        start_equity = equity_before(name, first)
        total, volatility, sharpe, drawdown = _series_metrics(frame["equity"].tolist(), start_equity, risk_free_rate)
        costs = float(frame["costs"].sum())
        counts = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(altered_by_risk), 0) AS altered, "
            "COALESCE(SUM(status IN ('hold_invalid_output', 'hold_error')), 0) AS invalid, SUM(cost_usd) AS llm_cost "
            "FROM decisions WHERE strategy = ? AND trading_date >= ? AND trading_date <= ?",
            (name, lo, hi),
        ).fetchone()
        limit_hit = conn.execute(
            "SELECT COUNT(DISTINCT decision_id) FROM risk_interventions "
            "WHERE strategy = ? AND rule != 'min_trade' AND trading_date >= ? AND trading_date <= ?",
            (name, lo, hi),
        ).fetchone()[0]
        metrics[name] = StrategyMetrics(
            strategy=name,
            type=types.get(name, "unknown"),
            first_date=first,
            last_date=last,
            days=len(frame),
            start_equity=start_equity,
            end_equity=float(frame["equity"].iloc[-1]),
            total_return=total,
            ann_volatility=volatility,
            sharpe=sharpe,
            max_drawdown=drawdown,
            turnover=float(frame["traded_notional"].sum()) / float(frame["equity"].mean()),
            costs=costs,
            cost_drag=costs / start_equity if start_equity else 0.0,
            decisions=counts["n"],
            altered=counts["altered"],
            limit_hit=limit_hit,
            invalid_outputs=counts["invalid"],
            llm_cost_usd=counts["llm_cost"],
            halted=bool(accounts[name]["halted"]) if name in accounts else False,
        )

    benchmark = next((m for m in metrics.values() if m.type == "buy_hold"), None)
    randoms = [name for name, m in metrics.items() if m.type == "random"]
    for name, m in metrics.items():
        if benchmark is not None and m is not benchmark:
            bench = groups[benchmark.strategy]
            window = bench[(bench["trading_date"] >= m.first_date) & (bench["trading_date"] <= m.last_date)]
            if not window.empty:
                bench_return = _series_metrics(window["equity"].tolist(), equity_before(benchmark.strategy, window["trading_date"].iloc[0]), risk_free_rate)[0]
                m.excess_vs_benchmark = m.total_return - bench_return
        if m.type == "random" or not randoms:
            continue
        returns, sharpes = [], []
        for other in randoms:
            frame = groups[other]
            window = frame[(frame["trading_date"] >= m.first_date) & (frame["trading_date"] <= m.last_date)]
            if len(window) != m.days:
                continue  # this agent does not cover the same days
            total, _, sharpe, _ = _series_metrics(window["equity"].tolist(), equity_before(other, window["trading_date"].iloc[0]), risk_free_rate)
            returns.append(total)
            if sharpe is not None:
                sharpes.append(sharpe)
        m.random_agents = len(returns)
        if returns:
            m.pct_vs_random_return = percentile_of(m.total_return, returns)
        if sharpes and m.sharpe is not None:
            m.pct_vs_random_sharpe = percentile_of(m.sharpe, sharpes)

    order = {"buy_hold": 0, "equal_weight": 1, "momentum": 2, "llm_trader": 3, "llm_analyst": 4, "random": 5}
    return sorted(metrics.values(), key=lambda m: (order.get(m.type, 9), m.strategy))


def _fmt(value: float | None, spec: str, scale: float = 1.0, dash: str = "-") -> str:
    return dash if value is None or (isinstance(value, float) and math.isnan(value)) else format(value * scale, spec)


def format_metrics(metrics: list[StrategyMetrics], *, dry_run: bool = False) -> str:
    if not metrics:
        return "no equity data in that date range"
    lines = []
    if dry_run:
        lines += [NOT_VALID_BANNER, ""]
    first = min(m.first_date for m in metrics)
    last = max(m.last_date for m in metrics)
    lines.append(f"Period {first} to {last}. Returns are after costs. Volatility and Sharpe are annualised from daily returns.")
    header = (
        f"{'strategy':<22}{'days':>5}{'return%':>9}{'vs SPY%':>9}{'vol%':>7}{'Sharpe':>8}{'maxDD%':>8}"
        f"{'turnover':>10}{'cost%':>7}{'altered%':>10}{'limit%':>8}{'invalid':>8}{'pct vs random':>15}{'LLM $':>8}"
    )
    lines += [header, "-" * len(header)]
    for m in metrics:
        percentile = "-"
        if m.pct_vs_random_return is not None:
            percentile = f"{m.pct_vs_random_return:.0f} (n={m.random_agents})"
        lines.append(
            f"{m.strategy:<22}{m.days:>5}{_fmt(m.total_return, '9.2f', 100)}{_fmt(m.excess_vs_benchmark, '+9.2f', 100):>9}"
            f"{_fmt(m.ann_volatility, '7.1f', 100):>7}{_fmt(m.sharpe, '8.2f'):>8}{_fmt(m.max_drawdown, '8.2f', 100)}"
            f"{_fmt(m.turnover, '9.2f')}x{_fmt(m.cost_drag, '7.3f', 100)}{_fmt(m.altered_pct, '10.0f'):>10}"
            f"{_fmt(m.limit_hit_pct, '8.0f'):>8}{m.invalid_outputs:>8}{percentile:>15}{_fmt(m.llm_cost_usd, '8.2f'):>8}"
            + ("  HALTED" if m.halted else "")
        )
    randoms = [m for m in metrics if m.type == "random"]
    if randoms:
        returns = sorted(m.total_return * 100 for m in randoms)
        turnovers = [m.turnover for m in randoms]
        lines.append("")
        lines.append(
            f"Random agents (n={len(randoms)}): return median {median(returns):+.2f}%, range {returns[0]:+.2f}% to {returns[-1]:+.2f}%; "
            f"median turnover {median(turnovers):.2f}x. Match it to the LLM's turnover with the `fraction` parameter."
        )
    lines += [
        "",
        "vs SPY: return minus the buy-and-hold benchmark over the same days.   turnover: traded notional / average equity.",
        "cost%: trading costs as a share of starting equity.   altered%: decisions the risk engine changed in any way.",
        "limit%: decisions where a limit other than the minimum trade size applied.   invalid: LLM decisions held after bad output.",
        "pct vs random: percentile of this strategy's return among the random agents over the same days (50 = median agent).",
    ]
    days = max(m.days for m in metrics)
    if days < 60:
        lines.append(f"Only {days} trading days: volatility, Sharpe and percentiles are very noisy at this length.")
    return "\n".join(lines)


def metrics_as_dicts(metrics: list[StrategyMetrics]) -> list[dict[str, Any]]:
    return [{**asdict(m), "altered_pct": m.altered_pct, "limit_hit_pct": m.limit_hit_pct} for m in metrics]


# --------------------------------------------------------------------------- daily report


def _limited(items: list[str], limit: int) -> list[str]:
    return items if len(items) <= limit else [*items[:limit], f"... and {len(items) - limit} more"]


def daily_report(conn: sqlite3.Connection, day: date, max_items: int = 12) -> str:
    """The end-of-day summary sent to Discord: every strategy next to the baselines, then
    trades, risk interventions, invalid LLM outputs and errors for the day."""
    d = day.isoformat()
    rows = conn.execute(
        "SELECT e.strategy, e.equity, e.day_return, e.drawdown, a.initial_cash, a.halted "
        "FROM equity_curve e JOIN accounts a ON a.strategy = e.strategy WHERE e.trading_date = ? ORDER BY e.strategy",
        (d,),
    ).fetchall()
    title = f"**Paper trading report: {day:%a %d %b %Y}**"
    if is_dry_run(conn):
        title += "\n" + NOT_VALID_BANNER
    if not rows:
        return f"{title}\nNo strategies were marked on this date."

    types = {r["strategy"]: r["strategy_type"] for r in conn.execute("SELECT DISTINCT strategy, strategy_type FROM decisions")}
    order = {"buy_hold": 0, "equal_weight": 1, "momentum": 2, "llm_trader": 3, "llm_analyst": 4}
    named = sorted((r for r in rows if types.get(r["strategy"]) != "random"), key=lambda r: (order.get(types.get(r["strategy"], ""), 9), r["strategy"]))
    randoms = [r for r in rows if types.get(r["strategy"]) == "random"]
    random_totals = [r["equity"] / r["initial_cash"] - 1.0 for r in randoms]

    table = [f"{'strategy':<22}{'equity':>12}{'day':>8}{'total':>8}{'drawdown':>9}{'vs random':>10}"]
    for r in named:
        total = r["equity"] / r["initial_cash"] - 1.0
        versus = f"p{percentile_of(total, random_totals):.0f}" if random_totals else "-"
        table.append(
            f"{r['strategy']:<22}{r['equity']:>12,.2f}{(r['day_return'] or 0) * 100:>+7.2f}%{total * 100:>+7.2f}%{r['drawdown'] * 100:>8.2f}%{versus:>10}"
            + ("  HALTED" if r["halted"] else "")
        )
    if randoms:
        days = sorted((r["day_return"] or 0) * 100 for r in randoms)
        totals = sorted(t * 100 for t in random_totals)
        table.append(
            f"{f'random agents (n={len(randoms)})':<22}{median(r['equity'] for r in randoms):>12,.2f}{median(days):>+7.2f}%{median(totals):>+7.2f}%"
            f"   total range {totals[0]:+.2f}% to {totals[-1]:+.2f}%"
        )
    sections = [title, "```\n" + "\n".join(table) + "\n```"]

    fills = conn.execute(
        "SELECT strategy, side, qty, symbol, raw_price, notional FROM fills WHERE trading_date = ? ORDER BY strategy, id", (d,)
    ).fetchall()
    named_fills = [f for f in fills if types.get(f["strategy"]) != "random"]
    random_fills = len(fills) - len(named_fills)
    trades = [f"{f['strategy']}: {f['side'].upper()} {f['qty']:.3f} {f['symbol']} @ {f['raw_price']:.2f} (${f['notional']:,.0f})" for f in named_fills]
    if random_fills:
        trades.append(f"random agents: {random_fills} fills")
    sections.append(f"**Trades ({len(fills)})**\n" + ("\n".join(_limited(trades, max_items)) if trades else "none"))

    interventions = conn.execute(
        "SELECT strategy, rule, symbol, before, after FROM risk_interventions WHERE trading_date = ? AND rule != 'min_trade' ORDER BY strategy, id",
        (d,),
    ).fetchall()
    skipped = conn.execute("SELECT COUNT(*) FROM risk_interventions WHERE trading_date = ? AND rule = 'min_trade'", (d,)).fetchone()[0]
    items = []
    for i in interventions:
        if types.get(i["strategy"]) == "random":
            continue
        change = f" {i['before']:.3f} -> {i['after']:.3f}" if i["before"] is not None and i["after"] is not None else ""
        items.append(f"{i['strategy']}: {i['rule']}{' ' + i['symbol'] if i['symbol'] else ''}{change}")
    random_interventions = sum(1 for i in interventions if types.get(i["strategy"]) == "random")
    if random_interventions:
        items.append(f"random agents: {random_interventions} interventions")
    if skipped:
        items.append(f"{skipped} trades below the minimum size were skipped")
    sections.append("**Risk interventions**\n" + ("\n".join(_limited(items, max_items)) if items else "none"))

    invalid = conn.execute(
        "SELECT strategy, status, retries, note FROM decisions WHERE trading_date = ? AND status IN ('hold_invalid_output', 'hold_error') ORDER BY strategy",
        (d,),
    ).fetchall()
    items = [f"{r['strategy']}: {r['status']} after {r['retries']} retry: {(r['note'] or '')[:160]}" for r in invalid]
    sections.append("**Invalid LLM outputs / held decisions**\n" + ("\n".join(_limited(items, max_items)) if items else "none"))

    errors = conn.execute(
        "SELECT job, strategy, kind, message FROM errors WHERE trading_date = ? ORDER BY id", (d,)
    ).fetchall()
    items = [f"[{e['job']}] {e['strategy'] + ' ' if e['strategy'] else ''}{e['kind']}: {e['message'][:160]}" for e in errors]
    sections.append(f"**Errors ({len(errors)})**\n" + ("\n".join(_limited(items, max_items)) if items else "none"))
    return "\n\n".join(sections)
