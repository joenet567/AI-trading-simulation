"""Plain-text summaries of the ledgers. (The full metrics report arrives in milestone 4.)"""

from __future__ import annotations

import sqlite3
from typing import Any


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
