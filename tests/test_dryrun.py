"""dry-run: the whole pipeline over synthetic history, clearly labelled as not an evaluation."""

from __future__ import annotations

import sqlite3
from datetime import date

import pytest

from papertrade.config import Settings, StrategyConfig
from papertrade.data.synthetic import SyntheticSource
from papertrade.db import open_db
from papertrade.dryrun import run_dry_run
from papertrade.replay import replay_decision
from tests.helpers import ny

END = date(2026, 11, 10)
NOW = ny(date(2026, 11, 11), "20:00")


def settings() -> Settings:
    defaults = Settings()
    strategies = [
        s if s.type != "random" else StrategyConfig(name="random", type="random", params={"seeds": 2})
        for s in defaults.strategies
    ]
    return Settings(strategies=strategies)


def dry_run(tmp_path, days=6, name="dry.sqlite"):
    cfg = settings()
    lines: list[str] = []
    path = tmp_path / name
    results = run_dry_run(cfg, SyntheticSource(cfg.data_symbols, END, sessions=330), path, days, NOW, out=lines.append)
    return path, results, "\n".join(lines)


def test_dry_run_runs_every_job_for_every_session_and_is_clearly_labelled(tmp_path):
    path, results, output = dry_run(tmp_path)
    assert [r.job for r in results] == ["decide", "settle", "mark"] * 6
    assert all(r.status == "done" for r in results)
    assert output.count("NOT A VALID EVALUATION") == 2  # banner before and after the numbers
    assert output.lstrip("=\n").startswith("DRY RUN") and "may have seen it during training" in output

    conn = open_db(path)
    assert conn.execute("SELECT value FROM meta WHERE key = 'mode'").fetchone()[0] == "dry_run"
    strategies = [r[0] for r in conn.execute("SELECT strategy FROM accounts ORDER BY 1")]
    assert strategies == ["buy_hold_spy", "equal_weight", "momentum", "random_s0", "random_s1"]
    assert conn.execute("SELECT COUNT(*) FROM equity_curve").fetchone()[0] == 5 * 6
    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 5 * 6
    assert conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM orders WHERE status != 'filled'").fetchone()[0] == 0
    sessions = [r[0] for r in conn.execute("SELECT DISTINCT trading_date FROM equity_curve ORDER BY 1")]
    assert sessions[-1] == END.isoformat() and len(sessions) == 6
    # Simulated clock: each decision is stamped 09:00 New York on its own day, not "now".
    stamps = {r[0][11:] for r in conn.execute("SELECT decision_time FROM decisions")}
    assert stamps == {"14:00:00Z"}
    conn.close()


def test_dry_run_has_no_lookahead_and_every_decision_replays(tmp_path):
    path, _, _ = dry_run(tmp_path)
    conn = open_db(path)
    for row in conn.execute("SELECT id, trading_date, decision_time, snapshot_hash FROM decisions").fetchall():
        newest_bar = conn.execute("SELECT json_extract(json, '$.market.bar_date') FROM snapshots WHERE hash = ?", (row["snapshot_hash"],)).fetchone()[0]
        assert newest_bar < row["trading_date"]  # only sessions that had closed before the decision
        replayed = replay_decision(conn, row["id"])
        assert replayed.proposal_matches and replayed.risk_matches
    # Every fill is from a bar at or after the open of its own session.
    for fill in conn.execute("SELECT f.bar_ts, o.eligible_at, f.trading_date FROM fills f JOIN orders o ON o.id = f.order_id"):
        assert fill["bar_ts"] >= fill["eligible_at"] and fill["bar_ts"][:10] == fill["trading_date"]
    conn.close()


def test_dry_run_is_deterministic_and_starts_from_a_clean_database(tmp_path):
    def curve(path):
        conn = sqlite3.connect(path)
        rows = conn.execute("SELECT strategy, trading_date, equity, cash FROM equity_curve ORDER BY 1, 2").fetchall()
        conn.close()
        return rows

    first_path, _, _ = dry_run(tmp_path, days=4)
    first = curve(first_path)
    second_path, _, _ = dry_run(tmp_path, days=4)  # same file: recreated, not appended to
    assert second_path == first_path and curve(second_path) == first and len(first) == 5 * 4


def test_dry_run_applies_the_synthetic_dividend(tmp_path):
    path, _, _ = dry_run(tmp_path, days=12)  # the dividend goes ex ten sessions before the end
    conn = open_db(path)
    credited = conn.execute("SELECT strategy, cash_delta FROM ca_applied WHERE strategy = 'buy_hold_spy'").fetchall()
    assert len(credited) == 1 and credited[0]["cash_delta"] > 0
    conn.close()


def test_dry_run_rejects_bad_arguments(tmp_path):
    cfg = settings()
    with pytest.raises(ValueError):
        run_dry_run(cfg, SyntheticSource(cfg.data_symbols, END, sessions=330), tmp_path / "x.sqlite", 0, NOW, out=lambda s: None)
