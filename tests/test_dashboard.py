"""The monitoring dashboard: read-only guarantee, health checks, endpoints, HTTP layer."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import shutil
import sqlite3
import threading
from datetime import date
from pathlib import Path

import pytest

from papertrade.cli import main
from papertrade.config import LLMTraderParams, ProviderConfig, Runtime, Secrets, Settings, SnapshotFlags, StrategyConfig
from papertrade.dashboard import queries as q
from papertrade.dashboard.server import STATIC_DIR, STATIC_FILES, DashboardApp, _hostname, allowed_host_names, make_server
from papertrade.db import open_db
from papertrade.jobs import Context, run_decide, run_mark, run_settle
from papertrade.llm.prompts import load_prompt
from papertrade.reporting import compute_metrics
from papertrade.strategies import build_strategies
from papertrade.strategies.llm import LLMTrader
from tests.helpers import Market, ScriptedProvider, ny, weekdays

REPO = Path(__file__).resolve().parents[1]
SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)  # ends Fri 13 Nov 2026
PLAYED = DAYS[-5:-1]  # Mon 9 .. Thu 12 Nov
NOW = ny(PLAYED[-1], "17:00")
SECRET_KEY = "PKDASHBOARDTEST0001"
SECRET = "dashboard-secret-value-42"
WEBHOOK = "https://discord.com/api/webhooks/1/dashboard-hook-token"


def reply(weights, cash) -> str:
    return json.dumps({"target_weights": weights, "cash_weight": cash, "confidence": 0.5, "reasoning": "because"})


def make_settings(**extra) -> Settings:
    return Settings(
        universe=SYMBOLS,
        providers={"local": ProviderConfig(type="ollama")},
        strategies=[
            StrategyConfig(name="buy_hold_spy", type="buy_hold", risk_overrides={"max_weight_per_ticker": 1.0, "kill_switch_drawdown": 1.0}),
            StrategyConfig(name="equal_weight", type="equal_weight"),
            StrategyConfig(name="momentum", type="momentum", params={"top_n": 3}),
            StrategyConfig(name="random", type="random", params={"seeds": 2}),
            StrategyConfig(name="llm_trader", type="llm_trader", provider="local", model="fake-model", prompt="trader_v1"),
        ],
        **extra,
    )


class Experiment:
    """Four sessions of real jobs written to a database file, plus a dashboard app over it."""

    def __init__(self, root: Path, secrets: dict[str, str] | None = None) -> None:
        self.root = root
        shutil.copytree(REPO / "prompts", root / "prompts")
        self.settings = make_settings()
        self.runtime = Runtime(
            settings=self.settings,
            secrets=Secrets(secrets if secrets is not None else {"ALPACA_API_KEY": SECRET_KEY, "ALPACA_SECRET_KEY": SECRET}),
            root=root,
        )
        self.db_path = root / "data" / "experiment.sqlite"
        provider = ScriptedProvider(
            [reply({"AAA": 0.2, "BBB": 0.15}, 0.65), "garbage", "more garbage", reply({"CCC": 0.2}, 0.8), reply({"CCC": 0.2}, 0.8)],
            name="local",
            model="fake-model",
            thinking="weighing AAA against BBB",
        )
        strategies = build_strategies(self.settings, baselines_only=True)
        strategies.append(
            LLMTrader("llm_trader", SnapshotFlags(), self.settings.risk, LLMTraderParams(), provider=provider, prompt=load_prompt(root / "prompts", "trader_v1"))
        )
        conn = open_db(self.db_path)
        ctx = Context(self.settings, conn, Market(SYMBOLS, DAYS, lambda s, i: 100.0 * (1 + 0.001 * (SYMBOLS.index(s) - 2)) ** i).source, strategies)
        for day in PLAYED:
            run_decide(ctx, ny(day, "09:00"), day)
            run_settle(ctx, ny(day, "09:35"), day)
            run_mark(ctx, ny(day, "16:15"), day)
        conn.close()
        self.app = DashboardApp(self.runtime, self.db_path, clock=lambda: NOW)

    def get(self, path: str):
        response = self.app.handle(path)
        body = json.loads(response.body) if response.content_type.startswith("application/json") else response.body
        return response.status, body

    def write(self, sql: str, *params) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(sql, params)
        conn.commit()
        conn.close()

    def checks(self) -> dict[str, dict]:
        status, body = self.get("/api/overview")
        assert status == 200
        return {c["id"]: c for c in body["checks"]}


@pytest.fixture
def exp(tmp_path) -> Experiment:
    return Experiment(tmp_path)


def files_digest(db_path: Path) -> dict[str, str]:
    """Hashes of the database and any write-ahead log with content. (SQLite may create an
    empty -wal or -shm file when it opens a WAL-mode database, even read-only; an empty
    log holds no data.)"""
    digests = {}
    for suffix in ("", "-wal"):
        path = Path(str(db_path) + suffix)
        if path.is_file() and path.stat().st_size:
            digests[suffix or "db"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


ENDPOINTS = [
    "/api/overview", "/api/metrics", "/api/equity", "/api/strategy?name=llm_trader", "/api/strategy?name=random_s0",
    "/api/decisions", "/api/decisions?strategy=random&problems=1", "/api/decision?id=1", "/api/replay?id=1",
    "/api/llm", "/api/risk", "/api/errors", "/api/jobs", "/api/data",
    "/api/metrics?start=2026-11-10", "/api/equity?start=2026-11-10&end=2026-11-11", "/api/stock?symbol=SPY",
]  # fmt: skip


# ------------------------------------------------------------------ read-only guarantee


def test_the_readonly_connection_refuses_writes(exp):
    conn = q.connect_readonly(exp.db_path)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO meta (key, value) VALUES ('x', 'y')")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM decisions")
    # Two independent layers: query_only is on...
    assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
    # ...and with it switched off, the file itself is still opened read-only.
    conn.execute("PRAGMA query_only = OFF")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM decisions")
    conn.close()


def test_every_endpoint_answers_and_nothing_is_written(exp):
    before = files_digest(exp.db_path)
    for path in ENDPOINTS:
        status, body = exp.get(path)
        assert status == 200, (path, body)
        json.dumps(body)
    assert files_digest(exp.db_path) == before


def test_secrets_never_appear_in_any_response(tmp_path):
    secrets = {"ALPACA_API_KEY": SECRET_KEY, "ALPACA_SECRET_KEY": SECRET, "DISCORD_WEBHOOK_URL": WEBHOOK, "OPENAI_API_KEY": "sk-dashboard-0001"}
    exp = Experiment(tmp_path, secrets)
    for path in ENDPOINTS:
        _, body = exp.get(path)
        text = json.dumps(body)
        for value in secrets.values():
            assert value not in text, path
    discord = exp.checks()["discord"]
    assert discord["title"] == "The daily report for Thu 12 Nov was not delivered"  # it knows a webhook is set, without exposing it


# ------------------------------------------------------------------ health checks


def test_checks_after_a_normal_run(exp):
    checks = exp.checks()
    status = {k: v["status"] for k, v in checks.items()}
    assert status == {
        "jobs": "ok", "data": "ok", "errors": "ok", "halted": "ok", "drawdown": "ok", "orders": "ok",
        "llm": "warning", "prompts": "ok", "discord": "warning",
    }  # fmt: skip
    assert checks["jobs"]["title"] == "Every job ran for the last 4 sessions"
    assert checks["data"]["detail"] == "Every symbol has its close for Thu 12 Nov."
    assert checks["llm"]["title"] == "1 of 4 LLM decisions were held after a failure"
    assert "Tue 10 Nov" in checks["llm"]["detail"]
    assert checks["prompts"]["detail"] == "trader_v1."

    _, overview = exp.get("/api/overview")
    assert overview["mode"] == "live" and overview["attention"] == 2
    assert overview["latest_session"]["date"] == "2026-11-12"
    assert [j["status"] for j in overview["latest_session"]["jobs"]] == ["done", "done", "done"]
    assert overview["latest_session"]["jobs"][0]["counts"]["decided"] == 6
    assert overview["next_job"] == {"job": "decide", "trading_date": "2026-11-13", "at": "2026-11-13T14:00:00Z"}
    assert overview["equity_dates"] == [d.isoformat() for d in PLAYED]


def test_errors_in_the_last_24_hours_are_reported(exp):
    exp.app.clock = lambda: ny(PLAYED[1], "18:00")  # the evening of the bad LLM day
    check = exp.checks()["errors"]
    assert check["status"] == "warning" and check["title"] == "1 error in the last 24 hours"
    assert "llm_invalid_output (1)" in check["detail"]
    exp.write("INSERT INTO errors (ts, job, kind, message) VALUES ('2026-11-10T20:00:00Z', 'mark', 'mark_failed', 'disk full')")
    assert exp.checks()["errors"]["status"] == "critical"


def test_a_missing_job_is_critical(exp):
    exp.write("DELETE FROM job_runs WHERE job = 'mark' AND trading_date = ?", PLAYED[1].isoformat())
    check = exp.checks()["jobs"]
    assert check["status"] == "critical" and check["title"] == "1 job did not run"
    assert "mark on Tue 10 Nov" in check["detail"]
    _, grid = exp.get("/api/jobs")
    row = next(r for r in grid["sessions"] if r["date"] == PLAYED[1].isoformat())
    assert [j["status"] for j in row["jobs"]] == ["done", "done", "missing"]


def test_jobs_not_yet_due_are_not_missing(exp):
    exp.app.clock = lambda: ny(PLAYED[-1], "12:00")  # before that day's mark
    exp.write("DELETE FROM job_runs WHERE job = 'mark' AND trading_date = ?", PLAYED[-1].isoformat())
    _, overview = exp.get("/api/overview")
    assert [j["status"] for j in overview["latest_session"]["jobs"]] == ["done", "done", "upcoming"]
    assert exp.checks()["jobs"]["status"] == "ok"
    exp.app.clock = lambda: ny(PLAYED[-1], "16:20")  # inside the grace period
    _, overview = exp.get("/api/overview")
    assert overview["latest_session"]["jobs"][2]["status"] == "due"


def test_a_skipped_job_is_a_warning(exp):
    exp.write("UPDATE job_runs SET status = 'skipped', detail = ? WHERE job = 'decide' AND trading_date = ?",
              f"decide {PLAYED[2]}: skipped (session already closed)", PLAYED[2].isoformat())  # fmt: skip
    check = exp.checks()["jobs"]
    assert check["status"] == "warning" and "session already closed" in check["detail"]


def test_stale_market_data_is_a_warning(exp):
    exp.write("DELETE FROM bars WHERE symbol = 'AAA' AND timeframe = '1Day' AND session_date = ?", PLAYED[-1].isoformat())
    check = exp.checks()["data"]
    assert check["status"] == "warning" and check["title"] == "1 symbol missing the close for Thu 12 Nov"
    assert check["items"] == ["AAA"] and "every strategy holds" in check["detail"]
    _, data = exp.get("/api/data")
    assert [r["symbol"] for r in data["market"]["symbols"] if r["stale"]] == ["AAA"]


def test_halted_strategies_and_closeness_to_the_kill_switch(exp):
    exp.write("UPDATE accounts SET halted = 1, halt_reason = 'drawdown 16% reached the 15% limit' WHERE strategy = 'momentum'")
    exp.write("UPDATE equity_curve SET drawdown = 0.12 WHERE strategy = 'equal_weight' AND trading_date = ?", PLAYED[-1].isoformat())
    exp.write("UPDATE equity_curve SET drawdown = 0.70 WHERE strategy = 'buy_hold_spy' AND trading_date = ?", PLAYED[-1].isoformat())
    checks = exp.checks()
    assert checks["halted"]["status"] == "warning" and checks["halted"]["items"] == ["momentum"]
    assert "reset-killswitch momentum" in checks["halted"]["detail"]
    assert checks["drawdown"]["status"] == "warning" and checks["drawdown"]["title"] == "equal_weight is 12.0% below its peak"
    assert checks["drawdown"]["items"] == ["equal_weight"]  # the benchmark has no kill switch, so its drawdown is not flagged


def test_orders_stuck_in_the_queue_are_critical(exp):
    exp.write("UPDATE orders SET status = 'queued' WHERE id = (SELECT MIN(id) FROM orders)")
    check = exp.checks()["orders"]
    assert check["status"] == "critical" and f"mark --date {PLAYED[0]}" in check["detail"]


def test_a_changed_prompt_is_critical(exp):
    prompt = exp.root / "prompts" / "trader_v1.md"
    prompt.write_text(prompt.read_text() + "\nOne more line.\n")
    check = exp.checks()["prompts"]
    assert check["status"] == "critical" and "refuse to run" in check["detail"]


def test_a_schema_mismatch_is_critical(exp):
    exp.write("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    assert exp.checks()["schema"]["status"] == "critical"


def test_undelivered_daily_report(tmp_path):
    exp = Experiment(tmp_path, {"DISCORD_WEBHOOK_URL": WEBHOOK})
    check = exp.checks()["discord"]
    assert check["status"] == "warning" and "report --daily 2026-11-12 --send" in check["detail"]
    exp.write("INSERT INTO meta (key, value) VALUES ('daily_report_sent:2026-11-12', 'x')")
    assert exp.checks()["discord"]["status"] == "ok"


def test_dry_run_database(exp):
    exp.write("INSERT OR REPLACE INTO meta (key, value) VALUES ('mode', 'dry_run')")
    exp.app.clock = lambda: ny(DAYS[-1], "23:00") + (ny(DAYS[-1], "23:00") - ny(PLAYED[0], "00:00"))  # long after the replay
    _, overview = exp.get("/api/overview")
    assert overview["mode"] == "dry_run" and overview["next_job"] is None
    assert overview["latest_session"]["date"] == PLAYED[-1].isoformat()
    checks = {c["id"]: c for c in overview["checks"]}
    assert checks["jobs"]["status"] == "ok"  # sessions after the replay are not "missing"
    assert checks["data"]["status"] == "ok"
    assert checks["discord"]["status"] == "info"


# ------------------------------------------------------------------ data endpoints


def test_equity_series_are_rebased_and_the_random_band_is_ordered(exp):
    _, eq = exp.get(f"/api/equity?start={PLAYED[1]}")
    assert eq["dates"] == [d.isoformat() for d in PLAYED[1:]]
    assert set(eq["series"]) == {"buy_hold_spy", "equal_weight", "momentum", "llm_trader"}  # random agents form the band
    conn = sqlite3.connect(exp.db_path)
    base = conn.execute("SELECT equity FROM equity_curve WHERE strategy = 'momentum' AND trading_date = ?", (PLAYED[0].isoformat(),)).fetchone()[0]
    last = conn.execute("SELECT equity FROM equity_curve WHERE strategy = 'momentum' AND trading_date = ?", (PLAYED[-1].isoformat(),)).fetchone()[0]
    random_returns = []
    for agent in ("random_s0", "random_s1"):
        start, end = (
            conn.execute("SELECT equity FROM equity_curve WHERE strategy = ? AND trading_date = ?", (agent, day.isoformat())).fetchone()[0]
            for day in (PLAYED[0], PLAYED[-1])
        )
        random_returns.append(end / start - 1)
    conn.close()
    assert eq["series"]["momentum"]["ret"][-1] == pytest.approx(last / base - 1)
    band = eq["random"]
    assert band["agents"] == 2 and band["n"] == [2, 2, 2]
    for i in range(3):
        assert band["min"][i] <= band["q1"][i] <= band["median"][i] <= band["q3"][i] <= band["max"][i]
    assert [band["min"][-1], band["max"][-1]] == pytest.approx(sorted(random_returns))
    assert band["median"][-1] == pytest.approx(sum(random_returns) / 2)


def test_metrics_match_the_report_command(exp):
    _, rows = exp.get("/api/metrics")
    conn = sqlite3.connect(exp.db_path)
    conn.row_factory = sqlite3.Row
    expected = {m.strategy: m for m in compute_metrics(conn)}
    conn.close()
    assert {r["strategy"] for r in rows} == set(expected)
    for r in rows:
        assert r["total_return"] == pytest.approx(expected[r["strategy"]].total_return)
        assert r["day_return"] is not None
    llm = next(r for r in rows if r["strategy"] == "llm_trader")
    assert llm["invalid_outputs"] == 1 and llm["random_agents"] == 2


def test_strategy_list_has_fixed_colour_slots(exp):
    _, overview = exp.get("/api/overview")
    slots = {s["name"]: s["slot"] for s in overview["strategies"]}
    assert slots == {"buy_hold_spy": 1, "equal_weight": 2, "momentum": 3, "llm_trader": 4, "random_s0": None, "random_s1": None}
    assert [s["name"] for s in overview["strategies"]][:4] == ["buy_hold_spy", "equal_weight", "momentum", "llm_trader"]


def test_stock_prices_and_trades(exp):
    status, d = exp.get("/api/stock?symbol=SPY")
    assert status == 200 and d["symbol"] == "SPY"
    assert len(d["dates"]) == len(d["close"]) >= 60 and d["dates"] == sorted(d["dates"])
    conn = sqlite3.connect(exp.db_path)
    n = conn.execute("SELECT COUNT(*) FROM fills WHERE symbol = 'SPY'").fetchone()[0]
    assert n > 0 and len(d["trades"]) == n
    assert [t["trading_date"] for t in d["trades"]] == sorted((t["trading_date"] for t in d["trades"]), reverse=True)
    assert {"strategy", "strategy_type", "side", "qty", "fill_price", "notional", "total_cost"} <= d["trades"][0].keys()
    # a one-session range still gets 60 sessions of price, and only that session's trades
    _, last = exp.get(f"/api/stock?symbol=SPY&start={PLAYED[-1].isoformat()}")
    assert len(last["dates"]) >= 60 and {t["trading_date"] for t in last["trades"]} <= {PLAYED[-1].isoformat()}
    assert exp.get("/api/stock?symbol=ZZZ")[0] == 404
    assert exp.get("/api/stock")[0] == 400


def test_strategy_detail(exp):
    status, d = exp.get("/api/strategy?name=momentum")
    assert status == 200 and d["type"] == "momentum" and d["as_of"] == PLAYED[-1].isoformat()
    assert d["config"]["params"]["top_n"] == 3 and d["config"]["risk"]["kill_switch_drawdown"] == 0.15
    assert {h["symbol"] for h in d["holdings"]} == {"DDD", "EEE", "SPY"}  # the three fastest risers in this market
    assert sum(h["weight"] for h in d["holdings"]) + d["cash"] / d["equity"] == pytest.approx(1.0, abs=1e-9)
    assert d["series"]["dates"] == [p.isoformat() for p in PLAYED] and len(d["series"]["drawdown"]) == 4
    assert "max_weight" in [r["rule"] for r in d["rules"]]  # top 3 at 1/3 each is cut to the 20% cap
    assert len(d["decisions"]) == 4 and d["decisions"][0]["trading_date"] == PLAYED[-1].isoformat()
    assert exp.get("/api/strategy?name=nobody")[0] == 404
    assert exp.get("/api/strategy")[0] == 400


def test_decision_list_filters_and_pagination(exp):
    _, named = exp.get("/api/decisions")
    assert named["total"] == 16 and {d["strategy_type"] for d in named["decisions"]} == {"buy_hold", "equal_weight", "momentum", "llm_trader"}
    _, randoms = exp.get("/api/decisions?strategy=random")
    assert randoms["total"] == 8 and {d["strategy_type"] for d in randoms["decisions"]} == {"random"}
    _, everything = exp.get("/api/decisions?strategy=*&limit=5&offset=5")
    assert everything["total"] == 24 and len(everything["decisions"]) == 5 and everything["offset"] == 5
    _, llm = exp.get("/api/decisions?strategy=llm_trader&problems=1")
    statuses = [d["status"] for d in llm["decisions"]]
    assert "hold_invalid_output" in statuses
    _, all_llm = exp.get("/api/decisions?strategy=llm_trader")
    first = all_llm["decisions"][-1]
    assert first["trading_date"] == PLAYED[0].isoformat()
    assert first["proposal"]["top"] == [{"symbol": "AAA", "weight": 0.2}, {"symbol": "BBB", "weight": 0.15}]
    assert first["proposal"]["cash_weight"] == 0.65 and first["orders"] == first["filled"] == 2
    _, ranged = exp.get(f"/api/decisions?start={PLAYED[-1]}")
    assert {d["trading_date"] for d in ranged["decisions"]} == {PLAYED[-1].isoformat()}


def test_decision_detail(exp):
    _, listing = exp.get("/api/decisions?strategy=llm_trader")
    held = next(d for d in listing["decisions"] if d["status"] == "hold_invalid_output")
    status, d = exp.get(f"/api/decision?id={held['id']}")
    assert status == 200 and d["strategy"] == "llm_trader" and d["snapshot_hash_ok"] is True
    assert d["snapshot"]["trading_date"] == PLAYED[1].isoformat()
    assert [c["attempt"] for c in d["llm_calls"]] == [1, 2] and all(not c["valid"] for c in d["llm_calls"])
    assert "not valid JSON" in d["llm_calls"][0]["validation_error"]
    assert d["llm_calls"][0]["thinking"] == "weighing AAA against BBB"
    assert "json_schema" not in d["llm_calls"][0]["request"] and d["json_schema"]["title"] == "trader_output"
    assert d["proposal"]["is_hold"] is True and all(c["trade"] == 0 for c in d["comparison"])

    _, first = exp.get(f"/api/decision?id={listing['decisions'][-1]['id']}")
    approved = first["approved"]["approved_weights"]
    assert {c["symbol"]: c["approved"] for c in first["comparison"] if c["approved"]} == pytest.approx(approved)
    assert first["cash"]["approved"] == pytest.approx(first["approved"]["approved_cash_weight"])
    assert {c["symbol"]: c["proposed"] for c in first["comparison"] if c["proposed"]} == {"AAA": 0.2, "BBB": 0.15}
    assert first["orders"] and all(o["status"] == "filled" and o["fill_price"] for o in first["orders"])

    exp.write("UPDATE snapshots SET json = replace(json, '\"AAA\"', '\"ZZZ\"') WHERE hash = ?", d["snapshot_hash"])
    assert exp.get(f"/api/decision?id={held['id']}")[1]["snapshot_hash_ok"] is False
    assert exp.get("/api/decision?id=99999")[0] == 404
    assert exp.get("/api/decision")[0] == 400


def test_replay_endpoint(exp):
    _, listing = exp.get("/api/decisions?strategy=*&limit=100")
    for row in listing["decisions"]:
        status, r = exp.get(f"/api/replay?id={row['id']}")
        assert status == 200 and r["ok"] and r["reproduced"], (row, r)
    llm = next(d for d in listing["decisions"] if d["strategy"] == "llm_trader")
    assert exp.get(f"/api/replay?id={llm['id']}")[1]["prompts_match"] is True
    prompt = exp.root / "prompts" / "trader_v1.md"
    prompt.write_text(prompt.read_text() + "\nchanged\n")
    status, r = exp.get(f"/api/replay?id={llm['id']}")
    assert status == 200 and r["ok"] is False and "PromptError" in r["error"]


def test_llm_summary(exp):
    _, data = exp.get("/api/llm")
    [s] = data["strategies"]
    assert (s["strategy"], s["decisions"], s["ok"], s["first_try"], s["held_invalid"], s["held_error"]) == ("llm_trader", 4, 3, 3, 1, 0)
    assert (s["calls"], s["invalid_replies"], s["provider_errors"]) == (5, 2, 0)
    assert s["tokens_in"] == 5 * 1200 and s["cost_usd"] == pytest.approx(5 * 0.0005) and s["unpriced_calls"] == 0
    assert s["models"] == ["fake-model"] and s["prompts"] == ["trader_v1"] and s["latency_median_ms"] == 250.0
    assert [p["status"] for p in data["problems"]] == ["hold_invalid_output"] and "not valid JSON" in data["problems"][0]["problem"]


def test_risk_errors_jobs_and_data(exp):
    _, risk = exp.get("/api/risk")
    assert "max_weight" in risk["rules"] and risk["decisions"]["momentum"] == 4 and risk["types"]["random_s0"] == "random"
    _, errors = exp.get("/api/errors")
    assert errors["total"] == 1 and errors["kinds"] == [{"kind": "llm_invalid_output", "n": 1}]
    assert exp.get("/api/errors?kind=order_expired")[1]["total"] == 0
    _, jobs = exp.get("/api/jobs")
    assert [r["date"] for r in jobs["sessions"]] == [d.isoformat() for d in reversed(PLAYED)]
    assert jobs["experiment_start"] == PLAYED[0].isoformat()
    _, data = exp.get("/api/data")
    assert [r["symbol"] for r in data["market"]["symbols"]] == SYMBOLS
    assert all(r["newest_close"] == PLAYED[-1].isoformat() and not r["stale"] for r in data["market"]["symbols"])
    assert data["database"]["rows"]["decisions"] == 24 and data["database"]["mode"] == "live"
    assert data["calendar"]["upcoming"][0]["date"] == DAYS[-1].isoformat() and data["calendar"]["upcoming"][0]["early_close"] is False


# ------------------------------------------------------------------ edge cases and input validation


def test_no_database_yet(tmp_path):
    runtime = Runtime(settings=make_settings(), secrets=Secrets({}), root=tmp_path)
    app = DashboardApp(runtime, tmp_path / "missing.sqlite")
    response = app.handle("/api/overview")
    body = json.loads(response.body)
    assert response.status == 503 and "No database" in body["error"] and "init-db" in body["hint"]
    assert app.handle("/").status == 200  # the page itself still loads and shows the message


def test_an_empty_database(tmp_path):
    db = tmp_path / "empty.sqlite"
    open_db(db).close()
    app = DashboardApp(Runtime(settings=make_settings(), secrets=Secrets({}), root=tmp_path), db, clock=lambda: NOW)
    overview = json.loads(app.handle("/api/overview").body)
    checks = {c["id"]: c for c in overview["checks"]}
    assert checks["jobs"]["status"] == "info" and checks["data"]["title"] == "No market data yet"
    assert overview["latest_session"] is None and overview["equity_dates"] == []
    for path in ("/api/metrics", "/api/equity", "/api/decisions", "/api/llm", "/api/risk", "/api/errors", "/api/jobs", "/api/data"):
        assert app.handle(path).status == 200, path
    assert json.loads(app.handle("/api/strategy?name=momentum").body)["holdings"] == []  # configured, not yet traded


def test_a_database_without_tables(tmp_path):
    db = tmp_path / "blank.sqlite"
    sqlite3.connect(db).close()
    app = DashboardApp(Runtime(settings=make_settings(), secrets=Secrets({}), root=tmp_path), db, clock=lambda: NOW)
    response = app.handle("/api/overview")
    assert response.status == 503 and "expected tables" in json.loads(response.body)["error"]


@pytest.mark.parametrize(
    "path,status",
    [
        ("/api/metrics?start=yesterday", 400),
        ("/api/decisions?limit=lots", 400),
        ("/api/decision?id=abc", 400),
        ("/api/nothing", 404),
        ("/api/../config.yaml", 404),
        ("/static/../queries.py", 404),
        ("/static/server.py", 404),
        ("/config.yaml", 404),
        ("/api/decisions?limit=100000", 200),
    ],
)
def test_bad_requests(exp, path, status):
    assert exp.app.handle(path).status == status


def test_static_files_are_served_with_their_types(exp):
    for path, (name, content_type) in STATIC_FILES.items():
        response = exp.app.handle(path)
        assert response.status == 200 and response.content_type == content_type
        assert response.body == (STATIC_DIR / name).read_bytes()


# ------------------------------------------------------------------ the page itself


def test_the_page_loads_nothing_from_the_network_and_never_builds_html_from_data():
    html = (STATIC_DIR / "index.html").read_text()
    referenced = set(re.findall(r'(?:src|href)="(/static/[^"]+)"', html))
    assert referenced <= set(STATIC_FILES)
    assert not re.search(r"<script(?![^>]*\bsrc=)", html), "inline scripts would be blocked by the CSP"
    assert not re.search(r"\sstyle=|\son[a-z]+=", html)
    for path in STATIC_DIR.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", text), f"{path.name} references an external URL"
        if path.suffix == ".js":
            for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
                assert banned not in text, f"{path.name} uses {banned}"
    imported = {m for p in STATIC_DIR.glob("*.js") for m in re.findall(r"from '\./([\w.]+)'", p.read_text())}
    assert {f"/static/{m}" for m in imported} <= set(STATIC_FILES)


# ------------------------------------------------------------------ HTTP layer


def test_host_name_parsing_and_allow_list():
    assert _hostname("localhost:8050") == "localhost"
    assert _hostname("127.0.0.1:8050") == "127.0.0.1"
    assert _hostname("[::1]:8050") == "::1"
    assert _hostname("Example.COM") == "example.com"
    assert allowed_host_names("127.0.0.1") == {"localhost", "127.0.0.1", "::1"}
    assert allowed_host_names("0.0.0.0", ["pi.local"]) == {"localhost", "127.0.0.1", "::1", "pi.local"}
    assert "192.168.1.5" in allowed_host_names("192.168.1.5")


def test_http_server(exp, allow_loopback):
    server = make_server(exp.app, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def request(method, path, host=f"127.0.0.1:{port}"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(method, path, headers={"Host": host})
            response = conn.getresponse()
            body = response.read()
            conn.close()
            return response, body

        response, body = request("GET", "/")
        assert response.status == 200 and b"Paper trading monitor" in body
        csp = response.getheader("Content-Security-Policy")
        assert "script-src 'self'" in csp and "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
        assert response.getheader("X-Content-Type-Options") == "nosniff" and response.getheader("X-Frame-Options") == "DENY"

        response, body = request("GET", "/api/overview", host=f"localhost:{port}")
        assert response.status == 200 and response.getheader("Cache-Control") == "no-store"
        assert json.loads(body)["experiment"] == "llm-vs-baselines"

        response, body = request("GET", "/api/overview", host="evil.example")  # DNS rebinding
        assert response.status == 403 and b"host not allowed" in body

        for method in ("POST", "PUT", "DELETE", "PATCH"):
            response, _ = request(method, "/api/overview")
            assert response.status == 405 and response.getheader("Allow") == "GET, HEAD"

        response, body = request("HEAD", "/api/overview")
        assert response.status == 200 and body == b""
    finally:
        server.shutdown()
        server.server_close()


def test_cli_dashboard_command(tmp_path, monkeypatch, capsys):
    (tmp_path / "config.yaml").write_text("universe: [AAA, BBB, SPY]\n", encoding="utf-8")
    seen = {}

    def fake_serve(runtime, db_path, host, port, allow_hosts, open_browser=False):
        seen.update(db=db_path, host=host, port=port, allow=allow_hosts, browser=open_browser)
        return 0

    monkeypatch.setattr("papertrade.dashboard.server.serve", fake_serve)
    monkeypatch.setattr("papertrade.cli.sys.platform", "linux")
    assert main(["--config", str(tmp_path / "config.yaml"), "dashboard"]) == 0
    assert seen == {"db": tmp_path / "data" / "papertrade.sqlite", "host": "127.0.0.1", "port": 8050, "allow": [], "browser": False}
    assert main(["--config", str(tmp_path / "config.yaml"), "dashboard", "--db", "data/dryrun.sqlite", "--port", "9000", "--host", "0.0.0.0", "--allow-host", "pi.local"]) == 0
    assert seen == {"db": tmp_path / "data" / "dryrun.sqlite", "host": "0.0.0.0", "port": 9000, "allow": ["pi.local"], "browser": False}

    # Windows and macOS open a browser tab unless told not to; Linux never does.
    monkeypatch.setattr("papertrade.cli.sys.platform", "win32")
    main(["--config", str(tmp_path / "config.yaml"), "dashboard"])
    assert seen["browser"] is True
    main(["--config", str(tmp_path / "config.yaml"), "dashboard", "--no-browser"])
    assert seen["browser"] is False


class _FakeServer:
    server_address = ("127.0.0.1", 8050)

    def serve_forever(self):
        raise KeyboardInterrupt

    def server_close(self):
        pass


def test_serve_explains_what_to_do_and_points_to_the_dry_run(tmp_path, monkeypatch):
    runtime = Runtime(settings=make_settings(), secrets=Secrets({}), root=tmp_path)
    (tmp_path / "data").mkdir()
    open_db(tmp_path / "data" / "dryrun.sqlite").close()
    monkeypatch.setattr("papertrade.dashboard.server.make_server", lambda *a, **k: _FakeServer())
    opened = []
    monkeypatch.setattr("papertrade.dashboard.server.webbrowser.open", opened.append)
    from papertrade.dashboard.server import serve

    lines: list[str] = []
    assert serve(runtime, tmp_path / "data" / "papertrade.sqlite", out=lines.append, open_browser=True) == 0
    text = "\n".join(lines)
    assert "Dashboard running at http://127.0.0.1:8050/" in text and "Keep this window open" in text
    assert "(this file does not exist yet)" in text and "add --db data/dryrun.sqlite" in text
    assert opened == ["http://127.0.0.1:8050/"] and lines[-1] == "Dashboard stopped."

    # The page says the same when it cannot find the database.
    body = json.loads(DashboardApp(runtime, tmp_path / "data" / "papertrade.sqlite").handle("/api/overview").body)
    assert "dryrun.sqlite" in body["hint"] and "init-db" in body["hint"]

    # No hint when looking at the dry run itself.
    lines.clear()
    serve(runtime, tmp_path / "data" / "dryrun.sqlite", out=lines.append)
    assert not any("dryrun.sqlite instead" in line or "add --db" in line for line in lines)


def test_serve_explains_a_busy_port(tmp_path):
    import socket

    runtime = Runtime(settings=make_settings(), secrets=Secrets({}), root=tmp_path)
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen()
    port = blocker.getsockname()[1]
    try:
        from papertrade.dashboard.server import serve

        lines: list[str] = []
        assert serve(runtime, tmp_path / "x.sqlite", "127.0.0.1", port, out=lines.append) == 2
        assert f"cannot listen on port {port}" in lines[0] and f"--port {port + 1}" in lines[0]
    finally:
        blocker.close()


def test_the_empty_experiment_database_points_to_the_dry_run(tmp_path):
    (tmp_path / "data").mkdir()
    open_db(tmp_path / "data" / "papertrade.sqlite").close()
    open_db(tmp_path / "data" / "dryrun.sqlite").close()
    app = DashboardApp(Runtime(settings=make_settings(), secrets=Secrets({}), root=tmp_path), tmp_path / "data" / "papertrade.sqlite", clock=lambda: NOW)
    checks = {c["id"]: c for c in json.loads(app.handle("/api/overview").body)["checks"]}
    assert checks["jobs"]["title"] == "No job has run yet" and "--db data/dryrun.sqlite" in checks["jobs"]["detail"]
