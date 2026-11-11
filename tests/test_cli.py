from __future__ import annotations

import json
import logging
from datetime import date

import pytest

from papertrade.cli import main
from papertrade.db import open_db
from tests.helpers import FakeSource, daily_bar, make_calendar, ny, seed_daily, weekdays

ENV = "ALPACA_API_KEY=PKTESTKEY000000001\nALPACA_SECRET_KEY=topsecretvalue99\n"
CONFIG = "universe: [AAA, BBB, SPY]\n"
DAYS = weekdays(date(2026, 1, 5), 40)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (tmp_path / ".env").write_text(ENV, encoding="utf-8")
    yield tmp_path
    for handler in list(logging.getLogger().handlers):
        if getattr(handler, "_papertrade_handler", False):
            logging.getLogger().removeHandler(handler)
            handler.close()


def run(project, *argv) -> int:
    return main(["--config", str(project / "config.yaml"), *argv])


def test_check_reports_paper_only_and_hides_secret_values(project, capsys):
    assert run(project, "check") == 0
    out = capsys.readouterr()
    assert "paper trading only" in out.out and "https://paper-api.alpaca.markets" in out.out
    assert "ALPACA_API_KEY" in out.out  # names are fine
    assert "topsecretvalue99" not in out.out + out.err and "PKTESTKEY000000001" not in out.out + out.err


@pytest.mark.parametrize(
    "command",
    [["check"], ["init-db"], ["ingest"], ["snapshot"], ["decide"], ["settle"], ["mark"], ["status"],
     ["replay", "1"], ["reset-killswitch", "momentum"], ["dry-run", "--synthetic"], ["lock-prompts"]],
)  # fmt: skip
def test_every_command_refuses_to_start_with_a_non_paper_url(project, capsys, command):
    (project / "config.yaml").write_text(CONFIG + "alpaca:\n  base_url: https://api.alpaca.markets\n", encoding="utf-8")
    assert run(project, *command) == 2
    assert "REFUSING TO START" in capsys.readouterr().err
    assert not (project / "data").exists()  # nothing was touched


def test_invalid_config_exits_with_a_clear_error(project, capsys):
    (project / "config.yaml").write_text("risk:\n  max_weight_per_ticker: 7\n", encoding="utf-8")
    assert run(project, "check") == 2
    assert "max_weight_per_ticker" in capsys.readouterr().err
    assert main(["--config", str(project / "missing.yaml"), "check"]) == 2


def test_init_db_then_ingest_then_snapshot(project, capsys, monkeypatch):
    assert run(project, "init-db") == 0
    db_path = project / "data" / "papertrade.sqlite"
    assert db_path.is_file()

    fake = FakeSource()
    fake.calendar = make_calendar(DAYS)
    for symbol in ("AAA", "BBB", "SPY"):
        for i, day in enumerate(DAYS):
            fake.add_daily(daily_bar(symbol, day, 100.0 + i))
    monkeypatch.setattr("papertrade.data.alpaca_source.AlpacaSource", lambda runtime: fake)
    monkeypatch.setattr("papertrade.cli.utcnow", lambda: ny(DAYS[-1], "09:00"))
    assert run(project, "ingest") == 0
    assert "daily_raw=117" in capsys.readouterr().out  # 3 symbols x 39 completed sessions

    assert run(project, "snapshot", "--date", DAYS[-1].isoformat(), "--no-news") == 0
    out = capsys.readouterr()
    snapshot = json.loads(out.out)
    assert snapshot["trading_date"] == DAYS[-1].isoformat()
    assert snapshot["decision_time"] == "2026-02-27T14:00:00Z"  # 09:00 New York
    assert snapshot["tickers"]["AAA"]["bar_date"] == DAYS[-2].isoformat()
    assert snapshot["tickers"]["AAA"]["headlines"] is None and snapshot["flags"]["include_news"] is False
    assert snapshot["portfolio"]["cash_weight"] == 1.0
    assert "sha256: " in out.err


def test_snapshot_command_reads_the_database_only(project, capsys):
    conn = open_db(project / "data" / "papertrade.sqlite")
    seed_daily(conn, ["AAA", "BBB", "SPY"], DAYS, lambda s, i: 50.0 + i)
    conn.close()
    assert run(project, "snapshot", "--date", DAYS[-1].isoformat(), "--delay", "1") == 0
    snapshot = json.loads(capsys.readouterr().out)
    assert snapshot["flags"]["data_delay_days"] == 1
    assert snapshot["tickers"]["BBB"]["bar_date"] == DAYS[-3].isoformat()


def test_unexpected_errors_exit_non_zero_with_secrets_masked(project, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("POST https://example.invalid/?key=topsecretvalue99 failed")

    monkeypatch.setattr("papertrade.cli.open_db", boom)
    assert run(project, "init-db") == 1
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "topsecretvalue99" not in err and "REDACTED" in err


# ------------------------------------------------------------------ trading commands


def fake_market():
    from tests.helpers import Market

    return Market(["AAA", "BBB", "SPY"], DAYS, lambda symbol, i: 100.0 + i)


def test_decide_settle_mark_status_and_replay_commands(project, capsys, monkeypatch):
    market = fake_market()
    day = DAYS[-1]
    monkeypatch.setattr("papertrade.data.alpaca_source.AlpacaSource", lambda runtime: market.source)

    clock = {"now": ny(day, "09:00")}
    monkeypatch.setattr("papertrade.cli.utcnow", lambda: clock["now"])
    assert run(project, "decide") == 0
    assert "decide 2026-02-27: done decided=13" in capsys.readouterr().out
    assert run(project, "decide") == 0  # idempotent
    assert "already_decided=13" in capsys.readouterr().out

    clock["now"] = ny(day, "09:35")
    assert run(project, "settle") == 0
    assert "still_queued=0" in capsys.readouterr().out
    clock["now"] = ny(day, "16:15")
    assert run(project, "mark", "--date", day.isoformat()) == 0
    assert "marked=13" in capsys.readouterr().out

    assert run(project, "status") == 0
    status = capsys.readouterr().out
    assert "buy_hold_spy" in status and "random_s9" in status and "active" in status

    assert run(project, "replay", "1") == 0
    replay = capsys.readouterr().out
    assert "proposal reproduced : yes" in replay and "risk result reproduced: yes" in replay
    assert run(project, "replay", "9999") == 2
    assert "no decision with id 9999" in capsys.readouterr().err


def test_job_command_exits_non_zero_when_errors_were_logged(project, capsys, monkeypatch):
    market = fake_market()
    market.drop_minutes(DAYS[-1])
    monkeypatch.setattr("papertrade.data.alpaca_source.AlpacaSource", lambda runtime: market.source)
    clock = {"now": ny(DAYS[-1], "09:00")}
    monkeypatch.setattr("papertrade.cli.utcnow", lambda: clock["now"])
    assert run(project, "decide") == 0
    clock["now"] = ny(DAYS[-1], "16:15")
    assert run(project, "mark") == 1  # every order expired: no bars
    assert "error(s) logged" in capsys.readouterr().err


def test_reset_killswitch_command(project, capsys, monkeypatch):
    from papertrade import ledger

    conn = open_db(project / "data" / "papertrade.sqlite")
    ledger.ensure_account(conn, "momentum", 100_000.0, DAYS[-1], ny(DAYS[-1], "09:00"))
    assert run(project, "reset-killswitch", "momentum") == 2
    assert "is not halted" in capsys.readouterr().err
    assert run(project, "reset-killswitch", "nobody") == 2
    assert "no account" in capsys.readouterr().err

    ledger.halt_account(conn, "momentum", "test", ny(DAYS[-1], "09:00"))
    assert run(project, "reset-killswitch", "momentum") == 0
    assert "kill switch reset" in capsys.readouterr().out
    assert not ledger.get_account(conn, "momentum").halted
    conn.close()


def test_dry_run_command_uses_its_own_database(project, capsys):
    (project / "config.yaml").write_text("", encoding="utf-8")  # default universe and strategies
    assert run(project, "--log-level", "ERROR", "dry-run", "--synthetic", "--days", "2") == 0
    out = capsys.readouterr().out
    assert out.count("NOT A VALID EVALUATION") == 2 and "SYNTHETIC DATA" in out and "sessions replayed: 2" in out
    assert (project / "data" / "dryrun.sqlite").is_file()
    assert not (project / "data" / "papertrade.sqlite").exists()  # the experiment database is never touched

    assert run(project, "dry-run", "--synthetic", "--db", "data/papertrade.sqlite") == 2
    assert "must not use the experiment database" in capsys.readouterr().err


# ------------------------------------------------------------------ prompts and LLM strategies

LLM_CONFIG = CONFIG + """
providers:
  local: {type: ollama}
strategies:
  - {name: equal_weight, type: equal_weight}
  - {name: llm_trader_local, type: llm_trader, provider: local, model: some-model, prompt: trader_v1}
"""


@pytest.fixture
def llm_project(project):
    import shutil
    from pathlib import Path

    shutil.copytree(Path(__file__).resolve().parents[1] / "prompts", project / "prompts")
    (project / "config.yaml").write_text(LLM_CONFIG, encoding="utf-8")
    return project


def test_check_lists_llm_strategies_with_model_and_prompt_hash(llm_project, capsys):
    assert run(llm_project, "check") == 0
    out = capsys.readouterr().out
    assert "llm_trader_local: local / some-model / prompt trader_v1 (" in out


@pytest.mark.parametrize("command", [["check"], ["decide"], ["dry-run", "--synthetic", "--days", "1"]])
def test_a_changed_prompt_refuses_to_run(llm_project, capsys, command):
    prompt = llm_project / "prompts" / "trader_v1.md"
    prompt.write_text(prompt.read_text(encoding="utf-8") + "\nOne more instruction.\n", encoding="utf-8")
    assert run(llm_project, *command) == 2
    err = capsys.readouterr().err
    assert "REFUSING TO RUN" in err and "trader_v1" in err
    assert not (llm_project / "data").exists()  # nothing was started


def test_lock_prompts_command(llm_project, capsys):
    assert run(llm_project, "lock-prompts") == 0
    assert "0 added, 2 already locked" in capsys.readouterr().out

    v1 = (llm_project / "prompts" / "trader_v1.md").read_text(encoding="utf-8")
    (llm_project / "prompts" / "trader_v2.md").write_text(v1 + "\nExtra context.\n", encoding="utf-8")
    (llm_project / "config.yaml").write_text(LLM_CONFIG.replace("prompt: trader_v1", "prompt: trader_v2"), encoding="utf-8")
    assert run(llm_project, "check") == 2  # a new version must be locked before it can run
    assert "lock-prompts" in capsys.readouterr().err
    assert run(llm_project, "lock-prompts") == 0
    assert "locked   trader_v2" in capsys.readouterr().out
    assert run(llm_project, "check") == 0


def test_baselines_only_dry_run_makes_no_model_calls(llm_project, capsys):
    # The Ollama endpoint is unreachable here (sockets are blocked), so any model call would be logged as an error.
    assert run(llm_project, "--log-level", "ERROR", "dry-run", "--synthetic", "--days", "2", "--baselines-only") == 0
    out = capsys.readouterr().out
    assert "errors logged: 0" in out and "llm_trader_local" not in out and "equal_weight" in out
