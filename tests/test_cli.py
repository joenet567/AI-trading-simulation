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


@pytest.mark.parametrize("command", [["check"], ["init-db"], ["ingest"], ["snapshot"]])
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
