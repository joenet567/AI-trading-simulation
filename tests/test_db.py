from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta, timezone

import pytest

from papertrade import db
from papertrade.timeutil import iso, ny_date, ny_datetime, parse_iso


def test_schema_creates_every_table_and_is_idempotent(tmp_path):
    path = tmp_path / "nested" / "t.sqlite"
    conn = db.open_db(path)
    db.init_db(conn)  # second call is a no-op
    names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert set(db.TABLES) <= names
    # Tables the spec requires at minimum.
    for table in ("bars", "news", "snapshots", "decisions", "risk_interventions", "orders",
                  "fills", "positions", "equity_curve", "errors"):  # fmt: skip
        assert table in names
    conn.close()


def test_decisions_table_has_the_replay_columns(conn):
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(decisions)")}
    assert {
        "strategy", "model", "prompt_version", "prompt_hash", "raw_prompt", "raw_response",
        "parsed_output", "valid", "retries", "tokens_in", "tokens_out", "latency_ms", "cost_usd",
        "snapshot_hash",
    } <= columns  # fmt: skip


def test_one_decision_per_strategy_per_date(conn):
    conn.execute("INSERT INTO snapshots VALUES ('h', '2026-01-05', '2026-01-05T14:00:00Z', '{}', 'now')")
    insert = (
        "INSERT INTO decisions (strategy, strategy_type, trading_date, decision_time, snapshot_hash, "
        "strategy_config, valid, status, proposal, risk_state, approved, equity, created_at) "
        "VALUES ('s', 't', '2026-01-05', 'x', 'h', '{}', 1, 'ok', '{}', '{}', '{}', 1.0, 'now')"
    )
    conn.execute(insert)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(insert)


def test_schema_version_mismatch_is_refused(tmp_path):
    conn = db.open_db(tmp_path / "t.sqlite")
    conn.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
    with pytest.raises(db.SchemaMismatch):
        db.init_db(conn)
    conn.close()


def test_transaction_rolls_back_on_error(conn):
    with pytest.raises(RuntimeError):
        with db.transaction(conn):
            conn.execute("INSERT INTO meta VALUES ('k', 'v')")
            raise RuntimeError("boom")
    assert conn.execute("SELECT COUNT(*) FROM meta WHERE key = 'k'").fetchone()[0] == 0
    with db.transaction(conn):
        with db.transaction(conn):  # nested joins the outer one
            conn.execute("INSERT INTO meta VALUES ('k', 'v')")
    assert conn.execute("SELECT COUNT(*) FROM meta WHERE key = 'k'").fetchone()[0] == 1


def test_timestamps_are_utc_fixed_width_and_sortable():
    sydney = timezone(timedelta(hours=11))
    assert iso(datetime(2026, 11, 11, 1, 0, 0, 999_999, tzinfo=sydney)) == "2026-11-10T14:00:00Z"
    stamps = [iso(datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=7 * i)) for i in range(50)]
    assert stamps == sorted(stamps) and len({len(s) for s in stamps}) == 1
    assert parse_iso("2026-11-10T14:00:00Z") == datetime(2026, 11, 10, 14, tzinfo=UTC)
    with pytest.raises(ValueError):
        iso(datetime(2026, 1, 1))  # naive datetimes are never accepted


def test_new_york_wall_clock_follows_us_daylight_saving():
    # 09:00 ET is 14:00 UTC in winter and 13:00 UTC in summer.
    assert ny_datetime(datetime(2026, 1, 15).date(), "09:00").hour == 14
    assert ny_datetime(datetime(2026, 7, 15).date(), "09:00").hour == 13
    # Late evening UTC is still the same New York date; early UTC morning is the day before.
    assert ny_date(datetime(2026, 1, 16, 3, 0, tzinfo=UTC)).isoformat() == "2026-01-15"


def test_init_db_adds_the_thinking_column_to_an_older_llm_calls_table(tmp_path):
    conn = db.open_db(tmp_path / "t.sqlite")
    conn.execute("ALTER TABLE llm_calls DROP COLUMN thinking")
    db.init_db(conn)
    assert "thinking" in [r[1] for r in conn.execute("PRAGMA table_info(llm_calls)")]
    conn.close()
