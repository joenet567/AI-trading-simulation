"""SQLite storage. All timestamps are UTC strings (see :mod:`papertrade.timeutil`)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- ------------------------------------------------------------------ market data

CREATE TABLE IF NOT EXISTS calendar (
    date        TEXT PRIMARY KEY,          -- New York session date, YYYY-MM-DD
    open_utc    TEXT NOT NULL,
    close_utc   TEXT NOT NULL,             -- early closes are reflected here
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bars (
    symbol       TEXT NOT NULL,
    timeframe    TEXT NOT NULL,            -- '1Day' | '1Min'
    adjustment   TEXT NOT NULL,            -- 'raw' | 'all' (splits + dividends)
    ts           TEXT NOT NULL,            -- bar start, UTC
    session_date TEXT NOT NULL,            -- New York session date
    available_at TEXT NOT NULL,            -- UTC instant the bar became complete; the no-lookahead key
    open         REAL NOT NULL,
    high         REAL NOT NULL,
    low          REAL NOT NULL,
    close        REAL NOT NULL,
    volume       REAL NOT NULL,
    vwap         REAL,
    trade_count  REAL,
    ingested_at  TEXT NOT NULL,
    PRIMARY KEY (symbol, timeframe, adjustment, ts)
);
CREATE INDEX IF NOT EXISTS idx_bars_available
    ON bars (timeframe, adjustment, symbol, available_at);
CREATE INDEX IF NOT EXISTS idx_bars_session
    ON bars (timeframe, adjustment, symbol, session_date);

CREATE TABLE IF NOT EXISTS news (
    id          INTEGER PRIMARY KEY,       -- Alpaca news id
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    headline    TEXT NOT NULL,
    source      TEXT,
    author      TEXT,
    summary     TEXT,
    url         TEXT,
    symbols     TEXT NOT NULL,             -- JSON array of every symbol tagged on the article
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_created ON news (created_at);

CREATE TABLE IF NOT EXISTS news_symbols (
    news_id INTEGER NOT NULL REFERENCES news (id) ON DELETE CASCADE,
    symbol  TEXT NOT NULL,
    PRIMARY KEY (news_id, symbol)
);
CREATE INDEX IF NOT EXISTS idx_news_symbols_symbol ON news_symbols (symbol);

CREATE TABLE IF NOT EXISTS corporate_actions (
    ca_id       TEXT PRIMARY KEY,
    symbol      TEXT NOT NULL,
    type        TEXT NOT NULL,             -- 'split' | 'cash_dividend' | 'other'
    ex_date     TEXT NOT NULL,
    split_ratio REAL,                      -- new shares per old share
    cash_rate   REAL,                      -- USD per share
    raw_json    TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ca_symbol_date ON corporate_actions (symbol, ex_date);

-- ------------------------------------------------------------------ decisions

CREATE TABLE IF NOT EXISTS snapshots (
    hash          TEXT PRIMARY KEY,        -- SHA-256 of json
    trading_date  TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    json          TEXT NOT NULL,           -- canonical JSON, exactly what was hashed
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decisions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy        TEXT NOT NULL,
    strategy_type   TEXT NOT NULL,
    trading_date    TEXT NOT NULL,
    decision_time   TEXT NOT NULL,
    snapshot_hash   TEXT NOT NULL REFERENCES snapshots (hash),
    strategy_config TEXT NOT NULL,         -- JSON: params, flags and effective risk limits
    provider        TEXT,
    model           TEXT,
    temperature     REAL,
    prompt_file     TEXT,
    prompt_version  TEXT,
    prompt_hash     TEXT,
    raw_prompt      TEXT,                  -- JSON {system, user, json_schema} of the final attempt
    raw_response    TEXT,
    parsed_output   TEXT,                  -- JSON
    valid           INTEGER NOT NULL,
    retries         INTEGER NOT NULL DEFAULT 0,
    tokens_in       INTEGER,
    tokens_out      INTEGER,
    latency_ms      REAL,
    cost_usd        REAL,
    status          TEXT NOT NULL,         -- 'ok' | 'hold_invalid_output' | 'hold_error' | 'halted'
    note            TEXT,
    proposal        TEXT NOT NULL,         -- JSON: the Proposal as returned by the strategy
    risk_state      TEXT NOT NULL,         -- JSON: exact account state the risk engine saw
    approved        TEXT NOT NULL,         -- JSON: the RiskDecision (weights, trades, interventions)
    altered_by_risk INTEGER NOT NULL DEFAULT 0,
    equity          REAL NOT NULL,         -- account equity used to size orders
    turnover        REAL NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    UNIQUE (strategy, trading_date)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id   INTEGER REFERENCES decisions (id),
    strategy      TEXT NOT NULL,
    trading_date  TEXT NOT NULL,
    attempt       INTEGER NOT NULL,
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    request       TEXT NOT NULL,           -- JSON {system, user, json_schema, temperature}
    response      TEXT,
    thinking      TEXT,                    -- the model's reasoning, when returned separately
    error         TEXT,
    valid         INTEGER NOT NULL,
    validation_error TEXT,
    tokens_in     INTEGER,
    tokens_out    INTEGER,
    latency_ms    REAL,
    cost_usd      REAL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_interventions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id  INTEGER NOT NULL REFERENCES decisions (id),
    strategy     TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    rule         TEXT NOT NULL,
    symbol       TEXT,
    before       REAL,
    after        REAL,
    detail       TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_risk_strategy_date ON risk_interventions (strategy, trading_date);

-- ------------------------------------------------------------------ shadow ledger

CREATE TABLE IF NOT EXISTS accounts (
    strategy     TEXT PRIMARY KEY,
    initial_cash REAL NOT NULL,
    cash         REAL NOT NULL,
    hwm_equity   REAL NOT NULL,            -- high-water mark used by the kill switch
    halted       INTEGER NOT NULL DEFAULT 0,
    halted_at    TEXT,
    halt_reason  TEXT,
    ca_through   TEXT NOT NULL,            -- corporate actions are applied up to this ex-date
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS account_events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL,
    strategy TEXT NOT NULL,
    event    TEXT NOT NULL,                -- 'created' | 'kill_switch' | 'kill_switch_reset'
    detail   TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id   INTEGER NOT NULL REFERENCES decisions (id),
    strategy      TEXT NOT NULL,
    trading_date  TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    side          TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    qty           REAL NOT NULL CHECK (qty > 0),
    ref_price     REAL NOT NULL,           -- price used to size the order
    notional      REAL NOT NULL,           -- qty * ref_price
    target_weight REAL NOT NULL,
    eligible_at   TEXT NOT NULL,           -- earliest bar start that may fill this order
    status        TEXT NOT NULL CHECK (status IN ('queued', 'filled', 'expired')),
    note          TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    UNIQUE (decision_id, symbol)
);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders (status, trading_date);

CREATE TABLE IF NOT EXISTS fills (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id      INTEGER NOT NULL UNIQUE REFERENCES orders (id),
    strategy      TEXT NOT NULL,
    trading_date  TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    side          TEXT NOT NULL,
    qty           REAL NOT NULL,
    bar_ts        TEXT NOT NULL,           -- the 1-minute bar whose open was used
    raw_price     REAL NOT NULL,           -- bar open
    fill_price    REAL NOT NULL,           -- after half-spread and slippage
    notional      REAL NOT NULL,           -- qty * raw_price
    spread_cost   REAL NOT NULL,
    slippage_cost REAL NOT NULL,
    fees          REAL NOT NULL,
    total_cost    REAL NOT NULL,
    cash_delta    REAL NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fills_strategy_date ON fills (strategy, trading_date);

CREATE TABLE IF NOT EXISTS positions (
    strategy   TEXT NOT NULL,
    symbol     TEXT NOT NULL,
    qty        REAL NOT NULL,
    last_price REAL NOT NULL,              -- last mark (split-adjusted when a split is applied)
    updated_at TEXT NOT NULL,
    PRIMARY KEY (strategy, symbol)
);

CREATE TABLE IF NOT EXISTS position_marks (
    strategy     TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    qty          REAL NOT NULL,
    price        REAL NOT NULL,
    value        REAL NOT NULL,
    weight       REAL NOT NULL,
    PRIMARY KEY (strategy, trading_date, symbol)
);

CREATE TABLE IF NOT EXISTS ca_applied (
    strategy     TEXT NOT NULL,
    ca_id        TEXT NOT NULL REFERENCES corporate_actions (ca_id),
    trading_date TEXT NOT NULL,
    qty_before   REAL NOT NULL,
    qty_after    REAL NOT NULL,
    cash_delta   REAL NOT NULL,
    created_at   TEXT NOT NULL,
    PRIMARY KEY (strategy, ca_id)
);

CREATE TABLE IF NOT EXISTS equity_curve (
    strategy        TEXT NOT NULL,
    trading_date    TEXT NOT NULL,
    cash            REAL NOT NULL,
    positions_value REAL NOT NULL,
    equity          REAL NOT NULL,
    peak_equity     REAL NOT NULL,
    drawdown        REAL NOT NULL,
    day_return      REAL,
    traded_notional REAL NOT NULL DEFAULT 0,
    costs           REAL NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (strategy, trading_date)
);

-- Orders copied to the Alpaca PAPER account for the one mirrored strategy (optional).
CREATE TABLE IF NOT EXISTS mirror_orders (
    fill_id         INTEGER PRIMARY KEY REFERENCES fills (id),
    strategy        TEXT NOT NULL,
    trading_date    TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    qty             REAL NOT NULL,
    client_order_id TEXT NOT NULL,
    alpaca_order_id TEXT,
    status          TEXT NOT NULL,         -- 'submitted' | 'failed'
    error           TEXT,
    submitted_at    TEXT NOT NULL
);

-- ------------------------------------------------------------------ operations

CREATE TABLE IF NOT EXISTS job_runs (
    job          TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    status       TEXT NOT NULL,            -- 'running' | 'done' | 'failed'
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    detail       TEXT,
    PRIMARY KEY (job, trading_date)
);

CREATE TABLE IF NOT EXISTS errors (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    job          TEXT,
    strategy     TEXT,
    trading_date TEXT,
    kind         TEXT NOT NULL,
    message      TEXT NOT NULL,
    traceback    TEXT,
    alerted      INTEGER NOT NULL DEFAULT 0
);
"""

TABLES = (
    "meta", "calendar", "bars", "news", "news_symbols", "corporate_actions", "snapshots",
    "decisions", "llm_calls", "risk_interventions", "accounts", "account_events", "orders", "fills", "positions",
    "position_marks", "ca_applied", "equity_curve", "mirror_orders", "job_runs", "errors",
)  # fmt: skip


class SchemaMismatch(RuntimeError):
    pass


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the database (creating parent directories) in autocommit mode.

    Use :func:`transaction` for anything that must be atomic.
    """
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables if needed and check the schema version. Safe to call repeatedly."""
    conn.executescript(SCHEMA)
    if "thinking" not in [r[1] for r in conn.execute("PRAGMA table_info(llm_calls)")]:
        conn.execute("ALTER TABLE llm_calls ADD COLUMN thinking TEXT")  # added after the first release
    row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
        )
    elif int(row["value"]) != SCHEMA_VERSION:
        raise SchemaMismatch(
            f"database schema version {row['value']} does not match code version "
            f"{SCHEMA_VERSION}; start a new database file for this code version"
        )


def open_db(path: str | Path) -> sqlite3.Connection:
    conn = connect(path)
    init_db(conn)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Atomic block. Nested use joins the outer transaction."""
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def placeholders(n: int) -> str:
    return ",".join("?" * n)
