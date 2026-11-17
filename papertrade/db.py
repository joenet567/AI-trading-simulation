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

-- ------------------------------------------------------------------ optional data modules
-- Added after the first release WITHOUT a SCHEMA_VERSION bump: these tables are purely
-- additive (CREATE TABLE IF NOT EXISTS), so a live experiment database keeps working.
--
-- CONVENTION for every datum table the optional modules add: each row carries
--   available_at  UTC iso: the instant the datum was publicly knowable (the no-lookahead key;
--                 reads use ``available_at < snapshot.data_cutoff``, never decision_time)
--   fetched_at    UTC iso: when we downloaded it (audit only, never used to filter)

-- Raw HTTP responses (status 200 only), so a repeated call within its TTL costs nothing.
-- ``url`` has secrets masked; ``key`` is a hash of the full request.
CREATE TABLE IF NOT EXISTS http_cache (
    key        TEXT PRIMARY KEY,
    url        TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    status     INTEGER NOT NULL,
    body       TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

-- SEC EDGAR XBRL facts, one row per (fact, filing): a restated value is a new row from the later
-- filing, so a read can pick the latest row with available_at < cutoff (point in time).
-- ``available_at`` is the day AFTER ``filed`` at 00:00 UTC (the filing time of day is unknown).
-- ``period_start`` is '' for point-in-time (balance sheet / share count) facts.
CREATE TABLE IF NOT EXISTS fundamental_facts (
    cik          TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    concept      TEXT NOT NULL,
    unit         TEXT NOT NULL,
    period_start TEXT NOT NULL DEFAULT '',
    period_end   TEXT NOT NULL,
    fy           INTEGER,
    fp           TEXT,
    form         TEXT,
    accn         TEXT NOT NULL,
    filed        TEXT NOT NULL,
    value        REAL NOT NULL,
    available_at TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (cik, concept, unit, period_start, period_end, accn)
);
CREATE INDEX IF NOT EXISTS idx_fundamental_symbol ON fundamental_facts (symbol, available_at);

-- FRED / ALFRED observations. A revised value is a second row with a later ``available_at``.
CREATE TABLE IF NOT EXISTS macro_observations (
    series_id    TEXT NOT NULL,
    obs_date     TEXT NOT NULL,
    value        REAL NOT NULL,
    available_at TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (series_id, obs_date, available_at)
);

-- Earnings dates. 'scheduled' rows: available_at = first seen (live only); a rescheduled date is a
-- newer row, the newest visible set wins. 'reported' rows: available_at = report date + 1 day 00:00 UTC.
CREATE TABLE IF NOT EXISTS earnings_events (
    symbol       TEXT NOT NULL,
    event_date   TEXT NOT NULL,
    when_        TEXT NOT NULL,                -- 'BMO' | 'AMC' | 'unknown'
    source       TEXT NOT NULL,                -- 'finnhub' | 'edgar' (8-K Item 2.02: date only)
    eps_actual   REAL,
    eps_estimate REAL,
    status       TEXT NOT NULL CHECK (status IN ('scheduled', 'reported')),
    available_at TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (symbol, event_date, source, status, available_at)
);
CREATE INDEX IF NOT EXISTS idx_earnings_symbol ON earnings_events (symbol, status, available_at);

-- Scheduled market-wide events (FOMC, CPI, NFP, GDP, PCE): the first row seen per (event, date) wins.
CREATE TABLE IF NOT EXISTS macro_events (
    event        TEXT NOT NULL,
    event_date   TEXT NOT NULL,
    source       TEXT NOT NULL,                -- 'static' | 'fred'
    available_at TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (event, event_date, source)
);

-- Daily option-chain summary per symbol. LIVE ONLY: a chain cannot be rebuilt for a past date, so
-- available_at = fetched_at = the capture time; a dry run never writes here. dte/spot/atm_iv (decimal)
-- are for the nearest expiry >= min_dte, skew_25d in vol points, volumes/OI summed up to max_dte.
CREATE TABLE IF NOT EXISTS options_daily (
    symbol       TEXT NOT NULL,
    snap_date    TEXT NOT NULL,                -- New York date of the capture
    expiry       TEXT NOT NULL,
    dte          INTEGER NOT NULL,
    spot         REAL NOT NULL,
    atm_iv       REAL,
    skew_25d     REAL,
    pc_vol       REAL,
    pc_oi        REAL,
    call_vol     REAL,
    put_vol      REAL,
    call_oi      REAL,
    put_oi       REAL,
    available_at TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (symbol, snap_date)
);

-- Full text of news articles, one row per canonical URL (lowercase host, no fragment, no utm_* params):
-- syndicated copies share a row. available_at = max(created_at, updated_at) of the article, like a headline,
-- never the time we fetched it. Symbols come from news_symbols through news_id. First seen wins.
CREATE TABLE IF NOT EXISTS article_texts (
    url_hash      TEXT PRIMARY KEY,            -- sha256 of the canonical URL
    url           TEXT NOT NULL,
    news_id       INTEGER,
    source        TEXT,
    title         TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    text          TEXT NOT NULL,               -- plain text (tags stripped)
    text_source   TEXT NOT NULL,               -- 'alpaca' | 'fetched'
    summary       TEXT,
    summary_model TEXT,                        -- 'provider/model' that wrote the summary
    fetched_at    TEXT NOT NULL,
    available_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_article_texts_available ON article_texts (available_at);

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

-- Web search research (flag enable_web_search), stored with the decision in the same transaction. Search
-- returns post-decision information, so these rows are what a replay reads instead of searching again.
CREATE TABLE IF NOT EXISTS searches (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id  INTEGER REFERENCES decisions (id),
    strategy     TEXT NOT NULL,
    trading_date TEXT NOT NULL,            -- New York date: the daily budget sums over it
    kind         TEXT NOT NULL,            -- 'plan' (the model's query proposal) | 'query' (one search)
    query        TEXT,
    request      TEXT NOT NULL,            -- JSON. plan: {system, user, json_schema, model, ...}; query: {provider, params}
    response     TEXT,                     -- plan: the model's raw reply
    results      TEXT,                     -- JSON list of {url, title, source, published_at, text} (query rows)
    status       TEXT NOT NULL,            -- 'ok' | 'error' | 'budget' | 'invalid'
    error        TEXT,
    tokens_in    INTEGER,
    tokens_out   INTEGER,
    cost_usd     REAL,
    created_at   TEXT NOT NULL             -- UTC time of the call
);
CREATE INDEX IF NOT EXISTS idx_searches_date ON searches (trading_date);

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
    "http_cache", "fundamental_facts", "macro_observations", "earnings_events", "macro_events", "options_daily",
    "article_texts", "searches",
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
