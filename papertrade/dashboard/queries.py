"""Read-only queries behind the monitoring dashboard.

Every function takes a connection from :func:`connect_readonly` and returns plain,
JSON-ready data. The connection is opened with ``mode=ro`` and ``query_only``, so a write
would fail instead of changing the experiment.

Times are UTC ISO strings and dates are ISO dates; the browser formats them. Short
human-readable sentences (health check titles) are written here so that the page and the
tests read the same words.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any

from ..config import Runtime, Secrets, Settings
from ..data.ingest import DAILY, MINUTE
from ..db import SCHEMA_VERSION, placeholders
from ..reporting import compute_metrics, metrics_as_dicts
from ..timeutil import NY, iso, ny_date, ny_datetime, parse_iso

JOBS = ("decide", "settle", "mark")
# A job counts as missing this long after its scheduled time.
JOB_GRACE = timedelta(minutes=20)
TYPE_ORDER = {"buy_hold": 0, "equal_weight": 1, "momentum": 2, "llm_trader": 3, "llm_analyst": 4, "random": 5}
LLM_TYPES = ("llm_trader", "llm_analyst")
HELD_STATUSES = ("hold_invalid_output", "hold_error")
SERIES_SLOTS = 8
JOB_GRID_SESSIONS = 20
RECENT_SESSIONS = 5
# Error kinds that mean a job could not do its work, as opposed to a single order or reply.
CRITICAL_ERROR_KINDS = frozenset({
    "decide_failed", "data_refresh_failed", "fill_failed", "mark_failed", "minute_bars_failed",
    "kill_switch", "report_failed", "mirror_failed",
})  # fmt: skip
STATUS_RANK = {"critical": 0, "warning": 1, "info": 2, "ok": 3}


class NotFound(KeyError):
    """The requested strategy or decision does not exist."""


# --------------------------------------------------------------------------- plumbing


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    """Open the experiment database for reading only."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _rows(conn: sqlite3.Connection, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute(sql, tuple(params))]


def _one(conn: sqlite3.Connection, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
    row = conn.execute(sql, tuple(params)).fetchone()
    return dict(row) if row is not None else None


def _json(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def _day(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None


def fmt_day(day: date) -> str:
    """'Tue 10 Nov', the way dates read in check titles."""
    return f"{day:%a} {day.day} {day:%b}"


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _range_sql(column: str, start: date | None, end: date | None) -> tuple[str, list[str]]:
    clauses, params = [], []
    if start is not None:
        clauses.append(f"{column} >= ?")
        params.append(start.isoformat())
    if end is not None:
        clauses.append(f"{column} <= ?")
        params.append(end.isoformat())
    return (" AND ".join(clauses) or "1 = 1"), params


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile of an already sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def file_size(path: Path) -> int:
    total = 0
    for suffix in ("", "-wal"):
        candidate = Path(str(path) + suffix)
        if candidate.is_file():
            total += candidate.stat().st_size
    return total


# --------------------------------------------------------------------------- database facts


def mode(conn: sqlite3.Connection) -> str:
    row = _one(conn, "SELECT value FROM meta WHERE key = 'mode'")
    return "dry_run" if row and row["value"] == "dry_run" else "live"


def schema_version(conn: sqlite3.Connection) -> int | None:
    row = _one(conn, "SELECT value FROM meta WHERE key = 'schema_version'")
    return int(row["value"]) if row else None


def strategy_types(conn: sqlite3.Connection) -> dict[str, str]:
    """The type each strategy had at its latest decision."""
    # SQLite takes the bare column from the row holding MAX(id).
    return {r["strategy"]: r["strategy_type"] for r in _rows(conn, "SELECT strategy, strategy_type, MAX(id) FROM decisions GROUP BY strategy")}


def strategy_list(conn: sqlite3.Connection, settings: Settings) -> list[dict[str, Any]]:
    """Every strategy in the database or the config, in display order, with a fixed colour slot.

    Colour slots follow the configuration order of non-random strategies (disabled ones
    included), so enabling or adding a strategy never repaints the others. Random agents
    get no slot: they are drawn together as a band.
    """
    config_names: list[str] = []
    config_types: dict[str, str] = {}
    for strategy in settings.strategies:
        for name in strategy.instance_names():
            config_names.append(name)
            config_types[name] = strategy.type
    accounts = {r["strategy"]: r for r in _rows(conn, "SELECT strategy, initial_cash, halted FROM accounts")}
    types = {**config_types, **strategy_types(conn)}
    seen = set(accounts) | set(strategy_types(conn))
    enabled = {name for s in settings.strategies if s.enabled for name in s.instance_names()}

    slot_order = [n for n in config_names if types.get(n) != "random"]
    slot_order += sorted(n for n in seen if n not in config_names and types.get(n) != "random")
    slots = {name: i + 1 for i, name in enumerate(slot_order) if i < SERIES_SLOTS}

    names = seen | enabled
    position = {name: i for i, name in enumerate(config_names)}
    ordered = sorted(names, key=lambda n: (TYPE_ORDER.get(types.get(n, ""), 9), position.get(n, 10_000), n))
    return [
        {
            "name": name,
            "type": types.get(name, "unknown"),
            "slot": slots.get(name),
            "in_database": name in seen,
            "enabled": name in enabled,
            "initial_cash": accounts[name]["initial_cash"] if name in accounts else settings.experiment.initial_cash,
            "halted": bool(accounts[name]["halted"]) if name in accounts else False,
        }
        for name in ordered
    ]


# --------------------------------------------------------------------------- jobs


def latest_session(conn: sqlite3.Connection, settings: Settings, now: datetime, db_mode: str) -> date | None:
    """The session the latest run belongs to.

    Live: the most recent session whose decide time has passed. Dry run: the last session
    that was replayed.
    """
    if db_mode == "dry_run":
        row = _one(conn, "SELECT MAX(j.trading_date) AS d FROM job_runs j JOIN calendar c ON c.date = j.trading_date")
        return _day(row["d"] if row else None)
    today = ny_date(now)
    for row in conn.execute("SELECT date FROM calendar WHERE date <= ? ORDER BY date DESC LIMIT 5", (today.isoformat(),)):
        day = date.fromisoformat(row["date"])
        if now >= ny_datetime(day, settings.schedule.decide_time):
            return day
    return None


def reference_now(settings: Settings, now: datetime, db_mode: str, latest: date | None) -> datetime:
    """'Now' for time-window checks. A dry run is judged as of the end of its last session."""
    if db_mode == "dry_run" and latest is not None:
        return ny_datetime(latest, settings.schedule.mark_time) + timedelta(hours=1)
    return now


def _job_times(settings: Settings) -> dict[str, str]:
    s = settings.schedule
    return {"decide": s.decide_time, "settle": s.settle_time, "mark": s.mark_time}


def _first_session_with_runs(conn: sqlite3.Connection) -> date | None:
    row = _one(conn, "SELECT MIN(j.trading_date) AS d FROM job_runs j JOIN calendar c ON c.date = j.trading_date")
    return _day(row["d"] if row else None)


def _sessions(conn: sqlite3.Connection, start: date | None, end: date | None) -> list[date]:
    where, params = _range_sql("date", start, end)
    return [date.fromisoformat(r["date"]) for r in conn.execute(f"SELECT date FROM calendar WHERE {where} ORDER BY date", params)]


def _job_runs(conn: sqlite3.Connection, days: list[date]) -> dict[tuple[str, str], dict[str, Any]]:
    if not days:
        return {}
    rows = _rows(
        conn,
        f"SELECT * FROM job_runs WHERE trading_date IN ({placeholders(len(days))})",
        [d.isoformat() for d in days],
    )
    return {(r["job"], r["trading_date"]): r for r in rows}


def _parse_detail(job: str, day: date, detail: str | None) -> tuple[str, dict[str, int], str | None]:
    text = (detail or "").removeprefix(f"{job} {day.isoformat()}: ")
    counts = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", text)}
    reason = re.search(r"\((.*?)\)", text)
    return text, counts, reason.group(1) if reason else None


def job_cells(settings: Settings, day: date, runs: dict[tuple[str, str], dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    """Status of each daily job for one session: done, skipped, upcoming, due or missing."""
    cells = []
    for job, hhmm in _job_times(settings).items():
        due = ny_datetime(day, hhmm)
        run = runs.get((job, day.isoformat()))
        cell: dict[str, Any] = {"job": job, "due": iso(due), "ran_at": None, "summary": None, "counts": {}, "reason": None}
        if run is not None:
            cell["status"] = "done" if run["status"] == "done" else "skipped"
            cell["ran_at"] = run["finished_at"] or run["started_at"]
            cell["summary"], cell["counts"], cell["reason"] = _parse_detail(job, day, run["detail"])
        elif now < due:
            cell["status"] = "upcoming"
        elif now < due + JOB_GRACE:
            cell["status"] = "due"
        else:
            cell["status"] = "missing"
        cells.append(cell)
    return cells


def next_job(conn: sqlite3.Connection, settings: Settings, now: datetime) -> dict[str, str] | None:
    today = ny_date(now)
    for row in conn.execute("SELECT date FROM calendar WHERE date >= ? ORDER BY date LIMIT 3", (today.isoformat(),)):
        day = date.fromisoformat(row["date"])
        for job, hhmm in _job_times(settings).items():
            due = ny_datetime(day, hhmm)
            if due > now:
                return {"job": job, "trading_date": day.isoformat(), "at": iso(due)}
    return None


def jobs_grid(
    conn: sqlite3.Connection,
    settings: Settings,
    now: datetime,
    start: date | None = None,
    end: date | None = None,
) -> dict[str, Any]:
    """One row per session (newest first) with the status of decide, settle and mark."""
    db_mode = mode(conn)
    latest = latest_session(conn, settings, now, db_mode)
    ref_now = reference_now(settings, now, db_mode, latest)
    first = _first_session_with_runs(conn)
    if first is None or latest is None:
        return {"sessions": [], "experiment_start": None}
    lo = max(first, start) if start else first
    hi = min(latest, end) if end else latest
    days = _sessions(conn, lo, hi)
    if not start:
        days = days[-JOB_GRID_SESSIONS:]
    runs = _job_runs(conn, days)
    rows = [{"date": d.isoformat(), "jobs": job_cells(settings, d, runs, ref_now)} for d in reversed(days)]
    return {"sessions": rows, "experiment_start": first.isoformat()}


# --------------------------------------------------------------------------- market data


def _expected_close(conn: sqlite3.Connection, settings: Settings, now: datetime, db_mode: str, latest: date | None) -> date | None:
    """The newest session whose close every symbol should have by now.

    The mark job (16:15 New York by default) stores the day's close, so before then the
    previous session's close is the newest one expected.
    """
    if db_mode == "dry_run":
        return latest
    today = ny_date(now)
    for row in conn.execute("SELECT date FROM calendar WHERE date <= ? ORDER BY date DESC LIMIT 5", (today.isoformat(),)):
        day = date.fromisoformat(row["date"])
        if now >= ny_datetime(day, settings.schedule.mark_time) + JOB_GRACE:
            return day
    return None


def market_data(conn: sqlite3.Connection, settings: Settings, now: datetime) -> dict[str, Any]:
    db_mode = mode(conn)
    latest = latest_session(conn, settings, now, db_mode)
    ref_now = reference_now(settings, now, db_mode, latest)
    expected = _expected_close(conn, settings, ref_now, db_mode, latest)
    symbols = settings.data_symbols
    marks = placeholders(len(symbols))

    newest = {
        (r["symbol"], r["adjustment"]): r["newest"]
        for r in _rows(
            conn,
            f"SELECT symbol, adjustment, MAX(session_date) AS newest FROM bars WHERE timeframe = ? AND symbol IN ({marks}) GROUP BY symbol, adjustment",
            (DAILY, *symbols),
        )
    }
    closes = {
        r["symbol"]: r["close"]
        for r in _rows(
            conn,
            f"""SELECT b.symbol, b.close FROM bars b
                JOIN (SELECT symbol, MAX(session_date) AS d FROM bars
                      WHERE timeframe = ? AND adjustment = 'raw' AND symbol IN ({marks}) GROUP BY symbol) x
                  ON x.symbol = b.symbol AND x.d = b.session_date
                WHERE b.timeframe = ? AND b.adjustment = 'raw'""",
            (DAILY, *symbols, DAILY),
        )
    }
    minute_row = _one(conn, "SELECT MAX(session_date) AS d FROM bars WHERE timeframe = ?", (MINUTE,))
    minute_session = minute_row["d"] if minute_row else None
    minutes: dict[str, dict[str, Any]] = {}
    session_open = None
    if minute_session:
        minutes = {
            r["symbol"]: r
            for r in _rows(
                conn,
                "SELECT symbol, COUNT(*) AS n, MIN(ts) AS first FROM bars WHERE timeframe = ? AND session_date = ? GROUP BY symbol",
                (MINUTE, minute_session),
            )
        }
        open_row = _one(conn, "SELECT open_utc FROM calendar WHERE date = ?", (minute_session,))
        session_open = open_row["open_utc"] if open_row else None
    hours = settings.features.news_lookback_hours
    news = {
        r["symbol"]: r
        for r in _rows(
            conn,
            f"""SELECT s.symbol, COUNT(*) AS n, MAX(n.created_at) AS newest FROM news_symbols s
                JOIN news n ON n.id = s.news_id
                WHERE n.created_at >= ? AND n.created_at <= ? AND s.symbol IN ({marks}) GROUP BY s.symbol""",
            (iso(ref_now - timedelta(hours=hours)), iso(ref_now), *symbols),
        )
    }

    rows = []
    for symbol in symbols:
        raw, adjusted = newest.get((symbol, "raw")), newest.get((symbol, "all"))
        stale = expected is not None and (raw is None or adjusted is None or min(raw, adjusted) < expected.isoformat())
        first_bar = minutes.get(symbol, {}).get("first")
        delay = None
        if first_bar and session_open:
            delay = int((parse_iso(first_bar) - parse_iso(session_open)).total_seconds() // 60)
        rows.append({
            "symbol": symbol,
            "in_universe": symbol in settings.universe,
            "newest_close": raw,
            "newest_adjusted": adjusted,
            "last_close": closes.get(symbol),
            "stale": stale,
            "minute_bars": minutes.get(symbol, {}).get("n", 0),
            "first_minute_bar": first_bar,
            "first_bar_delay_min": delay,
            "headlines": news.get(symbol, {}).get("n", 0),
            "newest_headline": news.get(symbol, {}).get("newest"),
        })  # fmt: skip
    return {
        "expected_close": expected.isoformat() if expected else None,
        "minute_session": minute_session,
        "news_hours": hours,
        "has_bars": bool(newest),
        "symbols": rows,
    }


# --------------------------------------------------------------------------- health checks


def _check(check_id: str, status: str, title: str, detail: str = "", **extra: Any) -> dict[str, Any]:
    return {"id": check_id, "status": status, "title": title, "detail": detail, **extra}


def _kill_limits(conn: sqlite3.Connection, settings: Settings) -> dict[str, float]:
    """Each strategy's kill-switch limit: from config when configured, else as last logged."""
    limits = {}
    for row in _rows(conn, "SELECT strategy, strategy_config, MAX(id) FROM decisions GROUP BY strategy"):
        risk = (_json(row["strategy_config"], {}) or {}).get("risk") or {}
        if "kill_switch_drawdown" in risk:
            limits[row["strategy"]] = float(risk["kill_switch_drawdown"])
    for strategy in settings.strategies:
        limit = settings.risk.with_overrides(strategy.risk_overrides).kill_switch_drawdown
        for name in strategy.instance_names():
            limits[name] = limit
    return limits


def health_checks(conn: sqlite3.Connection, runtime: Runtime, now: datetime) -> list[dict[str, Any]]:
    """Everything worth knowing at a glance, in a fixed order. Status: ok, info, warning, critical."""
    settings = runtime.settings
    db_mode = mode(conn)
    latest = latest_session(conn, settings, now, db_mode)
    ref_now = reference_now(settings, now, db_mode, latest)
    checks = []

    # 1. Did every job run?
    first = _first_session_with_runs(conn)
    if first is None or latest is None:
        detail = "Start the scheduler, or run `python -m papertrade decide` before the open."
        dry = runtime.resolve("data/dryrun.sqlite")
        if db_mode == "live" and dry.is_file():
            detail += " To look at your dry run instead, start the dashboard with `--db data/dryrun.sqlite`."
        checks.append(_check("jobs", "info", "No job has run yet", detail, section="jobs"))
    else:
        days = _sessions(conn, first, latest)
        runs = _job_runs(conn, days)
        missing, skipped = [], []
        for day in days:
            for cell in job_cells(settings, day, runs, ref_now):
                if cell["status"] == "missing":
                    missing.append(f"{cell['job']} on {fmt_day(day)}")
                elif cell["status"] == "skipped":
                    skipped.append(f"{cell['job']} on {fmt_day(day)} ({cell['reason'] or 'skipped'})")
        if missing:
            checks.append(_check(
                "jobs", "critical", f"{_plural(len(missing), 'job')} did not run",
                "Missing: " + ", ".join(missing[-6:]) + ". Run them by hand; every job is safe to run again.",
                items=missing, section="jobs",
            ))  # fmt: skip
        elif skipped:
            checks.append(_check(
                "jobs", "warning", f"{_plural(len(skipped), 'job')} ran but did nothing",
                "; ".join(skipped[-4:]) + ".", items=skipped, section="jobs",
            ))  # fmt: skip
        else:
            checks.append(_check(
                "jobs", "ok", f"Every job ran for the last {_plural(len(days), 'session')}",
                f"Since {fmt_day(first)}.", section="jobs",
            ))  # fmt: skip

    # 2. Is market data fresh?
    data = market_data(conn, settings, now)
    stale = [r["symbol"] for r in data["symbols"] if r["stale"]]
    if not data["has_bars"]:
        checks.append(_check("data", "info", "No market data yet", "Run `python -m papertrade ingest`.", section="market"))
    elif data["expected_close"] is None:
        checks.append(_check("data", "info", "Market data is loaded", "The calendar has no closed session to check against yet.", section="market"))
    elif stale:
        expected = fmt_day(date.fromisoformat(data["expected_close"]))
        checks.append(_check(
            "data", "warning", f"{_plural(len(stale), 'symbol')} missing the close for {expected}",
            f"{', '.join(stale)}. If this is still true at the next decide, every strategy holds for the day.",
            items=stale, section="market",
        ))  # fmt: skip
    else:
        expected = fmt_day(date.fromisoformat(data["expected_close"]))
        checks.append(_check("data", "ok", "Market data is up to date", f"Every symbol has its close for {expected}.", section="market"))

    # 3. Errors.
    window = "in this dry run" if db_mode == "dry_run" else "in the last 24 hours"
    since = "0000" if db_mode == "dry_run" else iso(ref_now - timedelta(hours=24))
    kinds = _rows(conn, "SELECT kind, COUNT(*) AS n FROM errors WHERE ts >= ? GROUP BY kind ORDER BY n DESC, kind", (since,))
    total = sum(k["n"] for k in kinds)
    if total == 0:
        checks.append(_check("errors", "ok", f"No errors {window}", section="errors"))
    else:
        latest_error = _one(conn, "SELECT kind, strategy, message FROM errors WHERE ts >= ? ORDER BY id DESC LIMIT 1", (since,))
        severe = any(k["kind"] in CRITICAL_ERROR_KINDS for k in kinds)
        summary = ", ".join(f"{k['kind']} ({k['n']})" for k in kinds[:5])
        last = f"{latest_error['kind']}{' for ' + latest_error['strategy'] if latest_error['strategy'] else ''}: {latest_error['message'][:160]}"
        checks.append(_check(
            "errors", "critical" if severe else "warning", f"{_plural(total, 'error')} {window}",
            f"{summary}. Latest: {last}", section="errors",
        ))  # fmt: skip

    # 4. Halted strategies.
    halted = _rows(conn, "SELECT strategy, halted_at, halt_reason FROM accounts WHERE halted = 1 ORDER BY strategy")
    if halted:
        names = ", ".join(h["strategy"] for h in halted)
        first_halt = halted[0]
        checks.append(_check(
            "halted", "warning", f"{_plural(len(halted), 'strategy is', 'strategies are')} halted by the kill switch",
            f"{names}: {(first_halt['halt_reason'] or 'the kill switch fired').rstrip('.')}. A halted strategy stays in cash until you run "
            f"`python -m papertrade reset-killswitch {first_halt['strategy']}`.",
            items=[h["strategy"] for h in halted], section="strategy",
        ))  # fmt: skip
    else:
        checks.append(_check("halted", "ok", "No strategy is halted", section="strategy"))

    # 5. Close to the kill switch?
    limits = _kill_limits(conn, settings)
    drawdowns = _rows(
        conn,
        "SELECT e.strategy, e.drawdown, e.trading_date FROM equity_curve e JOIN accounts a ON a.strategy = e.strategy "
        "WHERE a.halted = 0 AND e.trading_date = (SELECT MAX(trading_date) FROM equity_curve WHERE strategy = e.strategy)",
    )
    near = [
        (r["strategy"], r["drawdown"], limits[r["strategy"]])
        for r in drawdowns
        if limits.get(r["strategy"], 1.0) < 1.0 and r["drawdown"] >= 2 / 3 * limits[r["strategy"]]
    ]
    if near:
        near.sort(key=lambda x: -x[1] / x[2])
        name, drawdown, limit = near[0]
        others = f" Also close: {', '.join(n for n, _, _ in near[1:])}." if len(near) > 1 else ""
        checks.append(_check(
            "drawdown", "warning", f"{name} is {drawdown:.1%} below its peak",
            f"Its kill switch fires at {limit:.0%}.{others}", items=[n for n, _, _ in near], section="strategy",
        ))  # fmt: skip
    elif drawdowns:
        checks.append(_check("drawdown", "ok", "Every strategy is well inside its kill-switch limit", section="strategy"))

    # 6. Orders stuck in the queue.
    if db_mode == "dry_run":
        stuck = _rows(conn, "SELECT strategy, trading_date FROM orders WHERE status = 'queued'")
    else:
        today = ny_date(ref_now)
        after_mark = ref_now >= ny_datetime(today, settings.schedule.mark_time) + JOB_GRACE
        stuck = _rows(
            conn,
            "SELECT strategy, trading_date FROM orders WHERE status = 'queued' AND (trading_date < ? OR (trading_date = ? AND ?))",
            (today.isoformat(), today.isoformat(), int(after_mark)),
        )
    if stuck:
        days = sorted({s["trading_date"] for s in stuck})
        checks.append(_check(
            "orders", "critical", f"{_plural(len(stuck), 'order is', 'orders are')} still queued from an earlier session",
            f"They should have filled or expired. Run `python -m papertrade mark --date {days[-1]}`.", section="jobs",
        ))  # fmt: skip
    else:
        checks.append(_check("orders", "ok", "No orders are stuck in the queue", section="jobs"))

    # 7. LLM outputs.
    llm_strategies = [s for s in settings.strategies if s.is_llm and s.enabled]
    recent_days = [r["trading_date"] for r in _rows(
        conn,
        f"SELECT DISTINCT trading_date FROM decisions WHERE strategy_type IN ({placeholders(len(LLM_TYPES))}) ORDER BY trading_date DESC LIMIT ?",
        (*LLM_TYPES, RECENT_SESSIONS),
    )]  # fmt: skip
    if recent_days:
        decisions = _rows(
            conn,
            f"SELECT strategy, trading_date, status FROM decisions WHERE strategy_type IN ({placeholders(len(LLM_TYPES))}) "
            f"AND trading_date >= ? ORDER BY trading_date DESC",
            (*LLM_TYPES, min(recent_days)),
        )
        held = [d for d in decisions if d["status"] in HELD_STATUSES]
        sessions = _plural(len(recent_days), "session")
        if held:
            example = held[0]
            checks.append(_check(
                "llm", "warning", f"{len(held)} of {len(decisions)} LLM decisions were held after a failure",
                f"In the last {sessions}. Latest: {example['strategy']} on {fmt_day(date.fromisoformat(example['trading_date']))} "
                f"({'invalid output' if example['status'] == 'hold_invalid_output' else 'provider or strategy error'}).",
                section="llm",
            ))  # fmt: skip
        else:
            checks.append(_check("llm", "ok", f"Every LLM output was usable in the last {sessions}", f"{len(decisions)} decisions.", section="llm"))
    elif llm_strategies:
        checks.append(_check("llm", "info", "No LLM strategy has decided yet", section="llm"))

    # 8. Prompts still match their lock (otherwise decide refuses to run).
    if llm_strategies:
        from ..llm.prompts import PromptError, load_prompt

        problems = []
        for strategy in llm_strategies:
            try:
                load_prompt(runtime.prompts_dir, strategy.prompt or "")
            except PromptError as exc:
                problems.append(f"{strategy.name}: {exc}")
        if problems:
            checks.append(_check(
                "prompts", "critical", "A prompt no longer matches prompts.lock",
                problems[0] + " The next decide will refuse to run until this is fixed.", items=problems,
            ))  # fmt: skip
        else:
            versions = sorted({s.prompt or "" for s in llm_strategies})
            checks.append(_check("prompts", "ok", "Prompts match prompts.lock", ", ".join(versions) + "."))

    # 9. Database schema.
    db_version = schema_version(conn)
    if db_version != SCHEMA_VERSION:
        checks.append(_check(
            "schema", "critical", "The database was made by a different version of the code",
            f"Database schema {db_version}, code schema {SCHEMA_VERSION}. The jobs will refuse to run against it.",
        ))  # fmt: skip

    # 10. Notifications.
    has_webhook = bool(runtime.secrets.get(Secrets.DISCORD_WEBHOOK_URL))
    if db_mode == "dry_run":
        checks.append(_check("discord", "info", "Dry runs never send to Discord"))
    elif not has_webhook:
        checks.append(_check(
            "discord", "warning", "Discord is not set up",
            "Set DISCORD_WEBHOOK_URL in .env to get the daily report and an alert for every error.",
        ))  # fmt: skip
    else:
        status, title, detail = "ok", "Discord alerts are on", ""
        if settings.reporting.discord_daily_report and latest is not None:
            mark_ran = _one(conn, "SELECT 1 AS x FROM job_runs WHERE job = 'mark' AND trading_date = ? AND status = 'done'", (latest.isoformat(),))
            sent = _one(conn, "SELECT 1 AS x FROM meta WHERE key = ?", (f"daily_report_sent:{latest.isoformat()}",))
            if mark_ran and not sent:
                status, title = "warning", f"The daily report for {fmt_day(latest)} was not delivered"
                detail = f"Send it with `python -m papertrade report --daily {latest.isoformat()} --send`."
        checks.append(_check("discord", status, title, detail))

    # 11. Paper-account mirror.
    if settings.mirror.enabled:
        counts = {r["status"]: r["n"] for r in _rows(conn, "SELECT status, COUNT(*) AS n FROM mirror_orders GROUP BY status")}
        failed = counts.get("failed", 0)
        checks.append(_check(
            "mirror", "warning" if failed else "ok",
            f"{_plural(failed, 'mirror order')} failed" if failed else "Paper-account mirror is working",
            f"{settings.mirror.strategy}: {counts.get('submitted', 0)} submitted, {failed} failed.", section="errors",
        ))  # fmt: skip
    return checks


# --------------------------------------------------------------------------- overview


def overview(conn: sqlite3.Connection, runtime: Runtime, db_path: Path, now: datetime) -> dict[str, Any]:
    settings = runtime.settings
    db_mode = mode(conn)
    latest = latest_session(conn, settings, now, db_mode)
    ref_now = reference_now(settings, now, db_mode, latest)
    latest_block = None
    if latest is not None:
        latest_block = {"date": latest.isoformat(), "jobs": job_cells(settings, latest, _job_runs(conn, [latest]), ref_now)}
    checks = health_checks(conn, runtime, now)
    return {
        "experiment": settings.experiment.name,
        "mode": db_mode,
        "now": iso(now),
        "db": {
            "path": str(db_path),
            "size_bytes": file_size(db_path),
            "schema_version": schema_version(conn),
            "code_schema_version": SCHEMA_VERSION,
        },
        "schedule": _job_times(settings),
        "latest_session": latest_block,
        "next_job": next_job(conn, settings, now) if db_mode == "live" else None,
        "checks": checks,
        "attention": sum(1 for c in checks if c["status"] in ("warning", "critical")),
        "equity_dates": [r["trading_date"] for r in _rows(conn, "SELECT DISTINCT trading_date FROM equity_curve ORDER BY 1")],
        "strategies": strategy_list(conn, settings),
        "universe": list(settings.universe),
        "market_symbol": settings.market_symbol,
        "initial_cash": settings.experiment.initial_cash,
    }


# --------------------------------------------------------------------------- performance


def metrics(conn: sqlite3.Connection, settings: Settings, start: date | None, end: date | None) -> list[dict[str, Any]]:
    rows = metrics_as_dicts(compute_metrics(conn, start, end, settings.reporting.risk_free_rate))
    for row in rows:
        last = _one(conn, "SELECT day_return FROM equity_curve WHERE strategy = ? AND trading_date = ?", (row["strategy"], row["last_date"]))
        row["day_return"] = last["day_return"] if last else None
    return rows


def equity(conn: sqlite3.Connection, start: date | None, end: date | None) -> dict[str, Any]:
    """Total return since the start of the range, per strategy and session, plus the spread
    of the random agents (min, quartiles, median, max) for each session."""
    where, params = _range_sql("trading_date", start, end)
    rows = _rows(conn, f"SELECT strategy, trading_date, equity, drawdown FROM equity_curve WHERE {where} ORDER BY trading_date", params)
    dates = sorted({r["trading_date"] for r in rows})
    index = {d: i for i, d in enumerate(dates)}
    initial = {r["strategy"]: r["initial_cash"] for r in _rows(conn, "SELECT strategy, initial_cash FROM accounts")}
    types = strategy_types(conn)

    series: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = row["strategy"]
        if name not in series:
            before = _one(
                conn,
                "SELECT equity FROM equity_curve WHERE strategy = ? AND trading_date < ? ORDER BY trading_date DESC LIMIT 1",
                (name, row["trading_date"]),
            )
            base = before["equity"] if before else initial.get(name, row["equity"])
            series[name] = {"type": types.get(name, "unknown"), "base": base, "ret": [None] * len(dates), "equity": [None] * len(dates), "drawdown": [None] * len(dates)}
        i = index[row["trading_date"]]
        s = series[name]
        s["ret"][i] = row["equity"] / s["base"] - 1.0 if s["base"] else None
        s["equity"][i] = row["equity"]
        s["drawdown"][i] = row["drawdown"]

    randoms = [s for s in series.values() if s["type"] == "random"]
    band: dict[str, list[float | None]] = {k: [] for k in ("min", "q1", "median", "q3", "max")}
    band_n: list[int] = []
    for i in range(len(dates)):
        values = sorted(s["ret"][i] for s in randoms if s["ret"][i] is not None)
        band_n.append(len(values))
        for key, q in (("min", 0.0), ("q1", 0.25), ("median", 0.5), ("q3", 0.75), ("max", 1.0)):
            band[key].append(_quantile(values, q) if values else None)
    named = {name: {k: v for k, v in s.items() if k != "base"} for name, s in series.items() if s["type"] != "random"}
    return {"dates": dates, "series": named, "random": {**band, "n": band_n, "agents": len(randoms)}}


def stock(
    conn: sqlite3.Connection, settings: Settings, symbol: str, start: date | None, end: date | None, min_sessions: int = 60
) -> dict[str, Any]:
    """One stock's unadjusted daily closes and every fill in it, newest first.

    The price line always covers at least ``min_sessions`` sessions ending at the end of the
    range (or the latest bar), so the trend shows even when the range is a few sessions.
    """
    if symbol not in settings.universe:
        raise NotFound(f"{symbol!r} is not in the universe")
    bars = "FROM bars WHERE symbol = ? AND timeframe = ? AND adjustment = 'raw'"
    recent = [r["session_date"] for r in conn.execute(
        f"SELECT session_date {bars} AND session_date <= ? ORDER BY session_date DESC LIMIT ?",
        (symbol, DAILY, (end or date.max).isoformat(), min_sessions),
    )]  # fmt: skip
    first = min([*recent[-1:], *([start.isoformat()] if start else [])], default="0000")
    prices = _rows(
        conn,
        f"SELECT session_date, close {bars} AND session_date >= ? AND session_date <= ? ORDER BY session_date",
        (symbol, DAILY, first, (end or date.max).isoformat()),
    )
    where, params = _range_sql("trading_date", start, end)
    types = strategy_types(conn)
    trades = _rows(
        conn,
        "SELECT trading_date, strategy, side, qty, fill_price, notional, total_cost FROM fills "
        f"WHERE symbol = ? AND {where} ORDER BY trading_date DESC, strategy",
        (symbol, *params),
    )
    for trade in trades:
        trade["strategy_type"] = types.get(trade["strategy"], "unknown")
    return {"symbol": symbol, "dates": [p["session_date"] for p in prices], "close": [p["close"] for p in prices], "trades": trades}


# --------------------------------------------------------------------------- strategies and decisions


def _proposal_summary(proposal: dict[str, Any] | None) -> dict[str, Any]:
    proposal = proposal or {}
    weights = proposal.get("target_weights") or {}
    top = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "is_hold": bool(proposal.get("is_hold")),
        "cash_weight": proposal.get("cash_weight"),
        "positions": len(weights),
        "top": [{"symbol": s, "weight": w} for s, w in top[:3]],
    }


DECISION_COLUMNS = """
    d.id, d.strategy, d.strategy_type, d.trading_date, d.decision_time, d.status, d.valid, d.retries,
    d.altered_by_risk, d.turnover, d.equity, d.note, d.cost_usd, d.tokens_in, d.tokens_out, d.latency_ms,
    d.model, d.prompt_version, d.proposal,
    (SELECT GROUP_CONCAT(DISTINCT r.rule) FROM risk_interventions r WHERE r.decision_id = d.id) AS rules,
    (SELECT COUNT(*) FROM orders o WHERE o.decision_id = d.id) AS orders,
    (SELECT COUNT(*) FROM orders o WHERE o.decision_id = d.id AND o.status = 'filled') AS filled,
    (SELECT COUNT(*) FROM orders o WHERE o.decision_id = d.id AND o.status = 'expired') AS expired
"""


def _decision_row(row: dict[str, Any]) -> dict[str, Any]:
    proposal = _json(row.pop("proposal"), {})
    row["proposal"] = _proposal_summary(proposal)
    row["rules"] = sorted((row["rules"] or "").split(",")) if row["rules"] else []
    row["note"] = (row["note"] or "")[:300]
    return row


def decisions(
    conn: sqlite3.Connection,
    *,
    strategy: str | None = None,
    start: date | None = None,
    end: date | None = None,
    problems_only: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Decisions, newest first. ``strategy``: a name, 'random' for every random agent,
    '*' for everything, or empty for every strategy except the random agents."""
    where, params = _range_sql("d.trading_date", start, end)
    clauses = [where]
    if strategy == "random":
        clauses.append("d.strategy_type = 'random'")
    elif strategy == "*":
        pass
    elif strategy:
        clauses.append("d.strategy = ?")
        params.append(strategy)
    else:
        clauses.append("d.strategy_type != 'random'")
    if problems_only:
        clauses.append(
            "(d.status != 'ok' OR EXISTS (SELECT 1 FROM risk_interventions r WHERE r.decision_id = d.id AND r.rule != 'min_trade') "
            "OR EXISTS (SELECT 1 FROM orders o WHERE o.decision_id = d.id AND o.status = 'expired'))"
        )
    condition = " AND ".join(clauses)
    total = conn.execute(f"SELECT COUNT(*) FROM decisions d WHERE {condition}", params).fetchone()[0]
    rows = _rows(
        conn,
        f"SELECT {DECISION_COLUMNS} FROM decisions d WHERE {condition} ORDER BY d.trading_date DESC, d.id DESC LIMIT ? OFFSET ?",
        (*params, limit, offset),
    )
    return {"total": total, "offset": offset, "decisions": [_decision_row(r) for r in rows]}


def strategy_detail(
    conn: sqlite3.Connection, settings: Settings, name: str, start: date | None, end: date | None
) -> dict[str, Any]:
    account = _one(conn, "SELECT * FROM accounts WHERE strategy = ?", (name,))
    latest = _one(conn, "SELECT id, strategy_type, strategy_config FROM decisions WHERE strategy = ? ORDER BY id DESC LIMIT 1", (name,))
    configured = next((s for s in settings.strategies if name in s.instance_names()), None)
    if account is None and latest is None and configured is None:
        raise NotFound(f"no strategy named {name!r}")

    config = _json(latest["strategy_config"], {}) if latest else {}
    if configured is not None:
        risk = settings.risk.with_overrides(configured.risk_overrides).model_dump(mode="json")
        config = {**config, "risk": risk}
        config.setdefault("type", configured.type)
        config.setdefault("flags", configured.flags.model_dump(mode="json"))
    kind = (latest["strategy_type"] if latest else None) or config.get("type") or (configured.type if configured else "unknown")

    end_filter = (end or date.max).isoformat()
    curve = _one(conn, "SELECT * FROM equity_curve WHERE strategy = ? AND trading_date <= ? ORDER BY trading_date DESC LIMIT 1", (name, end_filter))
    holdings: list[dict[str, Any]] = []
    as_of = None
    if curve is not None:
        as_of = curve["trading_date"]
        holdings = _rows(
            conn,
            "SELECT symbol, qty, price, value, weight FROM position_marks WHERE strategy = ? AND trading_date = ? ORDER BY weight DESC, symbol",
            (name, as_of),
        )
    elif account is not None:
        holdings = [
            {"symbol": r["symbol"], "qty": r["qty"], "price": r["last_price"], "value": r["qty"] * r["last_price"], "weight": None}
            for r in _rows(conn, "SELECT * FROM positions WHERE strategy = ? ORDER BY symbol", (name,))
        ]

    where, params = _range_sql("trading_date", start, end)
    rules = _rows(
        conn,
        f"SELECT rule, COUNT(*) AS n, COUNT(DISTINCT decision_id) AS decisions FROM risk_interventions WHERE strategy = ? AND {where} GROUP BY rule ORDER BY n DESC",
        (name, *params),
    )
    statuses = {r["status"]: r["n"] for r in _rows(conn, f"SELECT status, COUNT(*) AS n FROM decisions WHERE strategy = ? AND {where} GROUP BY status", (name, *params))}
    costs = _one(conn, f"SELECT COALESCE(SUM(total_cost), 0) AS costs, COALESCE(SUM(notional), 0) AS notional, COUNT(*) AS fills FROM fills WHERE strategy = ? AND {where}", (name, *params))
    events = _rows(conn, "SELECT ts, event, detail FROM account_events WHERE strategy = ? ORDER BY id DESC LIMIT 20", (name,))
    curve_rows = _rows(conn, f"SELECT trading_date, equity, drawdown FROM equity_curve WHERE strategy = ? AND {where} ORDER BY trading_date", (name, *params))
    series: dict[str, list[Any]] = {"dates": [], "ret": [], "drawdown": []}
    if curve_rows:
        before = _one(
            conn,
            "SELECT equity FROM equity_curve WHERE strategy = ? AND trading_date < ? ORDER BY trading_date DESC LIMIT 1",
            (name, curve_rows[0]["trading_date"]),
        )
        base = before["equity"] if before else (account["initial_cash"] if account else curve_rows[0]["equity"])
        series = {
            "dates": [r["trading_date"] for r in curve_rows],
            "ret": [r["equity"] / base - 1.0 for r in curve_rows],
            "drawdown": [r["drawdown"] for r in curve_rows],
        }
    return {
        "name": name,
        "type": kind,
        "config": config,
        "account": account,
        "as_of": as_of,
        "equity": curve["equity"] if curve else (account["cash"] if account else None),
        "cash": curve["cash"] if curve else (account["cash"] if account else None),
        "peak_equity": curve["peak_equity"] if curve else None,
        "drawdown": curve["drawdown"] if curve else None,
        "holdings": holdings,
        "rules": rules,
        "statuses": statuses,
        "trading": costs,
        "events": events,
        "series": series,
        "decisions": decisions(conn, strategy=name, start=start, end=end, limit=40)["decisions"],
    }


def decision_detail(conn: sqlite3.Connection, decision_id: int) -> dict[str, Any]:
    row = _one(conn, "SELECT * FROM decisions WHERE id = ?", (decision_id,))
    if row is None:
        raise NotFound(f"no decision with id {decision_id}")
    for key in ("strategy_config", "proposal", "risk_state", "approved", "parsed_output", "raw_prompt"):
        row[key] = _json(row[key])

    snapshot_row = _one(conn, "SELECT json FROM snapshots WHERE hash = ?", (row["snapshot_hash"],))
    snapshot, hash_ok = None, False
    if snapshot_row is not None:
        hash_ok = hashlib.sha256(snapshot_row["json"].encode("utf-8")).hexdigest() == row["snapshot_hash"]
        snapshot = _json(snapshot_row["json"])

    interventions = _rows(conn, "SELECT rule, symbol, before, after, detail FROM risk_interventions WHERE decision_id = ? ORDER BY id", (decision_id,))
    proposal = row["proposal"] or {}
    state = row["risk_state"] or {}
    approved = row["approved"] or {}
    before = state.get("weights") or {}
    proposed = before if proposal.get("is_hold") else (proposal.get("target_weights") or {})
    after = approved.get("approved_weights") or {}
    trades = approved.get("trades") or {}
    by_symbol: dict[str, list[str]] = {}
    for i in interventions:
        if i["symbol"]:
            by_symbol.setdefault(i["symbol"], []).append(i["rule"])
    symbols = sorted(set(before) | set(proposed) | set(after) | set(trades), key=lambda s: (-max(before.get(s, 0), proposed.get(s, 0), after.get(s, 0)), s))
    comparison = [
        {"symbol": s, "before": before.get(s, 0.0), "proposed": proposed.get(s, 0.0), "approved": after.get(s, 0.0), "trade": trades.get(s, 0.0), "rules": by_symbol.get(s, [])}
        for s in symbols
    ]
    cash = {
        "before": 1.0 - sum(before.values()),
        "proposed": 1.0 - sum(before.values()) if proposal.get("is_hold") else proposal.get("cash_weight"),
        "approved": approved.get("approved_cash_weight"),
    }

    orders = _rows(
        conn,
        """SELECT o.id, o.symbol, o.side, o.qty, o.ref_price, o.notional, o.target_weight, o.eligible_at, o.status, o.note,
                  f.bar_ts, f.qty AS filled_qty, f.raw_price, f.fill_price, f.total_cost, f.cash_delta
           FROM orders o LEFT JOIN fills f ON f.order_id = o.id WHERE o.decision_id = ? ORDER BY o.side DESC, o.symbol""",
        (decision_id,),
    )
    calls = _rows(
        conn,
        "SELECT attempt, provider, model, request, response, thinking, error, valid, validation_error, tokens_in, tokens_out, latency_ms, cost_usd "
        "FROM llm_calls WHERE decision_id = ? ORDER BY attempt",
        (decision_id,),
    )
    json_schema = None
    for call in calls:
        request = _json(call.pop("request"), {}) or {}
        json_schema = request.pop("json_schema", json_schema)
        call["request"] = request
    if isinstance(row["raw_prompt"], dict):
        json_schema = row["raw_prompt"].pop("json_schema", json_schema)
    return {
        **row,
        "snapshot": snapshot,
        "snapshot_hash_ok": hash_ok,
        "comparison": comparison,
        "cash": cash,
        "interventions": interventions,
        "orders": orders,
        "llm_calls": calls,
        "json_schema": json_schema,
    }


def replay(conn: sqlite3.Connection, decision_id: int, prompts_dir: Path) -> dict[str, Any]:
    """Re-run a stored decision offline (stored LLM replies are played back) and say
    whether it reproduces. Reads only."""
    from ..replay import replay_decision

    if _one(conn, "SELECT id FROM decisions WHERE id = ?", (decision_id,)) is None:
        raise NotFound(f"no decision with id {decision_id}")
    try:
        result = replay_decision(conn, decision_id, prompts_dir=prompts_dir)
    except Exception as exc:  # e.g. the prompt changed since the decision
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "ok": True,
        "reproduced": result.reproduced,
        "proposal_matches": result.proposal_matches,
        "risk_matches": result.risk_matches,
        "prompts_match": result.prompts_match,
        "status": result.status,
        "text": result.render(),
    }


# --------------------------------------------------------------------------- LLM, risk, errors


def llm_summary(conn: sqlite3.Connection, start: date | None, end: date | None) -> dict[str, Any]:
    where, params = _range_sql("d.trading_date", start, end)
    types = placeholders(len(LLM_TYPES))
    per_strategy = []
    names = [r["strategy"] for r in _rows(conn, f"SELECT DISTINCT d.strategy FROM decisions d WHERE d.strategy_type IN ({types}) AND {where} ORDER BY 1", (*LLM_TYPES, *params))]
    for name in names:
        rows = _rows(conn, f"SELECT d.status, d.retries, d.cost_usd, d.model, d.provider, d.prompt_version FROM decisions d WHERE d.strategy = ? AND {where}", (name, *params))
        calls = _rows(
            conn,
            f"SELECT c.valid, c.error, c.latency_ms, c.tokens_in, c.tokens_out, c.cost_usd FROM llm_calls c JOIN decisions d ON d.id = c.decision_id WHERE d.strategy = ? AND {where}",
            (name, *params),
        )
        latencies = sorted(c["latency_ms"] for c in calls if c["latency_ms"] is not None)
        priced = [c["cost_usd"] for c in calls if c["cost_usd"] is not None]
        ok = sum(1 for r in rows if r["status"] == "ok")
        per_strategy.append({
            "strategy": name,
            "decisions": len(rows),
            "ok": ok,
            "first_try": sum(1 for r in rows if r["status"] == "ok" and (r["retries"] or 0) == 0),
            "needed_retry": sum(1 for r in rows if r["status"] == "ok" and (r["retries"] or 0) > 0),
            "held_invalid": sum(1 for r in rows if r["status"] == "hold_invalid_output"),
            "held_error": sum(1 for r in rows if r["status"] == "hold_error"),
            "calls": len(calls),
            "invalid_replies": sum(1 for c in calls if not c["valid"] and not c["error"]),
            "provider_errors": sum(1 for c in calls if c["error"]),
            "latency_median_ms": median(latencies) if latencies else None,
            "latency_p95_ms": _quantile(latencies, 0.95) if latencies else None,
            "tokens_in": sum(c["tokens_in"] or 0 for c in calls),
            "tokens_out": sum(c["tokens_out"] or 0 for c in calls),
            "cost_usd": sum(priced) if priced else None,
            # Calls that got a reply but have no price (a cloud model missing from `pricing`).
            "unpriced_calls": sum(1 for c in calls if c["cost_usd"] is None and not c["error"]),
            "models": sorted({r["model"] for r in rows if r["model"]}),
            "providers": sorted({r["provider"] for r in rows if r["provider"]}),
            "prompts": sorted({r["prompt_version"] for r in rows if r["prompt_version"]}),
        })  # fmt: skip
    problems = _rows(
        conn,
        f"""SELECT d.id, d.strategy, d.trading_date, d.status, d.retries,
                   (SELECT COALESCE(c.validation_error, c.error) FROM llm_calls c WHERE c.decision_id = d.id
                    AND (c.valid = 0) ORDER BY c.attempt DESC LIMIT 1) AS problem
            FROM decisions d WHERE d.strategy_type IN ({types}) AND {where} AND (d.status != 'ok' OR d.retries > 0)
            ORDER BY d.trading_date DESC, d.id DESC LIMIT 25""",
        (*LLM_TYPES, *params),
    )
    return {"strategies": per_strategy, "problems": problems}


def interventions(conn: sqlite3.Connection, start: date | None, end: date | None) -> dict[str, Any]:
    where, params = _range_sql("trading_date", start, end)
    counts = _rows(conn, f"SELECT strategy, rule, COUNT(*) AS n, COUNT(DISTINCT decision_id) AS decisions FROM risk_interventions WHERE {where} GROUP BY strategy, rule", params)
    totals = {r["strategy"]: r["n"] for r in _rows(conn, f"SELECT strategy, COUNT(*) AS n FROM decisions WHERE {where} GROUP BY strategy", params)}
    return {
        "rules": sorted({c["rule"] for c in counts}),
        "counts": counts,
        "decisions": totals,
        "types": strategy_types(conn),
    }


def errors(
    conn: sqlite3.Connection,
    *,
    start: date | None = None,
    end: date | None = None,
    kind: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    clauses, params = [], []
    if start is not None:
        clauses.append("COALESCE(trading_date, substr(ts, 1, 10)) >= ?")
        params.append(start.isoformat())
    if end is not None:
        clauses.append("COALESCE(trading_date, substr(ts, 1, 10)) <= ?")
        params.append(end.isoformat())
    scope = " AND ".join(clauses) or "1 = 1"
    kinds = _rows(conn, f"SELECT kind, COUNT(*) AS n FROM errors WHERE {scope} GROUP BY kind ORDER BY n DESC, kind", params)
    if kind:
        scope += " AND kind = ?"
        params.append(kind)
    total = conn.execute(f"SELECT COUNT(*) FROM errors WHERE {scope}", params).fetchone()[0]
    rows = _rows(
        conn,
        f"SELECT id, ts, job, strategy, trading_date, kind, message, substr(traceback, 1, 6000) AS traceback FROM errors WHERE {scope} ORDER BY id DESC LIMIT ?",
        (*params, limit),
    )
    return {"total": total, "kinds": kinds, "errors": rows}


# --------------------------------------------------------------------------- data, calendar, database


def data_status(conn: sqlite3.Connection, runtime: Runtime, db_path: Path, now: datetime) -> dict[str, Any]:
    settings = runtime.settings
    db_mode = mode(conn)
    latest = latest_session(conn, settings, now, db_mode)
    ref_now = reference_now(settings, now, db_mode, latest)
    today = ny_date(ref_now)

    # Sessions that have not closed yet (today's is included until its close).
    upcoming = _rows(conn, "SELECT date, open_utc, close_utc FROM calendar WHERE close_utc > ? ORDER BY date LIMIT 6", (iso(ref_now),))
    for session in upcoming:
        close_ny = parse_iso(session["close_utc"]).astimezone(NY)
        session["early_close"] = (close_ny.hour, close_ny.minute) != (16, 0)
    span = _one(conn, "SELECT MIN(date) AS lo, MAX(date) AS hi FROM calendar")
    holidays = []
    if span and span["hi"]:
        known = {r["date"] for r in _rows(conn, "SELECT date FROM calendar WHERE date >= ?", (today.isoformat(),))}
        day = today
        last = min(date.fromisoformat(span["hi"]), today + timedelta(days=45))
        while day <= last:
            if day.weekday() < 5 and day.isoformat() not in known:
                holidays.append(day.isoformat())
            day += timedelta(days=1)

    actions = _rows(
        conn,
        f"SELECT ca_id, symbol, type, ex_date, split_ratio, cash_rate FROM corporate_actions "
        f"WHERE ex_date >= ? AND ex_date <= ? AND symbol IN ({placeholders(len(settings.data_symbols))}) ORDER BY ex_date, symbol",
        ((today - timedelta(days=10)).isoformat(), (today + timedelta(days=30)).isoformat(), *settings.data_symbols),
    )
    tables = ("decisions", "llm_calls", "orders", "fills", "risk_interventions", "errors", "snapshots", "bars", "news")
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    mirror = None
    if settings.mirror.enabled or counts.get("orders"):
        rows = _rows(conn, "SELECT status, COUNT(*) AS n FROM mirror_orders GROUP BY status")
        if settings.mirror.enabled or rows:
            mirror = {
                "enabled": settings.mirror.enabled,
                "strategy": settings.mirror.strategy,
                "counts": {r["status"]: r["n"] for r in rows},
                "recent_failures": _rows(conn, "SELECT trading_date, symbol, side, qty, error FROM mirror_orders WHERE status = 'failed' ORDER BY submitted_at DESC LIMIT 10"),
            }
    return {
        "market": market_data(conn, settings, now),
        "calendar": {"first": span["lo"] if span else None, "last": span["hi"] if span else None, "upcoming": upcoming, "holidays": holidays},
        "corporate_actions": actions,
        "database": {
            "path": str(db_path),
            "size_bytes": file_size(db_path),
            "mode": db_mode,
            "schema_version": schema_version(conn),
            "code_schema_version": SCHEMA_VERSION,
            "rows": counts,
        },
        "mirror": mirror,
    }
