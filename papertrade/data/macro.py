"""Macro series from FRED (free key ``FRED_API_KEY`` in .env).

When a value becomes visible (``available_at``, always midnight UTC, never the observation date):

* daily market series (DGS*, DFII10, T5YIE, BAML*, VIXCLS, DFF): observation date + ``daily_lag_days``
  (FRED publishes day D on the next business morning);
* revised series (those in ``publication_lag_days``: CPI, UNRATE): the ALFRED initial-release date
  + 1 day (the release time of day is unknown). If ALFRED has no vintage dates for the series,
  observation date + ``publication_lag_days`` (conservatively later than the real release).

The builder uses, per observation date, the latest row with ``available_at < cutoff``. Only
initial releases are downloaded, so later revisions never enter the data.

Section items are in the order of ``extras.macro.series`` (highest priority first, the first
ones survive truncation); the 10y-2y spread (computed here) follows the later of its two legs.
"""

from __future__ import annotations

import calendar
import logging
import sqlite3
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Any

from ..config import Secrets, Settings, SnapshotFlags
from ..db import transaction
from ..redact import redact
from ..timeutil import day_start_utc, iso
from .budget import Section
from .http import CachedHttp, FetchError, require_key, unavailable

log = logging.getLogger(__name__)

URL = "https://api.stlouisfed.org/fred/series/observations"
DAY = 86400  # a series is downloaded at most once a day (http_cache ttl)
KEYS = {
    "DFF": "fed_funds_pct", "DGS2": "ust_2y_pct", "DGS10": "ust_10y_pct", "DFII10": "real_10y_pct",
    "T5YIE": "breakeven_5y_pct", "BAMLH0A0HYM2": "hy_spread_pct", "CPIAUCSL": "cpi_yoy_pct",
    "UNRATE": "unemployment_pct", "VIXCLS": "vix",
}  # fmt: skip
Obs = dict[date, float]


# ------------------------------------------------------------------ refresh


def _download(http: CachedHttp, key: str, sid: str, cfg: Any, now: datetime) -> list[tuple[Any, ...]]:
    base = {"series_id": sid, "api_key": key, "file_type": "json", "observation_start": f"{now.year - 2}-01-01"}
    lag = cfg.publication_lag_days.get(sid)
    data = None
    if lag is not None:  # revised series: initial release (output_type=4) with its release date
        try:
            data = http.get_json(URL, params={**base, "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "output_type": 4}, ttl=DAY)
        except FetchError as exc:
            log.warning("macro: no vintages for %s (%s); using a %d day publication lag", sid, redact(str(exc)), lag)
    vintage = data is not None
    if not vintage:
        data = http.get_json(URL, params=base, ttl=DAY)  # its realtime_start is just today: not a release date
    rows = []
    for o in data["observations"]:
        try:
            value = float(o["value"])  # "." means missing
        except ValueError:
            continue
        day, release = o["date"], o.get("realtime_start")
        if vintage and release and release >= day:
            avail = day_start_utc(release, 1)
        else:
            avail = day_start_utc(day, cfg.daily_lag_days if lag is None else lag)
        rows.append((sid, day, value, avail, iso(now)))
    return rows


def refresh(conn: sqlite3.Connection, settings: Settings, secrets: Secrets | None, http: CachedHttp | None, now: datetime) -> None:
    key = require_key(secrets, Secrets.FRED_API_KEY, "macro") if secrets is not None else None
    if key is None or http is None:
        return
    for sid in settings.extras.macro.series:
        try:
            rows = _download(http, key, sid, settings.extras.macro, now)
        except Exception as exc:  # one failing series must not stop the others
            log.warning("macro: %s: %s", sid, redact(f"{type(exc).__name__}: {exc}"))
            continue
        with transaction(conn):
            conn.executemany("INSERT OR IGNORE INTO macro_observations VALUES (?,?,?,?,?)", rows)


# ------------------------------------------------------------------ math


def _months_back(day: date, months: int) -> date:
    y, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    return date(y, m + 1, min(day.day, calendar.monthrange(y, m + 1)[1]))


def _read(conn: sqlite3.Connection, sid: str, cutoff: datetime) -> Obs:
    # SQLite returns the bare columns of the row that has the MAX(): the latest vintage per date.
    rows = conn.execute(
        "SELECT obs_date, value, MAX(available_at) FROM macro_observations "
        "WHERE series_id = ? AND available_at < ? GROUP BY obs_date",
        (sid, iso(cutoff)),
    )
    return {date.fromisoformat(r["obs_date"]): r["value"] for r in rows}


def _yoy(index: Obs) -> Obs:
    return {d: (v / index[p] - 1) * 100 for d, v in index.items() if (p := _months_back(d, 12)) in index and index[p]}


def _summary(obs: Obs) -> dict[str, Any] | None:
    """Latest value and its change over 1 week / 1 month / 3 months (calendar offsets, the
    nearest observation at or before; null when that is more than a week off the target)."""
    if not obs:
        return None
    last = max(obs)
    out: dict[str, Any] = {"value": round(obs[last], 2), "date": last.isoformat()}
    for name, target in (("chg_1w", last - timedelta(days=7)), ("chg_1m", _months_back(last, 1)), ("chg_3m", _months_back(last, 3))):
        before = max((d for d in obs if d <= target), default=None)
        out[name] = round(obs[last] - obs[before], 2) if before and (target - before).days <= 7 else None
    return out


# ------------------------------------------------------------------ builder


def build(
    conn: sqlite3.Connection, settings: Settings, flags: SnapshotFlags, cutoff: datetime,
    symbols: list[str], market_block: Mapping[str, Any], secrets: Secrets | None, http: CachedHttp | None,
) -> Section | dict[str, Any]:  # fmt: skip
    """Reads the database only; ``http`` is used by :func:`refresh`."""
    if secrets is None or require_key(secrets, Secrets.FRED_API_KEY, "macro") is None:
        return unavailable("no FRED_API_KEY")
    items: list[tuple[tuple[str, ...], Any]] = []
    loaded: dict[str, Obs] = {}
    for sid in settings.extras.macro.series:
        obs = _read(conn, sid, cutoff)
        loaded[sid] = _yoy(obs) if sid == "CPIAUCSL" else obs
        items.append(((KEYS.get(sid, sid.lower()),), _summary(loaded[sid]) or unavailable("no data")))
        if sid in ("DGS2", "DGS10") and {"DGS2", "DGS10"} <= loaded.keys():
            spread = {d: loaded["DGS10"][d] - loaded["DGS2"][d] for d in loaded["DGS10"] if d in loaded["DGS2"]}
            items.append((("curve_10y_2y_pct",), _summary(spread) or unavailable("no data")))
    missing = sum(1 for _, v in items if "_status" in v)
    if missing == len(items):
        return unavailable("no data")
    return Section("macro", items, status="partial" if missing else "ok")
