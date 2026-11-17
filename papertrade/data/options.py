"""Options and sentiment (flag ``include_options_sentiment``, section ``options_sentiment``).

Decisions on when a datum becomes visible (the builder reads only rows with ``available_at < data_cutoff``):

* O1 option chains are LIVE ONLY. A chain cannot be rebuilt for a past date, so the live refresher
  stores one daily snapshot per symbol (``options_daily``, unique per symbol and New York date,
  skipped when present) with ``available_at = fetched_at`` = the capture time. In a dry run or
  backtest (``meta.mode = 'dry_run'``) no chain is fetched at all (it would be post-decision
  information for a past date): chain-derived fields are ``unavailable`` ("live-only").
* O2 the chain is captured by the MARK job only (16:15 New York, after the close: fresh quotes); the
  decide job does not fetch chains (a 09:00 chain would be stale pre-market data). So decide on day D
  reads the chain captured at mark on D-1. A row older than ``max_age_days`` (New York calendar days,
  default 3: a Monday decide accepts Friday's close) is stale and reported as unavailable; a holiday
  weekend (4 days) can still go stale.
* O3 the IV percentile is computed against our own stored ATM IV history only (rows with
  ``snap_date`` before the shown row, ``available_at < cutoff``); null until ``min_history_days``.
* O4 VIX (FRED ``VIXCLS``) and VIX/VIX3M (``VXVCLS``) use the macro module's table and reader, so
  they are point in time and may be present in a dry run. The market put/call ratio is SPY's chain
  only: a proxy, since free total put/call history is unavailable.

Section items, highest priority first: market (vix, vix_vix3m, spy_put_call); per ticker ``iv``
(atm_iv_pct, iv_pctile, iv_history_days); per ticker ``skew_25d`` (IV put - IV call, vol points);
per ticker ``pc`` (put/call volume and open interest, expiries within ``max_dte``).
"""

from __future__ import annotations

import importlib.util
import logging
import math
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol, TypeVar

from ..config import OptionsConfig, Secrets, Settings, SnapshotFlags
from ..db import transaction
from ..redact import redact
from ..timeutil import iso, ny_date, utcnow
from . import calendar, http as http_mod, macro
from .budget import Section
from .http import CachedHttp, require_key, unavailable
from .ratelimit import RateLimiter

log = logging.getLogger(__name__)

VIX_SERIES = {"VIXCLS": "vix", "VXVCLS": "vix3m"}
LIVE_ONLY = "live-only: no stored chain"
TARGET_DELTA = 0.25
T = TypeVar("T")


# ------------------------------------------------------------------ source


@dataclass(frozen=True)
class Contract:
    strike: float
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    iv: float | None = None  # decimal (0.25 = 25%)
    volume: float | None = None
    open_interest: float | None = None


@dataclass(frozen=True)
class ExpiryChain:
    expiry: str  # ISO date
    dte: int
    calls: list[Contract] = field(default_factory=list)
    puts: list[Contract] = field(default_factory=list)


@dataclass(frozen=True)
class OptionsChain:
    symbol: str
    spot: float
    as_of: datetime  # when the chain was captured
    expiries: list[ExpiryChain]


class OptionsSource(Protocol):
    def chain(self, symbol: str) -> OptionsChain:
        """The current chain (expiries within ``max_dte``). Raises on failure."""


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


class YFinanceSource:
    """yfinance (free, unofficial). It does its own HTTP, so it bypasses CachedHttp: calls are
    rate limited and retried here, and nothing is cached (``options_daily`` is the cache)."""

    def __init__(
        self, cfg: OptionsConfig, retries: int = 2, backoff: float = 2.0,
        sleep: Callable[[float], None] = time.sleep, limiter: RateLimiter | None = None,
    ) -> None:  # fmt: skip
        self.cfg, self.retries, self.backoff, self._sleep = cfg, retries, backoff, sleep
        self.limiter = limiter or RateLimiter(1, 1.0 / cfg.calls_per_second)

    def _call(self, fn: Callable[[], T]) -> T:
        for attempt in range(self.retries + 1):
            self.limiter.acquire()
            try:
                return fn()
            except Exception as exc:
                if attempt == self.retries:
                    raise
                log.warning("yfinance: %s, retrying", redact(f"{type(exc).__name__}: {exc}"))
                self._sleep(self.backoff * 2**attempt)
        raise AssertionError("unreachable")

    @staticmethod
    def _contracts(frame: Any) -> list[Contract]:
        return [
            Contract(float(r["strike"]), _num(r.get("bid")), _num(r.get("ask")), _num(r.get("lastPrice")),
                     _num(r.get("impliedVolatility")), _num(r.get("volume")), _num(r.get("openInterest")))
            for r in frame.to_dict("records")
        ]  # fmt: skip

    def chain(self, symbol: str) -> OptionsChain:
        import yfinance as yf  # lazy: the package works (and tests run) without it

        ticker = yf.Ticker(symbol)
        spot = float(self._call(lambda: ticker.fast_info["last_price"]))
        today = ny_date(utcnow())
        expiries = []
        for expiry in self._call(lambda: ticker.options):  # ascending
            dte = (date.fromisoformat(expiry) - today).days
            if dte > self.cfg.max_dte:
                break
            if dte >= 0:
                oc = self._call(lambda: ticker.option_chain(expiry))
                expiries.append(ExpiryChain(expiry, dte, self._contracts(oc.calls), self._contracts(oc.puts)))
        return OptionsChain(symbol, spot, utcnow(), expiries)


def _default_source(cfg: OptionsConfig) -> OptionsSource | None:
    if importlib.util.find_spec("yfinance") is None:
        if ("options_sentiment", "yfinance") not in http_mod._warned:
            http_mod._warned.add(("options_sentiment", "yfinance"))
            log.warning("options_sentiment is disabled: yfinance not installed (pip install -e .[options])")
        return None
    return YFinanceSource(cfg)


# ------------------------------------------------------------------ math


def delta(is_call: bool, spot: float, strike: float, iv: float, years: float, rate: float) -> float:
    """Black-Scholes delta (no dividends)."""
    d1 = (math.log(spot / strike) + (rate + iv * iv / 2) * years) / (iv * math.sqrt(years))
    call = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return call if is_call else call - 1


def _near_25d(contracts: list[Contract], is_call: bool, spot: float, years: float, rate: float) -> Contract | None:
    valid = [c for c in contracts if c.iv and c.iv > 0 and c.strike > 0]
    return min(
        valid, key=lambda c: abs(abs(delta(is_call, spot, c.strike, c.iv, years, rate)) - TARGET_DELTA), default=None
    )


def _atm_iv(expiry: ExpiryChain, spot: float) -> float | None:
    for strike in sorted({c.strike for c in expiry.calls + expiry.puts}, key=lambda k: (abs(k - spot), k)):
        ivs = [c.iv for c in expiry.calls + expiry.puts if c.strike == strike and c.iv and c.iv > 0]
        if ivs:
            return sum(ivs) / len(ivs)
    return None


def analyze(chain: OptionsChain, cfg: OptionsConfig) -> dict[str, Any] | None:
    """The ``options_daily`` fields for one chain, or None when no expiry is far enough out."""
    usable = [e for e in chain.expiries if e.dte >= cfg.min_dte and e.dte > 0]
    if not usable or not chain.spot or chain.spot <= 0:
        return None
    near = min(usable, key=lambda e: e.dte)
    years = near.dte / 365
    put = _near_25d(near.puts, False, chain.spot, years, cfg.risk_free_rate)
    call = _near_25d(near.calls, True, chain.spot, years, cfg.risk_free_rate)
    atm = _atm_iv(near, chain.spot)
    within = [e for e in chain.expiries if e.dte <= cfg.max_dte]
    total = lambda side, attr: sum(getattr(c, attr) or 0 for e in within for c in getattr(e, side))  # noqa: E731
    cv, pv, coi, poi = (total("calls", "volume"), total("puts", "volume"), total("calls", "open_interest"), total("puts", "open_interest"))
    return {
        "expiry": near.expiry, "dte": near.dte, "spot": chain.spot,
        "atm_iv": None if atm is None else round(atm, 5),
        "skew_25d": None if put is None or call is None else round((put.iv - call.iv) * 100, 2),  # type: ignore[operator]
        "pc_vol": round(pv / cv, 3) if cv else None, "pc_oi": round(poi / coi, 3) if coi else None,
        "call_vol": cv, "put_vol": pv, "call_oi": coi, "put_oi": poi,
    }  # fmt: skip


# ------------------------------------------------------------------ refresh


def _refresh_vix(conn: sqlite3.Connection, settings: Settings, secrets: Secrets | None, http: CachedHttp | None, now: datetime) -> None:
    key = require_key(secrets, Secrets.FRED_API_KEY, "options_sentiment") if secrets is not None else None
    if key is None or http is None:
        return
    for sid in VIX_SERIES:  # point in time (available_at per observation), so also fine in a dry run
        try:
            rows = macro._download(http, key, sid, settings.extras.macro, now)
        except Exception as exc:
            log.warning("options_sentiment: %s: %s", sid, redact(f"{type(exc).__name__}: {exc}"))
            continue
        with transaction(conn):
            conn.executemany("INSERT OR IGNORE INTO macro_observations VALUES (?,?,?,?,?)", rows)


def refresh(
    conn: sqlite3.Connection, settings: Settings, secrets: Secrets | None, http: CachedHttp | None, now: datetime,
    source: OptionsSource | None = None, job: str | None = None,
) -> None:  # fmt: skip
    cfg = settings.extras.options
    _refresh_vix(conn, settings, secrets, http, now)
    if job == "decide" or calendar._is_dry_run(conn):  # O2: chains only at mark; O1: never in a dry run
        return
    source = source or _default_source(cfg)
    if source is None:
        return
    snap = ny_date(now).isoformat()
    done = {r["symbol"] for r in conn.execute("SELECT symbol FROM options_daily WHERE snap_date = ?", (snap,))}
    for symbol in dict.fromkeys([*settings.data_symbols, "SPY"]):  # SPY: the market put/call proxy
        if symbol in done:
            continue
        try:
            chain = source.chain(symbol)
            fields = analyze(chain, cfg)
            if fields is None:
                log.warning("options_sentiment: %s has no expiry with dte >= %d", symbol, cfg.min_dte)
                continue
        except Exception as exc:  # one failing ticker must not stop the others
            log.warning("options_sentiment: %s: %s", symbol, redact(f"{type(exc).__name__}: {exc}"))
            continue
        at = iso(chain.as_of)
        with transaction(conn):
            conn.execute(
                "INSERT OR IGNORE INTO options_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (symbol, snap, fields["expiry"], fields["dte"], fields["spot"], fields["atm_iv"], fields["skew_25d"],
                 fields["pc_vol"], fields["pc_oi"], fields["call_vol"], fields["put_vol"], fields["call_oi"], fields["put_oi"], at, at),
            )  # fmt: skip


# ------------------------------------------------------------------ builder


def _stored(conn: sqlite3.Connection, symbol: str, cutoff: datetime, cfg: OptionsConfig) -> sqlite3.Row | str:
    """The newest visible snapshot, or the reason it cannot be used."""
    row = conn.execute(
        "SELECT * FROM options_daily WHERE symbol = ? AND available_at < ? ORDER BY snap_date DESC LIMIT 1", (symbol, iso(cutoff))
    ).fetchone()
    if row is None:
        return LIVE_ONLY
    if (ny_date(cutoff) - date.fromisoformat(row["snap_date"])).days > cfg.max_age_days:
        return "live-only: stale chain"
    return row


def _percentile(conn: sqlite3.Connection, row: sqlite3.Row, cutoff: datetime, cfg: OptionsConfig) -> tuple[float | None, int]:
    hist = [
        r[0] for r in conn.execute(
            "SELECT atm_iv FROM options_daily WHERE symbol = ? AND snap_date < ? AND available_at < ? AND atm_iv IS NOT NULL "
            "ORDER BY snap_date DESC LIMIT ?", (row["symbol"], row["snap_date"], iso(cutoff), cfg.history_days),
        )
    ]  # fmt: skip
    if len(hist) < cfg.min_history_days or row["atm_iv"] is None:
        return None, len(hist)
    return round(100 * sum(v <= row["atm_iv"] for v in hist) / len(hist), 1), len(hist)


def _market(conn: sqlite3.Connection, cutoff: datetime, secrets: Secrets | None) -> tuple[Any, Any]:
    if secrets is None or require_key(secrets, Secrets.FRED_API_KEY, "options_sentiment") is None:
        return unavailable("no FRED_API_KEY"), unavailable("no FRED_API_KEY")
    vix, vix3m = (macro._read(conn, sid, cutoff) for sid in VIX_SERIES)
    level = {"value": round(vix[max(vix)], 2), "date": max(vix).isoformat()} if vix else unavailable("no data")
    common = max(vix.keys() & vix3m.keys(), default=None)
    term = {"ratio": round(vix[common] / vix3m[common], 3), "date": common.isoformat()} if common and vix3m[common] else unavailable("no data")
    return level, term


def build(
    conn: sqlite3.Connection, settings: Settings, flags: SnapshotFlags, cutoff: datetime,
    symbols: list[str], market_block: Mapping[str, Any], secrets: Secrets | None, http: CachedHttp | None,
) -> Section | dict[str, Any]:  # fmt: skip
    """Reads the database only; ``http`` and the chain source are used by :func:`refresh`."""
    cfg = settings.extras.options
    vix, term = _market(conn, cutoff, secrets)
    spy = _stored(conn, "SPY", cutoff, cfg)
    spy_pc = (
        unavailable(spy) if isinstance(spy, str)
        else {"pc_vol": spy["pc_vol"], "pc_oi": spy["pc_oi"], "date": spy["snap_date"]}  # SPY-only proxy for the market
    )
    items: list[tuple[tuple[str, ...], Any]] = [(("market", "vix"), vix), (("market", "vix_vix3m"), term), (("market", "spy_put_call"), spy_pc)]
    iv, skew, pc = [], [], []
    for symbol in symbols:
        row = _stored(conn, symbol, cutoff, cfg)
        if isinstance(row, str):
            iv.append((("tickers", symbol, "iv"), unavailable(row)))
            continue
        pctile, days = _percentile(conn, row, cutoff, cfg)
        atm = row["atm_iv"]
        iv.append((("tickers", symbol, "iv"), {"atm_iv_pct": None if atm is None else round(atm * 100, 1), "iv_pctile": pctile, "iv_history_days": days}))
        skew.append((("tickers", symbol, "skew_25d"), row["skew_25d"]))
        pc.append((("tickers", symbol, "pc"), {"vol": row["pc_vol"], "oi": row["pc_oi"]}))
    items += [*iv, *skew, *pc]
    flagged = sum(1 for _, v in items if isinstance(v, dict) and v.get("_status") == "unavailable")
    if flagged == len(items):
        return unavailable("no data")
    return Section("options_sentiment", items, status="partial" if flagged else "ok", meta={"live_only": True})
