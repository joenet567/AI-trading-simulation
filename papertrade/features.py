"""Feature builder: turns stored market data into a compact, hashable snapshot.

No lookahead is enforced here, at the point where data is read:

* bars are selected with ``available_at < data_cutoff`` (a daily bar becomes available at
  its session close, not at its midnight timestamp);
* news needs both ``created_at`` and ``updated_at`` strictly before ``data_cutoff``.

``data_cutoff`` equals the decision time, or the same New York wall-clock time N trading
days earlier when the ``data_delay_days`` ablation flag is set. The snapshot holds summary
features only, never raw price series.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from math import fsum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer

from .config import CostConfig, FeatureConfig, RiskConfig, Settings, SnapshotFlags
from .data.ingest import DAILY
from .data.market_calendar import CalendarError, previous_session
from .db import placeholders
from .timeutil import NY, floor_seconds, iso, parse_iso, utcnow

SNAPSHOT_SCHEMA_VERSION = 1
TRADING_DAYS_PER_YEAR = 252

RETURN_WINDOWS = (1, 5, 20, 60)
SMA_WINDOWS = (20, 50, 200)
VOL_WINDOW = 20
VOLUME_WINDOW = 20


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Headline(_Frozen):
    title: str
    source: str
    time: datetime


class TickerFeatures(_Frozen):
    """Per-ticker summary. Percentages are in percent units (1.5 means 1.5%)."""

    symbol: str
    bar_date: date | None = None  # session of the newest bar used; None if no data
    last_close: float | None = None  # unadjusted close of ``bar_date``
    ret_1d_pct: float | None = None
    ret_5d_pct: float | None = None
    ret_20d_pct: float | None = None
    ret_60d_pct: float | None = None
    vol_20d_ann_pct: float | None = None  # stdev of 20 daily log returns, annualised
    dist_sma20_pct: float | None = None  # close vs simple moving average
    dist_sma50_pct: float | None = None
    dist_sma200_pct: float | None = None
    volume_vs_avg20: float | None = None  # newest volume / mean of the 20 sessions before it
    headlines: list[Headline] | None = None  # None when news is switched off


class PortfolioState(_Frozen):
    cash: float
    equity: float
    weights: dict[str, float]  # held positions only
    cash_weight: float
    pnl_since_start: float
    pnl_since_start_pct: float
    drawdown_from_peak_pct: float  # 0 at the peak, 5.0 means 5% below it


class Constraints(_Frozen):
    """The limits the risk engine will enforce, stated as facts. Sourced from config, so a
    prompt that refers to them can never drift from what the code actually does."""

    long_only: bool = True
    max_gross_exposure: float
    max_weight_per_ticker: float
    max_daily_turnover: float
    min_trade_weight: float
    kill_switch_drawdown: float
    cost_bps_per_trade: float  # half-spread + slippage, charged on each buy and each sell

    @classmethod
    def from_config(cls, risk: RiskConfig, costs: CostConfig) -> Constraints:
        return cls(
            max_gross_exposure=risk.max_gross_exposure,
            max_weight_per_ticker=risk.max_weight_per_ticker,
            max_daily_turnover=risk.max_daily_turnover,
            min_trade_weight=risk.min_trade_weight,
            kill_switch_drawdown=risk.kill_switch_drawdown,
            cost_bps_per_trade=costs.price_impact_bps,
        )


class LastDecision(_Frozen):
    """What this strategy proposed last time and whether the turnover cap cut it short.

    Deterministic baselines need it (weekly rebalancers keep working towards a target the
    cap truncated). Whether an LLM sees it is decided when the prompt is rendered.
    """

    trading_date: date
    target_weights: dict[str, float]
    cash_weight: float
    turnover_capped: bool = False
    interventions: list[str] = Field(default_factory=list)


class Snapshot(_Frozen):
    schema_version: int = SNAPSHOT_SCHEMA_VERSION
    trading_date: date  # the session this decision is for
    decision_time: datetime  # T, UTC
    data_cutoff: datetime  # only data strictly before this instant was used
    flags: SnapshotFlags
    universe: list[str]
    market: TickerFeatures
    tickers: dict[str, TickerFeatures]
    portfolio: PortfolioState
    constraints: Constraints
    last_decision: LastDecision | None = None
    # Optional data modules: {section: {"_status": "ok"|"unavailable"|"partial", ...compact data}}.
    # Left out of the JSON when None, so snapshots without extras hash exactly as before.
    extras: dict[str, Any] | None = None

    @model_serializer(mode="wrap")
    def _omit_empty_extras(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if data.get("extras") is None:
            data.pop("extras", None)
        return data

    def canonical_json(self) -> str:
        """Deterministic JSON: sorted keys, no whitespace. This exact string is hashed and stored."""
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- portfolio


def portfolio_state(
    cash: float,
    position_values: Mapping[str, float],
    initial_cash: float,
    hwm_equity: float,
) -> PortfolioState:
    """Summarise an account. Weights are rounded to 1bp and always sum to 1 with cash."""
    equity = cash + fsum(position_values.values())
    weights = (
        {s: round(v / equity, 4) for s, v in sorted(position_values.items()) if abs(v) > 1e-9}
        if equity > 0
        else {}
    )
    overshoot = round(fsum(weights.values()) - 1.0, 4)
    if overshoot > 0:
        # Rounding a fully invested account can push the total past 1 (and cash below 0).
        # Take the excess off the largest position so the displayed weights stay consistent.
        largest = max(weights, key=lambda s: (weights[s], s))
        weights[largest] = round(weights[largest] - overshoot, 4)
    peak = max(hwm_equity, equity)
    return PortfolioState(
        cash=round(cash, 2),
        equity=round(equity, 2),
        weights=weights,
        cash_weight=max(round(1.0 - fsum(weights.values()), 4), 0.0),
        pnl_since_start=round(equity - initial_cash, 2),
        pnl_since_start_pct=round((equity / initial_cash - 1.0) * 100, 2),
        drawdown_from_peak_pct=round((1.0 - equity / peak) * 100, 2) if peak > 0 else 0.0,
    )


def all_cash_portfolio(cash: float) -> PortfolioState:
    return portfolio_state(cash, {}, cash, cash)


# --------------------------------------------------------------------------- market features


def _round(value: float | None, digits: int) -> float | None:
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits)


def compute_price_features(closes: np.ndarray, volumes: np.ndarray) -> dict[str, float | None]:
    """Features from adjusted closes and volumes, oldest first. Missing history gives None."""
    n = len(closes)
    out: dict[str, float | None] = {}
    last = closes[-1] if n else None

    for window in RETURN_WINDOWS:
        value = None
        if n > window and closes[-1 - window] > 0:
            value = (last / closes[-1 - window] - 1.0) * 100
        out[f"ret_{window}d_pct"] = _round(value, 2)

    vol = None
    if n > VOL_WINDOW and np.all(closes[-(VOL_WINDOW + 1):] > 0):
        log_returns = np.diff(np.log(closes[-(VOL_WINDOW + 1):]))
        vol = float(np.std(log_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100)
    out[f"vol_{VOL_WINDOW}d_ann_pct"] = _round(vol, 2)

    for window in SMA_WINDOWS:
        value = None
        if n >= window:
            sma = float(np.mean(closes[-window:]))
            if sma > 0:
                value = (last / sma - 1.0) * 100
        out[f"dist_sma{window}_pct"] = _round(value, 2)

    ratio = None
    if n > VOLUME_WINDOW:
        average = float(np.mean(volumes[-(VOLUME_WINDOW + 1):-1]))
        if average > 0:
            ratio = volumes[-1] / average
    out[f"volume_vs_avg{VOLUME_WINDOW}"] = _round(ratio, 2)
    return out


def clean_headline(text: str, max_chars: int) -> str:
    """Collapse whitespace, drop control characters, truncate. Headlines are untrusted text."""
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _headlines(
    conn: sqlite3.Connection, symbol: str, cutoff: datetime, cfg: FeatureConfig
) -> list[Headline]:
    if cfg.max_headlines == 0:
        return []
    cutoff_iso = iso(cutoff)
    rows = conn.execute(
        """
        SELECT n.headline, n.source, n.created_at
        FROM news n JOIN news_symbols s ON s.news_id = n.id
        WHERE s.symbol = ?
          AND n.created_at < ? AND n.updated_at < ?
          AND n.created_at >= ?
        ORDER BY n.created_at DESC, n.id DESC
        LIMIT ?
        """,
        (symbol, cutoff_iso, cutoff_iso, iso(cutoff - timedelta(hours=cfg.news_lookback_hours)), cfg.max_headlines),
    ).fetchall()
    return [
        Headline(
            title=clean_headline(row["headline"], cfg.headline_max_chars),
            source=row["source"] or "",
            time=parse_iso(row["created_at"]),
        )
        for row in rows
    ]


def build_market_block(
    conn: sqlite3.Connection,
    symbols: list[str],
    cutoff: datetime,
    cfg: FeatureConfig,
    include_news: bool,
) -> dict[str, TickerFeatures]:
    """Features for each symbol using only data available strictly before ``cutoff``.

    Depends only on the database and its arguments, so one block can be shared by every
    strategy that decides at the same time with the same flags.
    """
    cutoff_iso = iso(cutoff)
    marks = placeholders(len(symbols))
    history = max(*RETURN_WINDOWS, *SMA_WINDOWS, VOL_WINDOW, VOLUME_WINDOW) + 1

    adjusted: dict[str, list[tuple[str, float, float]]] = {s: [] for s in symbols}
    for row in conn.execute(
        f"SELECT symbol, session_date, close, volume FROM bars "
        f"WHERE timeframe = ? AND adjustment = 'all' AND available_at < ? AND symbol IN ({marks}) "
        f"ORDER BY symbol, session_date",
        (DAILY, cutoff_iso, *symbols),
    ):
        adjusted[row["symbol"]].append((row["session_date"], row["close"], row["volume"]))

    raw_close: dict[tuple[str, str], float] = {}
    for row in conn.execute(
        f"SELECT symbol, session_date, close FROM bars "
        f"WHERE timeframe = ? AND adjustment = 'raw' AND available_at < ? AND symbol IN ({marks})",
        (DAILY, cutoff_iso, *symbols),
    ):
        raw_close[(row["symbol"], row["session_date"])] = row["close"]

    block: dict[str, TickerFeatures] = {}
    for symbol in symbols:
        series = adjusted[symbol][-history:]
        headlines = _headlines(conn, symbol, cutoff, cfg) if include_news else None
        if not series:
            block[symbol] = TickerFeatures(symbol=symbol, headlines=headlines)
            continue
        bar_date = series[-1][0]
        closes = np.array([c for _, c, _ in series], dtype=float)
        volumes = np.array([v for _, _, v in series], dtype=float)
        block[symbol] = TickerFeatures(
            symbol=symbol,
            bar_date=date.fromisoformat(bar_date),
            last_close=_round(raw_close.get((symbol, bar_date), closes[-1]), 4),
            headlines=headlines,
            **compute_price_features(closes, volumes),
        )
    return block


# --------------------------------------------------------------------------- snapshot


def data_cutoff_for(
    conn: sqlite3.Connection, trading_date: date, decision_time: datetime, data_delay_days: int
) -> datetime:
    """The instant before which data may be used.

    With a delay of N, this is the decision's New York wall-clock time on the session N
    trading days before ``trading_date``.
    """
    decision_time = floor_seconds(decision_time)
    if data_delay_days == 0:
        return decision_time
    earlier = previous_session(conn, trading_date, data_delay_days)
    if earlier is None:
        raise CalendarError(
            f"calendar has no session {data_delay_days} trading days before {trading_date}"
        )
    wall_clock = decision_time.astimezone(NY).time()
    return datetime.combine(earlier.date, wall_clock, tzinfo=NY).astimezone(UTC)


def build_snapshot(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    trading_date: date,
    decision_time: datetime,
    portfolio: PortfolioState,
    flags: SnapshotFlags | None = None,
    risk: RiskConfig | None = None,
    last_decision: LastDecision | None = None,
    market_block: Mapping[str, TickerFeatures] | None = None,
    extras: dict[str, Any] | None = None,
) -> Snapshot:
    """Build the snapshot a strategy decides on at ``decision_time`` for ``trading_date``.

    ``market_block`` may be passed to reuse features already built for the same cutoff and
    news flag; it must come from :func:`build_market_block`. ``extras`` comes from
    :func:`papertrade.data.extras.build_extras` (built for the same cutoff) or is None.
    """
    flags = flags or SnapshotFlags()
    decision_time = floor_seconds(decision_time)
    cutoff = data_cutoff_for(conn, trading_date, decision_time, flags.data_delay_days)
    if cutoff > decision_time:
        raise ValueError("data cutoff is after the decision time; refusing to build a snapshot")

    if market_block is None:
        market_block = build_market_block(
            conn, settings.data_symbols, cutoff, settings.features, flags.include_news
        )
    return Snapshot(
        trading_date=trading_date,
        decision_time=decision_time,
        data_cutoff=cutoff,
        flags=flags,
        universe=list(settings.universe),
        market=market_block[settings.market_symbol],
        tickers={symbol: market_block[symbol] for symbol in settings.universe},
        portfolio=portfolio,
        constraints=Constraints.from_config(risk or settings.risk, settings.costs),
        last_decision=last_decision,
        extras=extras,
    )


def store_snapshot(conn: sqlite3.Connection, snapshot: Snapshot, now: datetime | None = None) -> str:
    """Store the canonical JSON keyed by its SHA-256. Identical snapshots share one row."""
    payload = snapshot.canonical_json()
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    conn.execute(
        "INSERT OR IGNORE INTO snapshots (hash, trading_date, decision_time, json, created_at) VALUES (?, ?, ?, ?, ?)",
        (digest, snapshot.trading_date.isoformat(), iso(snapshot.decision_time), payload, iso(now or utcnow())),
    )
    return digest


def load_snapshot(conn: sqlite3.Connection, digest: str) -> Snapshot:
    """Load a stored snapshot and verify it still hashes to its key."""
    row = conn.execute("SELECT json FROM snapshots WHERE hash = ?", (digest,)).fetchone()
    if row is None:
        raise KeyError(f"no snapshot with hash {digest}")
    actual = hashlib.sha256(row["json"].encode("utf-8")).hexdigest()
    if actual != digest:
        raise ValueError(f"snapshot {digest} is corrupted: content hashes to {actual}")
    return Snapshot.model_validate_json(row["json"])
