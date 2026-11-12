"""The risk engine. Every strategy's proposal passes through :func:`apply_risk`.

It is a pure function of (proposal, account state, limits): no database, no clock. The
inputs are stored with each decision, so any decision can be replayed exactly. Sums use
``math.fsum`` so the result does not depend on the Python version (the built-in ``sum``
of floats changed in 3.12).

Order of checks:

1. Kill switch / halted: drawdown from the high-water mark at or beyond the limit sends
   the account to cash and halts it. Nothing below applies to a liquidation.
2. Stale-data guard: hold everything.
3. Clean the target: unknown tickers and negative weights go to zero.
4. Per-ticker cap, then gross-exposure cap.
5. Skip trades below the minimum size.
6. Turnover cap: scale all trades down proportionally (then drop any that fell below the
   minimum size). Not applied to an all-cash account if so configured.
7. Cash limit: buys are scaled down if dropping small sells left them unfunded.

A "hold" proposal is treated as a target equal to the account's exact current weights, so
it goes through the same checks (a position that drifted well above the cap is trimmed).
Because of step 5, a position can sit above the per-ticker cap by less than the minimum
trade size. If a hold ends with no trades, the engine did nothing and reports no
interventions.

Weight differences below 1bp of equity are rounding (the snapshot shows weights to 1bp),
not trades: they are dropped without being logged as an intervention.
"""

from __future__ import annotations

from math import fsum

from pydantic import BaseModel, ConfigDict, Field

from .config import RiskConfig
from .strategies.base import Proposal

EPS = 1e-9
ROUNDING_NOISE = 1e-4  # 1bp of equity: below this a weight difference is not a trade

KILL_SWITCH = "kill_switch"
HALTED = "halted"
STALE_DATA = "stale_data"
UNKNOWN_SYMBOL = "unknown_symbol"
NEGATIVE_WEIGHT = "negative_weight"
MAX_WEIGHT = "max_weight"
GROSS_EXPOSURE = "gross_exposure"
MIN_TRADE = "min_trade"
TURNOVER_CAP = "turnover_cap"
CASH_LIMIT = "cash_limit"


class RiskState(BaseModel):
    """What the engine knows about the account and the data. Stored for replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    equity: float
    weights: dict[str, float]  # exact current weights of held positions
    drawdown: float  # fraction below the high-water mark, 0.15 means 15%
    halted: bool = False
    stale_symbols: list[str] = Field(default_factory=list)
    universe: list[str]


class Intervention(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: str
    symbol: str | None = None
    before: float | None = None
    after: float | None = None
    detail: str = ""


class RiskDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    approved_weights: dict[str, float]
    approved_cash_weight: float
    trades: dict[str, float]  # signed weight changes, non-zero only
    turnover: float  # sum of |trades|, as a fraction of equity
    interventions: list[Intervention]
    halt: bool = False  # the kill switch fired on this decision

    @property
    def altered(self) -> bool:
        return bool(self.interventions)

    @property
    def turnover_capped(self) -> bool:
        return any(i.rule == TURNOVER_CAP for i in self.interventions)


def _result(
    current: dict[str, float], trades: dict[str, float], interventions: list[Intervention], halt: bool = False
) -> RiskDecision:
    trades = {s: d for s, d in trades.items() if abs(d) > EPS}
    weights = {s: current.get(s, 0.0) + trades.get(s, 0.0) for s in sorted(set(current) | set(trades))}
    weights = {s: w for s, w in weights.items() if w > EPS}
    return RiskDecision(
        approved_weights=weights,
        approved_cash_weight=1.0 - fsum(weights.values()),
        trades=trades,
        turnover=fsum(abs(d) for d in trades.values()),
        interventions=interventions,
        halt=halt,
    )


def _drop_small(trades: dict[str, float], minimum: float, interventions: list[Intervention], why: str) -> dict[str, float]:
    kept = {}
    for symbol, delta in trades.items():
        if abs(delta) < ROUNDING_NOISE:
            continue
        if abs(delta) < minimum - EPS:
            interventions.append(Intervention(rule=MIN_TRADE, symbol=symbol, before=delta, after=0.0, detail=why))
        else:
            kept[symbol] = delta
    return kept


def apply_risk(proposal: Proposal, state: RiskState, cfg: RiskConfig) -> RiskDecision:
    current = {s: w for s, w in state.weights.items() if w > EPS}
    interventions: list[Intervention] = []

    # 1. Kill switch. Liquidation ignores the turnover cap and the minimum trade size.
    if state.halted or state.drawdown >= cfg.kill_switch_drawdown - EPS:
        fired = not state.halted
        interventions.append(
            Intervention(
                rule=KILL_SWITCH if fired else HALTED,
                before=state.drawdown,
                after=cfg.kill_switch_drawdown,
                detail=(
                    "drawdown reached the kill-switch limit: moving to cash and halting"
                    if fired
                    else "strategy is halted until reset-killswitch is run"
                ),
            )
        )
        return _result(current, {s: -w for s, w in current.items()}, interventions, halt=fired)

    # 2. Stale data: hold.
    if state.stale_symbols:
        interventions.append(
            Intervention(rule=STALE_DATA, detail="latest data is older than expected for: " + ", ".join(sorted(state.stale_symbols)))
        )
        return _result(current, {}, interventions)

    # 3. Clean the target.
    target = dict(current) if proposal.is_hold else dict(proposal.target_weights)
    universe = set(state.universe)
    for symbol in sorted(target):
        weight = target[symbol]
        if symbol not in universe and weight > EPS and not (proposal.is_hold and symbol in current):
            interventions.append(Intervention(rule=UNKNOWN_SYMBOL, symbol=symbol, before=weight, after=0.0))
            target[symbol] = 0.0
        elif weight < 0:
            interventions.append(Intervention(rule=NEGATIVE_WEIGHT, symbol=symbol, before=weight, after=0.0))
            target[symbol] = 0.0

    # 4. Per-ticker cap, then gross exposure.
    for symbol in sorted(target):
        if target[symbol] > cfg.max_weight_per_ticker + EPS:
            interventions.append(
                Intervention(rule=MAX_WEIGHT, symbol=symbol, before=target[symbol], after=cfg.max_weight_per_ticker)
            )
            target[symbol] = cfg.max_weight_per_ticker
    gross = fsum(target.values())
    if gross > cfg.max_gross_exposure + EPS:
        interventions.append(Intervention(rule=GROSS_EXPOSURE, before=gross, after=cfg.max_gross_exposure))
        scale = cfg.max_gross_exposure / gross
        target = {s: w * scale for s, w in target.items()}

    # 5. Trades, minus the ones too small to bother with.
    trades = {s: target.get(s, 0.0) - current.get(s, 0.0) for s in sorted(set(current) | set(target))}
    trades = _drop_small(trades, cfg.min_trade_weight, interventions, "below minimum trade size")

    # 6. Turnover cap.
    turnover = fsum(abs(d) for d in trades.values())
    exempt = cfg.turnover_exempt_when_all_cash and not current
    if turnover > cfg.max_daily_turnover + EPS and not exempt:
        interventions.append(
            Intervention(
                rule=TURNOVER_CAP, before=turnover, after=cfg.max_daily_turnover,
                detail="all trades scaled down proportionally",
            )  # fmt: skip
        )
        scale = cfg.max_daily_turnover / turnover
        trades = {s: d * scale for s, d in trades.items()}
        trades = _drop_small(trades, cfg.min_trade_weight, interventions, "below minimum trade size after turnover scaling")

    # 7. Cash limit: never spend more than the account has.
    for _ in range(len(trades) + 1):
        buys = fsum(d for d in trades.values() if d > 0)
        excess = fsum(current.values()) + fsum(trades.values()) - cfg.max_gross_exposure
        if excess <= EPS or buys <= EPS:
            break
        scale = max(0.0, (buys - excess) / buys)
        interventions.append(
            Intervention(rule=CASH_LIMIT, before=buys, after=buys * scale, detail="buys scaled down to available cash")
        )
        trades = {s: (d * scale if d > 0 else d) for s, d in trades.items()}
        trades = _drop_small(trades, cfg.min_trade_weight, interventions, "below minimum trade size after cash scaling")

    if proposal.is_hold and not trades:
        interventions = []  # e.g. a position a few bp over the cap: nothing was done about it
    return _result(current, trades, interventions)
