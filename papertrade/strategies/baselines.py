"""Baseline strategies. All are pure functions of the snapshot.

"Rebalanced weekly" means: a new target is chosen on the first decision of each ISO week
(which handles Monday holidays and missed runs). If the risk engine's turnover cap cut the
rebalance short, the same target is proposed again on the following days until it goes
through. On every other day the strategy holds.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from ..config import BuyHoldParams, EqualWeightParams, MomentumParams, RandomParams
from ..features import Snapshot
from .base import Proposal, Strategy

Action = Literal["new_target", "catch_up", "hold"]


def rebalance_action(snapshot: Snapshot, rebalance: Literal["never", "daily", "weekly"]) -> Action:
    last = snapshot.last_decision
    if last is None or not snapshot.portfolio.weights:
        return "new_target"  # first decision, or an all-cash account that should be invested
    if rebalance == "daily":
        return "new_target"
    if rebalance == "weekly" and snapshot.trading_date.isocalendar()[:2] != last.trading_date.isocalendar()[:2]:
        return "new_target"
    if last.turnover_capped:
        return "catch_up"
    return "hold"


def _continue_or_hold(snapshot: Snapshot, action: Action) -> Proposal:
    assert snapshot.last_decision is not None
    if action == "catch_up":
        return Proposal.from_weights(snapshot.last_decision.target_weights, note="catch-up after turnover cap")
    return Proposal.hold(snapshot.portfolio)


def _tradable(snapshot: Snapshot) -> list[str]:
    """Universe symbols that have price data in this snapshot."""
    return [s for s in snapshot.universe if snapshot.tickers[s].last_close is not None]


class BuyHold(Strategy):
    type = "buy_hold"
    params: BuyHoldParams

    def decide(self, snapshot: Snapshot) -> Proposal:
        action = rebalance_action(snapshot, "never")
        if action != "new_target":
            return _continue_or_hold(snapshot, action)
        return Proposal.from_weights({self.params.symbol: 1.0}, note="buy and hold")


class EqualWeight(Strategy):
    type = "equal_weight"
    params: EqualWeightParams

    def decide(self, snapshot: Snapshot) -> Proposal:
        action = rebalance_action(snapshot, self.params.rebalance)
        if action != "new_target":
            return _continue_or_hold(snapshot, action)
        symbols = _tradable(snapshot)
        if not symbols:
            return Proposal.hold(snapshot.portfolio, note="no price data")
        weight = 1.0 / len(snapshot.universe)
        return Proposal.from_weights({s: weight for s in symbols}, note="equal-weight rebalance")


class Momentum(Strategy):
    type = "momentum"
    params: MomentumParams

    def decide(self, snapshot: Snapshot) -> Proposal:
        action = rebalance_action(snapshot, self.params.rebalance)
        if action != "new_target":
            return _continue_or_hold(snapshot, action)
        field = f"ret_{self.params.lookback_days}d_pct"
        ranked = sorted(
            ((getattr(snapshot.tickers[s], field), s) for s in _tradable(snapshot)
             if getattr(snapshot.tickers[s], field) is not None),
            key=lambda pair: (-pair[0], pair[1]),  # best return first, ties by symbol
        )  # fmt: skip
        winners = [symbol for _, symbol in ranked[: self.params.top_n]]
        if not winners:
            return Proposal.hold(snapshot.portfolio, note="no return data")
        weight = 1.0 / self.params.top_n
        return Proposal.from_weights({s: weight for s in winners}, note=f"top {self.params.top_n} by {field}")


class RandomSeedParams(BaseModel):
    seed: int
    fraction: float
    alpha: float
    full_first_step: bool


class RandomAgent(Strategy):
    """Samples target weights from a Dirichlet over universe + cash and moves a fraction of
    the way there. The draw depends only on (seed, trading date), so it can be replayed."""

    type = "random"
    params: RandomSeedParams

    def decide(self, snapshot: Snapshot) -> Proposal:
        symbols = snapshot.universe
        rng = np.random.default_rng([self.params.seed, snapshot.trading_date.toordinal()])
        sample = rng.dirichlet([self.params.alpha] * (len(symbols) + 1))  # last slot is cash
        current = np.array([snapshot.portfolio.weights.get(s, 0.0) for s in symbols])
        all_cash = not snapshot.portfolio.weights
        step = 1.0 if (all_cash and self.params.full_first_step) else self.params.fraction
        target = current + step * (sample[:-1] - current)
        return Proposal.from_weights(
            {s: max(float(w), 0.0) for s, w in zip(symbols, target, strict=True)},
            note=f"random seed {self.params.seed}, step {step:g}",
        )


def random_instances(name: str, params: RandomParams) -> list[tuple[str, RandomSeedParams]]:
    return [
        (
            f"{name}_s{seed}",
            RandomSeedParams(seed=seed, fraction=params.fraction, alpha=params.alpha, full_first_step=params.full_first_step),
        )
        for seed in params.seed_list
    ]
