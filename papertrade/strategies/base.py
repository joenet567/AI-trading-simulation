"""The strategy interface: ``decide(snapshot) -> Proposal``.

A strategy sees only the snapshot. It never touches the database, the ledger or the
network (LLM strategies call their provider, nothing else), and it is not told what the
risk engine did beyond what the snapshot states. That keeps every decision replayable from
its stored snapshot.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from math import fsum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_validator

from ..config import RiskConfig, SnapshotFlags
from ..features import PortfolioState, Snapshot

SUM_TOLERANCE = 1e-6


class ProposalError(ValueError):
    """A proposal is malformed. The pipeline holds current positions and logs the failure."""


class Proposal(BaseModel):
    """Target weights per ticker plus cash, summing to 1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_weights: dict[str, float]
    cash_weight: float
    # True means "keep exactly what I hold". The risk engine then uses the account's exact
    # current weights as the target, so rounding in the snapshot cannot cause trades.
    is_hold: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> Proposal:
        values = [*self.target_weights.values(), self.cash_weight]
        if any(math.isnan(v) or math.isinf(v) for v in values):
            raise ValueError("weights must be finite numbers")
        for symbol, weight in self.target_weights.items():
            if not 0.0 <= weight <= 1.0:
                raise ValueError(f"weight for {symbol} must be between 0 and 1, got {weight}")
        if not 0.0 <= self.cash_weight <= 1.0:
            raise ValueError(f"cash_weight must be between 0 and 1, got {self.cash_weight}")
        total = fsum(values)
        if abs(total - 1.0) > SUM_TOLERANCE:
            raise ValueError(f"weights plus cash must sum to 1, got {total:.6f}")
        return self

    @classmethod
    def from_weights(cls, weights: Mapping[str, float], note: str = "") -> Proposal:
        """Build from ticker weights; whatever is left over is cash."""
        cleaned = {s: round(float(w), 6) for s, w in weights.items() if float(w) > 5e-7}
        cash = round(1.0 - fsum(cleaned.values()), 6)
        if -1e-5 < cash < 0:  # rounding only; a real overshoot fails validation below
            cash = 0.0
            scale = 1.0 / fsum(cleaned.values())
            cleaned = {s: w * scale for s, w in cleaned.items()}
        return cls(target_weights=cleaned, cash_weight=cash, note=note)

    @classmethod
    def hold(cls, portfolio: PortfolioState, note: str = "hold") -> Proposal:
        """Keep current positions. Never fails: it is the fallback when anything goes wrong.

        The weights recorded here are the snapshot's rounded ones, for the log only; the
        risk engine uses the account's exact weights when ``is_hold`` is set.
        """
        weights = {s: min(max(float(w), 0.0), 1.0) for s, w in portfolio.weights.items()}
        total = fsum(weights.values())
        if total > 1.0:
            weights = {s: w / total for s, w in weights.items()}
            total = fsum(weights.values())
        return cls(target_weights=weights, cash_weight=min(max(round(1.0 - total, 9), 0.0), 1.0), is_hold=True, note=note)

    @classmethod
    def all_cash(cls, note: str = "") -> Proposal:
        return cls(target_weights={}, cash_weight=1.0, note=note)


def validate_proposal(proposal: Proposal, universe: list[str]) -> None:
    """Reject tickers outside the universe. (Weight ranges and the sum are checked by the model.)"""
    unknown = sorted(set(proposal.target_weights) - set(universe))
    if unknown:
        raise ProposalError(f"unknown tickers: {unknown}")


class Strategy(ABC):
    """A named strategy instance with its own simulated account."""

    type: ClassVar[str]

    def __init__(self, name: str, flags: SnapshotFlags, risk: RiskConfig, params: BaseModel) -> None:
        self.name = name
        self.flags = flags
        self.risk = risk  # effective limits: global risk config plus this strategy's overrides
        self.params = params

    @abstractmethod
    def decide(self, snapshot: Snapshot) -> Proposal:
        """Return target weights for this snapshot. Must not use anything else."""

    def pop_trace(self) -> Any:
        """Details of the last decide() call worth logging (LLM strategies); None otherwise."""
        return None

    def describe(self) -> dict[str, Any]:
        """Everything that defines this instance; stored with each decision for replay."""
        return {
            "type": self.type,
            "params": self.params.model_dump(mode="json"),
            "flags": self.flags.model_dump(mode="json"),
            "risk": self.risk.model_dump(mode="json"),
        }
