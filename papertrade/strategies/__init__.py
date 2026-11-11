"""Strategies: one interface, ``decide(snapshot) -> Proposal``."""

from __future__ import annotations

from typing import Any

from ..config import STRATEGY_PARAMS, RiskConfig, Settings, SnapshotFlags, StrategyConfig
from .base import Proposal, ProposalError, Strategy, validate_proposal
from .baselines import BuyHold, EqualWeight, Momentum, RandomAgent, RandomSeedParams, random_instances

__all__ = [
    "Proposal", "ProposalError", "Strategy", "build_strategies", "strategy_from_description", "validate_proposal",
]  # fmt: skip

_SIMPLE: dict[str, type[Strategy]] = {
    "buy_hold": BuyHold,
    "equal_weight": EqualWeight,
    "momentum": Momentum,
}


def _instances(config: StrategyConfig, settings: Settings) -> list[Strategy]:
    risk = settings.risk.with_overrides(config.risk_overrides)
    params = config.typed_params()
    if config.type == "random":
        return [
            RandomAgent(name, config.flags, risk, seed_params)
            for name, seed_params in random_instances(config.name, params)
        ]
    return [_SIMPLE[config.type](config.name, config.flags, risk, params)]


def build_strategies(settings: Settings) -> list[Strategy]:
    """Instantiate every enabled strategy. ``random`` yields one instance per seed."""
    return [
        instance
        for config in settings.strategies
        if config.enabled
        for instance in _instances(config, settings)
    ]


def strategy_from_description(name: str, description: dict[str, Any]) -> Strategy:
    """Rebuild a strategy from ``Strategy.describe()`` as stored with a decision (for replay)."""
    kind = description["type"]
    flags = SnapshotFlags.model_validate(description["flags"])
    risk = RiskConfig.model_validate(description["risk"])
    if kind == "random":
        return RandomAgent(name, flags, risk, RandomSeedParams.model_validate(description["params"]))
    if kind in _SIMPLE:
        return _SIMPLE[kind](name, flags, risk, STRATEGY_PARAMS[kind].model_validate(description["params"]))
    raise ValueError(f"cannot rebuild a strategy of type {kind!r}")
