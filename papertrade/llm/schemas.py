"""LLM output schemas, validation, and the deterministic mapping from output to a Proposal.

Validation is strict and done here in code. The JSON schema handed to the provider is only
a hint to the model; nothing is trusted until it has passed these checks.
"""

from __future__ import annotations

import json
from math import fsum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..strategies.base import Proposal

# Small models rarely add up to exactly 1, so any total in this range is accepted and rescaled.
SUM_MIN = 0.5
SUM_MAX = 4.0
REASONING_MAX = 600
REASON_MAX = 200

Unit = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class OutputError(ValueError):
    """The model's reply is unusable. The message is sent back to the model on the retry."""


class TraderOutput(BaseModel):
    """Variant A: target weights directly."""

    model_config = ConfigDict(extra="forbid")

    target_weights: dict[str, float]
    cash_weight: float = Unit
    confidence: float = Unit
    reasoning: str = Field(max_length=REASONING_MAX)


class TickerScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    confidence: float = Unit
    reason: str = Field(max_length=REASON_MAX)


class AnalystOutput(BaseModel):
    """Variant B: a score per ticker."""

    model_config = ConfigDict(extra="forbid")

    scores: dict[str, TickerScore]


# --------------------------------------------------------------------------- parsing


def extract_json(text: str) -> Any:
    """Parse the reply as JSON. A single surrounding markdown code fence is tolerated;
    anything else that is not pure JSON is rejected."""
    body = text.strip()
    if body.startswith("```"):
        lines = body.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            body = "\n".join(lines[1:-1]).strip()
    if not body:
        raise OutputError("the reply is empty; a JSON object is required")
    try:
        return json.loads(body, parse_constant=_reject_constant)
    except ValueError as exc:
        raise OutputError(f"the reply is not valid JSON: {exc}") from exc


def _reject_constant(name: str) -> float:
    raise ValueError(f"{name} is not allowed")


def _explain(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors()[:8]:
        where = ".".join(str(p) for p in error["loc"]) or "(top level)"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def _unknown(symbols: Any, universe: list[str]) -> None:
    unknown = sorted(set(symbols) - set(universe))
    if unknown:
        raise OutputError(f"unknown tickers {unknown}; only these are allowed: {', '.join(universe)}")


def parse_trader(text: str, universe: list[str]) -> TraderOutput:
    data = extract_json(text)
    try:
        output = TraderOutput.model_validate(data)
    except ValidationError as exc:
        raise OutputError(_explain(exc)) from exc
    _unknown(output.target_weights, universe)
    for symbol, weight in output.target_weights.items():
        if not (weight == weight and 0.0 <= weight <= 1.0):  # also rejects NaN
            raise OutputError(f"target_weights.{symbol} must be between 0 and 1, got {weight}")
    total = fsum(output.target_weights.values()) + output.cash_weight
    if not (SUM_MIN - 1e-9 <= total <= SUM_MAX + 1e-9):  # the range is inclusive; 1e-9 absorbs float error
        raise OutputError(
            f"target_weights plus cash_weight must sum to 1; they sum to {total:.4f}, "
            f"too far off to rescale (allowed {SUM_MIN:g} to {SUM_MAX:g})"
        )
    return output


def parse_analyst(text: str, universe: list[str]) -> AnalystOutput:
    data = extract_json(text)
    try:
        output = AnalystOutput.model_validate(data)
    except ValidationError as exc:
        raise OutputError(_explain(exc)) from exc
    _unknown(output.scores, universe)
    return output


# --------------------------------------------------------------------------- output -> proposal


def trader_to_proposal(output: TraderOutput) -> Proposal:
    """Weights as given, rescaled so that weights plus cash sum to exactly 1.

    A total more than 0.01 away from 1 is noted at the front of the proposal note."""
    total = fsum(output.target_weights.values()) + output.cash_weight
    weights = {s: w / total for s, w in output.target_weights.items()}
    note = output.reasoning
    if abs(total - 1.0) > 0.01:
        note = f"weights summed to {total:.2f}; rescaled to 1. {note}"
    return Proposal.from_weights(weights, note=note)


def scores_to_proposal(output: AnalystOutput, max_weight: float) -> Proposal:
    """Deterministic mapping for Variant B.

    Only positive scores are held. Raw strength is score x confidence; weights are
    proportional to it, each capped at ``max_weight``. Whatever the cap cuts off stays in
    cash (it is not redistributed), and no positive score at all means all cash.
    """
    strength = {s: v.score * v.confidence for s, v in output.scores.items() if v.score > 0 and v.confidence > 0}
    total = fsum(strength.values())
    if total <= 0:
        return Proposal.all_cash(note="no positive scores")
    weights = {s: min(x / total, max_weight) for s, x in strength.items()}
    return Proposal.from_weights(weights, note="weights from scores")


# --------------------------------------------------------------------------- JSON schema for providers


def _number(low: float, high: float) -> dict[str, Any]:
    return {"type": "number", "minimum": low, "maximum": high}


def trader_json_schema(universe: list[str]) -> dict[str, Any]:
    return {
        "title": "trader_output",
        "type": "object",
        "properties": {
            "target_weights": {
                "type": "object",
                "properties": {symbol: _number(0, 1) for symbol in universe},
                "required": list(universe),
                "additionalProperties": False,
            },
            "cash_weight": _number(0, 1),
            "confidence": _number(0, 1),
            "reasoning": {"type": "string", "maxLength": REASONING_MAX},
        },
        "required": ["target_weights", "cash_weight", "confidence", "reasoning"],
        "additionalProperties": False,
    }


def analyst_json_schema(universe: list[str]) -> dict[str, Any]:
    score = {
        "type": "object",
        "properties": {
            "score": _number(-1, 1),
            "confidence": _number(0, 1),
            "reason": {"type": "string", "maxLength": REASON_MAX},
        },
        "required": ["score", "confidence", "reason"],
        "additionalProperties": False,
    }
    return {
        "title": "analyst_output",
        "type": "object",
        "properties": {
            "scores": {
                "type": "object",
                "properties": {symbol: score for symbol in universe},
                "required": list(universe),
                "additionalProperties": False,
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    }
