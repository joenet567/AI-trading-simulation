"""LLM output validation: bad weights, unknown tickers and malformed JSON are rejected."""

from __future__ import annotations

import json

import pytest

from papertrade.llm.schemas import (
    OutputError,
    analyst_json_schema,
    extract_json,
    parse_analyst,
    parse_trader,
    scores_to_proposal,
    trader_json_schema,
    trader_to_proposal,
)

UNIVERSE = ["AAA", "BBB", "CCC", "SPY"]


def trader(**overrides) -> str:
    body = {"target_weights": {"AAA": 0.3, "SPY": 0.2}, "cash_weight": 0.5, "confidence": 0.7, "reasoning": "because"}
    body.update(overrides)
    return json.dumps(body)


def scores(**entries) -> str:
    return json.dumps({"scores": {s: {"score": v[0], "confidence": v[1], "reason": "r"} for s, v in entries.items()}})


# ------------------------------------------------------------------ trader (Variant A)


def test_valid_trader_output_becomes_a_proposal():
    output = parse_trader(trader(), UNIVERSE)
    assert (output.confidence, output.reasoning) == (0.7, "because")
    proposal = trader_to_proposal(output)
    assert proposal.target_weights == {"AAA": 0.3, "SPY": 0.2} and proposal.cash_weight == 0.5
    assert proposal.note == "because" and not proposal.is_hold


def test_weights_slightly_off_one_are_rescaled_to_sum_to_exactly_one():
    output = parse_trader(trader(target_weights={"AAA": 0.303, "SPY": 0.202}, cash_weight=0.505), UNIVERSE)  # sums to 1.01
    proposal = trader_to_proposal(output)
    assert sum(proposal.target_weights.values()) + proposal.cash_weight == pytest.approx(1.0, abs=1e-6)
    assert proposal.target_weights["AAA"] == pytest.approx(0.3, abs=1e-6)


def test_a_total_of_1_17_is_rescaled_and_noted():
    output = parse_trader(trader(cash_weight=0.67), UNIVERSE)  # 0.3 + 0.2 + 0.67 = 1.17
    proposal = trader_to_proposal(output)
    assert sum(proposal.target_weights.values()) + proposal.cash_weight == pytest.approx(1.0, abs=1e-6)
    assert proposal.note == "weights summed to 1.17; rescaled to 1. because"


def test_a_total_of_exactly_one_gets_no_note_prefix():
    assert trader_to_proposal(parse_trader(trader(), UNIVERSE)).note == "because"
    near = parse_trader(trader(cash_weight=0.505), UNIVERSE)  # 1.005, within 0.01 of 1
    assert trader_to_proposal(near).note == "because"


@pytest.mark.parametrize(
    "weights,cash",
    [
        ({"AAA": 0.5}, 0.0),  # 0.5, the lower bound
        ({"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "SPY": 1.0}, 0.0),  # 4.0, the upper bound
    ],
)
def test_totals_at_the_edges_of_the_allowed_range_are_accepted(weights, cash):
    assert parse_trader(trader(target_weights=weights, cash_weight=cash), UNIVERSE)


@pytest.mark.parametrize(
    "reply,problem",
    [
        (trader(target_weights={"AAA": 0.2, "SPY": 0.2}, cash_weight=0.0), "too far off to rescale"),  # 0.4
        (trader(target_weights={"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "SPY": 1.0}, cash_weight=0.5), "allowed 0.5 to 4"),  # 4.5
        (trader(target_weights={"AAA": -0.1, "SPY": 0.6}), "between 0 and 1"),
        (trader(target_weights={"AAA": 1.4}, cash_weight=0.0), "between 0 and 1"),
        (trader(cash_weight=-0.1), "cash_weight"),
        (trader(cash_weight=1.5), "cash_weight"),
        (trader(confidence=1.2), "confidence"),
        (trader(confidence="high"), "confidence"),
        (trader(target_weights={"AAA": "lots"}), "target_weights.AAA"),
        (trader(target_weights=[0.3, 0.2]), "target_weights"),
        (trader(reasoning="x" * 601), "reasoning"),
        (trader(leverage=2), "leverage"),  # unexpected field
        (json.dumps({"target_weights": {"AAA": 0.5}, "cash_weight": 0.5}), "confidence"),  # missing fields
    ],
)
def test_bad_trader_output_is_rejected(reply, problem):
    with pytest.raises(OutputError, match=problem):
        parse_trader(reply, UNIVERSE)


def test_unknown_tickers_are_rejected_and_the_error_names_the_allowed_ones():
    with pytest.raises(OutputError) as excinfo:
        parse_trader(trader(target_weights={"TSLA": 0.3, "SPY": 0.2}), UNIVERSE)
    assert "TSLA" in str(excinfo.value) and "AAA, BBB, CCC, SPY" in str(excinfo.value)
    with pytest.raises(OutputError, match="unknown tickers"):
        parse_trader(trader(target_weights={"aaa": 0.3, "SPY": 0.2}), UNIVERSE)  # case matters


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   ",
        "I think you should buy AAA.",
        '{"target_weights": {"AAA": 0.5}, "cash_weight": 0.5,',  # truncated
        "{'target_weights': {'AAA': 0.5}}",  # single quotes
        'Here is my answer: {"target_weights": {}, "cash_weight": 1, "confidence": 1, "reasoning": ""}',
        '{"target_weights": {"AAA": NaN}, "cash_weight": 1, "confidence": 1, "reasoning": ""}',
        '{"target_weights": {"AAA": Infinity}, "cash_weight": 1, "confidence": 1, "reasoning": ""}',
        "[1, 2, 3]",
        "null",
        "42",
    ],
)
def test_malformed_json_is_rejected(reply):
    with pytest.raises(OutputError):
        parse_trader(reply, UNIVERSE)
    with pytest.raises(OutputError):
        parse_analyst(reply, UNIVERSE)


def test_a_single_markdown_code_fence_is_tolerated_and_nothing_else():
    fenced = "```json\n" + trader() + "\n```"
    assert parse_trader(fenced, UNIVERSE).cash_weight == 0.5
    assert extract_json("```\n{\"a\": 1}\n```") == {"a": 1}
    with pytest.raises(OutputError):
        extract_json("```json\n" + trader() + "\n```\nHope that helps!")


def test_all_cash_and_fully_invested_are_valid():
    assert trader_to_proposal(parse_trader(trader(target_weights={}, cash_weight=1.0), UNIVERSE)).cash_weight == 1.0
    full = trader_to_proposal(parse_trader(trader(target_weights={s: 0.25 for s in UNIVERSE}, cash_weight=0.0), UNIVERSE))
    assert full.cash_weight == 0.0 and len(full.target_weights) == 4


# ------------------------------------------------------------------ analyst (Variant B)


def test_valid_analyst_output():
    output = parse_analyst(scores(AAA=(0.8, 0.5), BBB=(-0.4, 0.9)), UNIVERSE)
    assert output.scores["AAA"].score == 0.8 and output.scores["BBB"].confidence == 0.9


@pytest.mark.parametrize(
    "reply,problem",
    [
        (scores(AAA=(1.5, 0.5)), "scores.AAA.score"),
        (scores(AAA=(-1.01, 0.5)), "scores.AAA.score"),
        (scores(AAA=(0.5, 1.1)), "scores.AAA.confidence"),
        (scores(AAA=(0.5, -0.1)), "scores.AAA.confidence"),
        (scores(TSLA=(0.5, 0.5)), "unknown tickers"),
        (json.dumps({"scores": {"AAA": {"score": 0.5, "confidence": 0.5, "reason": "x" * 201}}}), "reason"),
        (json.dumps({"scores": {"AAA": {"score": 0.5, "confidence": 0.5}}}), "reason"),
        (json.dumps({"scores": {"AAA": 0.5}}), "scores.AAA"),
        (json.dumps({"scores": {"AAA": {"score": 0.5, "confidence": 0.5, "reason": "", "weight": 1}}}), "weight"),
        (json.dumps({"ratings": {}}), "scores"),
    ],
)
def test_bad_analyst_output_is_rejected(reply, problem):
    with pytest.raises(OutputError, match=problem):
        parse_analyst(reply, UNIVERSE)


def test_scores_map_to_weights_proportional_to_score_times_confidence():
    # Strengths: AAA 0.8 x 0.5 = 0.40, BBB 0.2 x 1.0 = 0.20, CCC negative (ignored), SPY 0.5 x 0.4 = 0.20.
    # Total 0.80 -> weights 0.50, 0.25, 0.25; with a cap of 0.30 AAA is cut to 0.30 and the 0.20 stays in cash.
    output = parse_analyst(scores(AAA=(0.8, 0.5), BBB=(0.2, 1.0), CCC=(-0.9, 1.0), SPY=(0.5, 0.4)), UNIVERSE)
    uncapped = scores_to_proposal(output, max_weight=1.0)
    assert uncapped.target_weights == {"AAA": 0.5, "BBB": 0.25, "SPY": 0.25} and uncapped.cash_weight == 0.0

    capped = scores_to_proposal(output, max_weight=0.30)
    assert capped.target_weights == {"AAA": 0.30, "BBB": 0.25, "SPY": 0.25}
    assert capped.cash_weight == pytest.approx(0.20)  # not redistributed


def test_only_positive_scores_are_held():
    bearish = parse_analyst(scores(AAA=(-0.5, 1.0), BBB=(0.0, 1.0), CCC=(0.7, 0.0)), UNIVERSE)
    proposal = scores_to_proposal(bearish, max_weight=0.2)
    assert proposal.target_weights == {} and proposal.cash_weight == 1.0

    single = scores_to_proposal(parse_analyst(scores(AAA=(0.1, 0.1)), UNIVERSE), max_weight=0.2)
    assert single.target_weights == {"AAA": 0.2} and single.cash_weight == 0.8  # 100% of the strength, capped


def test_mapping_is_deterministic_and_ignores_key_order():
    a = scores_to_proposal(parse_analyst(scores(AAA=(0.3, 0.9), BBB=(0.6, 0.2), SPY=(0.9, 0.9)), UNIVERSE), 0.2)
    b = scores_to_proposal(parse_analyst(scores(SPY=(0.9, 0.9), BBB=(0.6, 0.2), AAA=(0.3, 0.9)), UNIVERSE), 0.2)
    assert a.target_weights == b.target_weights and a.cash_weight == b.cash_weight


# ------------------------------------------------------------------ schemas for providers


def test_json_schemas_list_exactly_the_universe():
    schema = trader_json_schema(UNIVERSE)
    weights = schema["properties"]["target_weights"]
    assert list(weights["properties"]) == UNIVERSE and weights["additionalProperties"] is False
    assert weights["properties"]["AAA"] == {"type": "number", "minimum": 0, "maximum": 1}
    assert schema["required"] == ["target_weights", "cash_weight", "confidence", "reasoning"]
    assert schema["properties"]["reasoning"]["maxLength"] == 600

    analyst = analyst_json_schema(UNIVERSE)["properties"]["scores"]
    assert list(analyst["properties"]) == UNIVERSE
    entry = analyst["properties"]["SPY"]
    assert entry["properties"]["score"] == {"type": "number", "minimum": -1, "maximum": 1}
    assert entry["properties"]["reason"]["maxLength"] == 200 and entry["required"] == ["score", "confidence", "reason"]
    json.dumps(schema), json.dumps(analyst)  # serialisable
