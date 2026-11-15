"""LLM strategies with a scripted provider: validation, one retry, then hold."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from papertrade.config import (
    ConfigError, LLMAnalystParams, LLMTraderParams, ProviderConfig, RiskConfig, Secrets, Settings, SnapshotFlags,
    StrategyConfig,
)  # fmt: skip
from papertrade.llm.prompts import PromptError, load_prompt, render_snapshot
from papertrade.llm.providers import LLMError
from papertrade.llm.schemas import analyst_json_schema, trader_json_schema
from papertrade.strategies import build_strategies
from papertrade.strategies.llm import LLMAnalyst, LLMTrader
from tests.helpers import ScriptedProvider, make_snapshot

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
DAY = date(2026, 11, 9)
UNIVERSE = ["AAA", "BBB", "CCC", "SPY"]
GOOD = json.dumps({"target_weights": {"AAA": 0.3, "SPY": 0.2}, "cash_weight": 0.5, "confidence": 0.6, "reasoning": "momentum in AAA"})
BAD_SUM = json.dumps({"target_weights": {"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "SPY": 1.0}, "cash_weight": 0.6, "confidence": 0.6, "reasoning": "oops"})
SCORES = json.dumps({"scores": {
    "AAA": {"score": 0.8, "confidence": 0.5, "reason": "strong"},
    "BBB": {"score": -0.5, "confidence": 0.9, "reason": "weak"},
    "SPY": {"score": 0.4, "confidence": 1.0, "reason": "steady"},
}})  # fmt: skip


def snapshot():
    return make_snapshot(DAY, universe=tuple(UNIVERSE), weights={"AAA": 0.1})


def trader(replies) -> tuple[LLMTrader, ScriptedProvider]:
    provider = ScriptedProvider(replies)
    strategy = LLMTrader("llm_t", SnapshotFlags(), RiskConfig(), LLMTraderParams(), provider=provider, prompt=load_prompt(PROMPTS, "trader_v1"))
    return strategy, provider


def analyst(replies, **params) -> tuple[LLMAnalyst, ScriptedProvider]:
    provider = ScriptedProvider(replies)
    strategy = LLMAnalyst("llm_a", SnapshotFlags(), RiskConfig(), LLMAnalystParams(**params), provider=provider, prompt=load_prompt(PROMPTS, "analyst_v1"))
    return strategy, provider


# ------------------------------------------------------------------ happy path


def test_valid_reply_first_time():
    strategy, provider = trader([GOOD])
    proposal = strategy.decide(snapshot())
    assert proposal.target_weights == {"AAA": 0.3, "SPY": 0.2} and proposal.cash_weight == 0.5 and not proposal.is_hold

    [call] = provider.calls
    prompt = load_prompt(PROMPTS, "trader_v1")
    assert call["system"] == prompt.system
    assert render_snapshot(snapshot()) in call["user"]  # the compact snapshot, not raw price series
    assert call["json_schema"] == trader_json_schema(UNIVERSE)

    trace = strategy.pop_trace()
    assert (trace.status, trace.valid, trace.retries, len(trace.attempts)) == ("ok", True, 0, 1)
    assert (trace.provider, trace.model, trace.temperature) == ("fake", "fake-model", 0.2)
    assert (trace.prompt_file, trace.prompt_version, trace.prompt_hash) == ("trader_v1.md", "trader_v1", prompt.sha256)
    assert (trace.tokens_in, trace.tokens_out, trace.latency_ms, trace.cost_usd) == (1200, 80, 250.0, 0.0005)
    assert trace.parsed_output["confidence"] == 0.6 and trace.parsed_output["reasoning"] == "momentum in AAA"
    request = trace.attempts[0].request
    assert request["system"] == call["system"] and request["user"] == call["user"] and request["temperature"] == 0.2
    assert strategy.pop_trace() is None  # handed over once


def test_description_records_model_prompt_and_hash():
    strategy, _ = trader([])
    llm = strategy.describe()["llm"]
    assert llm["provider"] == "fake" and llm["model"] == "fake-model" and llm["temperature"] == 0.2
    assert llm["prompt"] == "trader_v1" and llm["prompt_hash"] == load_prompt(PROMPTS, "trader_v1").sha256


# ------------------------------------------------------------------ retry once, then hold


def test_invalid_reply_is_retried_once_with_the_validation_error():
    strategy, provider = trader([BAD_SUM, GOOD])
    proposal = strategy.decide(snapshot())
    assert proposal.target_weights == {"AAA": 0.3, "SPY": 0.2}  # the corrected reply is used

    first, second = provider.calls
    assert second["system"] == first["system"]
    assert second["user"].startswith(first["user"])  # original message, then the correction request
    assert "they sum to 4.6000" in second["user"]  # the validation error
    assert BAD_SUM in second["user"]  # the rejected reply
    assert "rejected" in second["user"]

    trace = strategy.pop_trace()
    assert (trace.status, trace.valid, trace.retries) == ("ok", True, 1)
    assert [a.valid for a in trace.attempts] == [False, True]
    assert "sum to 1" in trace.attempts[0].validation_error and trace.attempts[1].validation_error is None
    assert (trace.tokens_in, trace.tokens_out, trace.cost_usd) == (2400, 160, 0.001)  # both calls are counted


@pytest.mark.parametrize("bad", [BAD_SUM, "not json at all", json.dumps({"target_weights": {"TSLA": 1.0}, "cash_weight": 0, "confidence": 1, "reasoning": ""})])
def test_still_invalid_after_the_retry_holds_current_positions(bad):
    strategy, provider = trader([bad, bad])
    proposal = strategy.decide(snapshot())
    assert proposal.is_hold and proposal.target_weights == {"AAA": 0.1}
    assert len(provider.calls) == 2  # exactly one retry, never more

    trace = strategy.pop_trace()
    assert (trace.status, trace.valid, trace.retries, trace.parsed_output) == ("hold_invalid_output", False, 1, None)
    assert trace.failure.startswith("invalid output:") and all(not a.valid for a in trace.attempts)
    assert trace.attempts[1].response == bad  # the raw reply is kept even though it was unusable


def test_provider_failure_is_retried_once_then_holds():
    strategy, provider = trader([LLMError("fake: HTTP 503: overloaded"), GOOD])
    assert strategy.decide(snapshot()).target_weights == {"AAA": 0.3, "SPY": 0.2}
    assert provider.calls[1]["user"] == provider.calls[0]["user"]  # nothing to correct: same message again
    trace = strategy.pop_trace()
    assert (trace.status, trace.retries, trace.attempts[0].error) == ("ok", 1, "fake: HTTP 503: overloaded")

    strategy, provider = trader([LLMError("down"), LLMError("still down")])
    assert strategy.decide(snapshot()).is_hold and len(provider.calls) == 2
    trace = strategy.pop_trace()
    assert (trace.status, trace.valid) == ("hold_error", False) and "still down" in trace.failure
    assert trace.tokens_in is None and trace.cost_usd is None  # nothing was received


def test_a_long_rejected_reply_is_truncated_in_the_retry_message():
    huge = "x" * 50_000
    strategy, provider = trader([huge, GOOD])
    strategy.decide(snapshot())
    assert len(provider.calls[1]["user"]) < len(provider.calls[0]["user"]) + 6_000


# ------------------------------------------------------------------ analyst


def test_analyst_scores_are_mapped_to_weights_by_code():
    strategy, provider = analyst([SCORES])
    proposal = strategy.decide(snapshot())
    # Strengths: AAA 0.8 x 0.5 = 0.4, SPY 0.4 x 1.0 = 0.4, BBB negative. 50% each, capped at the 20% limit.
    assert proposal.target_weights == {"AAA": 0.2, "SPY": 0.2} and proposal.cash_weight == pytest.approx(0.6)
    assert provider.calls[0]["json_schema"] == analyst_json_schema(UNIVERSE)
    assert provider.calls[0]["system"] == load_prompt(PROMPTS, "analyst_v1").system

    trace = strategy.pop_trace()
    assert trace.parsed_output["scores"]["BBB"] == {"score": -0.5, "confidence": 0.9, "reason": "weak"}
    assert trace.parsed_output["mapped_weights"] == {"AAA": 0.2, "SPY": 0.2}  # the mapping result is logged too
    assert trace.prompt_version == "analyst_v1"


def test_analyst_cap_can_be_set_per_strategy():
    strategy, _ = analyst([SCORES], max_weight_per_ticker=0.35)
    assert strategy.decide(snapshot()).target_weights == {"AAA": 0.35, "SPY": 0.35}


def test_analyst_invalid_twice_holds():
    bad = json.dumps({"scores": {"AAA": {"score": 7, "confidence": 0.5, "reason": ""}}})
    strategy, provider = analyst([bad, bad])
    assert strategy.decide(snapshot()).is_hold and len(provider.calls) == 2
    assert "scores.AAA.score" in provider.calls[1]["user"]


# ------------------------------------------------------------------ building from config


def llm_settings(**strategy) -> Settings:
    base = dict(name="llm_trader_cloud", type="llm_trader", provider="cloud", model="big-model", prompt="trader_v1")
    return Settings(
        universe=UNIVERSE,
        providers={
            "cloud": ProviderConfig(type="openai_compatible", base_url="https://llm.example/v1", api_key_env="CLOUD_KEY"),
            "local": ProviderConfig(type="ollama"),
        },
        strategies=[
            StrategyConfig(name="equal_weight", type="equal_weight"),
            StrategyConfig(**{**base, **strategy}),
            StrategyConfig(name="llm_analyst_local", type="llm_analyst", provider="local", model="llama", prompt="analyst_v1", temperature=0.0),
        ],
    )


def test_strategies_are_built_from_type_provider_model_prompt_and_flags():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": GOOD}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = llm_settings(flags={"include_news": False, "data_delay_days": 2}, temperature=0.7, max_tokens=900)
    built = build_strategies(settings, secrets=Secrets({"CLOUD_KEY": "sk-secret-000000"}), prompts_dir=PROMPTS, http_client=client)
    assert [(s.name, s.type) for s in built] == [("equal_weight", "equal_weight"), ("llm_trader_cloud", "llm_trader"), ("llm_analyst_local", "llm_analyst")]

    cloud = built[1]
    assert cloud.flags == SnapshotFlags(include_news=False, data_delay_days=2)
    assert cloud.decide(snapshot()).target_weights == {"AAA": 0.3, "SPY": 0.2}
    sent = json.loads(seen[0].content)
    assert (sent["model"], sent["temperature"], sent["max_tokens"]) == ("big-model", 0.7, 900)
    assert seen[0].headers["authorization"] == "Bearer sk-secret-000000"
    assert "sk-secret-000000" not in json.dumps(cloud.describe())
    assert built[2].provider.temperature == 0.0 and built[2].prompt.version == "analyst_v1"

    assert [s.name for s in build_strategies(settings, baselines_only=True)] == ["equal_weight"]


def test_default_temperature_is_0_2():
    assert llm_settings().strategies[1].temperature == 0.2


def test_llm_strategy_config_is_validated():
    with pytest.raises(ValueError, match="needs provider, model, prompt"):
        StrategyConfig(name="x", type="llm_trader")
    with pytest.raises(ValueError, match="versioned name"):
        StrategyConfig(name="x", type="llm_trader", provider="p", model="m", prompt="trader")
    with pytest.raises(ValueError, match="only apply to LLM strategies"):
        StrategyConfig(name="x", type="momentum", model="gpt")
    with pytest.raises(ValueError, match="unknown provider"):
        llm_settings(provider="nowhere")
    with pytest.raises(ConfigError, match="CLOUD_KEY is not set"):
        build_strategies(llm_settings(), secrets=Secrets({}), prompts_dir=PROMPTS)
    with pytest.raises(ConfigError, match="need secrets and a prompts directory"):
        build_strategies(llm_settings())


def test_building_strategies_refuses_a_changed_prompt(tmp_path):
    import shutil

    prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS, prompts)
    (prompts / "trader_v1.md").write_text((prompts / "trader_v1.md").read_text() + "\nAlso, buy the dip.\n")
    with pytest.raises(PromptError, match="REFUSING TO RUN"):
        build_strategies(llm_settings(), secrets=Secrets({"CLOUD_KEY": "sk-secret-000000"}), prompts_dir=prompts)
