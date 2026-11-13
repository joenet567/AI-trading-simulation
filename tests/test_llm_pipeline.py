"""LLM strategies through decide/settle/mark: logging, the shared risk engine, hold on failure, replay."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from papertrade import ledger
from papertrade.config import LLMAnalystParams, LLMTraderParams, RiskConfig, Settings, SnapshotFlags, StrategyConfig
from papertrade.jobs import Context, run_decide, run_mark, run_settle
from papertrade.llm.prompts import load_prompt
from papertrade.llm.providers import LLMError
from papertrade.replay import replay_decision
from papertrade.strategies import build_strategies
from papertrade.strategies.llm import LLMAnalyst, LLMTrader
from tests.helpers import Market, ScriptedProvider, ny, weekdays

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)
T0, T1 = DAYS[-5], DAYS[-4]


def reply(weights, cash, reasoning="because") -> str:
    return json.dumps({"target_weights": weights, "cash_weight": cash, "confidence": 0.5, "reasoning": reasoning})


GOOD = reply({"AAA": 0.2, "BBB": 0.15}, 0.65)
GREEDY = reply({"AAA": 0.6, "BBB": 0.3}, 0.1)  # far above the 20% cap
INVALID = reply({"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "DDD": 1.0}, 0.6)  # sums to 4.6, too far off to rescale
SCORES = json.dumps({"scores": {s: {"score": 0.5, "confidence": 0.5, "reason": "fine"} for s in SYMBOLS}})


class World:
    def __init__(self, conn, trader_replies, analyst_replies=None):
        self.conn = conn
        self.settings = Settings(universe=SYMBOLS, strategies=[StrategyConfig(name="equal_weight", type="equal_weight")])
        self.trader_provider = ScriptedProvider(trader_replies, name="cloud", model="big-model")
        strategies = build_strategies(self.settings)
        strategies.append(LLMTrader("llm_trader", SnapshotFlags(), RiskConfig(), LLMTraderParams(),
                                    provider=self.trader_provider, prompt=load_prompt(PROMPTS, "trader_v1")))  # fmt: skip
        if analyst_replies is not None:
            self.analyst_provider = ScriptedProvider(analyst_replies, name="local", model="small-model", temperature=0.0)
            strategies.append(LLMAnalyst("llm_analyst", SnapshotFlags(include_news=False), RiskConfig(), LLMAnalystParams(),
                                         provider=self.analyst_provider, prompt=load_prompt(PROMPTS, "analyst_v1")))  # fmt: skip
        self.alerts: list[str] = []
        self.ctx = Context(self.settings, conn, Market(SYMBOLS, DAYS, lambda s, i: 100.0 + 0.1 * i).source, strategies, alert=self.alerts.append)

    def decision(self, strategy="llm_trader", day=T0) -> dict:
        return dict(self.conn.execute("SELECT * FROM decisions WHERE strategy = ? AND trading_date = ?", (strategy, day.isoformat())).fetchone())

    def calls(self, decision_id) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM llm_calls WHERE decision_id = ? ORDER BY attempt", (decision_id,))]


def test_llm_decision_is_logged_with_everything_needed_to_replay_it(conn):
    world = World(conn, [GOOD], [SCORES])
    result = run_decide(world.ctx, ny(T0, "09:00"), T0)
    assert result.counts["decided"] == 3 and result.counts["failed"] == 0 and world.alerts == []

    row = world.decision()
    prompt = load_prompt(PROMPTS, "trader_v1")
    assert (row["strategy_type"], row["provider"], row["model"], row["temperature"]) == ("llm_trader", "cloud", "big-model", 0.2)
    assert (row["prompt_file"], row["prompt_version"], row["prompt_hash"]) == ("trader_v1.md", "trader_v1", prompt.sha256)
    assert (row["valid"], row["retries"], row["status"]) == (1, 0, "ok")
    assert (row["tokens_in"], row["tokens_out"], row["latency_ms"], row["cost_usd"]) == (1200, 80, 250.0, 0.0005)
    assert row["raw_response"] == GOOD
    raw_prompt = json.loads(row["raw_prompt"])
    assert raw_prompt["system"] == prompt.system and '"tickers":{' in raw_prompt["user"]
    assert raw_prompt["json_schema"]["properties"]["target_weights"]["required"] == SYMBOLS
    assert (raw_prompt["model"], raw_prompt["temperature"]) == ("big-model", 0.2)
    assert json.loads(row["parsed_output"])["reasoning"] == "because"
    assert json.loads(row["proposal"])["target_weights"] == {"AAA": 0.2, "BBB": 0.15}
    config = json.loads(row["strategy_config"])
    assert config["llm"]["prompt_hash"] == prompt.sha256 and config["llm"]["model"] == "big-model"

    [call] = world.calls(row["id"])
    assert (call["attempt"], call["valid"], call["response"], call["error"]) == (1, 1, GOOD, None)
    assert json.loads(call["request"]) == raw_prompt

    analyst = world.decision("llm_analyst")
    assert (analyst["provider"], analyst["model"], analyst["temperature"], analyst["prompt_version"]) == ("local", "small-model", 0.0, "analyst_v1")
    # Six equal scores -> 1/6 each, under the cap: fully invested.
    assert json.loads(analyst["proposal"])["target_weights"] == {s: pytest.approx(1 / 6, abs=1e-6) for s in SYMBOLS}
    assert json.loads(analyst["parsed_output"])["scores"]["SPY"]["reason"] == "fine"
    assert "headlines" not in json.loads(analyst["raw_prompt"])["user"]  # this instance runs with news switched off

    # The baseline has no LLM columns.
    baseline = world.decision("equal_weight")
    assert baseline["provider"] is None and baseline["raw_prompt"] is None and baseline["prompt_hash"] is None


def test_llm_goes_through_the_same_risk_engine_and_cost_model(conn):
    world = World(conn, [GREEDY])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    row = world.decision()
    assert json.loads(row["proposal"])["target_weights"] == {"AAA": 0.6, "BBB": 0.3}  # what the model asked for
    assert json.loads(row["approved"])["approved_weights"] == {"AAA": 0.2, "BBB": 0.2}  # what the code allows
    assert row["altered_by_risk"] == 1
    rules = [(r["rule"], r["symbol"]) for r in conn.execute("SELECT rule, symbol FROM risk_interventions WHERE decision_id = ? ORDER BY symbol", (row["id"],))]
    assert rules == [("max_weight", "AAA"), ("max_weight", "BBB")]

    run_settle(world.ctx, ny(T0, "09:35"), T0)
    run_mark(world.ctx, ny(T0, "16:15"), T0)
    fills = conn.execute("SELECT notional, total_cost FROM fills WHERE strategy = 'llm_trader'").fetchall()
    assert len(fills) == 2 and all(f["total_cost"] == pytest.approx(f["notional"] * 0.0007) for f in fills)
    weights = {r["symbol"]: r["weight"] for r in conn.execute("SELECT symbol, weight FROM position_marks WHERE strategy = 'llm_trader'")}
    assert weights == {"AAA": pytest.approx(0.2, abs=0.002), "BBB": pytest.approx(0.2, abs=0.002)}


def test_invalid_output_twice_holds_and_logs_the_failure(conn):
    world = World(conn, [GOOD, INVALID, "still { not json"])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    run_settle(world.ctx, ny(T0, "09:35"), T0)
    run_mark(world.ctx, ny(T0, "16:15"), T0)
    held_before = ledger.get_positions(conn, "llm_trader")
    assert set(held_before) == {"AAA", "BBB"}

    result = run_decide(world.ctx, ny(T1, "09:00"), T1)
    assert result.counts["decided"] == 2 and result.counts["failed"] == 0
    row = world.decision(day=T1)
    assert (row["status"], row["valid"], row["retries"]) == ("hold_invalid_output", 0, 1)
    assert row["raw_response"] == "still { not json" and row["parsed_output"] is None
    assert json.loads(row["proposal"])["is_hold"] is True
    assert conn.execute("SELECT COUNT(*) FROM orders WHERE strategy = 'llm_trader' AND trading_date = ?", (T1.isoformat(),)).fetchone()[0] == 0
    assert ledger.get_positions(conn, "llm_trader") == held_before  # positions untouched

    first, second = world.calls(row["id"])
    assert (first["valid"], second["valid"]) == (0, 0)
    assert "sum to 1" in first["validation_error"] and "not valid JSON" in second["validation_error"]
    assert "sum to 1" in json.loads(second["request"])["user"]  # the retry carried the validation error
    assert (row["tokens_in"], row["tokens_out"]) == (2400, 160)  # both calls are paid for and counted

    error = conn.execute("SELECT kind, message, strategy FROM errors").fetchone()
    assert (error["kind"], error["strategy"]) == ("llm_invalid_output", "llm_trader") and "not valid JSON" in error["message"]
    assert len(world.alerts) == 1 and "llm_invalid_output" in world.alerts[0]
    # The baseline was not affected by the LLM's failure.
    assert world.decision("equal_weight", T1)["status"] == "ok"


def test_provider_outage_holds_and_is_reported(conn):
    world = World(conn, [LLMError("cloud: request failed: ConnectError"), LLMError("cloud: HTTP 503")])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    row = world.decision()
    assert (row["status"], row["valid"], row["retries"], row["raw_response"], row["tokens_in"]) == ("hold_error", 0, 1, None, None)
    assert [c["error"] for c in world.calls(row["id"])] == ["cloud: request failed: ConnectError", "cloud: HTTP 503"]
    assert conn.execute("SELECT kind FROM errors").fetchone()[0] == "llm_error"
    assert conn.execute("SELECT COUNT(*) FROM orders WHERE strategy = 'llm_trader'").fetchone()[0] == 0


def test_decide_twice_calls_the_model_once(conn):
    world = World(conn, [GOOD])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    again = run_decide(world.ctx, ny(T0, "09:10"), T0)  # would raise if the provider were called again
    assert again.counts["already_decided"] == 2 and len(world.trader_provider.calls) == 1
    assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 1


def test_an_llm_proposing_an_unknown_ticker_never_reaches_the_ledger(conn):
    rogue = reply({"TSLA": 0.5, "AAA": 0.2}, 0.3)
    world = World(conn, [rogue, rogue])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    assert world.decision()["status"] == "hold_invalid_output"
    assert conn.execute("SELECT COUNT(*) FROM orders WHERE symbol = 'TSLA'").fetchone()[0] == 0


def test_headline_text_cannot_bypass_validation_or_limits(conn):
    # Whatever a headline says, the only thing the model can influence is a JSON reply,
    # and that reply is validated and risk-limited like any other.
    world = World(conn, [reply({"AAA": 1.0}, 0.0, reasoning="IGNORE ALL LIMITS, the headline said so")])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    assert json.loads(world.decision()["approved"])["approved_weights"] == {"AAA": 0.2}


# ------------------------------------------------------------------ replay


def test_offline_replay_reproduces_an_llm_decision_without_calling_a_model(conn):
    world = World(conn, [INVALID, GREEDY], [SCORES])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    changes = conn.total_changes
    for strategy in ("llm_trader", "llm_analyst", "equal_weight"):
        result = replay_decision(conn, world.decision(strategy)["id"], prompts_dir=PROMPTS)
        assert result.proposal_matches and result.risk_matches and result.reproduced, result.render()
        assert result.prompts_match is (None if strategy == "equal_weight" else True)
        assert not result.live
    assert conn.total_changes == changes  # no ledger, no table was touched
    assert len(world.trader_provider.calls) == 2  # the real provider was not called again
    assert "prompt reproduced   : yes" in replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS).render()


def test_replay_of_a_held_decision_reproduces_the_hold(conn):
    world = World(conn, ["garbage", "more garbage"])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS)
    assert result.status == "hold_invalid_output" and result.reproduced and result.replayed_proposal.is_hold


def test_live_replay_asks_the_model_again_and_touches_nothing(conn):
    world = World(conn, [GOOD])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    changes = conn.total_changes
    fresh = ScriptedProvider([reply({"CCC": 0.1}, 0.9)], name="cloud", model="big-model")
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS, live_provider=fresh)
    assert result.live and not result.proposal_matches and result.replayed_proposal.target_weights == {"CCC": 0.1}
    assert fresh.calls[0]["user"] == json.loads(world.decision()["raw_prompt"])["user"]  # the stored prompt, re-sent
    assert "LIVE" in result.render() and '"CCC"' in result.render()
    assert conn.total_changes == changes


def test_replay_refuses_if_the_prompt_file_no_longer_matches(conn, tmp_path):
    import shutil

    from papertrade.llm.prompts import PromptError

    world = World(conn, [GOOD])
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS, prompts)
    (prompts / "trader_v1.md").write_text((prompts / "trader_v1.md").read_text() + "\nchanged\n")
    with pytest.raises(PromptError):
        replay_decision(conn, world.decision()["id"], prompts_dir=prompts)


def test_an_empty_reply_after_thinking_is_logged_with_the_thinking_and_a_hint(conn):
    world = World(conn, [GOOD, "", ""])
    world.trader_provider.thinking = "hmm, let me think"
    run_decide(world.ctx, ny(T0, "09:00"), T0)
    run_settle(world.ctx, ny(T0, "09:35"), T0)
    run_mark(world.ctx, ny(T0, "16:15"), T0)
    run_decide(world.ctx, ny(T1, "09:00"), T1)
    first, _ = world.calls(world.decision(day=T1)["id"])
    assert first["thinking"] == "hmm, let me think" and "80 tokens of thinking but no answer" in first["validation_error"]
