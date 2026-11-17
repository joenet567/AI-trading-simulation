"""replay: re-run a stored decision from its stored inputs. Reads only; no ledger is touched.

The strategy is rebuilt from the configuration stored with the decision (not from today's
config.yaml), fed the stored snapshot, and its proposal is passed through the risk engine
with the stored account state.

* Deterministic strategies must reproduce the stored result exactly.
* LLM strategies are replayed offline by default: the stored replies are played back in
  order, which re-checks prompt rendering, validation, the score-to-weight mapping and the
  risk engine without calling a model. With a live provider the model is asked again, and
  its new answer is shown next to the stored one (it is not expected to match).
* Web search is never run again. A decision made with ``enable_web_search`` is replayed from
  its ``searches`` rows: the research plan is played back from the stored reply (also with a live
  provider, which is then asked only the decision, with the stored research text in its prompt) and
  the results come from the stored rows; a query that was not stored is a loud error.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .features import load_snapshot
from .llm.providers import LLMError, LLMResponse
from .risk import RiskDecision, RiskState, apply_risk
from .strategies import Proposal, strategy_from_description


class StoredReplies:
    """Stands in for a provider and answers with the replies stored for a decision."""

    type = "replay"

    def __init__(self, llm: dict[str, Any], calls: list[sqlite3.Row]) -> None:
        self.name, self.model = llm["provider"], llm["model"]
        self.temperature, self.max_tokens = llm["temperature"], llm["max_tokens"]
        self._description = {k: llm[k] for k in ("provider", "provider_type", "base_url", "model", "temperature", "max_tokens")}
        self._calls = list(calls)
        self.requests: list[dict[str, Any]] = []

    def describe(self) -> dict[str, Any]:
        return dict(self._description)

    def complete(self, system: str, user: str, json_schema: dict[str, Any]) -> LLMResponse:
        index = len(self.requests)
        self.requests.append({
            "system": system, "user": user, "json_schema": json_schema,
            "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
        })  # fmt: skip
        if index >= len(self._calls):
            raise LLMError("replay: the strategy asked for more replies than were stored")
        call = self._calls[index]
        if call["response"] is None:
            raise LLMError(call["error"] or "stored provider error")
        return LLMResponse(call["response"], call["tokens_in"], call["tokens_out"], call["latency_ms"] or 0.0, call["cost_usd"])


@dataclass(frozen=True)
class ReplayResult:
    decision_id: int
    strategy: str
    trading_date: str
    status: str
    stored_proposal: Proposal
    replayed_proposal: Proposal
    stored_decision: RiskDecision
    replayed_decision: RiskDecision
    prompts_match: bool | None = None  # LLM only: rebuilt prompts equal the stored ones
    live: bool = False  # the model was really called again
    live_reply: str | None = None

    @property
    def proposal_matches(self) -> bool:
        return self.stored_proposal == self.replayed_proposal

    @property
    def risk_matches(self) -> bool:
        return self.stored_decision == self.replayed_decision

    @property
    def reproduced(self) -> bool:
        return self.proposal_matches and self.risk_matches and self.prompts_match is not False

    def render(self) -> str:
        def yes(flag: bool) -> str:
            return "yes" if flag else "NO"

        lines = [f"decision {self.decision_id}: {self.strategy} on {self.trading_date} (status: {self.status})"]
        if self.live:
            lines.append("  mode                : LIVE - the model was called again; a different answer is normal")
        if self.prompts_match is not None:
            lines.append(f"  prompt reproduced   : {yes(self.prompts_match)}")
        lines += [
            f"  proposal reproduced : {yes(self.proposal_matches)}",
            f"  risk result reproduced: {yes(self.risk_matches)}",
            f"  replayed proposal   : {json.dumps(self.replayed_proposal.model_dump(mode='json'), sort_keys=True)}",
            f"  replayed approved   : {json.dumps(self.replayed_decision.approved_weights, sort_keys=True)}",
            f"  interventions       : {[i.rule + (':' + i.symbol if i.symbol else '') for i in self.replayed_decision.interventions]}",
        ]
        if not self.proposal_matches:
            lines.append(f"  stored proposal     : {json.dumps(self.stored_proposal.model_dump(mode='json'), sort_keys=True)}")
        if self.live_reply is not None:
            lines.append(f"  live reply          : {self.live_reply[:2000]}")
        if self.status not in ("ok", "halted") and not self.proposal_matches and not self.live:
            lines.append("  note: the stored decision was a hold after a failure, so a fresh run of the strategy can differ")
        return "\n".join(lines)


def replay_decision(
    conn: sqlite3.Connection,
    decision_id: int,
    *,
    prompts_dir: Path | None = None,
    live_provider: Any = None,
) -> ReplayResult:
    row = conn.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()
    if row is None:
        raise KeyError(f"no decision with id {decision_id}")
    snapshot = load_snapshot(conn, row["snapshot_hash"])  # verifies the stored hash
    description = json.loads(row["strategy_config"])
    stored_proposal = Proposal.model_validate_json(row["proposal"])

    prompts_match, stand_in, live_reply = None, None, None
    if "llm" in description:
        calls = conn.execute("SELECT * FROM llm_calls WHERE decision_id = ? ORDER BY attempt", (decision_id,)).fetchall()
        stand_in = StoredReplies(description["llm"], calls)
        searches = conn.execute("SELECT * FROM searches WHERE decision_id = ? ORDER BY id", (decision_id,)).fetchall()
        plan_calls = [{**dict(s), "latency_ms": None} for s in searches if s["kind"] == "plan" and s["request"] != "{}"]
        plan_stand_in = StoredReplies(description["llm"], plan_calls)  # {} = no model call was made (search was skipped)
        strategy = strategy_from_description(
            row["strategy"], description, provider=live_provider or stand_in, prompts_dir=prompts_dir,
            search_rows=searches, plan_provider=plan_stand_in,
        )
    else:
        strategy = strategy_from_description(row["strategy"], description)

    if row["status"] == "halted":
        proposal = stored_proposal  # a halted strategy is not called
    else:
        proposal = strategy.decide(snapshot)
        trace = strategy.pop_trace()
        if stand_in is not None and live_provider is None:
            prompts_match = stand_in.requests == [json.loads(call["request"]) for call in calls] and (
                plan_stand_in.requests == [json.loads(call["request"]) for call in plan_calls]
            )  # the research request and the decision prompt that carries the research text
        if live_provider is not None and trace is not None and trace.attempts:
            live_reply = trace.attempts[-1].response or trace.attempts[-1].error

    state = RiskState.model_validate_json(row["risk_state"])
    return ReplayResult(
        decision_id=decision_id,
        strategy=row["strategy"],
        trading_date=row["trading_date"],
        status=row["status"],
        stored_proposal=stored_proposal,
        replayed_proposal=proposal,
        stored_decision=RiskDecision.model_validate_json(row["approved"]),
        replayed_decision=apply_risk(proposal, state, strategy.risk),
        prompts_match=prompts_match,
        live=live_provider is not None,
        live_reply=live_reply,
    )
