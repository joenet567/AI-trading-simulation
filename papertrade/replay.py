"""replay: re-run a stored decision from its stored inputs. Reads only; no ledger is touched.

The strategy is rebuilt from the configuration stored with the decision (not from today's
config.yaml), fed the stored snapshot, and its proposal is passed through the risk engine
with the stored account state. Deterministic strategies must reproduce the stored result.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from .features import load_snapshot
from .risk import RiskDecision, RiskState, apply_risk
from .strategies import Proposal, strategy_from_description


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

    @property
    def proposal_matches(self) -> bool:
        return self.stored_proposal == self.replayed_proposal

    @property
    def risk_matches(self) -> bool:
        return self.stored_decision == self.replayed_decision

    def render(self) -> str:
        lines = [
            f"decision {self.decision_id}: {self.strategy} on {self.trading_date} (status: {self.status})",
            f"  proposal reproduced : {'yes' if self.proposal_matches else 'NO'}",
            f"  risk result reproduced: {'yes' if self.risk_matches else 'NO'}",
            f"  replayed proposal   : {json.dumps(self.replayed_proposal.model_dump(mode='json'), sort_keys=True)}",
            f"  replayed approved   : {json.dumps(self.replayed_decision.approved_weights, sort_keys=True)}",
            f"  interventions       : {[i.rule + (':' + i.symbol if i.symbol else '') for i in self.replayed_decision.interventions]}",
        ]
        if not self.proposal_matches:
            lines.append(f"  stored proposal     : {json.dumps(self.stored_proposal.model_dump(mode='json'), sort_keys=True)}")
        if self.status != "ok" and not self.proposal_matches:
            lines.append("  note: the stored decision was a hold/halt, so a fresh run of the strategy can differ")
        return "\n".join(lines)


def replay_decision(conn: sqlite3.Connection, decision_id: int) -> ReplayResult:
    row = conn.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()
    if row is None:
        raise KeyError(f"no decision with id {decision_id}")
    snapshot = load_snapshot(conn, row["snapshot_hash"])  # verifies the stored hash
    strategy = strategy_from_description(row["strategy"], json.loads(row["strategy_config"]))
    stored_proposal = Proposal.model_validate_json(row["proposal"])

    if row["status"] == "halted":
        proposal = stored_proposal  # a halted strategy is not called
    else:
        proposal = strategy.decide(snapshot)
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
    )
