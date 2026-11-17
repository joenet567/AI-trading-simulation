"""LLM strategies.

* ``llm_trader`` (Variant A): the model returns target weights directly.
* ``llm_analyst`` (Variant B): the model returns a score per ticker and deterministic code
  maps scores to weights.

Both share one flow: render the snapshot into the versioned prompt, call the provider,
validate the reply, and on an invalid reply retry once with the validation error included.
If the second reply is also unusable, the strategy holds current positions. Everything
sent and received is kept in a trace that the pipeline stores with the decision.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..config import LLMAnalystParams, LLMTraderParams, RiskConfig, SnapshotFlags, WebSearchNotLive
from ..features import Snapshot
from ..llm.prompts import Prompt, render_snapshot
from ..llm.providers import LLMError, LLMProvider
from ..llm.schemas import (
    OutputError,
    analyst_json_schema,
    parse_analyst,
    parse_trader,
    scores_to_proposal,
    trader_json_schema,
    trader_to_proposal,
)
from ..redact import redact
from ..research import MAX_ATTEMPTS, PREVIOUS_RESPONSE_LIMIT, ReplayError, ResearchStep, SearchRecord, render_unavailable
from .base import Proposal, Strategy

log = logging.getLogger(__name__)


@dataclass
class Attempt:
    number: int
    request: dict[str, Any]  # {system, user, json_schema, model, temperature, max_tokens}
    response: str | None = None
    error: str | None = None  # provider failure (network, HTTP, bad body)
    valid: bool = False
    validation_error: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    thinking: str | None = None  # reasoning returned separately from the reply, if any


@dataclass
class DecisionTrace:
    """Everything needed to audit or replay one LLM decision."""

    provider: str
    model: str
    temperature: float | None
    prompt_file: str
    prompt_version: str
    prompt_hash: str
    attempts: list[Attempt] = field(default_factory=list)
    searches: list[SearchRecord] = field(default_factory=list)  # web-search research (flag enable_web_search)
    status: str = "ok"  # 'ok' | 'hold_invalid_output' | 'hold_error'
    parsed_output: dict[str, Any] | None = None
    failure: str | None = None

    @property
    def valid(self) -> bool:
        return self.status == "ok"

    @property
    def retries(self) -> int:
        return max(len(self.attempts) - 1, 0)

    def _total(self, name: str) -> float | None:
        values = [getattr(a, name) for a in self.attempts if getattr(a, name) is not None]
        return sum(values) if values else None

    @property
    def tokens_in(self) -> int | None:
        total = self._total("tokens_in")
        return None if total is None else int(total)

    @property
    def tokens_out(self) -> int | None:
        total = self._total("tokens_out")
        return None if total is None else int(total)

    @property
    def latency_ms(self) -> float | None:
        return self._total("latency_ms")

    @property
    def cost_usd(self) -> float | None:
        return self._total("cost_usd")


class LLMStrategy(Strategy):
    def __init__(
        self,
        name: str,
        flags: SnapshotFlags,
        risk: RiskConfig,
        params: BaseModel,
        *,
        provider: LLMProvider,
        prompt: Prompt,
        research: ResearchStep | None = None,
    ) -> None:
        super().__init__(name, flags, risk, params)
        self.provider = provider
        self.prompt = prompt
        self.research = research  # the web-search step; used when flags.enable_web_search is on
        self._trace: DecisionTrace | None = None

    @abstractmethod
    def output_schema(self, universe: list[str]) -> dict[str, Any]:
        """JSON schema handed to the provider's structured-output option."""

    @abstractmethod
    def parse(self, text: str, snapshot: Snapshot) -> tuple[Proposal, dict[str, Any]]:
        """Validate a reply and turn it into a proposal. Raises OutputError if it is unusable."""

    def describe(self) -> dict[str, Any]:
        description = super().describe()
        description["llm"] = {
            **self.provider.describe(),
            "prompt": self.prompt.version,
            "prompt_file": self.prompt.filename,
            "prompt_hash": self.prompt.sha256,
        }
        if self.research is not None and self.flags.enable_web_search:
            description["llm"]["research"] = self.research.describe()
        return description

    def pop_trace(self) -> DecisionTrace | None:
        trace, self._trace = self._trace, None
        return trace

    def _research_text(self, snapshot: Snapshot, trace: DecisionTrace) -> str | None:
        """Web-search research for the decision prompt; None when the flag is off (the prompt is then unchanged).

        A research step that fails gives an 'unavailable' text, not a hold. The two exceptions are
        :class:`WebSearchNotLive` (search in a dry run) and :class:`ReplayError`, which are hard errors."""
        if not snapshot.flags.enable_web_search:
            return None
        if self.research is None:
            return render_unavailable("web search is not set up for this strategy")
        try:
            return self.research.run(snapshot, self.provider, trace)
        except (WebSearchNotLive, ReplayError):
            raise
        except Exception as exc:
            log.warning("%s: the research step failed: %s: %s", self.name, type(exc).__name__, redact(str(exc)))
            return render_unavailable("the research step failed")

    def decide(self, snapshot: Snapshot) -> Proposal:
        trace = DecisionTrace(
            provider=self.provider.name,
            model=self.provider.model,
            temperature=self.provider.temperature,
            prompt_file=self.prompt.filename,
            prompt_version=self.prompt.version,
            prompt_hash=self.prompt.sha256,
        )
        self._trace = trace
        schema = self.output_schema(snapshot.universe)
        first_user = self.prompt.render_user(render_snapshot(snapshot), self._research_text(snapshot, trace))
        user = first_user

        for number in range(1, MAX_ATTEMPTS + 1):
            attempt = Attempt(
                number=number,
                request={
                    "system": self.prompt.system,
                    "user": user,
                    "json_schema": schema,
                    "model": self.provider.model,
                    "temperature": self.provider.temperature,
                    "max_tokens": self.provider.max_tokens,
                },
            )
            trace.attempts.append(attempt)
            try:
                response = self.provider.complete(self.prompt.system, user, schema)
            except LLMError as exc:
                attempt.error = redact(str(exc))[:2000]
                trace.status, trace.failure = "hold_error", f"provider error: {attempt.error}"
                user = first_user  # nothing to correct: ask again with the original message
                continue

            attempt.response, attempt.thinking = response.text, response.thinking
            attempt.tokens_in, attempt.tokens_out = response.tokens_in, response.tokens_out
            attempt.latency_ms, attempt.cost_usd = response.latency_ms, response.cost_usd
            try:
                proposal, parsed = self.parse(response.text, snapshot)
            except OutputError as exc:
                attempt.validation_error = str(exc)[:2000]
                if response.thinking and not response.text.strip():
                    used = f"{response.tokens_out} tokens of " if response.tokens_out else ""
                    attempt.validation_error += (
                        f" (the model produced {used}thinking but no answer; it may have run out of max_tokens while thinking"
                        " - raise max_tokens or turn thinking off with extra_body: {think: false})"
                    )
                trace.status, trace.failure = "hold_invalid_output", f"invalid output: {attempt.validation_error}"
                user = self.prompt.render_retry(first_user, response.text[:PREVIOUS_RESPONSE_LIMIT], attempt.validation_error)
                continue

            attempt.valid = True
            trace.status, trace.failure, trace.parsed_output = "ok", None, parsed
            return proposal

        return Proposal.hold(snapshot.portfolio, note=f"held: {trace.failure}"[:500])


class LLMTrader(LLMStrategy):
    type = "llm_trader"
    params: LLMTraderParams

    def output_schema(self, universe: list[str]) -> dict[str, Any]:
        return trader_json_schema(universe)

    def parse(self, text: str, snapshot: Snapshot) -> tuple[Proposal, dict[str, Any]]:
        output = parse_trader(text, snapshot.universe)
        try:
            return trader_to_proposal(output), output.model_dump(mode="json")
        except ValueError as exc:
            raise OutputError(f"weights could not be used: {exc}") from exc


class LLMAnalyst(LLMStrategy):
    type = "llm_analyst"
    params: LLMAnalystParams

    def output_schema(self, universe: list[str]) -> dict[str, Any]:
        return analyst_json_schema(universe)

    def parse(self, text: str, snapshot: Snapshot) -> tuple[Proposal, dict[str, Any]]:
        output = parse_analyst(text, snapshot.universe)
        cap = self.params.max_weight_per_ticker or snapshot.constraints.max_weight_per_ticker
        proposal = scores_to_proposal(output, cap)
        parsed = output.model_dump(mode="json")
        parsed["mapped_weights"] = proposal.target_weights  # what the deterministic mapping produced
        parsed["mapped_cash_weight"] = proposal.cash_weight
        return proposal, parsed
