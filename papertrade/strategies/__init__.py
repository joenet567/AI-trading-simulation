"""Strategies: one interface, ``decide(snapshot) -> Proposal``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from ..config import (
    STRATEGY_PARAMS,
    ConfigError,
    ProviderConfig,
    RiskConfig,
    Secrets,
    Settings,
    SnapshotFlags,
    StrategyConfig,
)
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


def _llm_class(kind: str) -> Any:
    from .llm import LLMAnalyst, LLMTrader

    return {"llm_trader": LLMTrader, "llm_analyst": LLMAnalyst}[kind]


def _llm_instance(
    config: StrategyConfig,
    settings: Settings,
    risk: RiskConfig,
    secrets: Secrets | None,
    prompts_dir: Path | None,
    http_client: httpx.Client | None,
) -> Strategy:
    from ..llm.prompts import load_prompt
    from ..llm.providers import build_provider

    if secrets is None or prompts_dir is None:
        raise ConfigError(f"strategy {config.name}: LLM strategies need secrets and a prompts directory")
    assert config.provider and config.model and config.prompt  # enforced by StrategyConfig
    provider = build_provider(
        config.provider, settings.providers[config.provider], secrets,
        config.model, config.temperature, config.max_tokens, http_client,
    )  # fmt: skip
    prompt = load_prompt(prompts_dir, config.prompt)  # refuses a prompt that changed under its version name
    research = None
    if config.flags.enable_web_search:
        from ..research import ResearchStep

        cfg = settings.extras.web_search
        research = ResearchStep(load_prompt(prompts_dir, cfg.research_prompt), cfg, settings.extras.token_caps["web_search"])
    return _llm_class(config.type)(
        config.name, config.flags, risk, config.typed_params(), provider=provider, prompt=prompt, research=research
    )


def build_strategies(
    settings: Settings,
    *,
    secrets: Secrets | None = None,
    prompts_dir: Path | None = None,
    http_client: httpx.Client | None = None,
    baselines_only: bool = False,
) -> list[Strategy]:
    """Instantiate every enabled strategy. ``random`` yields one instance per seed.

    Building an LLM strategy loads its prompt and checks it against the lock file, so a
    changed prompt stops the app here, before anything runs.
    """
    strategies: list[Strategy] = []
    for config in settings.strategies:
        if not config.enabled or (baselines_only and config.is_llm):
            continue
        risk = settings.risk.with_overrides(config.risk_overrides)
        params = config.typed_params()
        if config.is_llm:
            strategies.append(_llm_instance(config, settings, risk, secrets, prompts_dir, http_client))
        elif config.type == "random":
            strategies.extend(
                RandomAgent(name, config.flags, risk, seed_params)
                for name, seed_params in random_instances(config.name, params)
            )
        else:
            strategies.append(_SIMPLE[config.type](config.name, config.flags, risk, params))
    return strategies


def strategy_from_description(
    name: str,
    description: dict[str, Any],
    *,
    provider: Any = None,
    prompts_dir: Path | None = None,
    search_rows: list[Any] | None = None,
    plan_provider: Any = None,
) -> Strategy:
    """Rebuild a strategy from ``Strategy.describe()`` as stored with a decision (for replay).

    An LLM strategy needs a ``provider`` to answer its calls (replay passes one that plays
    back the stored replies) and the prompts directory; its prompt must still hash to the
    value stored with the decision. A decision made with web search is rebuilt with the ``searches`` rows
    stored for it (``search_rows``) and a ``plan_provider`` that plays back the stored research plan: it
    can never search.
    """
    kind = description["type"]
    flags = SnapshotFlags.model_validate(description["flags"])
    risk = RiskConfig.model_validate(description["risk"])
    if kind == "random":
        return RandomAgent(name, flags, risk, RandomSeedParams.model_validate(description["params"]))
    if kind in _SIMPLE:
        return _SIMPLE[kind](name, flags, risk, STRATEGY_PARAMS[kind].model_validate(description["params"]))
    if kind in ("llm_trader", "llm_analyst"):
        from ..llm.prompts import PromptError, load_prompt

        if provider is None or prompts_dir is None:
            raise ValueError("replaying an LLM strategy needs a provider and the prompts directory")
        llm = description["llm"]
        prompt = load_prompt(prompts_dir, llm["prompt"])
        if prompt.sha256 != llm["prompt_hash"]:
            raise PromptError(f"prompt {llm['prompt']} no longer matches the hash stored with this decision")
        params = STRATEGY_PARAMS[kind].model_validate(description["params"])
        research = None
        if "research" in llm:
            from ..config import WebSearchConfig
            from ..research import ResearchStep

            stored = llm["research"]
            research_prompt = load_prompt(prompts_dir, stored["prompt"])
            if research_prompt.sha256 != stored["prompt_hash"]:
                raise PromptError(f"prompt {stored['prompt']} no longer matches the hash stored with this decision")
            research = ResearchStep.for_replay(
                research_prompt, WebSearchConfig.model_validate(stored["config"]), stored["token_cap"], search_rows or [], plan_provider
            )
        return _llm_class(kind)(name, flags, risk, params, provider=provider, prompt=prompt, research=research)
    raise ValueError(f"cannot rebuild a strategy of type {kind!r}")


def provider_config_for(settings: Settings, name: str) -> ProviderConfig:
    try:
        return settings.providers[name]
    except KeyError:
        raise ConfigError(f"provider {name!r} is not configured") from None
