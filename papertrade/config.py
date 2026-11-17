"""Configuration loading: ``config.yaml`` for settings, ``.env`` for secrets.

The paper-only guard lives here and runs inside :func:`load_runtime`, so there is no way to
obtain a usable configuration object without passing it.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from .redact import register_secrets
from .timeutil import parse_hhmm

log = logging.getLogger(__name__)

PAPER_HOST = "paper-api.alpaca.markets"
PAPER_URL = f"https://{PAPER_HOST}"

DEFAULT_UNIVERSE = [
    "SPY", "QQQ", "IWM", "TLT", "GLD",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META",
    "JPM", "XOM", "UNH", "COST",
]  # fmt: skip

_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")

# Keys that must never appear in config.yaml: secrets belong in .env.
_SECRET_KEYS = {
    "api_key", "apikey", "api_secret", "secret", "secret_key", "password", "token",
    "access_token", "webhook", "webhook_url", "discord_webhook_url",
}  # fmt: skip


class ConfigError(Exception):
    """The configuration is invalid; the app must not start."""


class LiveTradingRefused(ConfigError):
    """Something points at a non-paper Alpaca endpoint; the app must not start."""


class WebSearchNotLive(ConfigError):
    """Web search was asked for in a dry run or backtest. Search returns today's web, which is
    post-decision information for a past date, so this is a hard error that is never swallowed
    (not a hold, not an 'unavailable' section). ConfigError so the CLI prints it and exits 2."""


# --------------------------------------------------------------------------- models


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExperimentConfig(_Model):
    name: str = "llm-vs-baselines"
    db_path: str = "data/papertrade.sqlite"
    initial_cash: float = Field(100_000.0, gt=0)


class AlpacaConfig(_Model):
    # The only configurable Alpaca URL. It must be the paper endpoint or the app refuses to start.
    base_url: str = PAPER_URL
    feed: Literal["iex", "sip"] = "iex"
    # Free tier allows 200 historical calls/minute; stay a little under it.
    max_calls_per_minute: int = Field(180, ge=1, le=200)
    # Free tier allows 30 streaming symbols. The harness only uses REST, but the universe is
    # held to the same limit so the experiment stays inside the free plan.
    max_symbols: int = Field(30, ge=1)


class DataConfig(_Model):
    backfill_days: int = Field(400, ge=30)  # calendar days of daily bars (~275 sessions)
    news_backfill_hours: int = Field(96, ge=1)
    news_max_items: int = Field(2000, ge=1)


class FeatureConfig(_Model):
    max_headlines: int = Field(5, ge=0)
    news_lookback_hours: int = Field(72, ge=1)
    headline_max_chars: int = Field(160, ge=20)


class ScheduleConfig(_Model):
    # Jobs are scheduled on New York time. This is not configurable on purpose: the US and
    # Australia change daylight saving on different dates.
    timezone: Literal["America/New_York"] = "America/New_York"
    decide_time: str = "09:00"
    settle_time: str = "09:35"
    mark_time: str = "16:15"
    # Wakes the GPU and loads the local models shortly before decide (not a job_runs job).
    warmup_time: str = "08:45"

    @field_validator("decide_time", "settle_time", "mark_time", "warmup_time")
    @classmethod
    def _hhmm(cls, value: str) -> str:
        parse_hhmm(value)
        return value


class RiskConfig(_Model):
    """Risk limits. Enforced by the risk engine in code, never by a prompt.

    Long-only is not a switch: proposals can only express weights in [0, 1].
    """

    max_gross_exposure: float = Field(1.0, gt=0, le=1.0)
    max_weight_per_ticker: float = Field(0.20, gt=0, le=1.0)
    max_daily_turnover: float = Field(0.30, gt=0)
    # The turnover cap limits churn, not the first investment of an all-cash account.
    turnover_exempt_when_all_cash: bool = True
    min_trade_weight: float = Field(0.01, ge=0, lt=1.0)
    # Stale-data guard: how many sessions behind the previous close the newest bar may be.
    max_stale_sessions: int = Field(0, ge=0)
    kill_switch_drawdown: float = Field(0.15, gt=0, le=1.0)

    def with_overrides(self, overrides: Mapping[str, Any] | None) -> RiskConfig:
        if not overrides:
            return self
        return RiskConfig.model_validate({**self.model_dump(), **overrides})


class CostConfig(_Model):
    half_spread_bps: float = Field(2.0, ge=0)
    slippage_bps: float = Field(5.0, ge=0)
    fee_per_order: float = Field(0.0, ge=0)
    fee_per_share: float = Field(0.0, ge=0)

    @property
    def price_impact_bps(self) -> float:
        return self.half_spread_bps + self.slippage_bps


# Optional data modules: flag name -> section name in ``Snapshot.extras``. The order is the
# default section priority (highest first); see ``ExtrasConfig.token_caps``.
EXTRAS_FLAGS = {
    "include_fundamentals": "fundamentals",
    "include_calendar": "calendar",
    "include_macro": "macro",
    "include_options_sentiment": "options_sentiment",
    "include_article_text": "article_text",
    "enable_web_search": "web_search",
}


class SnapshotFlags(_Model):
    """Ablation switches. They are part of the snapshot, so they are hashed and logged."""

    include_news: bool = True
    data_delay_days: int = Field(0, ge=0)
    # Optional data modules, all off by default. A flag that is False is left out of the
    # serialized form, so snapshots (and hashes) made before these existed stay identical.
    include_fundamentals: bool = False
    include_calendar: bool = False
    include_macro: bool = False
    include_options_sentiment: bool = False
    include_article_text: bool = False
    enable_web_search: bool = False

    @model_serializer(mode="wrap")
    def _omit_extras_flags_that_are_off(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        for flag in EXTRAS_FLAGS:
            if not data.get(flag):
                data.pop(flag, None)
        return data

    def extras_sections(self) -> tuple[str, ...]:
        """Names of the optional sections switched on, in default priority order."""
        return tuple(section for flag, section in EXTRAS_FLAGS.items() if getattr(self, flag))


class BuyHoldParams(_Model):
    symbol: str = "SPY"


class EqualWeightParams(_Model):
    rebalance: Literal["daily", "weekly"] = "weekly"


class MomentumParams(_Model):
    top_n: int = Field(3, ge=1)
    lookback_days: Literal[1, 5, 20, 60] = 60  # must be one of the snapshot's return windows
    rebalance: Literal["daily", "weekly"] = "weekly"


class RandomParams(_Model):
    # Number of independent agents (seeds 0..N-1) or an explicit list of seeds.
    seeds: int | list[int] = 10
    # Fraction of the way to move from current weights towards the sampled target each
    # decision. Tune it so the random agents' turnover matches the LLM's.
    fraction: float = Field(0.25, gt=0, le=1.0)
    alpha: float = Field(1.0, gt=0)  # Dirichlet concentration over universe + cash
    # An all-cash account goes straight to its first sampled target instead of creeping in.
    full_first_step: bool = True

    @field_validator("seeds")
    @classmethod
    def _seeds(cls, value: int | list[int]) -> int | list[int]:
        seeds = list(range(value)) if isinstance(value, int) else value
        if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
            raise ValueError("seeds must be a positive count or a list of distinct non-negative integers")
        return value

    @property
    def seed_list(self) -> list[int]:
        return list(range(self.seeds)) if isinstance(self.seeds, int) else list(self.seeds)


class LLMTraderParams(_Model):
    """Variant A: the model returns target weights directly. No parameters."""


class LLMAnalystParams(_Model):
    """Variant B: the model returns a score per ticker; code turns scores into weights."""

    # Cap applied when mapping scores to weights. None means the risk engine's per-ticker cap.
    max_weight_per_ticker: float | None = Field(None, gt=0, le=1.0)


STRATEGY_PARAMS: dict[str, type[_Model]] = {
    "buy_hold": BuyHoldParams,
    "equal_weight": EqualWeightParams,
    "momentum": MomentumParams,
    "random": RandomParams,
    "llm_trader": LLMTraderParams,
    "llm_analyst": LLMAnalystParams,
}
LLM_TYPES = ("llm_trader", "llm_analyst")

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_PROMPT_RE = re.compile(r"^[a-z][a-z0-9_]*_v[0-9]+$")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


class ModelPrice(_Model):
    """USD per million tokens, used to estimate the cost of each call."""

    input_per_mtok: float = Field(0.0, ge=0)
    output_per_mtok: float = Field(0.0, ge=0)


class ProviderConfig(_Model):
    """An LLM endpoint. The API key itself lives in .env; only its variable name goes here."""

    type: Literal["ollama", "openai_compatible"]
    base_url: str = "http://localhost:11434"
    api_key_env: str | None = None
    timeout_seconds: float = Field(300.0, gt=0)
    # Ollama: context window to request. Its default is small and silently truncates long prompts.
    num_ctx: int = Field(16384, ge=2048)
    # OpenAI-compatible: how to ask for JSON. Not every server supports json_schema.
    structured_output: Literal["json_schema", "json_object", "none"] = "json_schema"
    strict_schema: bool = False
    max_tokens_field: str = "max_tokens"  # some newer APIs call it max_completion_tokens
    extra_body: dict[str, Any] = Field(default_factory=dict)  # merged into every request
    pricing: dict[str, ModelPrice] = Field(default_factory=dict)  # by model name

    @field_validator("base_url")
    @classmethod
    def _base_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"invalid provider base_url: {value!r}")
        return value.rstrip("/")

    @field_validator("api_key_env")
    @classmethod
    def _api_key_env(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_NAME_RE.match(value):
            raise ValueError("api_key_env must be the NAME of a variable in .env, e.g. OPENAI_API_KEY")
        return value


class StrategyConfig(_Model):
    """One configured strategy. ``random`` expands into one instance per seed."""

    name: str
    type: Literal["buy_hold", "equal_weight", "momentum", "random", "llm_trader", "llm_analyst"]
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    flags: SnapshotFlags = SnapshotFlags()
    # LLM strategies only: which endpoint, which model, which prompt file (prompts/<prompt>.md).
    provider: str | None = None
    model: str | None = None
    prompt: str | None = None
    temperature: float | None = Field(0.2, ge=0, le=2.0)  # null: do not send a temperature
    max_tokens: int = Field(2000, ge=64)
    # Per-strategy risk limits. They go through the same risk engine and are logged with
    # every decision.
    risk_overrides: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _NAME_RE.match(value):
            raise ValueError(f"invalid strategy name {value!r}: use lowercase letters, digits and underscores")
        return value

    @model_validator(mode="after")
    def _typed_params(self) -> StrategyConfig:
        self.typed_params()  # fail at startup on a bad or misspelled parameter
        llm_fields = {"provider": self.provider, "model": self.model, "prompt": self.prompt}
        if self.is_llm:
            missing = [key for key, value in llm_fields.items() if not value]
            if missing:
                raise ValueError(f"strategy {self.name}: {self.type} needs {', '.join(missing)}")
            if not _PROMPT_RE.match(self.prompt or ""):
                raise ValueError(f"strategy {self.name}: prompt must be a versioned name like 'trader_v1'")
        else:
            given = [key for key, value in llm_fields.items() if value]
            if given:
                raise ValueError(f"strategy {self.name}: {', '.join(given)} only apply to LLM strategies")
        return self

    @property
    def is_llm(self) -> bool:
        return self.type in LLM_TYPES

    def typed_params(self) -> Any:
        return STRATEGY_PARAMS[self.type].model_validate(self.params)

    def instance_names(self) -> list[str]:
        if self.type == "random":
            return [f"{self.name}_s{seed}" for seed in self.typed_params().seed_list]
        return [self.name]


def default_strategies() -> list[StrategyConfig]:
    return [
        # The benchmark: exempt from the single-ticker cap and the kill switch, otherwise it
        # would not be a buy-and-hold SPY benchmark.
        StrategyConfig(
            name="buy_hold_spy",
            type="buy_hold",
            params={"symbol": "SPY"},
            risk_overrides={"max_weight_per_ticker": 1.0, "kill_switch_drawdown": 1.0},
        ),
        StrategyConfig(name="equal_weight", type="equal_weight"),
        StrategyConfig(name="momentum", type="momentum", params={"top_n": 3, "lookback_days": 60}),
        StrategyConfig(name="random", type="random", params={"seeds": 10, "fraction": 0.25}),
    ]


class ReportingConfig(_Model):
    risk_free_rate: float = Field(0.0, ge=0, le=0.2)  # annual, used for the Sharpe ratio
    discord_daily_report: bool = True  # sent by the mark job when DISCORD_WEBHOOK_URL is set
    discord_error_alerts: bool = True


class MirrorConfig(_Model):
    """Optionally copy ONE strategy's fills to the Alpaca paper account, for comparison only.
    Results are always judged on the shadow ledger."""

    enabled: bool = False
    strategy: str | None = None  # a strategy instance name, e.g. llm_trader_local or random_s0


SEC_UA_PLACEHOLDER = "papertrade-research contact@example.com"
# Rough tokens used by the base snapshot plus the prompt text, on top of the extras.
BASE_PROMPT_TOKENS = 3000
DEFAULT_TOKEN_CAPS = {
    "fundamentals": 1200, "calendar": 600, "macro": 600,
    "options_sentiment": 800, "article_text": 2500, "web_search": 1500,
}  # fmt: skip


class MacroConfig(_Model):
    """FRED series for the macro section, in priority order (highest first)."""

    series: list[str] = Field(default_factory=lambda: [
        "DFF", "DGS10", "DGS2", "VIXCLS", "BAMLH0A0HYM2", "CPIAUCSL", "UNRATE", "DFII10", "T5YIE",
    ])  # fmt: skip
    # Daily market series (FRED publishes day D's value on the next business morning).
    daily_lag_days: int = Field(1, ge=0)
    # Revised monthly series: used only when ALFRED has no vintage dates for them. A value is
    # taken as known this many days after the observation date (a month's first day), so it is
    # deliberately later than the real release. Series listed here are fetched as initial releases.
    publication_lag_days: dict[str, int] = Field(default_factory=lambda: {"CPIAUCSL": 45, "UNRATE": 40})

    @field_validator("series")
    @classmethod
    def _series(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value) or not all(re.fullmatch(r"[A-Z0-9_]{1,40}", s) for s in value):
            raise ValueError("macro.series: distinct FRED series ids like DGS10")
        return value


class MarketEvent(_Model):
    event: Literal["FOMC", "CPI", "NFP", "GDP", "PCE"]
    date: Date


class CalendarConfig(_Model):
    """The calendar section: earnings dates and the market-wide events of the next days."""

    source: Literal["finnhub"] = "finnhub"  # earnings dates (FINNHUB_API_KEY in .env); the extension point
    earnings_window_days: int = Field(7, ge=1)  # earnings_within_n_days is true up to this many days ahead
    market_events: Literal["fred", "static"] = "static"  # where CPI/NFP/GDP/PCE dates come from; FOMC is always static
    market_window_days: int = Field(7, ge=1)
    # Scheduled macro dates are known this many days before they happen (agencies publish months ahead).
    schedule_lead_days: int = Field(30, ge=0)
    refresh_hours: int = Field(24, ge=1)  # live decide re-downloads at most this often
    # TODO: add the 2027 FOMC dates and the 2026/2027 CPI, NFP, GDP and PCE dates from the agencies'
    # published calendars; none is guessed here. 2026-12-09 is the second day of the Dec 8-9 FOMC meeting.
    static_events: list[MarketEvent] = Field(default_factory=lambda: [MarketEvent(event="FOMC", date=Date(2026, 12, 9))])


class OptionsConfig(_Model):
    """The options and sentiment section (chains come from yfinance: ``pip install -e .[options]``)."""

    min_dte: int = Field(7, ge=0)  # the nearest expiry at least this far out (avoids expiry-day noise)
    max_dte: int = Field(45, ge=1)  # put/call ratios use the expiries within this many days
    risk_free_rate: float = 0.0  # for the Black-Scholes delta behind the 25-delta skew
    history_days: int = Field(252, ge=1)  # stored daily ATM IV values behind the IV percentile
    min_history_days: int = Field(60, ge=1)  # the percentile stays null until this many days are stored
    # Decision: the chain is captured by the mark job (16:15, post-close), so decide on day D reads the chain of
    # D-1. Measured in New York calendar days: 3 lets a Monday decide use Friday's close; a holiday weekend (4 days)
    # can still go stale, and then the fields read unavailable.
    max_age_days: int = Field(3, ge=0)
    calls_per_second: float = Field(1.0, gt=0)  # yfinance rate limit


class ArticleTextConfig(_Model):
    """The article-text section: full text of the newest articles per ticker (Alpaca content, else the page)."""

    top_k: int = Field(3, ge=1)  # articles per ticker
    max_chars: int = Field(1500, ge=100)  # per article, after cleaning
    lookback_hours: int = Field(72, ge=1)
    user_agent: str = SEC_UA_PLACEHOLDER  # sent when fetching pages and robots.txt: put your own contact
    fetch_timeout_seconds: float = Field(10.0, gt=0)
    max_fetch_bytes: int = Field(2_000_000, ge=1000)
    calls_per_second: float = Field(1.0, gt=0)  # page fetches; robots.txt too
    respect_robots: bool = True
    # Optional cached summary instead of the truncated body: a provider from ``providers`` and a model.
    summarizer_provider: str | None = None
    summarizer_model: str | None = None
    summary_max_chars: int = Field(600, ge=50)

    @model_validator(mode="after")
    def _summarizer(self) -> ArticleTextConfig:
        if self.summarizer_provider and not self.summarizer_model:
            raise ValueError("article_text.summarizer_provider needs summarizer_model")
        return self


class WebSearchConfig(_Model):
    """Web search (flag ``enable_web_search``): the model proposes queries, code runs them within hard limits.

    Every limit is enforced in code. Live only: a dry run with the flag on is refused."""

    provider: Literal["tavily", "brave"] = "tavily"  # TAVILY_API_KEY / BRAVE_API_KEY in .env
    research_prompt: str = "research_v1"  # prompts/<research_prompt>.md, locked like the decision prompts
    max_queries: int = Field(3, ge=1)  # a longer plan is cut to its first max_queries
    results_per_query: int = Field(3, ge=1)
    max_chars_per_result: int = Field(1200, ge=100)
    max_chars_total: int = Field(6000, ge=100)  # all results together, before the section token cap
    min_content_chars: int = Field(200, ge=0)  # shorter provider text: the page itself is fetched
    daily_budget_usd: float = Field(1.0, ge=0)  # searches + research calls, all strategies, per New York date
    cost_per_query_usd: float = Field(0.008, ge=0)
    timeout_seconds: float = Field(15.0, gt=0)

    @field_validator("research_prompt")
    @classmethod
    def _prompt(cls, value: str) -> str:
        if not _PROMPT_RE.match(value):
            raise ValueError("research_prompt must be a versioned name like 'research_v1'")
        return value


class ExtrasConfig(_Model):
    """Settings for the optional snapshot sections (see ``SnapshotFlags``).

    Every read these modules make uses the snapshot's ``data_cutoff`` (which already
    includes ``data_delay_days``), never the decision time.
    """

    # SEC EDGAR requires a descriptive User-Agent with a contact address. Put your own here.
    sec_user_agent: str = SEC_UA_PLACEHOLDER
    # Symbols that are funds, not companies (no fundamentals, different options handling).
    etf_symbols: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "IWM", "TLT", "GLD"])
    # Token cap per section. The key order is the section priority, highest first: when the
    # total is over ``max_total_tokens``, the last sections lose items first.
    token_caps: dict[str, int] = Field(default_factory=lambda: dict(DEFAULT_TOKEN_CAPS))
    max_total_tokens: int = Field(7000, ge=100)
    fundamentals_refresh_hours: int = Field(24, ge=1)  # live decide re-downloads SEC facts at most this often
    macro: MacroConfig = MacroConfig()
    calendar: CalendarConfig = CalendarConfig()
    options: OptionsConfig = OptionsConfig()
    article_text: ArticleTextConfig = ArticleTextConfig()
    web_search: WebSearchConfig = WebSearchConfig()

    @field_validator("etf_symbols")
    @classmethod
    def _etfs(cls, value: list[str]) -> list[str]:
        symbols = [str(s).strip().upper() for s in value]
        for symbol in symbols:
            if not _SYMBOL_RE.match(symbol):
                raise ValueError(f"invalid ticker symbol: {symbol!r}")
        return symbols

    @field_validator("token_caps")
    @classmethod
    def _caps(cls, value: dict[str, int]) -> dict[str, int]:
        sections = set(EXTRAS_FLAGS.values())
        unknown = sorted(set(value) - sections)
        if unknown or any(cap < 0 for cap in value.values()):
            raise ValueError(f"token_caps: unknown sections {unknown} or negative caps; sections are {sorted(sections)}")
        # Sections left out keep their default cap and go after the listed ones.
        return {**value, **{s: c for s, c in DEFAULT_TOKEN_CAPS.items() if s not in value}}


class Settings(_Model):
    experiment: ExperimentConfig = ExperimentConfig()
    universe: list[str] = Field(default_factory=lambda: list(DEFAULT_UNIVERSE))
    market_symbol: str = "SPY"
    alpaca: AlpacaConfig = AlpacaConfig()
    data: DataConfig = DataConfig()
    features: FeatureConfig = FeatureConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    risk: RiskConfig = RiskConfig()
    costs: CostConfig = CostConfig()
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    strategies: list[StrategyConfig] = Field(default_factory=default_strategies)
    reporting: ReportingConfig = ReportingConfig()
    mirror: MirrorConfig = MirrorConfig()
    extras: ExtrasConfig = ExtrasConfig()

    @field_validator("universe")
    @classmethod
    def _universe(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("universe must not be empty")
        symbols = [str(s).strip().upper() for s in value]
        for symbol in symbols:
            if not _SYMBOL_RE.match(symbol):
                raise ValueError(f"invalid ticker symbol: {symbol!r}")
        if len(set(symbols)) != len(symbols):
            raise ValueError("universe contains duplicate symbols")
        return symbols

    @field_validator("market_symbol")
    @classmethod
    def _market_symbol(cls, value: str) -> str:
        symbol = value.strip().upper()
        if not _SYMBOL_RE.match(symbol):
            raise ValueError(f"invalid market symbol: {value!r}")
        return symbol

    @model_validator(mode="after")
    def _symbol_budget(self) -> Settings:
        if len(self.data_symbols) > self.alpaca.max_symbols:
            raise ValueError(
                f"{len(self.data_symbols)} symbols exceed alpaca.max_symbols="
                f"{self.alpaca.max_symbols} (free tier limit is 30)"
            )
        if self.data.news_backfill_hours < self.features.news_lookback_hours:
            raise ValueError(
                "data.news_backfill_hours must be >= features.news_lookback_hours, "
                "otherwise headlines the snapshot should show are never fetched"
            )
        names = [name for strategy in self.strategies for name in strategy.instance_names()]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate strategy names: {duplicates}")
        for strategy in self.strategies:
            self.risk.with_overrides(strategy.risk_overrides)  # validate overrides at startup
            if strategy.type == "buy_hold" and strategy.typed_params().symbol not in self.universe:
                raise ValueError(f"strategy {strategy.name}: symbol must be in the universe")
            if strategy.type == "momentum" and strategy.typed_params().top_n > len(self.universe):
                raise ValueError(f"strategy {strategy.name}: top_n exceeds the universe size")
            if strategy.is_llm and strategy.provider not in self.providers:
                raise ValueError(f"strategy {strategy.name}: unknown provider {strategy.provider!r}")
            if strategy.is_llm and strategy.flags.extras_sections():
                # num_ctx is only sent to Ollama; other providers manage their own context.
                provider = self.providers[strategy.provider or ""]
                needed = self.extras.max_total_tokens + BASE_PROMPT_TOKENS
                if provider.type == "ollama" and needed >= provider.num_ctx:
                    raise ValueError(
                        f"strategy {strategy.name}: extras.max_total_tokens + {BASE_PROMPT_TOKENS} (base snapshot "
                        f"and prompt) = {needed} must be below provider {strategy.provider!r} num_ctx={provider.num_ctx}"
                    )
            if strategy.flags.include_fundamentals and self.extras.sec_user_agent == SEC_UA_PLACEHOLDER:
                log.warning("strategy %s uses fundamentals but extras.sec_user_agent is still the placeholder; "
                            "SEC may block requests: put your own contact in config.yaml", strategy.name)
        summarizer = self.extras.article_text.summarizer_provider
        if summarizer and summarizer not in self.providers:
            raise ValueError(f"extras.article_text.summarizer_provider: unknown provider {summarizer!r}")
        for name in self.providers:
            if not _NAME_RE.match(name):
                raise ValueError(f"invalid provider name {name!r}")
        if self.mirror.enabled:
            enabled = [n for s in self.strategies if s.enabled for n in s.instance_names()]
            if self.mirror.strategy not in enabled:
                raise ValueError(
                    f"mirror.strategy must name one enabled strategy instance, got {self.mirror.strategy!r}; "
                    f"choose from: {', '.join(enabled)}"
                )
        return self

    @property
    def data_symbols(self) -> list[str]:
        """Universe plus the market symbol (if it is not already in the universe)."""
        extra = [] if self.market_symbol in self.universe else [self.market_symbol]
        return [*self.universe, *extra]


# --------------------------------------------------------------------------- secrets


class Secrets:
    """Values from ``.env``. Never printed; ``repr`` shows names only."""

    # Names the harness itself uses. Provider keys are looked up by the name in config.yaml.
    ALPACA_API_KEY = "ALPACA_API_KEY"
    ALPACA_SECRET_KEY = "ALPACA_SECRET_KEY"
    DISCORD_WEBHOOK_URL = "DISCORD_WEBHOOK_URL"
    FRED_API_KEY = "FRED_API_KEY"
    FINNHUB_API_KEY = "FINNHUB_API_KEY"
    TAVILY_API_KEY = "TAVILY_API_KEY"
    BRAVE_API_KEY = "BRAVE_API_KEY"

    def __init__(self, values: Mapping[str, str | None] | None = None) -> None:
        self._values = {k: v.strip() for k, v in (values or {}).items() if v and v.strip()}
        register_secrets(self._values.values())

    def get(self, name: str) -> str | None:
        return self._values.get(name)

    def require(self, name: str) -> str:
        value = self._values.get(name)
        if not value:
            raise ConfigError(f"missing secret {name}: set it in .env")
        return value

    def names(self) -> list[str]:
        return sorted(self._values)

    def items(self) -> Iterator[tuple[str, str]]:
        return iter(self._values.items())

    def __repr__(self) -> str:
        return f"Secrets(names={self.names()}, values=<hidden>)"

    __str__ = __repr__


@dataclass(frozen=True)
class Runtime:
    """Validated settings + secrets + the directory relative paths resolve against."""

    settings: Settings
    secrets: Secrets
    root: Path

    @property
    def db_path(self) -> Path:
        return self.resolve(self.settings.experiment.db_path)

    @property
    def prompts_dir(self) -> Path:
        return self.root / "prompts"

    @property
    def log_dir(self) -> Path:
        return self.root / "logs"

    def resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.root / path


# --------------------------------------------------------------------------- paper-only guard


def check_paper_url(url: str, where: str) -> None:
    """Raise :class:`LiveTradingRefused` unless ``url`` is exactly the Alpaca paper endpoint."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        parts, host, port = None, "", None
    ok = (
        parts is not None
        and parts.scheme == "https"
        and host == PAPER_HOST
        and port in (None, 443)
        and not parts.username
        and not parts.password
        and parts.path in ("", "/")
        and not parts.query
        and not parts.fragment
    )
    if not ok:
        raise LiveTradingRefused(
            f"REFUSING TO START: {where} is {url!r}, which is not the Alpaca paper endpoint "
            f"({PAPER_URL}). This harness is paper-trading only."
        )


def _walk_strings(node: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield from _walk_strings(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list | tuple):
        for index, value in enumerate(node):
            yield from _walk_strings(value, f"{path}[{index}]")
    elif isinstance(node, str):
        yield path, node


def _walk_keys(node: Any, path: str = "") -> Iterator[tuple[str, str, Any]]:
    if isinstance(node, Mapping):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            yield here, str(key), value
            yield from _walk_keys(value, here)
    elif isinstance(node, list | tuple):
        for index, value in enumerate(node):
            yield from _walk_keys(value, f"{path}[{index}]")


def _is_alpaca_url_var(name: str) -> bool:
    upper = name.upper()
    return ("ALPACA" in upper or "APCA" in upper) and ("URL" in upper or "ENDPOINT" in upper)


def enforce_paper_only(
    settings: Settings,
    secrets: Secrets,
    raw_config: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Refuse to start if anything could direct Alpaca traffic at a non-paper endpoint.

    Checks, in order:
      1. ``alpaca.base_url`` in the validated settings.
      2. Every string anywhere in config.yaml that mentions ``alpaca.markets``.
      3. Alpaca URL variables in ``.env`` and in the process environment
         (e.g. ``APCA_API_BASE_URL``), plus any ``.env`` value mentioning ``alpaca.markets``.
      4. The API key ID: Alpaca live key IDs start with ``AK`` (paper key IDs with ``PK``).
    """
    check_paper_url(settings.alpaca.base_url, "config alpaca.base_url")

    for path, value in _walk_strings(raw_config or {}):
        if "alpaca.markets" in value.lower():
            check_paper_url(value, f"config {path}")

    for name, value in secrets.items():
        if _is_alpaca_url_var(name) or "alpaca.markets" in value.lower():
            check_paper_url(value, f".env {name}")

    for name, value in (environ or {}).items():
        if _is_alpaca_url_var(name) and value.strip():
            check_paper_url(value, f"environment variable {name}")

    key_id = secrets.get(Secrets.ALPACA_API_KEY)
    if key_id and key_id.upper().startswith("AK"):
        raise LiveTradingRefused(
            "REFUSING TO START: ALPACA_API_KEY looks like a LIVE key (live key IDs start with "
            "'AK', paper key IDs with 'PK'). This harness is paper-trading only."
        )


def _reject_secrets_in_config(raw_config: Mapping[str, Any]) -> None:
    for path, key, value in _walk_keys(raw_config):
        if key.lower() in _SECRET_KEYS and value not in (None, ""):
            raise ConfigError(
                f"config.yaml must not contain secrets (found key {path!r}). "
                "Put the value in .env and reference it by variable name."
            )
    for path, value in _walk_strings(raw_config):
        if "discord.com/api/webhooks" in value.lower() or "discordapp.com/api/webhooks" in value.lower():
            raise ConfigError(
                f"config.yaml must not contain the Discord webhook URL (found at {path!r}). "
                "Set DISCORD_WEBHOOK_URL in .env instead."
            )


# --------------------------------------------------------------------------- loading


def load_runtime(
    config_path: str | Path = "config.yaml",
    env_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Runtime:
    """Load and validate settings and secrets. Raises :class:`ConfigError` if anything is off.

    ``env_path`` defaults to ``.env`` next to the config file. Secrets come from that file
    only. ``environ`` (default: the process environment) is inspected solely by the
    paper-only guard.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    root = config_path.resolve().parent

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{config_path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a mapping at the top level")

    _reject_secrets_in_config(raw)

    env_file = Path(env_path) if env_path is not None else root / ".env"
    # interpolate=False: values are literal, and nothing is pulled in from the process environment.
    secrets = Secrets(dotenv_values(env_file, interpolate=False) if env_file.is_file() else {})

    # Run the URL part of the guard on the raw file first, so a live URL is reported as such
    # even if the file also has unrelated validation problems.
    for path, value in _walk_strings(raw):
        if "alpaca.markets" in value.lower():
            check_paper_url(value, f"config {path}")

    try:
        settings = Settings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid {config_path.name}:\n{exc}") from exc

    enforce_paper_only(settings, secrets, raw, os.environ if environ is None else environ)
    return Runtime(settings=settings, secrets=secrets, root=root)
