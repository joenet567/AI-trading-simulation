"""Config loading, the paper-only startup guard, and secret hygiene."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from papertrade.config import (
    DEFAULT_UNIVERSE,
    PAPER_URL,
    ConfigError,
    LiveTradingRefused,
    Secrets,
    Settings,
    check_paper_url,
    load_runtime,
)
from papertrade.redact import MASK, RedactingFormatter, redact

REPO = Path(__file__).resolve().parents[1]


def write_config(tmp_path: Path, body: str = "", env: str | None = None) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    if env is not None:
        (tmp_path / ".env").write_text(env, encoding="utf-8")
    return path


# ------------------------------------------------------------------ defaults


def test_empty_config_gives_spec_defaults(tmp_path):
    runtime = load_runtime(write_config(tmp_path), environ={})
    s = runtime.settings
    assert s.universe == DEFAULT_UNIVERSE
    assert s.alpaca.base_url == PAPER_URL
    assert s.alpaca.feed == "iex"
    assert s.experiment.initial_cash == 100_000
    assert (s.risk.max_weight_per_ticker, s.risk.max_daily_turnover) == (0.20, 0.30)
    assert (s.risk.min_trade_weight, s.risk.kill_switch_drawdown) == (0.01, 0.15)
    assert (s.costs.half_spread_bps, s.costs.slippage_bps, s.costs.fee_per_order) == (2, 5, 0)
    assert s.schedule.timezone == "America/New_York"
    assert runtime.db_path == tmp_path / "data" / "papertrade.sqlite"


def test_shipped_config_yaml_loads_and_is_consistent(tmp_path):
    # config.yaml is the live experiment config: strategies, providers and their params may be tuned.
    shipped = load_runtime(REPO / "config.yaml", env_path=tmp_path / "absent.env", environ={}).settings
    defaults = Settings()
    strip = {"strategies": [], "providers": {}}
    assert shipped.model_copy(update=strip) == defaults.model_copy(update=strip)

    llm_types = {"llm_trader", "llm_analyst"}
    baselines = [(s.name, s.type) for s in shipped.strategies if s.enabled and s.type not in llm_types]
    assert baselines == [(s.name, s.type) for s in defaults.strategies]
    llms = [s for s in shipped.strategies if s.type in llm_types]
    assert llms
    for s in llms:
        assert s.provider in shipped.providers, s.name
        assert (REPO / "prompts" / f"{s.prompt}.md").is_file(), s.name
    assert shipped.providers["ollama_local"].base_url == "http://localhost:11434"


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="max_wieght"):
        load_runtime(write_config(tmp_path, "risk:\n  max_wieght_per_ticker: 0.5\n"), environ={})


def test_scheduler_timezone_cannot_be_changed(tmp_path):
    with pytest.raises(ConfigError):
        load_runtime(write_config(tmp_path, "schedule:\n  timezone: Australia/Sydney\n"), environ={})


def test_universe_is_validated(tmp_path):
    with pytest.raises(ConfigError, match="duplicate"):
        load_runtime(write_config(tmp_path, "universe: [SPY, spy]\n"), environ={})
    with pytest.raises(ConfigError, match="invalid ticker"):
        load_runtime(write_config(tmp_path, "universe: ['SP Y']\n"), environ={})
    too_many = ", ".join(f"T{i}" for i in range(31))
    with pytest.raises(ConfigError, match="free tier"):
        load_runtime(write_config(tmp_path, f"universe: [{too_many}]\n"), environ={})


def test_market_symbol_outside_universe_is_still_fetched():
    s = Settings(universe=["AAPL", "MSFT"], market_symbol="SPY", strategies=[])
    assert s.data_symbols == ["AAPL", "MSFT", "SPY"]
    assert Settings(universe=["SPY", "AAPL"], strategies=[]).data_symbols == ["SPY", "AAPL"]


def test_risk_overrides_are_validated():
    base = Settings().risk
    assert base.with_overrides({"max_weight_per_ticker": 1.0}).max_weight_per_ticker == 1.0
    assert base.with_overrides(None) is base
    with pytest.raises(ValueError):
        base.with_overrides({"max_gross_exposure": 1.5})  # leverage is never allowed
    with pytest.raises(ValueError):
        base.with_overrides({"no_such_limit": 1})


# ------------------------------------------------------------------ paper-only guard


@pytest.mark.parametrize(
    "url",
    [
        "https://api.alpaca.markets",  # the live endpoint
        "https://api.alpaca.markets/v2",
        "http://paper-api.alpaca.markets",  # not https
        "https://paper-api.alpaca.markets.evil.example",  # lookalike host
        "https://evil.example/paper-api.alpaca.markets",
        "https://user:pw@paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets:8443",
        "https://paper-api.alpaca.markets/v2",  # only the bare endpoint is accepted
        "https://broker-api.alpaca.markets",
        "wss://api.alpaca.markets/stream",
        "paper-api.alpaca.markets",
        "",
    ],
)
def test_non_paper_alpaca_url_refuses_to_start(tmp_path, url):
    config = write_config(tmp_path, f"alpaca:\n  base_url: '{url}'\n")
    with pytest.raises(LiveTradingRefused, match="REFUSING TO START"):
        load_runtime(config, environ={})


@pytest.mark.parametrize("url", [PAPER_URL, PAPER_URL + "/", "https://PAPER-API.alpaca.markets"])
def test_paper_url_is_accepted(url):
    check_paper_url(url, "test")


def test_live_url_anywhere_in_config_refuses_even_with_other_errors(tmp_path):
    # An unknown section holding a live URL must be reported as a live-trading refusal.
    config = write_config(tmp_path, "sneaky:\n  endpoints: ['https://api.alpaca.markets']\n")
    with pytest.raises(LiveTradingRefused):
        load_runtime(config, environ={})


@pytest.mark.parametrize("name", ["APCA_API_BASE_URL", "ALPACA_BASE_URL", "ALPACA_API_ENDPOINT"])
def test_live_url_in_environment_refuses_to_start(tmp_path, name):
    with pytest.raises(LiveTradingRefused, match=name):
        load_runtime(write_config(tmp_path), environ={name: "https://api.alpaca.markets"})


def test_paper_url_in_environment_is_fine(tmp_path):
    load_runtime(write_config(tmp_path), environ={"APCA_API_BASE_URL": PAPER_URL})


def test_live_url_in_dotenv_refuses_to_start(tmp_path):
    config = write_config(tmp_path, env="APCA_API_BASE_URL=https://api.alpaca.markets\n")
    with pytest.raises(LiveTradingRefused, match=".env"):
        load_runtime(config, environ={})


def test_live_api_key_refuses_to_start(tmp_path):
    config = write_config(tmp_path, env="ALPACA_API_KEY=AKLIVEKEY1234567890\nALPACA_SECRET_KEY=s3cr3tvalue\n")
    with pytest.raises(LiveTradingRefused, match="LIVE key") as excinfo:
        load_runtime(config, environ={})
    assert "AKLIVEKEY1234567890" not in str(excinfo.value)


def test_paper_api_key_is_accepted(tmp_path):
    config = write_config(tmp_path, env="ALPACA_API_KEY=PKPAPERKEY123456789\nALPACA_SECRET_KEY=s3cr3tvalue\n")
    runtime = load_runtime(config, environ={})
    assert runtime.secrets.require("ALPACA_API_KEY") == "PKPAPERKEY123456789"


# ------------------------------------------------------------------ secrets


@pytest.mark.parametrize(
    "body",
    [
        "alpaca:\n  api_key: PK123\n",
        "providers:\n  cloud:\n    api_key: sk-abc\n",
        "discord:\n  webhook_url: https://discord.com/api/webhooks/1/abc\n",
        "notes: 'https://discord.com/api/webhooks/1/abc'\n",
    ],
)
def test_secrets_in_config_yaml_are_rejected(tmp_path, body):
    with pytest.raises(ConfigError, match="must not contain"):
        load_runtime(write_config(tmp_path, body), environ={})


def test_secrets_come_from_dotenv_only_not_the_process_environment(tmp_path):
    config = write_config(tmp_path, env="ALPACA_API_KEY=PKFROMDOTENV000001\n")
    runtime = load_runtime(config, environ={"ALPACA_SECRET_KEY": "from-process-env", "DISCORD_WEBHOOK_URL": "x"})
    assert runtime.secrets.get("ALPACA_API_KEY") == "PKFROMDOTENV000001"
    assert runtime.secrets.get("ALPACA_SECRET_KEY") is None
    with pytest.raises(ConfigError, match="ALPACA_SECRET_KEY"):
        runtime.secrets.require("ALPACA_SECRET_KEY")


def test_secrets_never_appear_in_repr_or_logs(tmp_path, caplog):
    webhook = "https://discord.com/api/webhooks/123456/very-secret-token"
    config = write_config(tmp_path, env=f"ALPACA_SECRET_KEY=supersecretvalue42\nDISCORD_WEBHOOK_URL={webhook}\n")
    runtime = load_runtime(config, environ={})

    assert "supersecretvalue42" not in repr(runtime.secrets)
    assert "supersecretvalue42" not in str(runtime)
    assert "very-secret-token" not in repr(runtime)

    # A third-party exception that embeds the webhook URL must come out masked.
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "POST %s failed with key %s", (webhook, "supersecretvalue42"), None)
    rendered = RedactingFormatter("%(message)s").format(record)
    assert webhook not in rendered and "supersecretvalue42" not in rendered
    assert rendered.count(MASK) == 2
    assert redact(f"error for url '{webhook}'") == f"error for url '{MASK}'"


def test_secrets_object_hides_values():
    secrets = Secrets({"A_KEY": "abcdef123456", "EMPTY": "", "NONE": None})
    assert secrets.names() == ["A_KEY"]
    assert "abcdef123456" not in f"{secrets} {secrets!r}"


def test_dotenv_values_are_literal_with_no_expansion_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME_SECRET", "from-process-environment")
    config = write_config(tmp_path, env="ALPACA_SECRET_KEY=abc${HOME_SECRET}$xyz\n")
    assert load_runtime(config, environ={}).secrets.get("ALPACA_SECRET_KEY") == "abc${HOME_SECRET}$xyz"


def test_news_fetch_window_must_cover_the_feature_lookback(tmp_path):
    body = "data:\n  news_backfill_hours: 24\nfeatures:\n  news_lookback_hours: 72\n"
    with pytest.raises(ConfigError, match="news_backfill_hours"):
        load_runtime(write_config(tmp_path, body), environ={})
