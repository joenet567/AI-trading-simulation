"""There must be no live-trading code path at all. These tests read the source to prove it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from papertrade.config import PAPER_URL, LiveTradingRefused, Runtime, Secrets, Settings
from papertrade.data import alpaca_source

PACKAGE = Path(__file__).resolve().parents[1] / "papertrade"
SOURCES = sorted(PACKAGE.rglob("*.py"))

FORBIDDEN = [
    (re.compile(r"paper\s*=\s*False"), "paper=False"),
    (re.compile(r"TRADING_LIVE|TRADING_STREAM_LIVE|BROKER_PRODUCTION"), "live endpoint constant"),
    (re.compile(r"(?<![\w-])api\.alpaca\.markets"), "live Alpaca host"),
    (re.compile(r"BrokerClient|TradingStream"), "broker/streaming trading client"),
]


def test_package_has_sources():
    assert len(SOURCES) >= 8


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_source_has_no_live_trading_reference(path):
    text = path.read_text(encoding="utf-8")
    for pattern, label in FORBIDDEN:
        assert not pattern.search(text), f"{path.name} references {label}"


def test_trading_client_is_only_built_in_one_guarded_place():
    users = [p.name for p in SOURCES if re.search(r"\bTradingClient\(", p.read_text(encoding="utf-8"))]
    assert users == ["alpaca_source.py"]
    body = (PACKAGE / "data" / "alpaca_source.py").read_text(encoding="utf-8")
    assert body.count("TradingClient(") == 1
    assert "paper=True" in body and "url_override=PAPER_URL" in body


def _runtime(tmp_path, **settings) -> Runtime:
    secrets = Secrets({"ALPACA_API_KEY": "PKTESTKEY000000001", "ALPACA_SECRET_KEY": "testsecret0001"})
    return Runtime(settings=Settings(**settings), secrets=secrets, root=tmp_path)


def test_trading_client_points_at_paper(tmp_path):
    client = alpaca_source.make_trading_client(_runtime(tmp_path))
    assert str(getattr(client._base_url, "value", client._base_url)) == PAPER_URL
    assert client._sandbox is True


def test_adapter_refuses_settings_that_bypassed_the_loader(tmp_path):
    # Settings built by hand (not via load_runtime) with a live URL are still refused.
    runtime = _runtime(tmp_path, alpaca={"base_url": "https://api.alpaca" + ".markets"})
    with pytest.raises(LiveTradingRefused):
        alpaca_source.make_trading_client(runtime)
    with pytest.raises(LiveTradingRefused):
        alpaca_source.AlpacaSource(runtime)


def test_adapter_refuses_live_key_even_with_paper_url(tmp_path):
    secrets = Secrets({"ALPACA_API_KEY": "AKLIVEKEY000000001", "ALPACA_SECRET_KEY": "testsecret0001"})
    with pytest.raises(LiveTradingRefused):
        alpaca_source.AlpacaSource(Runtime(settings=Settings(), secrets=secrets, root=tmp_path))
