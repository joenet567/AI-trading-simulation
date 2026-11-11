from __future__ import annotations

import pytest

from papertrade import redact
from papertrade.config import Settings
from papertrade.db import open_db


@pytest.fixture(autouse=True)
def _clean_secret_registry():
    redact.clear_secrets()
    yield
    redact.clear_secrets()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail fast if any test tries to open a socket."""
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("tests must not make network calls")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def conn():
    connection = open_db(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def settings() -> Settings:
    return Settings(universe=["AAA", "BBB", "SPY"], market_symbol="SPY")
