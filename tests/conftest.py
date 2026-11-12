from __future__ import annotations

import socket

import pytest

from papertrade import redact
from papertrade.config import Settings
from papertrade.db import open_db


@pytest.fixture(autouse=True)
def _clean_secret_registry():
    redact.clear_secrets()
    yield
    redact.clear_secrets()


_REAL_CONNECT = socket.socket.connect
_REAL_CREATE_CONNECTION = socket.create_connection
LOOPBACK = ("127.0.0.1", "::1", "localhost")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail fast if any test tries to open a socket."""

    def refuse(*args, **kwargs):
        raise AssertionError("tests must not make network calls")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def allow_loopback(monkeypatch):
    """Allow connections to this machine only (for testing the dashboard's own HTTP server)."""

    def connect(sock, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK:
            raise AssertionError("tests must not make network calls")
        return _REAL_CONNECT(sock, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", _REAL_CREATE_CONNECTION)


@pytest.fixture
def conn():
    connection = open_db(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def settings() -> Settings:
    return Settings(universe=["AAA", "BBB", "SPY"], market_symbol="SPY")
