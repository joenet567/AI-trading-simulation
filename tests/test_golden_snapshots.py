"""Golden regression: with every extras flag off, snapshots must stay byte-identical.

``tests/golden/snapshots_v1.json`` was generated with the code as it was BEFORE the optional
data modules were added. Do not regenerate it to make this test pass: a difference means the
baseline snapshot (and therefore every stored hash and replay) changed.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from papertrade.config import Settings, SnapshotFlags
from papertrade.data.ingest import ingest_news
from papertrade.features import all_cash_portfolio, build_snapshot, portfolio_state
from tests.helpers import FakeSource, news_item, ny, seed_daily, weekdays

GOLDEN = Path(__file__).parent / "golden" / "snapshots_v1.json"
DAYS = weekdays(date(2026, 1, 5), 90)
HISTORY, TODAY = DAYS[:-1], DAYS[-1]
T = ny(TODAY, "09:00")
CASES = {
    "news_on_delay_0": SnapshotFlags(include_news=True, data_delay_days=0),
    "news_off_delay_2": SnapshotFlags(include_news=False, data_delay_days=2),
}


def price(symbol: str, i: int) -> float:
    return {"AAA": 100.0, "BBB": 50.0, "SPY": 400.0}[symbol] + 0.5 * i + (i * 7) % 5 - 2


def build_all(conn) -> dict[str, dict[str, str]]:
    settings = Settings(universe=["AAA", "BBB", "SPY"], market_symbol="SPY")
    seed_daily(conn, settings.data_symbols, HISTORY, price, lambda s, i: 1_000_000.0 + 1000.0 * (i % 9))
    src = FakeSource()
    src.news = [
        news_item(1, T - timedelta(hours=50), "AAA beats estimates", ("AAA",), source="wire-a"),
        news_item(2, T - timedelta(hours=5), "BBB and AAA announce deal", ("AAA", "BBB"), source="wire-b"),
        news_item(3, T - timedelta(minutes=1), "SPY edges up premarket", ("SPY",)),
    ]
    ingest_news(conn, src, settings.data_symbols, T - timedelta(days=10), T, 100, T)
    portfolio = portfolio_state(25_000.0, {"AAA": 40_000.0, "SPY": 36_000.0}, 100_000.0, 102_000.0)
    out = {}
    for name, flags in CASES.items():
        for label, pf in (("cash", all_cash_portfolio(100_000.0)), ("invested", portfolio)):
            snap = build_snapshot(
                conn, settings, trading_date=TODAY, decision_time=T, portfolio=pf, flags=flags
            )
            out[f"{name}/{label}"] = {"json": snap.canonical_json(), "sha256": snap.sha256()}
    return out


def test_flags_off_snapshots_are_byte_identical_to_golden(conn):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = build_all(conn)
    assert actual.keys() == golden.keys()
    for key in golden:
        assert actual[key]["json"] == golden[key]["json"], key
        assert actual[key]["sha256"] == golden[key]["sha256"], key
