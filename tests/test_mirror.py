"""Optional mirror of one strategy to the Alpaca paper account. The trading client is faked."""

from __future__ import annotations

from datetime import date

import pytest

from papertrade import ledger
from papertrade.config import Settings, StrategyConfig
from papertrade.jobs import Context, run_decide, run_mark, run_settle
from papertrade.mirror import Mirror
from papertrade.strategies import build_strategies
from tests.helpers import Market, ny, weekdays

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)
T0, T1 = DAYS[-5], DAYS[-4]


class FakeTradingClient:
    def __init__(self, fail_symbols=()):
        self.orders, self.fail_symbols = [], set(fail_symbols)

    def submit_order(self, order_data):
        if order_data.symbol in self.fail_symbols:
            raise RuntimeError(f"422 insufficient buying power for {order_data.symbol}")
        self.orders.append(order_data)
        return type("Order", (), {"id": f"alpaca-{len(self.orders)}"})()


def settings(**kwargs) -> Settings:
    return Settings(
        universe=SYMBOLS,
        strategies=[
            StrategyConfig(name="equal_weight", type="equal_weight"),
            StrategyConfig(name="momentum", type="momentum", params={"top_n": 3}),
        ],
        **kwargs,
    )


@pytest.fixture
def world(conn):
    cfg = settings(mirror={"enabled": True, "strategy": "momentum"})
    client = FakeTradingClient()
    alerts: list[str] = []
    ctx = Context(cfg, conn, Market(SYMBOLS, DAYS, lambda s, i: 100.0 * (1 + 0.001 * SYMBOLS.index(s)) ** i).source,
                  build_strategies(cfg), alert=alerts.append, mirror=Mirror("momentum", client))  # fmt: skip
    ctx.client, ctx.alerts = client, alerts  # type: ignore[attr-defined]
    return ctx


def test_mirror_is_off_by_default_and_must_name_one_enabled_strategy():
    assert Settings().mirror.enabled is False and Settings().mirror.strategy is None
    assert settings(mirror={"enabled": True, "strategy": "momentum"}).mirror.strategy == "momentum"
    with pytest.raises(ValueError, match="must name one enabled strategy instance"):
        settings(mirror={"enabled": True, "strategy": "no_such_strategy"})
    with pytest.raises(ValueError, match="must name one enabled strategy instance"):
        settings(mirror={"enabled": True})
    assert Settings(mirror={"enabled": True, "strategy": "random_s3"}).mirror.strategy == "random_s3"


def test_only_the_chosen_strategys_fills_are_sent_to_the_paper_account(world):
    conn = world.conn
    run_decide(world, ny(T0, "09:00"), T0)
    assert world.client.orders == []  # nothing is sent before the shadow fill exists
    run_settle(world, ny(T0, "09:35"), T0)

    fills = conn.execute("SELECT id, symbol, side, qty FROM fills WHERE strategy = 'momentum' ORDER BY id").fetchall()
    assert len(fills) == 3 and len(world.client.orders) == 3  # equal_weight's six fills are not mirrored
    for fill, order in zip(fills, world.client.orders, strict=True):
        assert (order.symbol, order.side.value, order.type.value, order.time_in_force.value) == (fill["symbol"], "buy", "market", "day")
        assert order.qty == pytest.approx(fill["qty"], abs=1e-6)
        assert order.client_order_id == f"papertrade-momentum-{fill['id']}"
    rows = conn.execute("SELECT status, alpaca_order_id, strategy FROM mirror_orders ORDER BY fill_id").fetchall()
    assert [(r["status"], r["alpaca_order_id"], r["strategy"]) for r in rows] == [("submitted", f"alpaca-{i}", "momentum") for i in (1, 2, 3)]
    assert world.alerts == [] and conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0


def test_each_fill_is_mirrored_exactly_once(world):
    run_decide(world, ny(T0, "09:00"), T0)
    run_settle(world, ny(T0, "09:35"), T0)
    run_settle(world, ny(T0, "09:50"), T0)
    run_mark(world, ny(T0, "16:15"), T0)
    run_mark(world, ny(T0, "16:30"), T0)
    assert len(world.client.orders) == 3
    assert world.conn.execute("SELECT COUNT(*) FROM mirror_orders").fetchone()[0] == 3


def test_a_failed_paper_order_is_reported_and_leaves_the_shadow_ledger_alone(world):
    conn = world.conn
    world.client.fail_symbols = {"EEE"}  # the best performer here, so momentum buys it
    run_decide(world, ny(T0, "09:00"), T0)
    run_settle(world, ny(T0, "09:35"), T0)

    assert len(world.client.orders) == 2  # the other two orders still went out
    failed = conn.execute("SELECT symbol, status, error FROM mirror_orders WHERE status = 'failed'").fetchall()
    assert len(failed) == 1 and failed[0]["symbol"] == "EEE" and "insufficient buying power" in failed[0]["error"]
    error = conn.execute("SELECT kind, strategy, message FROM errors").fetchone()
    assert (error["kind"], error["strategy"]) == ("mirror_order_failed", "momentum") and len(world.alerts) == 1
    # The shadow ledger is the source of truth: it holds all three positions regardless.
    assert set(ledger.get_positions(conn, "momentum")) == {"DDD", "EEE", "SPY"}
    run_settle(world, ny(T0, "09:50"), T0)
    assert len(world.client.orders) == 2  # a failed order is not retried behind your back


def test_sells_are_sent_before_buys(world):
    conn = world.conn
    run_decide(world, ny(T0, "09:00"), T0)
    run_settle(world, ny(T0, "09:35"), T0)
    run_mark(world, ny(T0, "16:15"), T0)
    world.client.orders.clear()
    # Insert a sell and a buy for the next day directly, buy first.
    from tests.helpers import put_minute, put_order

    put_order(conn, "momentum", T1, "AAA", "buy", 5.0)
    put_order(conn, "momentum", T1, "EEE", "sell", 5.0)
    for symbol in ("AAA", "EEE"):
        put_minute(conn, symbol, ny(T1, "09:30"), 100.0)
    ledger.fill_orders(conn, "momentum", T1, world.settings.costs, ny(T1, "09:35"))
    assert world.mirror.sync(conn, T1, ny(T1, "09:36")) == []
    assert [(o.side.value, o.symbol) for o in world.client.orders] == [("sell", "EEE"), ("buy", "AAA")]


def test_a_crashing_mirror_never_breaks_the_job(world):
    class Exploding:
        strategy = "momentum"

        def sync(self, conn, day, now):
            raise RuntimeError("paper API unreachable")

    world.mirror = Exploding()
    run_decide(world, ny(T0, "09:00"), T0)
    result = run_settle(world, ny(T0, "09:35"), T0)
    assert result.status == "done" and result.counts["filled"] == 9
    assert world.conn.execute("SELECT kind FROM errors").fetchone()[0] == "mirror_failed"


def test_dry_run_never_mirrors_or_notifies(tmp_path):
    from papertrade.data.synthetic import SyntheticSource
    from papertrade.dryrun import run_dry_run

    cfg = Settings(mirror={"enabled": True, "strategy": "momentum"})
    seen = []

    def spy_context(*args, **kwargs):
        from papertrade.jobs import Context as RealContext

        ctx = RealContext(*args, **kwargs)
        seen.append(ctx)
        return ctx

    import papertrade.dryrun as dryrun

    original = dryrun.Context
    dryrun.Context = spy_context
    try:
        run_dry_run(cfg, SyntheticSource(cfg.data_symbols, date(2026, 11, 10), sessions=330), tmp_path / "d.sqlite", 1,
                    ny(date(2026, 11, 11), "20:00"), out=lambda s: None, strategies=build_strategies(cfg)[:2])  # fmt: skip
    finally:
        dryrun.Context = original
    assert seen and seen[0].mirror is None and seen[0].send_report is None
