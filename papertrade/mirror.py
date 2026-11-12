"""Optional mirror: copy ONE strategy's shadow fills to the Alpaca PAPER account.

This exists only so the paper account can be compared with the shadow ledger. The shadow
ledger remains the source of truth and is never changed by anything here. The trading
client comes from the single guarded constructor, which is pinned to the paper endpoint.

Each shadow fill is mirrored at most once (``mirror_orders`` is keyed by fill id, and the
order carries a deterministic client order id that Alpaca would also reject as a duplicate).
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime
from typing import Any

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from .redact import redact
from .timeutil import iso

log = logging.getLogger(__name__)

QTY_DECIMALS = 6  # Alpaca accepts fractional quantities; keep well inside its precision


class Mirror:
    def __init__(self, strategy: str, trading_client: Any) -> None:
        self.strategy = strategy
        self._client = trading_client

    def sync(self, conn: sqlite3.Connection, day: date, now: datetime) -> list[str]:
        """Submit a paper market order for each not-yet-mirrored fill of the mirrored strategy.

        Returns a list of problems (empty if all went well). Never raises.
        """
        problems = []
        fills = conn.execute(
            "SELECT f.* FROM fills f LEFT JOIN mirror_orders m ON m.fill_id = f.id "
            "WHERE f.strategy = ? AND f.trading_date = ? AND m.fill_id IS NULL ORDER BY (f.side = 'buy'), f.id",
            (self.strategy, day.isoformat()),
        ).fetchall()
        for fill in fills:
            qty = round(fill["qty"], QTY_DECIMALS)
            client_order_id = f"papertrade-{self.strategy}-{fill['id']}"
            order_id, status, error = None, "submitted", None
            if qty <= 0:
                status, error = "failed", "quantity rounds to zero"
            else:
                try:
                    order = self._client.submit_order(
                        order_data=MarketOrderRequest(
                            symbol=fill["symbol"],
                            qty=qty,
                            side=OrderSide.BUY if fill["side"] == "buy" else OrderSide.SELL,
                            time_in_force=TimeInForce.DAY,
                            client_order_id=client_order_id,
                        )
                    )
                    order_id = str(getattr(order, "id", "") or "")
                except Exception as exc:  # the mirror must never disturb the jobs
                    status, error = "failed", redact(f"{type(exc).__name__}: {exc}")[:500]
            conn.execute(
                "INSERT OR IGNORE INTO mirror_orders (fill_id, strategy, trading_date, symbol, side, qty, client_order_id, "
                "alpaca_order_id, status, error, submitted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (fill["id"], self.strategy, day.isoformat(), fill["symbol"], fill["side"], qty, client_order_id,
                 order_id, status, error, iso(now)),
            )  # fmt: skip
            if error:
                problems.append(f"mirror order for fill {fill['id']} ({fill['side']} {qty} {fill['symbol']}) failed: {error}")
            else:
                log.info("mirrored fill %s to the paper account: %s %s %s", fill["id"], fill["side"], qty, fill["symbol"])
        return problems
