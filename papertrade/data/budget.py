"""Token budgeting for the optional snapshot sections. Pure and deterministic."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# An item is (path, value): the value is stored at ``section[path[0]][path[1]]...``, e.g.
# (("tickers", "AAPL"), {...}) gives {"tickers": {"AAPL": {...}}}.
Item = tuple[tuple[str, ...], Any]


@dataclass
class Section:
    """One section of ``Snapshot.extras``. ``items`` are in priority order, highest first;
    ``meta`` is always kept (small fixed fields, or the ``reason`` of an unavailable section)."""

    name: str
    items: list[Item] = field(default_factory=list)
    status: str = "ok"  # 'ok' | 'unavailable' | 'partial'
    meta: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(obj: Any) -> int:
    """Rough token count: canonical JSON length / 3.5, rounded up. Real tokenizers differ by
    model; this only has to be stable and about right."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return math.ceil(len(text) / 3.5)


def render(section: Section, kept: int, truncated: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"_status": "partial" if truncated and section.status == "ok" else section.status}
    out.update(section.meta)
    for path, value in section.items[:kept]:
        node = out
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return out


def fit_extras(
    sections: list[Section], caps: Mapping[str, int], total_cap: int
) -> dict[str, dict[str, Any]]:
    """Render the sections, dropping the lowest-priority items until everything fits.

    1. Each section is cut (last item first) until it is within ``caps[name]``.
    2. If the total is still over ``total_cap``, items are dropped from the lowest-priority
       section first. Section priority is the key order of ``caps`` (sections not in ``caps``
       come last); a cut section is marked ``partial``.

    Logs one INFO line: tokens per section and what was dropped.
    """
    order = {name: i for i, name in enumerate(caps)}
    ranked = sorted(sections, key=lambda s: order.get(s.name, len(order)))  # stable
    kept = {s.name: len(s.items) for s in ranked}

    def tokens(s: Section) -> int:
        return estimate_tokens(render(s, kept[s.name], kept[s.name] < len(s.items)))

    for s in ranked:
        cap = caps.get(s.name, 0)
        while kept[s.name] and tokens(s) > cap:
            kept[s.name] -= 1
    while sum(tokens(s) for s in ranked) > total_cap:
        victim = next((s for s in reversed(ranked) if kept[s.name]), None)
        if victim is None:
            break  # only fixed fields left; nothing more can be dropped
        kept[victim.name] -= 1

    out = {s.name: render(s, kept[s.name], kept[s.name] < len(s.items)) for s in ranked}
    dropped = {s.name: len(s.items) - kept[s.name] for s in ranked if kept[s.name] < len(s.items)}
    log.info(
        "extras tokens (est.): %s, total %d/%d; dropped items: %s",
        " ".join(f"{s.name}={tokens(s)}" for s in ranked) or "none",
        sum(tokens(s) for s in ranked), total_cap,
        ", ".join(f"{k}:{v}" for k, v in dropped.items()) or "none",
    )  # fmt: skip
    return out
