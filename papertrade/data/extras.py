"""Hooks that put the optional data modules into a snapshot.

``BUILDERS`` maps a section name (see ``config.EXTRAS_FLAGS``) to a function::

    builder(conn, settings, flags, cutoff, symbols, market_block, secrets, http)
        -> Section | {"_status": ..., ...} | None

Builders read only data with ``available_at < cutoff`` (the snapshot's ``data_cutoff``, which
already includes ``data_delay_days``; never the decision time). ``REFRESHERS`` maps a section
name to ``refresher(conn, settings, secrets, http, now)``, which downloads fresh data. Later
modules register themselves in these two dicts.

Neither hook ever raises: a failing builder gives an ``unavailable`` section, a failing
refresher is logged, and the decision goes ahead.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from ..config import EXTRAS_FLAGS, Secrets, Settings, SnapshotFlags
from ..redact import redact
from . import article_text, calendar, fundamentals, macro, options
from .budget import Section, fit_extras
from .http import CachedHttp, unavailable

log = logging.getLogger(__name__)

BUILDERS: dict[str, Callable[..., Any]] = {
    "fundamentals": fundamentals.build, "calendar": calendar.build, "macro": macro.build,
    "options_sentiment": options.build, "article_text": article_text.build,
}  # fmt: skip
REFRESHERS: dict[str, Callable[..., None]] = {
    "fundamentals": fundamentals.refresh, "calendar": calendar.refresh, "macro": macro.refresh,
    "options_sentiment": options.refresh, "article_text": article_text.refresh,
}  # fmt: skip

JOB_AWARE = {"options_sentiment"}  # refreshers that take a ``job`` keyword


def _as_section(name: str, result: Any) -> Section:
    if isinstance(result, Section):
        return result
    if isinstance(result, dict) and "_status" in result:
        meta = {k: v for k, v in result.items() if k != "_status"}
        return Section(name, status=result["_status"], meta=meta)
    raise TypeError(f"builder returned {type(result).__name__}")


def build_extras(
    conn: sqlite3.Connection,
    settings: Settings,
    flags: SnapshotFlags,
    cutoff: datetime,
    symbols: list[str],
    market_block: Mapping[str, Any],
    secrets: Secrets | None,
    http: CachedHttp | None,
) -> dict[str, Any] | None:
    """The ``Snapshot.extras`` for these flags, or None when no section is switched on."""
    # web_search is not a snapshot section: the research runs at decision time (papertrade.research).
    names = tuple(name for name in flags.extras_sections() if name != "web_search")
    if not names:
        return None
    sections = []
    for name in names:
        builder = BUILDERS.get(name)
        try:
            if builder is None:
                log.warning("extras section %s is switched on but not implemented yet", name)
                result = unavailable("not implemented")
            else:
                result = builder(conn, settings, flags, cutoff, symbols, market_block, secrets, http)
            sections.append(_as_section(name, result))
        except Exception as exc:  # a module must never break or force a hold on a decision
            log.warning("extras section %s failed: %s: %s", name, type(exc).__name__, redact(str(exc)))
            sections.append(Section(name, status="unavailable", meta={"reason": "error"}))
    return fit_extras(sections, settings.extras.token_caps, settings.extras.max_total_tokens)


def refresh_extras(
    conn: sqlite3.Connection,
    settings: Settings,
    sections: set[str],
    secrets: Secrets | None,
    http: CachedHttp | None,
    now: datetime,
    job: str | None = None,
) -> None:
    """Best-effort live fetch for the sections some strategy uses. Never raises.

    ``job`` ('decide' or 'mark') is passed on only to modules that care which job calls them."""
    for name in EXTRAS_FLAGS.values():
        if name in sections and name in REFRESHERS:
            try:
                REFRESHERS[name](conn, settings, secrets, http, now, **({"job": job} if name in JOB_AWARE else {}))
            except Exception as exc:
                log.warning("extras refresh %s failed: %s: %s", name, type(exc).__name__, redact(str(exc)))
