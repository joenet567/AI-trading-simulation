"""Macro module: FRED / ALFRED -> point-in-time observations -> compact section. No network."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from papertrade.config import Secrets, Settings, SnapshotFlags, StrategyConfig
from papertrade.data import http as http_mod
from papertrade.data import macro
from papertrade.data.budget import estimate_tokens, fit_extras
from papertrade.data.extras import build_extras
from papertrade.data.http import default_http
from papertrade.jobs import run_decide
from tests.helpers import ny
from tests.test_extras import TODAY, Clock, make_http, stored_extras, world

KEY = "fredkey123456"
SETTINGS = Settings(universe=["AAA", "BBB", "SPY"])
NOW = datetime(2026, 3, 13, tzinfo=UTC)
FLAGS = SnapshotFlags(include_macro=True)


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def obs(points: dict[str, float], release=None):
    out = []
    for day, value in points.items():
        row = {"date": day, "value": str(value), "realtime_start": "2026-01-01", "realtime_end": "9999-12-31"}
        if release:
            row["realtime_start"] = release(day)
        out.append(row)
    return out


DGS10 = {"2025-12-01": 4.00, "2026-01-02": 4.10, "2026-02-02": 4.20, "2026-02-23": 4.30, "2026-02-27": 4.35, "2026-03-02": 4.40}
DGS2 = {"2025-12-01": 3.50, "2026-02-02": 3.80, "2026-02-23": 3.85, "2026-02-27": 3.88, "2026-03-02": 3.90}
MONTHS = [date(2024 + (9 + m) // 12, (9 + m) % 12 + 1, 1) for m in range(17)]  # 2024-10-01 .. 2026-02-01
CPI = {d.isoformat(): 300.0 + m + 2 * max(m - 12, 0) for m, d in enumerate(MONTHS)}


def cpi_release(day: str) -> str:
    """The 11th of the month after the observation month."""
    d = date.fromisoformat(day)
    return date(d.year + d.month // 12, d.month % 12 + 1, 11).isoformat()


UNRATE = {"2025-12-01": 4.4, "2026-01-01": 4.3, "2026-02-01": 4.2}


def fred_handler(calls, series=None, vintages=True):
    data = {
        "DGS10": obs(DGS10), "DGS2": obs(DGS2), "DFF": obs({"2026-03-02": 4.33}), "VIXCLS": obs({"2026-03-02": 18.5, "2026-02-27": "."}),
        "BAMLH0A0HYM2": obs({"2026-03-02": 3.1}), "DFII10": obs({"2026-03-02": 1.9}), "T5YIE": obs({"2026-03-02": 2.3}),
        "CPIAUCSL": obs(CPI, cpi_release), "UNRATE": obs(UNRATE, lambda d: "2026-03-06"),
    }  # fmt: skip
    data.update(series or {})

    def handler(request):
        calls.append(request.url)
        q = request.url.params
        assert q["api_key"] == KEY and request.url.host == "api.stlouisfed.org"
        if "output_type" in q:
            if not vintages:
                return httpx.Response(400, json={"error_message": "no vintages"})
            assert q["output_type"] == "4" and q["realtime_end"] == "9999-12-31"
        return httpx.Response(200, json={"observations": data[q["series_id"]]})

    return handler


@pytest.fixture
def loaded(conn):
    secrets = Secrets({"FRED_API_KEY": KEY})
    calls: list = []
    http, clock = make_http(conn, fred_handler(calls))
    macro.refresh(conn, SETTINGS, secrets, http, NOW)
    return conn, secrets, calls, http


def section(conn, secrets, cutoff):
    out = macro.build(conn, SETTINGS, FLAGS, cutoff, [], {}, secrets, None)
    assert out.name == "macro"
    return out, dict(out.items)


# ------------------------------------------------------------------ math


def test_levels_and_changes_over_1w_1m_3m(loaded):
    conn, secrets, *_ = loaded
    sec, s = section(conn, secrets, at("2026-03-12T14:00:00"))
    assert sec.status == "ok"
    assert s[("ust_10y_pct",)] == {"value": 4.4, "date": "2026-03-02", "chg_1w": 0.1, "chg_1m": 0.2, "chg_3m": 0.4}
    assert s[("ust_2y_pct",)] == {"value": 3.9, "date": "2026-03-02", "chg_1w": 0.05, "chg_1m": 0.1, "chg_3m": 0.4}
    assert s[("curve_10y_2y_pct",)] == {"value": 0.5, "date": "2026-03-02", "chg_1w": 0.05, "chg_1m": 0.1, "chg_3m": 0.0}  # 10y - 2y
    assert s[("vix",)] == {"value": 18.5, "date": "2026-03-02", "chg_1w": None, "chg_1m": None, "chg_3m": None}  # "." is no observation
    assert s[("unemployment_pct",)] == {"value": 4.2, "date": "2026-02-01", "chg_1w": None, "chg_1m": -0.1, "chg_3m": None}


def test_cpi_is_year_on_year_from_the_index_and_its_change(loaded):
    conn, secrets, *_ = loaded
    _, s = section(conn, secrets, at("2026-03-12T14:00:00"))
    # 324 / 304 - 1; one month earlier 321 / 303 - 1 = 5.94%; three months earlier 315 / 301 - 1 = 4.65%
    assert s[("cpi_yoy_pct",)] == {"value": 6.58, "date": "2026-02-01", "chg_1w": None, "chg_1m": 0.64, "chg_3m": 1.93}


def test_items_follow_the_configured_priority(loaded):
    conn, secrets, *_ = loaded
    sec, _ = section(conn, secrets, at("2026-03-12T14:00:00"))
    assert [path[0] for path, _ in sec.items] == [
        "fed_funds_pct", "ust_10y_pct", "ust_2y_pct", "curve_10y_2y_pct", "vix", "hy_spread_pct", "cpi_yoy_pct",
        "unemployment_pct", "real_10y_pct", "breakeven_5y_pct",
    ]  # fmt: skip


# ------------------------------------------------------------------ no lookahead


def test_daily_values_are_known_one_day_after_their_date(loaded):
    conn, secrets, *_ = loaded
    assert conn.execute("SELECT available_at FROM macro_observations WHERE series_id = 'DGS10' AND obs_date = '2026-03-02'").fetchone()[0] == "2026-03-03T00:00:00Z"
    assert section(conn, secrets, at("2026-03-03T00:00:00"))[1][("ust_10y_pct",)]["date"] == "2026-02-27"  # exactly then: not yet
    assert section(conn, secrets, at("2026-03-03T00:00:01"))[1][("ust_10y_pct",)]["date"] == "2026-03-02"


def test_data_delay_days_gives_an_older_cutoff_and_older_data(loaded):
    conn, secrets, *_ = loaded
    now, delayed = at("2026-03-04T14:00:00"), at("2026-03-02T14:00:00")  # a 2-day delay
    assert section(conn, secrets, now)[1][("ust_10y_pct",)]["date"] == "2026-03-02"
    latest = section(conn, secrets, delayed)[1][("ust_10y_pct",)]
    assert (latest["value"], latest["date"]) == (4.35, "2026-02-27")


def test_a_release_after_the_cutoff_is_invisible_until_its_vintage_date(loaded):
    conn, secrets, *_ = loaded
    # February CPI is released 2026-03-11, so it is known from 2026-03-12 00:00 UTC.
    assert conn.execute("SELECT available_at FROM macro_observations WHERE series_id = 'CPIAUCSL' AND obs_date = '2026-02-01'").fetchone()[0] == "2026-03-12T00:00:00Z"
    assert section(conn, secrets, at("2026-03-12T00:00:00"))[1][("cpi_yoy_pct",)]["date"] == "2026-01-01"
    assert section(conn, secrets, at("2026-03-12T00:00:01"))[1][("cpi_yoy_pct",)]["date"] == "2026-02-01"


def test_a_revision_after_the_cutoff_does_not_replace_the_first_release(loaded):
    conn, secrets, *_ = loaded
    conn.execute("INSERT INTO macro_observations VALUES ('UNRATE', '2026-02-01', 4.6, '2026-04-04T00:00:00Z', 'x')")
    assert section(conn, secrets, at("2026-03-20T00:00:00"))[1][("unemployment_pct",)]["value"] == 4.2  # first release
    assert section(conn, secrets, at("2026-04-05T00:00:00"))[1][("unemployment_pct",)]["value"] == 4.6  # once it is public


def test_without_vintages_a_revised_series_waits_for_the_publication_lag(conn):
    secrets, calls = Secrets({"FRED_API_KEY": KEY}), []
    http, _ = make_http(conn, fred_handler(calls, vintages=False))
    macro.refresh(conn, SETTINGS, secrets, http, NOW)
    # UNRATE: 2026-02-01 + 40 days; CPI: 2026-02-01 + 45 days
    assert conn.execute("SELECT available_at FROM macro_observations WHERE series_id = 'UNRATE' AND obs_date = '2026-02-01'").fetchone()[0] == "2026-03-13T00:00:00Z"
    assert conn.execute("SELECT available_at FROM macro_observations WHERE series_id = 'CPIAUCSL' AND obs_date = '2026-02-01'").fetchone()[0] == "2026-03-18T00:00:00Z"
    assert section(conn, secrets, at("2026-03-12T14:00:00"))[1][("unemployment_pct",)]["date"] == "2026-01-01"


# ------------------------------------------------------------------ failures and the key


def test_missing_key_disables_the_module_with_one_warning(conn, caplog, monkeypatch):
    monkeypatch.setattr(http_mod, "_warned", set())
    secrets = Secrets({})
    http, _ = make_http(conn, lambda r: pytest.fail("no request without a key"))
    with caplog.at_level(logging.WARNING):
        macro.refresh(conn, SETTINGS, secrets, http, NOW)
        macro.refresh(conn, SETTINGS, secrets, http, NOW)
        for _ in range(2):
            assert macro.build(conn, SETTINGS, FLAGS, NOW, [], {}, secrets, None) == {"_status": "unavailable", "reason": "no FRED_API_KEY"}
    assert caplog.text.count("macro is disabled: FRED_API_KEY is not set in .env") == 1
    assert macro.build(conn, SETTINGS, FLAGS, NOW, [], {}, None, None)["reason"] == "no FRED_API_KEY"


def test_server_errors_make_the_section_unavailable_and_the_decision_still_goes_ahead(conn):
    secrets = Secrets({"FRED_API_KEY": KEY})
    http, _ = make_http(conn, lambda r: httpx.Response(500), retries=1)
    macro.refresh(conn, SETTINGS, secrets, http, NOW)  # never raises
    assert macro.build(conn, SETTINGS, FLAGS, NOW, [], {}, secrets, None) == {"_status": "unavailable", "reason": "no data"}

    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=FLAGS))
    ctx.secrets, ctx.http = secrets, http
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1
    assert conn.execute("SELECT status FROM decisions").fetchone()["status"] == "ok"  # not a forced hold
    assert stored_extras(conn, "a") == {"macro": {"_status": "unavailable", "reason": "no data"}}


def test_a_timeout_on_one_series_marks_just_that_series_and_the_section_partial(conn):
    secrets, calls = Secrets({"FRED_API_KEY": KEY}), []
    inner = fred_handler(calls)

    def handler(request):
        if request.url.params["series_id"] == "VIXCLS":
            raise httpx.ReadTimeout("slow", request=request)
        return inner(request)

    http, _ = make_http(conn, handler, retries=1)
    macro.refresh(conn, SETTINGS, secrets, http, NOW)
    sec, s = section(conn, secrets, at("2026-03-12T14:00:00"))
    assert sec.status == "partial"
    assert s[("vix",)] == {"_status": "unavailable", "reason": "no data"} and s[("ust_10y_pct",)]["value"] == 4.4


def test_the_api_key_is_in_neither_the_database_nor_the_logs(conn, caplog):
    secrets, calls = Secrets({"FRED_API_KEY": KEY}), []
    http, _ = make_http(conn, fred_handler(calls))
    with caplog.at_level(logging.INFO, logger="papertrade"):
        macro.refresh(conn, SETTINGS, secrets, http, NOW)  # the key does go out in the request...
        assert calls and all(KEY in str(url) for url in calls)
        later = Clock()
        later.now += timedelta(days=2)  # the cache has expired
        failing, _ = make_http(conn, lambda r: httpx.Response(503), clock=later, retries=1)
        macro.refresh(conn, SETTINGS, secrets, failing, at("2026-03-14T00:00:00"))  # ...and into error messages
    assert "retrying" in caplog.text and "macro: DFF" in caplog.text and KEY not in caplog.text
    assert "***REDACTED***" in " ".join(r["url"] for r in conn.execute("SELECT url FROM http_cache"))
    assert KEY not in "\n".join(conn.iterdump())


# ------------------------------------------------------------------ wiring and budget


def test_default_http_uses_the_injected_transport_and_shares_one_limiter(conn):
    first = default_http(conn, httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": 1})))
    second = default_http(conn, httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    assert first.get_json("https://x.test/a", ttl=1) == {"ok": 1}
    assert first.limiter is second.limiter and first.limiter.total_calls >= 1


def test_section_respects_tiny_caps_and_keeps_the_first_series(loaded):
    conn, secrets, *_ = loaded
    cutoff = at("2026-03-12T14:00:00")
    full = build_extras(conn, SETTINGS, FLAGS, cutoff, [], {}, secrets, None)["macro"]
    assert full["_status"] == "ok"
    small = Settings(universe=["AAA", "BBB", "SPY"], extras={"token_caps": {"macro": 120}})
    out = build_extras(conn, small, FLAGS, cutoff, [], {}, secrets, None)["macro"]
    assert out["_status"] == "partial" and estimate_tokens(out) <= 120
    assert "fed_funds_pct" in out and "unemployment_pct" not in out  # the last series go first
    total = fit_extras([macro.build(conn, SETTINGS, FLAGS, cutoff, [], {}, secrets, None)], {"macro": 10_000}, 150)
    assert estimate_tokens(total["macro"]) <= 150
