"""Fundamentals module: SEC companyfacts -> point-in-time facts -> compact section. No network."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from papertrade.config import Settings, SnapshotFlags, StrategyConfig
from papertrade.data import fundamentals
from papertrade.data.budget import estimate_tokens, fit_extras
from papertrade.data.extras import build_extras
from papertrade.features import TickerFeatures
from papertrade.jobs import run_decide
from tests.helpers import ny
from tests.test_extras import TODAY, make_http, stored_extras, world

UA = "papertrade-tests t@example.org"
SETTINGS = Settings(universe=["AAA", "BBB", "SPY"], market_symbol="SPY", extras={"sec_user_agent": UA})
BLOCK = {"AAA": TickerFeatures(symbol="AAA", last_close=57.5), "SPY": TickerFeatures(symbol="SPY", last_close=500.0)}
FETCHED = datetime(2025, 10, 1, tzinfo=UTC)


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def fact(start, end, val, filed, form="10-Q"):
    out = {"end": end, "val": val, "accn": f"acc-{filed}", "fy": int(end[:4]), "fp": "X", "form": form, "filed": filed}
    if start:
        out["start"] = start
    return out


def flow(rows):
    """rows: (start, end, value, filed[, form])"""
    return [fact(*row) for row in rows]


Q = {  # period -> (start, end), fiscal year = calendar year
    "23Q1": ("2023-01-01", "2023-03-31"), "23Q2": ("2023-04-01", "2023-06-30"), "23H1": ("2023-01-01", "2023-06-30"),
    "23Q3": ("2023-07-01", "2023-09-30"), "23M9": ("2023-01-01", "2023-09-30"), "23FY": ("2023-01-01", "2023-12-31"),
    "24Q1": ("2024-01-01", "2024-03-31"), "24Q2": ("2024-04-01", "2024-06-30"), "24H1": ("2024-01-01", "2024-06-30"),
    "24Q3": ("2024-07-01", "2024-09-30"), "24M9": ("2024-01-01", "2024-09-30"), "24FY": ("2024-01-01", "2024-12-31"),
    "25Q1": ("2025-01-01", "2025-03-31"), "25Q2": ("2025-04-01", "2025-06-30"), "25H1": ("2025-01-01", "2025-06-30"),
}  # fmt: skip
FILED = {  # when each period's filing came out
    "23Q1": "2023-05-01", "23Q2": "2023-08-01", "23H1": "2023-08-01", "23Q3": "2023-11-01", "23M9": "2023-11-01",
    "23FY": "2024-02-01", "24Q1": "2024-05-01", "24Q2": "2024-08-01", "24H1": "2024-08-01", "24Q3": "2024-11-01",
    "24M9": "2024-11-01", "24FY": "2025-02-01", "25Q1": "2025-05-01", "25Q2": "2025-08-01", "25H1": "2025-08-01",
}  # fmt: skip


def series(values: dict[str, float]) -> list[dict]:
    return flow([(*Q[k], v, FILED[k], "10-K" if k.endswith("FY") else "10-Q") for k, v in values.items()])


REVENUE = {
    "23Q1": 90, "23Q2": 95, "23H1": 185, "23Q3": 105, "23M9": 290, "23FY": 400,
    "24Q1": 100, "24Q2": 120, "24H1": 220, "24Q3": 130, "24M9": 350, "24FY": 500,
    "25Q1": 125, "25Q2": 150, "25H1": 275,
}  # fmt: skip
EPS = {
    "23Q1": 0.9, "23Q2": 0.95, "23H1": 1.85, "23Q3": 1.05, "23M9": 2.9, "23FY": 4.0,
    "24Q1": 0.8, "24Q2": 1.2, "24H1": 2.0, "24Q3": 1.3, "24M9": 3.3, "24FY": 5.0,
    "25Q1": 1.25, "25Q2": 1.5, "25H1": 2.75,
}  # fmt: skip


def ytd(fy, h1_now, h1_prior):  # a flow reported only as fiscal year and year-to-date (like cash flow items)
    return series({"24FY": fy, "25H1": h1_now, "24H1": h1_prior})


def companyfacts(extra_revenue=()):
    def gaap(concept, unit, facts):
        return concept, {"units": {unit: facts}}

    us = dict([
        gaap("RevenueFromContractWithCustomerExcludingAssessedTax", "USD", series(REVENUE) + list(extra_revenue)),
        gaap("EarningsPerShareDiluted", "USD/shares", series(EPS)),
        gaap("GrossProfit", "USD", ytd(250, 140, 110)),
        gaap("OperatingIncomeLoss", "USD", ytd(100, 60, 40)),
        gaap("NetCashProvidedByUsedInOperatingActivities", "USD", ytd(150, 80, 50)),
        gaap("PaymentsToAcquirePropertyPlantAndEquipment", "USD", ytd(40, 25, 15)),
        gaap("StockholdersEquity", "USD", [fact(None, "2024-12-31", 280, "2025-02-01", "10-K"), fact(None, "2025-06-30", 300, "2025-08-01")]),
        gaap("LongTermDebtNoncurrent", "USD", [fact(None, "2025-06-30", 150, "2025-08-01")]),
        gaap("LongTermDebtCurrent", "USD", [fact(None, "2025-06-30", 30, "2025-08-01")]),
    ])  # fmt: skip
    dei = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        fact(None, "2025-04-25", 9.5, "2025-05-01"), fact(None, "2025-07-25", 10, "2025-08-01")]}}}  # fmt: skip
    return {"cik": 1234, "facts": {"us-gaap": us, "dei": dei}}


def sec_handler(payload, calls):
    def handler(request):
        calls.append(str(request.url))
        assert request.headers["User-Agent"] == UA
        if request.url.path.endswith("company_tickers.json"):
            tickers = {"0": {"cik_str": 1234, "ticker": "AAA"}, "1": {"cik_str": 99, "ticker": "SPY"}}
            return httpx.Response(200, json=tickers)
        if request.url.path.endswith("CIK0000001234.json"):
            return httpx.Response(200, json=payload)
        return httpx.Response(404)

    return handler


@pytest.fixture
def loaded(conn):
    """A database holding the fixture company's facts, loaded through the real refresh path."""
    calls: list[str] = []
    http, clock = make_http(conn, sec_handler(companyfacts(), calls))
    fundamentals.refresh(conn, SETTINGS, None, http, FETCHED)
    return conn, calls, http, clock


def tickers(conn, cutoff, settings=SETTINGS):
    out = fundamentals.build(conn, settings, SnapshotFlags(include_fundamentals=True), cutoff, ["AAA", "SPY"], BLOCK, None, None)
    assert out.name == "fundamentals"
    result = {}
    for path, value in out.items:
        node = result
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return out, result["tickers"]


# ------------------------------------------------------------------ math


def test_ttm_growth_margins_valuation_and_latest_quarter(loaded):
    conn, *_ = loaded
    section, t = tickers(conn, at("2025-08-02T14:00:00"))
    assert section.status == "ok"
    assert t["AAA"] == {
        "pe_ttm": 10.0,  # 57.5 / (5.00 + 2.75 - 2.00)
        "ps_ttm": 1.04,  # 57.5 * 10 shares / (500 + 275 - 220)
        "ttm_revenue_growth_yoy_pct": 27.59,  # 555 / (400 + 220 - 185)
        "ttm_eps_growth_yoy_pct": 38.55,  # 5.75 / 4.15
        "last_filed": "2025-08-01",
        "stale_days": 1,
        "gross_margin_pct": 50.45,  # (250 + 140 - 110) / 555
        "operating_margin_pct": 21.62,
        "fcf_margin_pct": 23.42,  # (180 - 50) / 555
        "debt_to_equity": 0.6,  # (150 + 30) / 300
        "latest_quarter": {"period_end": "2025-06-30", "revenue_yoy_pct": 25.0, "eps_yoy_pct": 25.0},
    }  # fmt: skip
    assert t["SPY"] == {"_status": "n/a", "reason": "etf"}


def test_q4_is_the_fiscal_year_minus_the_first_nine_months(loaded):
    conn, *_ = loaded
    _, t = tickers(conn, at("2025-03-01T00:00:00"))
    assert t["AAA"]["latest_quarter"] == {"period_end": "2024-12-31", "revenue_yoy_pct": 36.36, "eps_yoy_pct": 54.55}  # 150/110, 1.7/1.1
    assert t["AAA"]["ttm_revenue_growth_yoy_pct"] == 25.0 and t["AAA"]["pe_ttm"] == 11.5
    assert t["AAA"]["ps_ttm"] is None and t["AAA"]["debt_to_equity"] is None  # no share count / debt reported yet: null, not an error


def test_q4_from_three_quarters_when_there_is_no_nine_month_fact():
    f = {
        (date(2024, 1, 1), date(2024, 3, 31)): 100.0, (date(2024, 4, 1), date(2024, 6, 30)): 110.0,
        (date(2024, 7, 1), date(2024, 9, 30)): 120.0, (date(2024, 1, 1), date(2024, 12, 31)): 500.0,
    }  # fmt: skip
    assert fundamentals._quarter(f, date(2024, 12, 31)) == 170.0


def test_a_stock_with_too_little_history_gets_nulls(conn):
    payload = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": series({"25Q1": 125})}}}}}
    calls: list[str] = []
    http, _ = make_http(conn, sec_handler(payload | {"cik": 1234}, calls))
    fundamentals.refresh(conn, SETTINGS, None, http, FETCHED)
    _, t = tickers(conn, at("2025-08-02T14:00:00"))
    assert t["AAA"]["ttm_revenue_growth_yoy_pct"] is None and t["AAA"]["pe_ttm"] is None and t["AAA"]["gross_margin_pct"] is None


def test_valuation_is_null_after_a_split_the_last_filing_does_not_know(loaded):
    conn, *_ = loaded
    conn.execute(
        "INSERT INTO corporate_actions VALUES ('ca1', 'AAA', 'split', '2025-08-15', 2.0, NULL, '{}', 'x')"
    )
    _, t = tickers(conn, at("2025-09-01T14:00:00"))
    assert t["AAA"]["pe_ttm"] is None and t["AAA"]["ps_ttm"] is None and t["AAA"]["gross_margin_pct"] == 50.45


# ------------------------------------------------------------------ no lookahead


def test_a_filing_is_visible_only_from_the_day_after_it_was_filed(loaded):
    conn, *_ = loaded
    # The Q2 10-Q is filed 2025-08-01 and the period ended 2025-06-30, before any of these cutoffs.
    _, t = tickers(conn, at("2025-08-01T14:00:00"))
    assert t["AAA"]["last_filed"] == "2025-05-01"
    assert t["AAA"]["latest_quarter"]["period_end"] == "2025-03-31"
    _, t = tickers(conn, at("2025-08-02T00:00:00"))  # strictly before: exactly midnight is still too early
    assert t["AAA"]["last_filed"] == "2025-05-01"
    _, t = tickers(conn, at("2025-08-02T00:00:01"))
    assert t["AAA"]["last_filed"] == "2025-08-01" and t["AAA"]["latest_quarter"]["period_end"] == "2025-06-30"
    assert [r["available_at"] for r in conn.execute("SELECT DISTINCT available_at FROM fundamental_facts WHERE filed = '2025-08-01'")] == [
        "2025-08-02T00:00:00Z"
    ]  # fmt: skip


def test_a_restatement_filed_after_the_cutoff_does_not_override_the_first_value(conn):
    restated = [fact("2024-01-01", "2024-12-31", 510, "2025-09-10", "10-K/A")]
    http, _ = make_http(conn, sec_handler(companyfacts(restated), []))
    fundamentals.refresh(conn, SETTINGS, None, http, FETCHED)
    assert conn.execute("SELECT COUNT(*) FROM fundamental_facts WHERE period_end = '2024-12-31' AND value IN (500, 510)").fetchone()[0] == 2
    _, before = tickers(conn, at("2025-09-10T14:00:00"))  # the amendment is filed this very day
    _, after = tickers(conn, at("2025-09-12T14:00:00"))
    assert before["AAA"]["ps_ttm"] == 1.04 and before["AAA"]["last_filed"] == "2025-08-01"  # 575 / 555
    assert after["AAA"]["ps_ttm"] == 1.02 and after["AAA"]["last_filed"] == "2025-09-10"  # 575 / 565


# ------------------------------------------------------------------ fetching


def test_refresh_skips_etfs_caches_the_ticker_map_and_is_idempotent(loaded):
    conn, calls, http, clock = loaded
    assert [c.rsplit("/", 1)[1] for c in calls] == ["company_tickers.json", "CIK0000001234.json"]  # nothing for SPY
    n = conn.execute("SELECT COUNT(*) FROM fundamental_facts").fetchone()[0]
    fundamentals.refresh(conn, SETTINGS, None, http, FETCHED + timedelta(hours=1))  # fresh enough: no call at all
    assert len(calls) == 2
    clock.now += timedelta(hours=25)  # the 24 h facts cache has expired, the weekly ticker map has not
    fundamentals.refresh(conn, SETTINGS, None, http, FETCHED + timedelta(hours=25))
    assert [c.rsplit("/", 1)[1] for c in calls[2:]] == ["CIK0000001234.json"]
    assert conn.execute("SELECT COUNT(*) FROM fundamental_facts").fetchone()[0] == n  # refetching adds no duplicates


def test_failing_fetch_gives_an_unavailable_section_and_the_decision_still_goes_ahead(conn, caplog):
    def down(request):
        raise httpx.ConnectTimeout("slow", request=request)

    http, _ = make_http(conn, down, retries=1)
    with caplog.at_level(logging.WARNING):
        fundamentals.refresh(conn, SETTINGS, None, http, FETCHED)  # never raises
    assert "ticker list unavailable" in caplog.text
    assert fundamentals.build(conn, SETTINGS, SnapshotFlags(include_fundamentals=True), at("2025-08-02T14:00:00"), ["AAA", "SPY"], BLOCK, None, None) == {
        "_status": "unavailable", "reason": "no filings for any ticker",
    }  # fmt: skip

    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=SnapshotFlags(include_fundamentals=True)))
    ctx.http = http
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1
    assert conn.execute("SELECT status FROM decisions").fetchone()["status"] == "ok"  # not a forced hold
    assert stored_extras(conn, "a")["fundamentals"]["_status"] == "unavailable"


def test_server_errors_are_retried_then_reported_not_raised(conn):
    statuses = []
    http, _ = make_http(conn, lambda r: statuses.append(1) or httpx.Response(500), retries=2)
    fundamentals.refresh(conn, SETTINGS, None, http, FETCHED)
    assert len(statuses) == 3 and conn.execute("SELECT COUNT(*) FROM fundamental_facts").fetchone()[0] == 0


# ------------------------------------------------------------------ token budget


def test_section_respects_tiny_caps_and_drops_quarter_detail_first(loaded):
    conn, *_ = loaded
    cutoff = at("2025-08-02T14:00:00")
    full = estimate_tokens(tickers(conn, cutoff)[0].items)
    assert full > 100
    section, _ = tickers(conn, cutoff)
    out = fit_extras([section], {"fundamentals": 100}, 10_000)["fundamentals"]
    assert out["_status"] == "partial" and estimate_tokens(out) <= 100
    kept = out["tickers"]["AAA"]
    assert "pe_ttm" in kept and "latest_quarter" not in kept  # valuation and growth first, quarter detail last


def test_flag_on_puts_the_section_into_extras_within_the_caps(loaded):
    conn, *_ = loaded
    settings = Settings(universe=["AAA", "BBB", "SPY"], extras={"sec_user_agent": UA, "token_caps": {"fundamentals": 120}})
    out = build_extras(conn, settings, SnapshotFlags(include_fundamentals=True), at("2025-08-02T14:00:00"), ["AAA", "SPY"], BLOCK, None, None)
    assert list(out) == ["fundamentals"] and estimate_tokens(out["fundamentals"]) <= 120
    assert build_extras(conn, settings, SnapshotFlags(), at("2025-08-02T14:00:00"), ["AAA", "SPY"], BLOCK, None, None) is None
