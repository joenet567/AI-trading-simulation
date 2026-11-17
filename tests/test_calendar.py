"""Calendar module: Finnhub earnings + EDGAR 8-K dates + market events -> compact section. No network."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError

from papertrade.config import Secrets, Settings, SnapshotFlags, StrategyConfig
from papertrade import redact
from papertrade.data import calendar
from papertrade.data import http as http_mod
from papertrade.data.budget import estimate_tokens
from papertrade.data.extras import build_extras
from papertrade.data.ratelimit import RateLimiter
from papertrade.jobs import run_decide
from papertrade.redact import register_secrets
from papertrade.timeutil import day_start_utc
from tests.helpers import ny, put_daily
from tests.test_extras import DAYS, TODAY, Clock, make_http, stored_extras, world

KEY, FRED = "finnhubkey1234", "fredkey123456"
UA = "papertrade-tests t@example.org"
NOW = datetime(2026, 3, 2, 14, 0, tzinfo=UTC)  # when the data is refreshed
CUT = datetime(2026, 3, 3, 14, 0, tzinfo=UTC)  # the decision cutoff used by most tests (NY date 2026-03-03)
FLAGS = SnapshotFlags(include_calendar=True)
SYMBOLS = ["AAA", "BBB", "SPY"]
EVENTS = [  # fictional dates around CUT
    {"event": "PCE", "date": "2026-03-03"}, {"event": "FOMC", "date": "2026-03-04"}, {"event": "NFP", "date": "2026-03-06"},
    {"event": "CPI", "date": "2026-03-10"}, {"event": "GDP", "date": "2026-03-12"},
]  # fmt: skip


def make_settings(**calendar_cfg):
    return Settings(universe=SYMBOLS, market_symbol="SPY", extras={"sec_user_agent": UA, "calendar": {"static_events": EVENTS, **calendar_cfg}})


SETTINGS = make_settings()
SECRETS = Secrets({"FINNHUB_API_KEY": KEY})


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


UPCOMING = {"AAA": [{"date": "2026-03-06", "hour": "bmo"}], "BBB": [{"date": "2026-03-20", "hour": "dmh"}]}
HISTORY = {
    "AAA": [
        {"date": "2026-01-29", "hour": "amc", "epsActual": 1.1, "epsEstimate": 1.0},
        {"date": "2025-10-30", "hour": "bmo", "epsActual": 0.9, "epsEstimate": 0},
        {"date": "2026-03-02", "hour": "amc", "epsActual": None, "epsEstimate": 1.2},  # today: not reported yet
    ],
    "BBB": [{"date": "2026-01-30", "hour": "bmo", "epsActual": 0.5, "epsEstimate": 0.4}],
}  # fmt: skip
FILINGS = {  # 8-K items per CIK
    1234: ([("8-K", "2026-01-29", "2.02,9.01"), ("8-K", "2026-02-20", "5.02"), ("10-Q", "2026-01-30", "")]),
    5678: ([("8-K", "2026-01-30", "2.02")]),
}  # fmt: skip


class Backend:
    """The three services behind one mock transport."""

    def __init__(self, **overrides):
        self.calls: list[httpx.Request] = []
        self.upcoming, self.history, self.filings = dict(UPCOMING), dict(HISTORY), dict(FILINGS)
        self.fred = {10: ["2026-03-05"], 50: ["2026-03-06"], 53: ["2026-03-26"], 54: ["2026-03-27"]}
        self.__dict__.update(overrides)

    def finnhub(self):
        return [c for c in self.calls if c.url.host == "finnhub.io"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        q, host = request.url.params, request.url.host
        if host == "finnhub.io":
            assert request.headers["X-Finnhub-Token"] == KEY and KEY not in str(request.url)
            span = (date.fromisoformat(q["to"]) - date.fromisoformat(q["from"])).days
            rows = (self.upcoming if span == calendar.UPCOMING_DAYS else self.history).get(q["symbol"], [])
            return httpx.Response(200, json={"earningsCalendar": rows})
        if host == "api.stlouisfed.org":
            assert q["api_key"] == FRED
            return httpx.Response(200, json={"release_dates": [{"release_id": q["release_id"], "date": d} for d in self.fred[int(q["release_id"])]]})
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 1234, "ticker": "AAA"}, "1": {"cik_str": 5678, "ticker": "BBB"}, "2": {"cik_str": 9, "ticker": "SPY"}})
        for cik, filings in self.filings.items():
            if request.url.path.endswith(f"CIK{cik:010d}.json"):
                forms, dates, items = zip(*filings, strict=True)
                return httpx.Response(200, json={"filings": {"recent": {"form": forms, "filingDate": dates, "items": items}}})
        return httpx.Response(404)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(http_mod, "_warned", set())
    monkeypatch.setattr(calendar, "utcnow", lambda: NOW)
    register_secrets([KEY, FRED])  # the module-level SECRETS was created before the registry was cleared
    monkeypatch.setattr(calendar, "_FINNHUB_LIMITER", RateLimiter(1000, 60.0))


@pytest.fixture
def loaded(conn):
    """Everything fetched through the real refresh path at NOW; bars around the reports."""
    backend = Backend()
    http, clock = make_http(conn, backend)
    calendar.refresh(conn, SETTINGS, SECRETS, http, NOW)
    for day, aaa, bbb in (("2026-01-28", 100, None), ("2026-01-29", 102, 50), ("2026-01-30", 107.1, 55), ("2026-02-02", 96.39, 44)):
        put_daily(conn, "AAA", date.fromisoformat(day), aaa)
        if bbb:
            put_daily(conn, "BBB", date.fromisoformat(day), bbb)
    return conn, backend, http, clock


def section(conn, cutoff, settings=SETTINGS, secrets=SECRETS):
    out = calendar.build(conn, settings, FLAGS, cutoff, SYMBOLS, {}, secrets, None)
    assert not isinstance(out, dict), out
    return out, dict(out.items)


def scheduled(conn):
    return [tuple(r) for r in conn.execute("SELECT symbol, event_date, when_, available_at FROM earnings_events WHERE status = 'scheduled' ORDER BY 1, 4, 2")]


# ------------------------------------------------------------------ math


def test_next_and_last_earnings_with_surprise_and_reaction(loaded):
    conn, *_ = loaded
    sec, s = section(conn, CUT)
    assert sec.status == "ok"
    assert s[("tickers", "AAA", "next_earnings")] == {"date": "2026-03-06", "when": "BMO", "days_until": 3}
    assert s[("tickers", "AAA", "earnings_within_n_days")] is True
    assert s[("tickers", "BBB", "next_earnings")] == {"date": "2026-03-20", "when": "unknown", "days_until": 17}  # dmh: during market hours
    assert s[("tickers", "BBB", "earnings_within_n_days")] is False
    assert s[("tickers", "AAA", "last_earnings")] == {"date": "2026-01-29", "days_since": 33, "eps_surprise_pct": 10.0}
    assert s[("tickers", "BBB", "last_earnings")] == {"date": "2026-01-30", "days_since": 32, "eps_surprise_pct": 25.0}
    assert s[("tickers", "AAA", "last_reaction_1d_pct")] == 5.0  # AMC on Jan 29: 107.1 / 102
    assert s[("tickers", "BBB", "last_reaction_1d_pct")] == 10.0  # BMO on Jan 30: 55 / 50
    assert s[("tickers", "SPY")] == {"_status": "n/a", "reason": "etf"}


def test_surprise_is_relative_to_the_absolute_estimate_and_null_without_one():
    assert calendar._surprise(1.1, 1.0) == 10.0
    assert calendar._surprise(-0.5, -1.0) == 50.0  # a smaller loss than expected is a positive surprise
    assert calendar._surprise(0.9, 0) is None and calendar._surprise(0.9, None) is None and calendar._surprise(None, 1.0) is None


def test_reaction_uses_the_previous_close_for_bmo_and_the_next_close_otherwise(loaded):
    conn, *_ = loaded
    jan30 = date(2026, 1, 30)
    assert calendar._reaction(conn, "BBB", jan30, "BMO", CUT) == 10.0  # 55 / 50
    assert calendar._reaction(conn, "BBB", jan30, "AMC", CUT) == -20.0  # 44 (Feb 2) / 55
    assert calendar._reaction(conn, "BBB", jan30, "unknown", CUT) == -20.0  # treated like AMC
    assert calendar._reaction(conn, "BBB", date(2026, 2, 2), "AMC", CUT) is None  # no later bar


def test_window_flag_includes_the_boundary_day(loaded):
    conn, *_ = loaded
    assert section(conn, CUT, make_settings(earnings_window_days=3))[1][("tickers", "AAA", "earnings_within_n_days")] is True
    assert section(conn, CUT, make_settings(earnings_window_days=2))[1][("tickers", "AAA", "earnings_within_n_days")] is False


def test_market_events_of_the_next_7_days_sorted_with_days_until(loaded):
    conn, *_ = loaded
    sec, s = section(conn, CUT)
    assert s[("market_events",)] == [
        {"event": "PCE", "date": "2026-03-03", "days_until": 0}, {"event": "FOMC", "date": "2026-03-04", "days_until": 1},
        {"event": "NFP", "date": "2026-03-06", "days_until": 3}, {"event": "CPI", "date": "2026-03-10", "days_until": 7},
    ]  # GDP on the 12th is 9 days out  # fmt: skip
    wide = section(conn, CUT, make_settings(market_window_days=9))[1][("market_events",)]
    assert [e["event"] for e in wide][-1] == "GDP"


def test_items_follow_the_priority_next_then_surprise_then_reaction(loaded):
    conn, *_ = loaded
    sec, _ = section(conn, CUT)
    rank = {"next_earnings": 0, "earnings_within_n_days": 0, "market_events": 1, "last_earnings": 2, "last_reaction_1d_pct": 3}
    ranks = [rank.get(path[-1], 4) for path, _ in sec.items]  # 4: the fund entries
    assert ranks == sorted(ranks) and set(ranks) == {0, 1, 2, 3, 4}


# ------------------------------------------------------------------ no lookahead


def test_a_scheduled_date_is_known_only_after_it_was_first_fetched(loaded):
    conn, *_ = loaded
    assert {r[3] for r in scheduled(conn)} == {"2026-03-02T14:00:00Z"}  # available_at = fetched_at
    at_fetch = section(conn, NOW)[1][("tickers", "AAA", "next_earnings")]
    assert at_fetch == {"_status": "unavailable", "reason": "no scheduled date"}  # strictly before: the same instant is too early
    assert section(conn, NOW + timedelta(seconds=1))[1][("tickers", "AAA", "next_earnings")]["date"] == "2026-03-06"


def test_a_rescheduled_date_is_a_new_row_and_the_newest_visible_one_wins(loaded):
    conn, backend, _, _ = loaded
    moved = Backend(upcoming={"AAA": [{"date": "2026-03-12", "hour": "amc"}], "BBB": UPCOMING["BBB"]})
    http, clock = make_http(conn, moved)
    clock.now += timedelta(days=2)
    calendar.refresh(conn, SETTINGS, SECRETS, http, NOW + timedelta(days=2))
    assert [r[1:3] for r in scheduled(conn) if r[0] == "AAA"] == [("2026-03-06", "BMO"), ("2026-03-12", "AMC")]
    assert len([r for r in scheduled(conn) if r[0] == "BBB"]) == 1  # unchanged: no new row
    assert section(conn, CUT)[1][("tickers", "AAA", "next_earnings")]["date"] == "2026-03-06"
    assert section(conn, NOW + timedelta(days=3))[1][("tickers", "AAA", "next_earnings")] == {"date": "2026-03-12", "when": "AMC", "days_until": 7}


def test_a_past_scheduled_date_is_not_a_next_date(loaded):
    conn, *_ = loaded
    assert section(conn, at("2026-03-07T14:00:00"))[1][("tickers", "AAA", "next_earnings")]["reason"] == "no scheduled date"


def test_a_result_dated_before_the_cutoff_but_available_after_it_is_invisible(loaded):
    conn, *_ = loaded
    assert [r[0] for r in conn.execute("SELECT available_at FROM earnings_events WHERE event_date = '2026-01-29' AND source = 'finnhub'")] == ["2026-01-30T00:00:00Z"]
    before = section(conn, at("2026-01-29T23:00:00"))[1]  # the report day itself, after the close
    assert before[("tickers", "AAA", "last_earnings")] == {"date": "2025-10-30", "days_since": 91, "eps_surprise_pct": None}  # estimate 0
    assert before[("tickers", "AAA", "last_reaction_1d_pct")] is None
    after = section(conn, at("2026-01-30T00:00:01"))[1]
    assert after[("tickers", "AAA", "last_earnings")]["eps_surprise_pct"] == 10.0


def test_the_reaction_is_null_until_its_bar_is_available(loaded):
    conn, *_ = loaded
    key = ("tickers", "AAA", "last_reaction_1d_pct")
    assert section(conn, at("2026-01-30T12:00:00"))[1][key] is None  # Jan 30's bar completes at 16:00 New York
    assert section(conn, at("2026-01-30T20:59:00"))[1][key] is None
    assert section(conn, at("2026-01-30T22:00:00"))[1][key] == 5.0
    assert section(conn, at("2026-01-30T22:00:00"))[1][("tickers", "AAA", "last_earnings")]["eps_surprise_pct"] == 10.0  # surprise is visible earlier


def test_the_results_stored_for_today_or_without_an_actual_never_reach_the_database(loaded):
    conn, *_ = loaded
    assert conn.execute("SELECT COUNT(*) FROM earnings_events WHERE event_date = '2026-03-02'").fetchone()[0] == 0


def test_data_delay_days_gives_an_older_cutoff_and_older_data(conn):
    flags, lagged = SnapshotFlags(include_calendar=True), SnapshotFlags(include_calendar=True, data_delay_days=2)
    ctx, _ = world(conn, StrategyConfig(name="now", type="equal_weight", flags=flags), StrategyConfig(name="lagged", type="equal_weight", flags=lagged))
    reported = DAYS[-4]  # two sessions before TODAY: known from the next UTC midnight, i.e. after the lagged cutoff
    conn.execute(
        "INSERT INTO earnings_events VALUES ('AAA', ?, 'AMC', 'finnhub', 1.0, 1.0, 'reported', ?, 'x')",
        (reported.isoformat(), day_start_utc(reported.isoformat(), 1)),
    )
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 2
    assert stored_extras(conn, "now")["calendar"]["tickers"]["AAA"]["last_earnings"]["date"] == reported.isoformat()
    assert stored_extras(conn, "lagged")["calendar"]["tickers"]["AAA"]["last_earnings"] == {"_status": "unavailable", "reason": "no earnings history"}


def test_an_8k_filed_after_the_cutoff_is_invisible_and_only_item_2_02_counts(conn):
    backend = Backend()
    http, _ = make_http(conn, backend)
    calendar.refresh(conn, SETTINGS, Secrets({}), http, NOW)  # no Finnhub key: 8-K dates only
    assert [r[0] for r in conn.execute("SELECT event_date FROM earnings_events WHERE symbol = 'AAA'")] == ["2026-01-29"]  # not 5.02, not the 10-Q
    assert conn.execute("SELECT available_at FROM earnings_events WHERE symbol = 'AAA'").fetchone()[0] == "2026-01-30T00:00:00Z"
    unseen = calendar.build(conn, SETTINGS, FLAGS, at("2026-01-29T23:00:00"), SYMBOLS, {}, Secrets({}), None)
    assert unseen == {"_status": "unavailable", "reason": "no data"}  # nothing at all is known yet
    seen = section(conn, at("2026-01-30T00:00:01"), secrets=Secrets({}))[1][("tickers", "AAA", "last_earnings")]
    assert seen == {"date": "2026-01-29", "days_since": 0, "eps_surprise_pct": None}  # 19:00 New York on the 29th


def test_market_events_are_known_only_after_their_lead_time(conn):
    settings = make_settings(market_window_days=60, static_events=[{"event": "CPI", "date": "2026-03-10"}])
    calendar.refresh(conn, settings, None, None, NOW)  # the static list needs no network
    assert conn.execute("SELECT available_at FROM macro_events").fetchone()[0] == "2026-02-08T00:00:00Z"  # 30 days before
    gone = calendar._market_events(conn, settings.extras.calendar, at("2026-02-08T00:00:00"), date(2026, 2, 8))
    assert gone == {"_status": "unavailable", "reason": "no schedule"}
    seen = calendar._market_events(conn, settings.extras.calendar, at("2026-02-08T14:00:00"), date(2026, 2, 8))
    assert seen == [{"event": "CPI", "date": "2026-03-10", "days_until": 30}]


# ------------------------------------------------------------------ fetching


def test_dry_run_does_not_store_scheduled_dates_as_if_known_historically(conn):
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('mode', 'dry_run')")
    backend = Backend()
    http, _ = make_http(conn, backend)
    calendar.refresh(conn, SETTINGS, SECRETS, http, at("2026-02-02T14:00:00"))
    assert len(backend.finnhub()) == 2 and all(c.url.params["from"] < "2026-03-01" for c in backend.finnhub())  # history only
    assert scheduled(conn) == []
    assert conn.execute("SELECT COUNT(*) FROM earnings_events WHERE status = 'reported'").fetchone()[0] > 0
    assert section(conn, at("2026-02-02T14:00:00"))[1][("tickers", "AAA", "next_earnings")]["reason"] == "no scheduled date"
    # replaying: a cutoff before a report cannot see it; the static list is known by its lead time
    sec, s_ = section(conn, at("2026-01-29T23:00:00"))
    assert s_[("tickers", "AAA", "last_earnings")]["date"] == "2025-10-30" and s_[("market_events",)]["reason"] == "no schedule"
    wide = section(conn, at("2026-02-02T14:00:00"), make_settings(market_window_days=40))[1]
    assert [e["event"] for e in wide[("market_events",)]] == ["PCE", "FOMC"]  # NFP (Feb 4), CPI and GDP are not yet published then


def test_live_refresh_fetches_upcoming_and_history_through_the_rate_limiter(conn, monkeypatch):
    limiter = RateLimiter(1000, 60.0)
    monkeypatch.setattr(calendar, "_FINNHUB_LIMITER", limiter)
    backend = Backend()
    http, _ = make_http(conn, backend)
    calendar.refresh(conn, SETTINGS, SECRETS, http, NOW)
    assert len(backend.finnhub()) == 4 and limiter.total_calls == 4  # (upcoming + history) x 2 stocks
    assert {c.url.params["symbol"] for c in backend.finnhub()} == {"AAA", "BBB"}  # never the fund
    assert not any("CIK0000000009" in str(c.url) for c in backend.calls)


def test_refreshing_again_adds_no_rows(loaded):
    conn, backend, _, _ = loaded
    n = conn.execute("SELECT COUNT(*) FROM earnings_events").fetchone()[0]
    http, clock = make_http(conn, backend)
    clock.now += timedelta(hours=25)  # the cache has expired
    calendar.refresh(conn, SETTINGS, SECRETS, http, NOW + timedelta(hours=25))
    assert conn.execute("SELECT COUNT(*) FROM earnings_events").fetchone()[0] == n


def test_fred_dates_are_live_known_when_fetched_and_in_a_dry_run_by_lead_time(conn):
    secrets = Secrets({"FINNHUB_API_KEY": KEY, "FRED_API_KEY": FRED})
    settings = make_settings(market_events="fred")
    http, _ = make_http(conn, Backend())
    calendar.refresh(conn, settings, secrets, http, NOW)
    rows = {(r["event"], r["event_date"], r["source"]): r["available_at"] for r in conn.execute("SELECT * FROM macro_events")}
    assert rows[("CPI", "2026-03-05", "fred")] == "2026-03-02T14:00:00Z"  # first seen now
    assert {k[0] for k in rows if k[2] == "static"} == {"FOMC"}  # FOMC only from the list, the other list entries are ignored
    assert {k[0] for k in rows if k[2] == "fred"} == {"CPI", "NFP", "GDP", "PCE"}

    conn.execute("DELETE FROM macro_events")
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('mode', 'dry_run')")
    http, clock = make_http(conn, Backend())
    clock.now += timedelta(days=2)
    calendar.refresh(conn, settings, secrets, http, NOW)
    rows = {(r["event"], r["event_date"], r["source"]): r["available_at"] for r in conn.execute("SELECT * FROM macro_events")}
    assert rows[("CPI", "2026-03-05", "fred")] == "2026-02-03T00:00:00Z"  # event date - 30 days
    assert KEY not in "\n".join(conn.iterdump()) and FRED not in "\n".join(conn.iterdump())


# ------------------------------------------------------------------ failures and keys


@pytest.mark.parametrize("failure", ["500", "timeout"])
def test_a_failing_source_gives_unavailable_and_the_decision_still_goes_ahead(conn, failure, caplog):
    def down(request):
        if failure == "timeout":
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(500)

    http, _ = make_http(conn, down, retries=1)
    with caplog.at_level(logging.WARNING):
        calendar.refresh(conn, SETTINGS, SECRETS, http, NOW)  # never raises
    assert "calendar:" in caplog.text and conn.execute("SELECT COUNT(*) FROM earnings_events").fetchone()[0] == 0
    sec, s = section(conn, CUT)  # only the static market list (no network) is left
    assert sec.status == "partial" and s[("tickers", "AAA", "next_earnings")]["_status"] == "unavailable" and s[("market_events",)]
    assert calendar.build(conn, SETTINGS, FLAGS, at("2026-01-01T00:00:00"), SYMBOLS, {}, SECRETS, None) == {"_status": "unavailable", "reason": "no data"}

    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=FLAGS))
    ctx.secrets, ctx.http = SECRETS, http
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1
    assert conn.execute("SELECT status FROM decisions").fetchone()["status"] == "ok"  # not a forced hold
    assert stored_extras(conn, "a")["calendar"]["_status"] in ("partial", "unavailable")


def test_one_failing_ticker_leaves_the_others(conn):
    inner = Backend()

    def handler(request):
        if request.url.params.get("symbol") == "AAA" and request.url.host == "finnhub.io":
            return httpx.Response(500)
        return inner(request)

    http, _ = make_http(conn, handler, retries=0)
    calendar.refresh(conn, SETTINGS, SECRETS, http, NOW)
    assert section(conn, CUT)[1][("tickers", "BBB", "next_earnings")]["date"] == "2026-03-20"
    assert section(conn, CUT)[1][("tickers", "AAA", "next_earnings")]["reason"] == "no scheduled date"


def test_a_missing_key_disables_finnhub_with_one_warning_and_leaves_the_8k_dates(conn, caplog):
    backend = Backend()
    http, _ = make_http(conn, backend)
    secrets = Secrets({})
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            calendar.refresh(conn, SETTINGS, secrets, http, NOW)
            sec, s = section(conn, CUT, secrets=secrets)
    assert caplog.text.count("calendar is disabled: FINNHUB_API_KEY is not set in .env") == 1
    assert backend.finnhub() == [] and sec.status == "partial"
    assert s[("tickers", "AAA", "next_earnings")] == {"_status": "unavailable", "reason": "no FINNHUB_API_KEY"}
    assert s[("tickers", "AAA", "last_earnings")]["date"] == "2026-01-29" and s[("tickers", "AAA", "last_earnings")]["eps_surprise_pct"] is None
    assert calendar.build(conn, SETTINGS, FLAGS, CUT, SYMBOLS, {}, None, None).name == "calendar"  # no secrets object at all


def test_a_finnhub_history_is_preferred_to_the_8k_of_the_same_report(loaded):
    conn, *_ = loaded
    assert conn.execute("SELECT COUNT(*) FROM earnings_events WHERE event_date = '2026-01-29'").fetchone()[0] == 2  # finnhub and edgar
    assert section(conn, CUT)[1][("tickers", "AAA", "last_earnings")]["eps_surprise_pct"] == 10.0


def test_a_much_newer_8k_replaces_an_older_finnhub_history(conn):
    backend = Backend(filings={1234: [("8-K", "2026-02-24", "2.02")]})
    http, _ = make_http(conn, backend)
    calendar.refresh(conn, SETTINGS, SECRETS, http, NOW)
    assert section(conn, CUT)[1][("tickers", "AAA", "last_earnings")] == {"date": "2026-02-24", "days_since": 7, "eps_surprise_pct": None}


def test_the_api_key_is_in_neither_the_database_nor_the_logs(conn, caplog):
    backend = Backend()
    http, _ = make_http(conn, backend)
    with caplog.at_level(logging.INFO, logger="papertrade"):
        calendar.refresh(conn, SETTINGS, SECRETS, http, NOW)  # the backend asserts the key is sent in a header only
        assert backend.finnhub()
        later = Clock()
        later.now += timedelta(days=2)  # the cache has expired
        failing, _ = make_http(conn, lambda r: httpx.Response(503), clock=later, retries=1)
        calendar.refresh(conn, SETTINGS, SECRETS, failing, at("2026-03-04T00:00:00"))
    assert redact.redact(KEY) != KEY  # registered, so any leak would be masked in logs and errors
    assert "retrying" in caplog.text and "calendar:" in caplog.text and KEY not in caplog.text
    assert KEY not in "\n".join(conn.iterdump())
    assert "finnhub.io/api/v1/calendar/earnings?" in " ".join(r["url"] for r in conn.execute("SELECT url FROM http_cache"))


# ------------------------------------------------------------------ budget and wiring


def test_flag_on_puts_the_section_into_extras_within_the_caps_and_off_leaves_it_out(loaded):
    conn, *_ = loaded
    cheap = Settings(universe=SYMBOLS, extras={"calendar": {"static_events": EVENTS}, "token_caps": {"calendar": 150}})
    out = build_extras(conn, cheap, FLAGS, CUT, SYMBOLS, {}, SECRETS, None)
    assert list(out) == ["calendar"] and estimate_tokens(out["calendar"]) <= 150
    assert out["calendar"]["_status"] == "partial"
    assert out["calendar"]["tickers"]["AAA"]["next_earnings"]["date"] == "2026-03-06"  # the highest priority item survives
    full = build_extras(conn, SETTINGS, FLAGS, CUT, SYMBOLS, {}, SECRETS, None)["calendar"]
    assert full["_status"] == "ok" and estimate_tokens(full) <= SETTINGS.extras.token_caps["calendar"]
    assert build_extras(conn, SETTINGS, SnapshotFlags(), CUT, SYMBOLS, {}, SECRETS, None) is None


def test_the_calendar_config_is_validated():
    assert Settings().extras.calendar.market_events == "static" and Settings().extras.calendar.earnings_window_days == 7
    for bad in ({"source": "yahoo"}, {"market_events": "ics"}, {"earnings_window_days": 0}, {"colour": 1}, {"static_events": [{"event": "XYZ", "date": "2026-01-01"}]}):
        with pytest.raises(ValidationError):
            Settings(extras={"calendar": bad})
