"""Options and sentiment module: chain snapshots, IV maths, point in time, live-only. No network."""

from __future__ import annotations

import logging
import sys
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from papertrade.config import Secrets, Settings, SnapshotFlags, StrategyConfig
from papertrade.data import http as http_mod
from papertrade.data import options
from papertrade.data.budget import estimate_tokens
from papertrade.data.extras import build_extras
from papertrade.data.options import Contract, ExpiryChain, OptionsChain
from papertrade.data.synthetic import SyntheticSource
from papertrade.dryrun import run_dry_run
from papertrade.jobs import run_decide
from tests.helpers import ny
from tests.test_extras import SYMBOLS, TODAY, make_http, stored_extras, world

SETTINGS = Settings(universe=SYMBOLS)
FLAGS = SnapshotFlags(include_options_sentiment=True)
D0 = date(2026, 3, 2)
NOW = ny(D0, "09:00")  # the decide that takes the snapshot
NEXT = ny(D0 + timedelta(days=1), "09:00")  # the first decide that may use it
LIVE_ONLY = {"_status": "unavailable", "reason": "live-only: no stored chain"}


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def expiry(dte, calls=(), puts=()):
    return ExpiryChain((D0 + timedelta(days=dte)).isoformat(), dte, list(calls), list(puts))


def flat(symbol, as_of=NOW, iv=0.3, spot=100.0, dtes=(10,), calls=(100, 1000), puts=(150, 1500)):
    """Every expiry has one call and one put at the spot, with (volume, open interest) each."""
    exps = [expiry(d, [Contract(spot, iv=iv, volume=calls[0], open_interest=calls[1])], [Contract(spot, iv=iv, volume=puts[0], open_interest=puts[1])]) for d in dtes]
    return OptionsChain(symbol, spot, as_of, exps)


class FakeOptionsSource:
    def __init__(self, make=flat, fail=()):
        self.make, self.fail, self.calls = make, set(fail), []

    def chain(self, symbol):
        self.calls.append(symbol)
        if symbol in self.fail:
            raise RuntimeError("yahoo is down")
        return self.make(symbol)


def snapshot(conn, source=None, now=NOW, settings=SETTINGS):
    options.refresh(conn, settings, None, None, now, source or FakeOptionsSource())


@pytest.fixture
def no_yahoo(monkeypatch):
    monkeypatch.setattr(options, "_default_source", lambda cfg: None)


def put_row(conn, symbol, day, atm_iv, available_at=None):
    available_at = available_at or f"{day}T15:00:00Z"
    conn.execute(
        "INSERT INTO options_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (symbol, day, "2026-12-01", 10, 100.0, atm_iv, 1.0, 1.2, 1.1, 100, 120, 1000, 1100, available_at, available_at),
    )


def built(conn, cutoff=NEXT, symbols=("AAA",), settings=SETTINGS, secrets=None):
    out = options.build(conn, settings, FLAGS, cutoff, list(symbols), {}, secrets, None)
    return out if isinstance(out, dict) else (out, dict(out.items))


# ------------------------------------------------------------------ math


def test_black_scholes_delta_matches_the_table_values():
    # S=100, K=100, sigma=0.2, T=1, r=0: d1 = 0.1 and N(0.1) = 0.5398
    assert options.delta(True, 100, 100, 0.2, 1.0, 0.0) == pytest.approx(0.5398, abs=1e-4)
    assert options.delta(False, 100, 100, 0.2, 1.0, 0.0) == pytest.approx(-0.4602, abs=1e-4)
    # a positive rate raises the call delta: d1 = (0 + (0.05 + 0.02) * 1) / 0.2 = 0.35, N = 0.6368
    assert options.delta(True, 100, 100, 0.2, 1.0, 0.05) == pytest.approx(0.6368, abs=1e-4)


def hand_chain():
    """S=100, 365 days (T=1), r=0. Call deltas at sigma 0.20: K=110 0.3533, K=115 0.2746, K=120 0.2085.
    Put deltas: K=90 (sigma 0.25) -0.2924, K=85 (sigma 0.27) -0.2306, K=80 (sigma 0.30) -0.1857."""
    calls = [Contract(k, iv=0.2) for k in (100, 110, 115, 120)]
    puts = [Contract(100, iv=0.22), Contract(90, iv=0.25), Contract(85, iv=0.27), Contract(80, iv=0.30)]
    return OptionsChain("AAA", 100.0, NOW, [expiry(365, calls, puts)])


def test_atm_iv_and_25_delta_skew_on_a_hand_built_chain():
    cfg = Settings(extras={"options": {"max_dte": 400}}).extras.options
    out = options.analyze(hand_chain(), cfg)
    assert out["atm_iv"] == 0.21  # mean of the call (0.20) and put (0.22) IV at the strike 100
    # nearest to |delta| 0.25: call K=115 (0.2746, iv 0.20) and put K=85 (-0.2306, iv 0.27): (0.27 - 0.20) * 100
    assert out["skew_25d"] == 7.0
    assert options.analyze(OptionsChain("AAA", 100.0, NOW, [expiry(365, hand_chain().expiries[0].calls, [])]), cfg)["skew_25d"] is None  # no puts


def test_the_risk_free_rate_moves_the_25_delta_picks():
    # r = 0.2: call deltas K=100/110/115/120 are 0.864/0.734/0.656/0.575, so K=120 is nearest 0.25; put deltas
    # K=100/90/85/80 are -0.154/-0.089/-0.070/-0.060, so K=100 (iv 0.22): (0.22 - 0.20) * 100
    cfg = Settings(extras={"options": {"max_dte": 400, "risk_free_rate": 0.2}}).extras.options
    assert options.analyze(hand_chain(), cfg)["skew_25d"] == 2.0


def test_nearest_expiry_with_at_least_min_dte_and_atm_fallback_to_one_side():
    cfg = SETTINGS.extras.options  # min_dte 7
    soon = expiry(3, [Contract(100, iv=0.9)], [Contract(100, iv=0.9)])
    wanted = expiry(10, [Contract(100, iv=0.3), Contract(105, iv=0.5)], [Contract(105, iv=0.34)])  # spot 101: strike 100 has a call only
    later = expiry(30, [Contract(100, iv=0.4)], [Contract(100, iv=0.4)])
    out = options.analyze(OptionsChain("AAA", 101.0, NOW, [later, soon, wanted]), cfg)
    assert (out["dte"], out["expiry"], out["atm_iv"]) == (10, (D0 + timedelta(days=10)).isoformat(), 0.3)
    assert options.analyze(OptionsChain("AAA", 101.0, NOW, [soon]), cfg) is None  # nothing at least 7 days out
    no_iv = OptionsChain("AAA", 100.0, NOW, [expiry(10, [Contract(100)], [Contract(100)])])
    assert options.analyze(no_iv, cfg)["atm_iv"] is None and options.analyze(no_iv, cfg)["skew_25d"] is None


def test_put_call_ratios_cover_every_expiry_within_max_dte():
    chain = flat("AAA", dtes=(3, 10, 40, 60), calls=(100, 1000), puts=(150, 1500))  # 60 days is outside 45
    out = options.analyze(chain, SETTINGS.extras.options)
    assert (out["call_vol"], out["put_vol"], out["call_oi"], out["put_oi"]) == (300, 450, 3000, 4500)
    assert (out["pc_vol"], out["pc_oi"]) == (1.5, 1.5)
    no_calls = flat("AAA", calls=(0, 0))
    out = options.analyze(no_calls, SETTINGS.extras.options)
    assert out["pc_vol"] is None and out["pc_oi"] is None  # call side is 0


def test_iv_percentile_is_null_at_59_stored_days_and_computed_at_60(conn):
    for i in range(59):  # 0.10 .. 0.68
        put_row(conn, "AAA", (date(2026, 1, 1) + timedelta(days=i)).isoformat(), 0.10 + 0.01 * i)
    t1 = ny(date(2026, 4, 1), "09:00")
    snapshot(conn, FakeOptionsSource(lambda s: flat(s, as_of=t1, iv=0.305)), now=t1)  # today's value: 0.305
    cutoff = ny(date(2026, 4, 2), "09:00")
    iv = built(conn, cutoff)[1][("tickers", "AAA", "iv")]
    assert iv == {"atm_iv_pct": 30.5, "iv_pctile": None, "iv_history_days": 59}
    put_row(conn, "AAA", "2025-12-31", 0.10)  # the 60th stored day
    iv = built(conn, cutoff)[1][("tickers", "AAA", "iv")]
    assert iv["iv_history_days"] == 60 and iv["iv_pctile"] == round(100 * 22 / 60, 1)  # 0.10 twice and 0.11 .. 0.30: 22 values <= 0.305


# ------------------------------------------------------------------ the daily snapshot


def test_one_snapshot_per_symbol_per_day_and_a_second_refresh_does_nothing(conn):
    source = FakeOptionsSource()
    snapshot(conn, source)
    assert sorted(source.calls) == ["AAA", "BBB", "SPY"]
    row = conn.execute("SELECT * FROM options_daily WHERE symbol = 'AAA'").fetchone()
    assert (row["snap_date"], row["dte"], row["atm_iv"], row["pc_vol"]) == ("2026-03-02", 10, 0.3, 1.5)
    assert row["available_at"] == row["fetched_at"] == "2026-03-02T14:00:00Z"
    snapshot(conn, source, now=NOW + timedelta(hours=7))  # the same New York day
    assert len(source.calls) == 3 and conn.execute("SELECT COUNT(*) FROM options_daily").fetchone()[0] == 3
    snapshot(conn, source, now=NEXT)  # the next day: a new row
    assert len(source.calls) == 6 and conn.execute("SELECT COUNT(*) FROM options_daily").fetchone()[0] == 6


def test_the_market_proxy_symbol_is_fetched_even_when_not_in_the_universe(conn):
    source = FakeOptionsSource()
    snapshot(conn, source, settings=Settings(universe=["AAA"], market_symbol="BBB", strategies=[StrategyConfig(name="e", type="equal_weight")]))
    assert sorted(source.calls) == ["AAA", "BBB", "SPY"]


def test_section_shape_and_market_put_call_from_spy(conn):
    snapshot(conn, FakeOptionsSource(lambda s: flat(s, puts=(300, 1500) if s == "SPY" else (150, 1500))))
    sec, s = built(conn, symbols=("AAA", "SPY"))
    assert sec.status == "partial" and sec.meta == {"live_only": True}  # no FRED key: vix fields unavailable
    assert s[("market", "spy_put_call")] == {"pc_vol": 3.0, "pc_oi": 1.5, "date": "2026-03-02"}
    assert s[("market", "vix")] == {"_status": "unavailable", "reason": "no FRED_API_KEY"}
    assert s[("tickers", "AAA", "iv")] == {"atm_iv_pct": 30.0, "iv_pctile": None, "iv_history_days": 0}
    assert s[("tickers", "AAA", "pc")] == {"vol": 1.5, "oi": 1.5} and s[("tickers", "AAA", "skew_25d")] == 0.0
    assert [p[-1] for p, _ in sec.items][:3] == ["vix", "vix_vix3m", "spy_put_call"]  # market first


# ------------------------------------------------------------------ no lookahead


def test_a_chain_captured_after_the_cutoff_is_invisible(conn):
    snapshot(conn)  # available_at 2026-03-02T14:00:00Z
    assert built(conn, NOW) == {"_status": "unavailable", "reason": "no data"}  # exactly then: not yet (strict <)
    assert built(conn, NOW - timedelta(hours=1)) == {"_status": "unavailable", "reason": "no data"}
    assert built(conn, NOW + timedelta(seconds=1))[1][("tickers", "AAA", "iv")]["atm_iv_pct"] == 30.0


def test_history_rows_after_the_cutoff_do_not_enter_the_percentile(conn):
    for i in range(60):
        put_row(conn, "AAA", (date(2026, 1, 1) + timedelta(days=i)).isoformat(), 0.10 + 0.01 * i)
    snapshot(conn, now=ny(date(2026, 4, 1), "09:00"), source=FakeOptionsSource(lambda s: flat(s, as_of=ny(date(2026, 4, 1), "09:00"))))
    cutoff = ny(date(2026, 4, 2), "09:00")
    assert built(conn, cutoff)[1][("tickers", "AAA", "iv")]["iv_history_days"] == 60
    put_row(conn, "AAA", "2026-03-20", 0.99, available_at="2026-04-02T15:00:00Z")  # captured after the cutoff
    assert built(conn, cutoff)[1][("tickers", "AAA", "iv")]["iv_history_days"] == 60


def test_friday_capture_is_accepted_on_monday_and_a_four_day_old_row_is_stale(conn):
    fri, thu = date(2026, 2, 27), date(2026, 2, 26)
    for day in (fri, thu):
        snapshot(conn, FakeOptionsSource(lambda s, d=day: flat(s, as_of=ny(d, "16:15"))), now=ny(day, "16:15"))
    cfg = SETTINGS.extras.options
    assert cfg.max_age_days == 3
    monday = ny(D0, "09:00")  # 2026-03-02
    assert options._stored(conn, "AAA", monday, cfg)["snap_date"] == "2026-02-27"  # 3 days old: accepted
    assert built(conn, monday)[1][("tickers", "AAA", "iv")]["atm_iv_pct"] == 30.0
    tuesday = ny(D0 + timedelta(days=1), "09:00")  # Friday's row is 4 days old now (a holiday weekend)
    assert options._stored(conn, "AAA", tuesday, cfg) == "live-only: stale chain"
    assert built(conn, tuesday) == {"_status": "unavailable", "reason": "no data"}
    strict = Settings(universe=SYMBOLS, extras={"options": {"max_age_days": 4}})
    assert built(conn, tuesday, settings=strict)[1][("tickers", "AAA", "iv")]["atm_iv_pct"] == 30.0


def test_only_the_mark_job_fetches_chains(conn, monkeypatch):
    from papertrade.data.extras import refresh_extras

    source = FakeOptionsSource()
    monkeypatch.setattr(options, "_default_source", lambda cfg: source)
    refresh_extras(conn, SETTINGS, {"options_sentiment"}, None, None, ny(D0, "09:00"), "decide")
    assert source.calls == [] and conn.execute("SELECT COUNT(*) FROM options_daily").fetchone()[0] == 0
    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=FLAGS))
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1  # the real decide hook
    assert source.calls == []
    refresh_extras(conn, SETTINGS, {"options_sentiment"}, None, None, ny(D0, "16:15"), "mark")
    assert sorted(source.calls) == ["AAA", "BBB", "SPY"]
    refresh_extras(conn, SETTINGS, {"options_sentiment"}, None, None, ny(D0, "16:20"), "mark")  # one row per day
    assert len(source.calls) == 3 and conn.execute("SELECT COUNT(*) FROM options_daily").fetchone()[0] == 3


def test_data_delay_days_gives_an_earlier_cutoff_that_cannot_see_the_chain(conn, no_yahoo):
    snapshot(conn, FakeOptionsSource(lambda s: flat(s, as_of=ny(TODAY - timedelta(days=1), "09:00"))), now=ny(TODAY - timedelta(days=1), "09:00"))
    ctx, _ = world(
        conn,
        StrategyConfig(name="a", type="equal_weight", flags=FLAGS),
        StrategyConfig(name="b", type="equal_weight", flags=SnapshotFlags(include_options_sentiment=True, data_delay_days=2)),
    )
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 2
    assert stored_extras(conn, "a")["options_sentiment"]["tickers"]["AAA"]["iv"]["atm_iv_pct"] == 30.0
    assert stored_extras(conn, "b") == {"options_sentiment": {"_status": "unavailable", "reason": "no data"}}


def fred_series(points):
    def handler(request):
        sid = request.url.params["series_id"]
        rows = [{"date": d, "value": str(v), "realtime_start": "2026-01-01", "realtime_end": "9999-12-31"} for d, v in points[sid].items()]
        return httpx.Response(200, json={"observations": rows})

    return handler


VIX = {"VIXCLS": {"2026-02-27": 20.0, "2026-03-02": 24.0}, "VXVCLS": {"2026-02-27": 22.0, "2026-03-02": 22.0}}


def test_vix_term_structure_released_after_the_cutoff_is_invisible(conn):
    secrets = Secrets({"FRED_API_KEY": "fredkey123456"})
    http, _ = make_http(conn, fred_series(VIX))
    options.refresh(conn, SETTINGS, secrets, http, at("2026-03-04T00:00:00"))  # no chain source: yfinance is not installed here
    # 2026-03-02 is known from 2026-03-03 00:00 UTC (daily lag of one day)
    _, s = built(conn, at("2026-03-03T00:00:00"), secrets=secrets)
    assert s[("market", "vix")] == {"value": 20.0, "date": "2026-02-27"}
    assert s[("market", "vix_vix3m")] == {"ratio": 0.909, "date": "2026-02-27"}
    _, s = built(conn, at("2026-03-03T00:00:01"), secrets=secrets)
    assert s[("market", "vix")] == {"value": 24.0, "date": "2026-03-02"}
    assert s[("market", "vix_vix3m")] == {"ratio": 1.091, "date": "2026-03-02"}  # backwardation: above 1


# ------------------------------------------------------------------ dry-run and backtest: live only


def test_dry_run_never_fetches_a_chain_and_reports_chain_fields_as_live_only(conn):
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('mode', 'dry_run')")
    secrets = Secrets({"FRED_API_KEY": "fredkey123456"})
    http, _ = make_http(conn, fred_series(VIX))
    source = FakeOptionsSource()
    options.refresh(conn, SETTINGS, secrets, http, at("2026-03-04T00:00:00"), source)
    assert source.calls == [] and conn.execute("SELECT COUNT(*) FROM options_daily").fetchone()[0] == 0
    sec, s = built(conn, at("2026-03-04T14:00:00"), symbols=("AAA", "SPY"), secrets=secrets)
    assert sec.status == "partial" and sec.meta == {"live_only": True}
    assert s[("market", "vix")]["value"] == 24.0  # FRED history is point in time: fine in a dry run
    assert s[("tickers", "AAA", "iv")] == LIVE_ONLY and s[("market", "spy_put_call")] == LIVE_ONLY
    assert ("tickers", "AAA", "pc") not in s


def test_dry_run_prints_one_line_about_the_live_only_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(options, "_default_source", lambda cfg: pytest.fail("a dry run must not make a chain source"))
    strategies = [StrategyConfig(name="o", type="equal_weight", flags=FLAGS), StrategyConfig(name="p", type="equal_weight")]
    cfg = Settings(strategies=strategies)
    lines: list[str] = []
    end = date(2026, 11, 10)
    run_dry_run(cfg, SyntheticSource(cfg.data_symbols, end, sessions=330), tmp_path / "d.sqlite", 2, ny(date(2026, 11, 11), "20:00"), out=lines.append)
    expected = "options/sentiment: chain-derived fields are live-only and unavailable in dry-run"
    assert lines.count(expected) == 1

    lines.clear()
    plain = Settings(strategies=[StrategyConfig(name="p", type="equal_weight")])
    run_dry_run(plain, SyntheticSource(plain.data_symbols, end, sessions=330), tmp_path / "e.sqlite", 2, ny(date(2026, 11, 11), "20:00"), out=lines.append)
    assert not any("options/sentiment" in line for line in lines)


# ------------------------------------------------------------------ failures


def test_yfinance_missing_disables_the_module_with_one_warning(conn, caplog, monkeypatch):
    monkeypatch.setattr(http_mod, "_warned", set())
    monkeypatch.setitem(sys.modules, "yfinance", None)  # as if it were not installed
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            options.refresh(conn, SETTINGS, None, None, NOW)
        ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=FLAGS))
        assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1  
    assert caplog.text.count("yfinance not installed (pip install -e .[options])") == 1
    assert conn.execute("SELECT COUNT(*) FROM options_daily").fetchone()[0] == 0
    assert conn.execute("SELECT status FROM decisions").fetchone()["status"] == "ok"  # not a forced hold
    assert stored_extras(conn, "a") == {"options_sentiment": {"_status": "unavailable", "reason": "no data"}}


def test_a_source_error_marks_that_ticker_unavailable_and_never_raises(conn, caplog):
    source = FakeOptionsSource(fail={"AAA"})
    with caplog.at_level(logging.WARNING):
        snapshot(conn, source)
    assert "options_sentiment: AAA: RuntimeError: yahoo is down" in caplog.text
    sec, s = built(conn, symbols=("AAA", "BBB"))
    assert s[("tickers", "AAA", "iv")] == LIVE_ONLY and s[("tickers", "BBB", "iv")]["atm_iv_pct"] == 30.0
    assert sec.status == "partial"


def test_a_failing_builder_still_lets_the_decision_go_ahead(conn, monkeypatch, no_yahoo):
    from papertrade.data import extras as extras_mod

    monkeypatch.setitem(extras_mod.BUILDERS, "options_sentiment", lambda *a: 1 / 0)
    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=FLAGS))
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1
    assert stored_extras(conn, "a") == {"options_sentiment": {"_status": "unavailable", "reason": "error"}}


def test_yfinance_source_retries_with_backoff_and_rate_limits():
    slept, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "ok"

    source = options.YFinanceSource(SETTINGS.extras.options, sleep=slept.append)
    source.limiter.acquire = lambda: None
    assert source._call(flaky) == "ok" and slept == [2.0, 4.0]
    calls.clear()

    def always():
        calls.append(1)
        raise ConnectionError("x")

    with pytest.raises(ConnectionError):
        source._call(always)
    assert len(calls) == 3


# ------------------------------------------------------------------ budget


def test_the_section_respects_its_token_cap_and_the_flag_off_leaves_it_out(conn):
    symbols = ["AAA", "BBB", "SPY"]
    snapshot(conn)
    full = build_extras(conn, SETTINGS, FLAGS, NEXT, symbols, {}, None, None)["options_sentiment"]
    assert full["_status"] == "partial" and full["live_only"] is True and set(full["tickers"]) == set(symbols)
    small = Settings(universe=SYMBOLS, extras={"token_caps": {"options_sentiment": 150}})
    out = build_extras(conn, small, FLAGS, NEXT, symbols, {}, None, None)["options_sentiment"]
    assert estimate_tokens(out) <= 150 and out["_status"] == "partial" and out["live_only"] is True
    assert build_extras(conn, SETTINGS, SnapshotFlags(), NEXT, symbols, {}, None, None) is None
