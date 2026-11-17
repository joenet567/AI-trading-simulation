"""Shared plumbing for the optional data modules: flags, extras, fetch layer, budget, hooks."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from papertrade.config import ConfigError, Secrets, Settings, SnapshotFlags, StrategyConfig, load_runtime
from papertrade.data import extras as extras_mod
from papertrade.data.budget import Section, estimate_tokens, fit_extras
from papertrade.data.http import CachedHttp, FetchError, require_key, unavailable
from papertrade.data.ratelimit import RateLimiter
from papertrade.features import load_snapshot, store_snapshot
from papertrade.jobs import Context, run_decide
from papertrade.strategies import build_strategies
from tests.helpers import Market, make_snapshot, ny, weekdays
from tests.test_config import write_config

ALL_FLAGS = (
    "include_fundamentals", "include_calendar", "include_macro",
    "include_options_sentiment", "include_article_text", "enable_web_search",
)  # fmt: skip


# ------------------------------------------------------------------ flags and snapshot


def test_flags_serialize_only_when_true():
    assert SnapshotFlags().model_dump(mode="json") == {"include_news": True, "data_delay_days": 0}
    assert SnapshotFlags().model_dump_json() == '{"include_news":true,"data_delay_days":0}'
    on = SnapshotFlags(include_macro=True, enable_web_search=True)
    assert on.model_dump(mode="json") == {
        "include_news": True, "data_delay_days": 0, "include_macro": True, "enable_web_search": True,
    }  # fmt: skip
    assert SnapshotFlags.model_validate(on.model_dump(mode="json")) == on
    assert on.extras_sections() == ("macro", "web_search")


def test_extras_change_the_hash_and_round_trip_through_storage(conn):
    base = make_snapshot(date(2026, 3, 2))
    assert "extras" not in json.loads(base.canonical_json())
    extras = {"macro": {"_status": "ok", "fed_funds_pct": 4.33}, "calendar": unavailable("no data")}
    with_extras = base.model_copy(update={"extras": extras, "flags": SnapshotFlags(include_macro=True, include_calendar=True)})
    assert with_extras.sha256() != base.sha256()
    assert json.loads(with_extras.canonical_json())["extras"] == extras

    digest = store_snapshot(conn, with_extras)
    loaded = load_snapshot(conn, digest)  # verifies the hash
    assert loaded == with_extras and loaded.sha256() == digest


# ------------------------------------------------------------------ fetch layer


class Clock:
    def __init__(self):
        self.now = datetime(2026, 3, 2, 14, 0, tzinfo=UTC)
        self.slept: list[float] = []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += timedelta(seconds=seconds)

    def __call__(self):
        return self.now


def make_http(conn, handler, clock=None, **kwargs):
    clock = clock or Clock()
    client = httpx.Client(transport=httpx.MockTransport(handler))
    mono = lambda: clock.now.timestamp()  # noqa: E731
    limiter = kwargs.pop("limiter", None) or RateLimiter(1000, 60.0, clock=mono, sleep=clock.sleep)
    return CachedHttp(conn, client, limiter, sleep=clock.sleep, clock=clock, jitter=lambda: 0.5, **kwargs), clock


def test_cache_hit_avoids_second_request_until_ttl_expires(conn):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, text=f'{{"n": {len(calls)}}}')

    http, clock = make_http(conn, handler)
    assert http.get_json("https://x.test/a", params={"k": "v"}, ttl=3600) == {"n": 1}
    assert http.get_json("https://x.test/a", params={"k": "v"}, ttl=3600) == {"n": 1}
    assert len(calls) == 1
    http.get("https://x.test/a", params={"k": "other"}, ttl=3600)  # different request, different key
    assert len(calls) == 2
    clock.now += timedelta(seconds=3601)
    assert http.get_json("https://x.test/a", params={"k": "v"}, ttl=3600) == {"n": 3}
    assert conn.execute("SELECT COUNT(*) FROM http_cache").fetchone()[0] == 2


def test_cache_url_has_secrets_masked(conn):
    Secrets({"FRED_API_KEY": "s3cr3tkey"})
    http, _ = make_http(conn, lambda r: httpx.Response(200, text="{}"))
    http.get("https://x.test/a", params={"api_key": "s3cr3tkey"}, ttl=10)
    assert "s3cr3tkey" not in conn.execute("SELECT url FROM http_cache").fetchone()["url"]


def test_retries_with_backoff_then_succeeds(conn):
    statuses = iter([500, 503, 200])
    http, clock = make_http(conn, lambda r: httpx.Response(next(statuses), text="ok"), backoff=2.0)
    assert http.get("https://x.test/a", ttl=1) == "ok"
    assert clock.slept == [2.0 * 1 + 1.0, 2.0 * 2 + 1.0]  # backoff * 2**attempt + jitter(0.5) * backoff


def test_gives_up_with_fetch_error_and_caches_nothing(conn):
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectTimeout("slow", request=request)

    http, clock = make_http(conn, handler, retries=2)
    with pytest.raises(FetchError, match="after 3 attempts"):
        http.get("https://x.test/a", ttl=1)
    assert len(calls) == 3 and len(clock.slept) == 2
    assert conn.execute("SELECT COUNT(*) FROM http_cache").fetchone()[0] == 0


def test_non_retryable_status_fails_at_once(conn):
    calls = []
    http, clock = make_http(conn, lambda r: calls.append(1) or httpx.Response(404))
    with pytest.raises(FetchError, match="HTTP 404"):
        http.get("https://x.test/a", ttl=1)
    assert len(calls) == 1 and clock.slept == []


def test_retry_after_is_honored_and_capped(conn):
    replies = iter([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(429, headers={"Retry-After": "9999"}), httpx.Response(200, text="ok")])
    http, clock = make_http(conn, lambda r: next(replies), max_wait=30.0)
    assert http.get("https://x.test/a", ttl=1) == "ok"
    assert clock.slept == [7.0, 30.0]


def test_rate_limiter_is_used_for_every_attempt(conn):
    clock = Clock()
    limiter = RateLimiter(2, 10.0, clock=lambda: clock.now.timestamp(), sleep=clock.sleep)
    http, _ = make_http(conn, lambda r: httpx.Response(200, text="ok"), clock=clock, limiter=limiter)
    for i in range(3):
        http.get(f"https://x.test/{i}", ttl=1)
    assert limiter.total_calls == 3
    assert clock.slept and clock.slept[0] > 9.9  # the third call had to wait for the window


def test_require_key_warns_once(caplog):
    secrets = Secrets({"HAVE": "x"})
    with caplog.at_level(logging.WARNING):
        assert require_key(secrets, "HAVE", "macro_test") == "x"
        assert require_key(secrets, "MISSING_KEY_TEST", "macro_test") is None
        assert require_key(secrets, "MISSING_KEY_TEST", "macro_test") is None
    assert [r.getMessage() for r in caplog.records].count("macro_test is disabled: MISSING_KEY_TEST is not set in .env") == 1


# ------------------------------------------------------------------ token budget


def section(name, n, size=40, status="ok"):
    items = [(("tickers", f"S{i}"), {"note": "x" * size}) for i in range(n)]
    return Section(name, items, status=status)


def test_fit_drops_lowest_priority_items_first_within_a_section():
    s = section("fundamentals", 10)
    cap = estimate_tokens(
        {"_status": "partial", "tickers": {f"S{i}": {"note": "x" * 40} for i in range(4)}}
    )
    out = fit_extras([s], {"fundamentals": cap}, 10_000)
    assert list(out["fundamentals"]["tickers"]) == ["S0", "S1", "S2", "S3"]  # the first = highest priority kept
    assert out["fundamentals"]["_status"] == "partial"
    assert estimate_tokens(out["fundamentals"]) <= cap


def test_fit_untouched_when_within_caps():
    out = fit_extras([section("macro", 2)], {"macro": 10_000}, 10_000)
    assert out["macro"]["_status"] == "ok" and len(out["macro"]["tickers"]) == 2


def test_total_cap_takes_from_lowest_priority_section_first():
    caps = {"fundamentals": 10_000, "calendar": 10_000, "macro": 10_000}  # key order = priority
    sections = [section("macro", 6), section("fundamentals", 6), section("calendar", 6)]  # order given is irrelevant
    full = {s.name: estimate_tokens({"_status": "ok", "tickers": dict(((p[1], v) for p, v in s.items))}) for s in sections}
    total = sum(full.values())
    out = fit_extras(sections, caps, total - 2 * (full["macro"] // 6))
    assert len(out["macro"]["tickers"]) < 6
    assert len(out["calendar"]["tickers"]) == 6 and len(out["fundamentals"]["tickers"]) == 6
    assert sum(estimate_tokens(v) for v in out.values()) <= total - 2 * (full["macro"] // 6)


def test_fit_is_deterministic_and_logs_one_line(caplog):
    args = lambda: ([section("calendar", 8), section("macro", 8)], {"calendar": 150, "macro": 150}, 220)  # noqa: E731
    with caplog.at_level(logging.INFO, logger="papertrade.data.budget"):
        first = fit_extras(*args())
        lines = [r.getMessage() for r in caplog.records if r.name == "papertrade.data.budget"]
        second = fit_extras(*args())
    assert first == second
    assert len(lines) == 1 and "calendar=" in lines[0] and "macro=" in lines[0] and "dropped items:" in lines[0]
    assert sum(estimate_tokens(v) for v in first.values()) <= 220


def test_unavailable_sections_pass_through():
    out = fit_extras([Section("macro", status="unavailable", meta={"reason": "no key"})], {"macro": 100}, 100)
    assert out == {"macro": {"_status": "unavailable", "reason": "no key"}}


def test_estimate_tokens_is_length_over_3_5_rounded_up():
    assert estimate_tokens({"a": "bcdefgh"}) == 5  # '{"a":"bcdefgh"}' is 15 characters: 15 / 3.5 = 4.3


# ------------------------------------------------------------------ hooks in the decide job


SYMBOLS = ["AAA", "BBB", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)
TODAY = DAYS[-2]


def world(conn, *strategies):
    market = Market(SYMBOLS, DAYS, lambda s, i: round(100.0 * 1.001**i, 4))
    settings = Settings(universe=SYMBOLS, strategies=list(strategies))
    return Context(settings, conn, market.source, build_strategies(settings)), settings


def stored_extras(conn, strategy):
    row = conn.execute("SELECT snapshot_hash FROM decisions WHERE strategy = ?", (strategy,)).fetchone()
    return load_snapshot(conn, row["snapshot_hash"]).extras


def test_no_flags_means_no_extras_and_no_builder_call(conn, monkeypatch):
    monkeypatch.setitem(extras_mod.BUILDERS, "macro", lambda *a: pytest.fail("must not be called"))
    ctx, _ = world(conn, StrategyConfig(name="ew", type="equal_weight"))
    run_decide(ctx, ny(TODAY, "09:00"), TODAY)
    assert stored_extras(conn, "ew") is None


def test_builder_gets_the_cutoff_and_strategies_share_the_result(conn, monkeypatch):
    seen = []

    def macro(conn_, settings, flags, cutoff, symbols, market_block, secrets, http):
        seen.append(cutoff)
        return Section("macro", [(("rate",), 4.3)])

    monkeypatch.setitem(extras_mod.BUILDERS, "macro", macro)
    flags = SnapshotFlags(include_macro=True)
    ctx, _ = world(
        conn,
        StrategyConfig(name="a", type="equal_weight", flags=flags),
        StrategyConfig(name="b", type="momentum", flags=flags),
        StrategyConfig(name="lagged", type="equal_weight", flags=SnapshotFlags(include_macro=True, data_delay_days=2)),
    )
    result = run_decide(ctx, ny(TODAY, "09:00"), TODAY)
    assert result.counts["decided"] == 3 and result.counts["failed"] == 0
    assert stored_extras(conn, "a") == stored_extras(conn, "b") == {"macro": {"_status": "ok", "rate": 4.3}}
    assert len(seen) == 2 and ny(TODAY, "09:00") in seen  # shared by a and b; the lagged one has its own, earlier cutoff
    assert min(seen) < ny(TODAY, "09:00")


def test_raising_builder_gives_unavailable_and_the_decision_still_completes(conn, monkeypatch):
    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setitem(extras_mod.BUILDERS, "macro", broken)
    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=SnapshotFlags(include_macro=True, include_article_text=True)))
    result = run_decide(ctx, ny(TODAY, "09:00"), TODAY)
    assert result.counts["decided"] == 1 and result.counts["failed"] == 0
    status = conn.execute("SELECT status FROM decisions WHERE strategy = 'a'").fetchone()["status"]
    assert status == "ok"  # not a forced hold
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] > 0
    assert stored_extras(conn, "a") == {
        "macro": {"_status": "unavailable", "reason": "error"},
        "article_text": {"_status": "unavailable", "reason": "no articles"},
    }  # fmt: skip


def test_a_failing_refresher_does_not_stop_the_job(conn, monkeypatch):
    def refresher(*args):
        raise RuntimeError("down")

    monkeypatch.setitem(extras_mod.REFRESHERS, "macro", refresher)
    ctx, _ = world(conn, StrategyConfig(name="a", type="equal_weight", flags=SnapshotFlags(include_macro=True)))
    assert run_decide(ctx, ny(TODAY, "09:00"), TODAY).counts["decided"] == 1
    assert conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0


def test_extras_reach_the_llm_prompt_only_when_present():
    from papertrade.llm.prompts import render_snapshot

    base = make_snapshot(date(2026, 3, 2))
    assert '"extras"' not in render_snapshot(base)
    shown = render_snapshot(base.model_copy(update={"extras": {"macro": {"_status": "ok", "rate": 4.3}}}))
    assert '"extras":{"macro":{"_status":"ok","rate":4.3}},' in shown
    json.loads(shown)  # still valid JSON


# ------------------------------------------------------------------ startup validation


PROVIDER = "providers:\n  local: {type: ollama, num_ctx: %d}\n"
STRATEGY = (
    "strategies:\n  - {name: llm_a, type: llm_trader, provider: local, model: m, prompt: trader_v1, "
    "flags: {include_macro: %s}}\n"
)


def test_extras_must_fit_the_ollama_context_window(tmp_path):
    ok = write_config(tmp_path, PROVIDER % 8000 + STRATEGY % "true" + "extras: {max_total_tokens: 4000}\n")
    load_runtime(ok, environ={})  # 4000 + 3000 < 8000
    for ctx_size in (7000, 6000):  # 7000 is not below 7000
        bad = write_config(tmp_path, PROVIDER % ctx_size + STRATEGY % "true" + "extras: {max_total_tokens: 4000}\n")
        with pytest.raises(ConfigError, match="num_ctx"):
            load_runtime(bad, environ={})


def test_context_check_applies_only_to_strategies_using_extras(tmp_path):
    cfg = write_config(tmp_path, PROVIDER % 4096 + STRATEGY % "false")
    load_runtime(cfg, environ={})


def test_extras_config_rejects_unknown_keys_and_fills_missing_caps(tmp_path):
    with pytest.raises(ConfigError):
        load_runtime(write_config(tmp_path, "extras: {sec_user_agnt: x}\n"), environ={})
    with pytest.raises(ConfigError, match="token_caps"):
        load_runtime(write_config(tmp_path, "extras:\n  token_caps: {weather: 10}\n"), environ={})
    caps = load_runtime(write_config(tmp_path, "extras:\n  token_caps: {macro: 50}\n"), environ={}).settings.extras.token_caps
    assert list(caps)[0] == "macro" and caps["macro"] == 50 and set(caps) == {
        "fundamentals", "calendar", "macro", "options_sentiment", "article_text", "web_search"
    }


def test_placeholder_sec_user_agent_warns_when_fundamentals_is_on(caplog):
    flags = SnapshotFlags(include_fundamentals=True)
    with caplog.at_level(logging.WARNING, logger="papertrade.config"):
        Settings(universe=SYMBOLS, strategies=[StrategyConfig(name="a", type="equal_weight", flags=flags)])
    assert "sec_user_agent" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="papertrade.config"):
        Settings(universe=SYMBOLS, extras={"sec_user_agent": "me me@mine.org"},
                 strategies=[StrategyConfig(name="a", type="equal_weight", flags=flags)])  # fmt: skip
    assert "sec_user_agent" not in caplog.text
