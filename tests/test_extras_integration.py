"""All optional data modules together, through the real decide job: storage, caps, replay, context fit, resilience.

Offline: every table is filled directly or through a module's own refresh with a mock transport, and the
model and the search engine are fakes.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import httpx
import pytest

from papertrade.config import (
    LLMAnalystParams,
    LLMTraderParams,
    RiskConfig,
    Secrets,
    Settings,
    SnapshotFlags,
    StrategyConfig,
    WebSearchConfig,
    load_runtime,
)
from papertrade.data import fundamentals
from papertrade.data.budget import Section, estimate_tokens, fit_extras
from papertrade.data.ingest import ingest_news
from papertrade.data.source import NewsRecord
from papertrade.data.websearch import BraveSearch, TavilySearch
from papertrade.features import Headline, TickerFeatures, load_snapshot
from papertrade.jobs import Context, run_decide
from papertrade.llm.prompts import load_prompt, render_snapshot
from papertrade.replay import replay_decision
from papertrade.research import HEADER, ResearchStep
from papertrade.strategies.llm import LLMAnalyst, LLMTrader
from papertrade.timeutil import iso
from tests.helpers import FakeSource, Market, ScriptedProvider, make_snapshot, ny, weekdays
from tests.test_extras import make_http
from tests.test_fundamentals import companyfacts, sec_handler
from tests.test_websearch import GOOD, SCORES, FakeSearch, plan, research_json

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"
UA = "papertrade-tests t@example.org"
SYMBOLS = ["AAA", "BBB", "SPY"]  # SPY is a fund: n/a for fundamentals and earnings
DAYS = weekdays(date(2026, 7, 6), 95)
T0 = DAYS[-5]
NOW = ny(T0, "09:00")
ALL_ON = SnapshotFlags(
    include_fundamentals=True, include_calendar=True, include_macro=True,
    include_options_sentiment=True, include_article_text=True, enable_web_search=True,
)  # fmt: skip
SECTIONS = {"fundamentals", "calendar", "macro", "options_sentiment", "article_text"}  # web search is not a snapshot section
SECRETS = Secrets({"FRED_API_KEY": "fredkey123456", "FINNHUB_API_KEY": "finnhubkey1234", "TAVILY_API_KEY": "tvly-test-0123456789"})
SETTINGS = Settings(universe=SYMBOLS, market_symbol="SPY", strategies=[StrategyConfig(name="equal_weight", type="equal_weight")],
                    extras={"sec_user_agent": UA})  # fmt: skip

# Tokens kept free in the context window on top of the estimate, because the estimate (characters / 3.5) is rough: real
# tokenizers are denser on JSON and numbers, and the chat template adds a few tokens. 1500 is about 9% of a full prompt.
CONTEXT_HEADROOM_TOKENS = 1500
# The context window a worst-case v2 prompt needs (every section full, research included, longest headlines): about 17k
# prompt tokens plus the 14000-token reply of the shipped local trader. The shipped num_ctx matches it.
WORST_CASE_NUM_CTX = 32768


def midnight(day: date) -> str:
    return iso(datetime.combine(day, time(0), UTC))


# ------------------------------------------------------------------ fixtures for every module


def fill_database(conn) -> None:
    """Every module's tables, with data visible to a decide at NOW (all ``available_at`` before it)."""
    fundamentals.refresh(conn, SETTINGS, None, make_http(conn, sec_handler(companyfacts(), []))[0], datetime(2025, 10, 1, tzinfo=UTC))

    macro = []
    for sid, base in {"DFF": 4.33, "DGS10": 4.4, "DGS2": 3.9, "VIXCLS": 18.5, "VXVCLS": 20.1, "BAMLH0A0HYM2": 3.1, "DFII10": 1.9, "T5YIE": 2.3}.items():
        macro += [(sid, d.isoformat(), round(base + 0.01 * i, 3), midnight(d + timedelta(days=1)), iso(NOW)) for i, d in enumerate(DAYS[-80:-5])]
    for sid, base, lag in (("CPIAUCSL", 300.0, 45), ("UNRATE", 4.2, 40)):  # monthly: 2025-01 .. 2026-10, known `lag` days after the month starts
        months = [date(2025 + m // 12, m % 12 + 1, 1) for m in range(22)]
        macro += [(sid, d.isoformat(), base + 0.3 * m, midnight(d + timedelta(days=lag)), iso(NOW)) for m, d in enumerate(months)]
    conn.executemany("INSERT INTO macro_observations VALUES (?,?,?,?,?)", macro)

    seen = iso(NOW - timedelta(days=2))
    conn.executemany("INSERT INTO earnings_events VALUES (?,?,?,?,?,?,?,?,?)", [
        ("AAA", (T0 + timedelta(days=3)).isoformat(), "BMO", "finnhub", None, None, "scheduled", seen, seen),
        ("AAA", DAYS[-45].isoformat(), "AMC", "finnhub", 1.1, 1.0, "reported", midnight(DAYS[-45] + timedelta(days=1)), seen),
        ("BBB", DAYS[-50].isoformat(), "BMO", "finnhub", 0.5, 0.4, "reported", midnight(DAYS[-50] + timedelta(days=1)), seen),
    ])  # fmt: skip
    conn.executemany("INSERT INTO macro_events VALUES (?,?,?,?,?)", [
        ("FOMC", (T0 + timedelta(days=2)).isoformat(), "static", seen, seen), ("CPI", (T0 + timedelta(days=4)).isoformat(), "static", seen, seen),
    ])  # fmt: skip

    captured = iso(ny(DAYS[-6], "16:20"))  # the mark job of the previous session
    rows = [(s, DAYS[-6].isoformat(), "2026-12-01", 10, 100.0, 0.30, -1.5, 0.9, 1.1, 1000, 900, 5000, 5500, captured, captured) for s in SYMBOLS]
    rows += [("AAA", d.isoformat(), "2026-12-01", 10, 100.0, 0.20 + 0.001 * i, 1.0, 1.2, 1.1, 100, 120, 1000, 1100, iso(ny(d, "16:20")), iso(ny(d, "16:20")))
             for i, d in enumerate(DAYS[-70:-6])]  # 64 days of history: the IV percentile exists
    conn.executemany("INSERT INTO options_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    created, source = NOW - timedelta(hours=5), FakeSource()
    source.news = [
        NewsRecord(i, created, created, f"{s} headline", "wire", "", "", f"https://news.test/{s}", (s,), f"Full text of the {s} story. " * 20)
        for i, s in enumerate(("AAA", "BBB"), start=1)
    ]  # fmt: skip
    ingest_news(conn, source, SYMBOLS, NOW - timedelta(days=4), NOW - timedelta(hours=2), 50, NOW - timedelta(hours=2), include_content=True)


class World:
    """An llm_trader and an llm_analyst on the v2 prompts, all six flags on, fake model and fake search engine."""

    def __init__(self, conn, *, secrets=SECRETS, http=None, search=None, fill=True):
        self.conn = conn
        if fill:
            fill_database(conn)
        self.search = search or FakeSearch()
        self.market = Market(SYMBOLS, DAYS, lambda s, i: 100.0 + 0.1 * i)
        self.providers, strategies = {}, []
        for name, cls, params, prompt, decision in (
            ("llm_trader", LLMTrader, LLMTraderParams(), "trader_v2", GOOD), ("llm_analyst", LLMAnalyst, LLMAnalystParams(), "analyst_v2", SCORES),
        ):  # fmt: skip
            step = ResearchStep(load_prompt(PROMPTS, "research_v1"), WebSearchConfig(), 1500, search=self.search if secrets is SECRETS else None, clock=lambda: NOW)
            self.providers[name] = ScriptedProvider([plan("AAA outlook", "market news"), decision] if secrets is SECRETS else [decision], name="cloud", model="big-model")
            strategies.append(cls(name, ALL_ON, RiskConfig(), params, provider=self.providers[name], prompt=load_prompt(PROMPTS, prompt), research=step))
        self.ctx = Context(SETTINGS, conn, self.market.source, strategies, secrets=secrets, http=http)

    def decide(self):
        return run_decide(self.ctx, NOW, T0)

    def decision(self, name):
        return dict(self.conn.execute("SELECT * FROM decisions WHERE strategy = ?", (name,)).fetchone())

    def extras(self, name):
        return load_snapshot(self.conn, self.decision(name)["snapshot_hash"]).extras


# ------------------------------------------------------------------ all flags on


@pytest.mark.parametrize("name", ["llm_trader", "llm_analyst"])
def test_all_flags_on_stores_every_section_the_searches_and_stays_within_the_caps(conn, name):
    world = World(conn)
    result = world.decide()
    assert result.counts["decided"] == 2 and result.counts["failed"] == 0
    row = world.decision(name)
    assert row["status"] == "ok" and row["valid"] == 1 and row["prompt_version"] == ("trader_v2" if name == "llm_trader" else "analyst_v2")
    assert conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0

    extras = world.extras(name)
    assert set(extras) == SECTIONS  # all five snapshot sections, none missing
    assert {extras[s]["_status"] for s in SECTIONS} <= {"ok", "partial"}, {s: extras[s]["_status"] for s in SECTIONS}
    assert extras["fundamentals"]["tickers"]["AAA"]["pe_ttm"] is not None and extras["fundamentals"]["tickers"]["SPY"]["_status"] == "n/a"
    assert extras["calendar"]["tickers"]["AAA"]["next_earnings"]["days_until"] == 3
    assert extras["macro"]["cpi_yoy_pct"]["value"] is not None and extras["macro"]["ust_10y_pct"]["chg_1m"] is not None
    assert extras["options_sentiment"]["tickers"]["AAA"]["iv"]["iv_pctile"] is not None and extras["options_sentiment"]["market"]["vix"]["value"] > 0
    assert {a["source"] for t in extras["article_text"]["tickers"].values() for a in t["articles"].values()} == {"wire"}

    caps = SETTINGS.extras.token_caps
    sizes = {s: estimate_tokens(extras[s]) for s in extras}
    assert all(sizes[s] <= caps[s] for s in sizes), (sizes, caps)
    assert sum(sizes.values()) <= SETTINGS.extras.max_total_tokens

    user = json.loads(row["raw_prompt"])["user"]  # the sections and the research reached the model
    assert '"extras":{' in user and "untrusted_content" in user and research_json(user)["_status"] in ("ok", "partial")
    stored = [dict(r) for r in conn.execute("SELECT * FROM searches WHERE decision_id = ? ORDER BY id", (row["id"],))]
    assert [r["kind"] for r in stored] == ["plan", "query", "query"] and all(r["strategy"] == name and r["trading_date"] == T0.isoformat() for r in stored)
    assert [r["status"] for r in stored] == ["ok"] * 3 and all(json.loads(r["results"]) for r in stored[1:])


@pytest.mark.parametrize("name", ["llm_trader", "llm_analyst"])
def test_all_flags_on_replay_reproduces_the_decision_without_searching_or_calling_the_model(conn, monkeypatch, name):
    world = World(conn)
    world.decide()
    searched, model_calls, changes = list(world.search.calls), {k: len(p.calls) for k, p in world.providers.items()}, conn.total_changes

    def forbidden(*args, **kwargs):
        raise AssertionError("replay must never search")

    monkeypatch.setattr(TavilySearch, "search", forbidden)
    monkeypatch.setattr(BraveSearch, "search", forbidden)
    result = replay_decision(conn, world.decision(name)["id"], prompts_dir=PROMPTS)
    assert result.proposal_matches and result.risk_matches and result.prompts_match is True and result.reproduced, result.render()
    assert world.search.calls == searched and {k: len(p.calls) for k, p in world.providers.items()} == model_calls
    assert conn.total_changes == changes


# ------------------------------------------------------------------ nothing available


def no_data(entry) -> bool:
    """An entry that is marked unavailable / n/a, or holds only such entries."""
    if entry.get("_status") in ("unavailable", "n/a"):
        return True
    return "_status" not in entry and all(isinstance(v, dict) and no_data(v) for v in entry.values())


def test_no_keys_no_network_and_empty_tables_still_decide_and_no_section_has_data(conn, caplog):
    def down(request):
        raise httpx.ConnectError("no network")

    http, _ = make_http(conn, down)
    world = World(conn, secrets=Secrets({}), http=http, fill=False)
    with caplog.at_level(logging.WARNING):
        result = world.decide()
    assert result.counts["decided"] == 2 and result.counts["failed"] == 0
    for name in ("llm_trader", "llm_analyst"):
        row = world.decision(name)
        assert row["status"] == "ok" and row["valid"] == 1  # extras never force a hold
        assert conn.execute("SELECT COUNT(*) FROM orders WHERE decision_id = ?", (row["id"],)).fetchone()[0] > 0
        extras = world.extras(name)
        assert set(extras) == SECTIONS
        for section, value in extras.items():
            assert value["_status"] in ("unavailable", "partial", "n/a"), (section, value)
            entries = [*value.get("tickers", {}).values(), *value.get("market", {}).values()]
            assert all(no_data(v) for v in entries) and value.get("market_events", []) == [], (section, value)
        user = json.loads(row["raw_prompt"])["user"]
        assert research_json(user)["_status"] == "unavailable" and "TAVILY_API_KEY" in user
    assert conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0
    assert "Traceback" not in caplog.text


# ------------------------------------------------------------------ context fit


def _shipped():
    return load_runtime(ROOT / "config.yaml", environ={}).settings


def _prompt_tokens(settings, version: str, *, symbols=None, headline_chars=None, research=True) -> tuple[int, dict[str, int]]:
    """Estimated tokens of the v2 system + user message when every snapshot section is filled to its cap, plus the
    section sizes. Defaults to the worst case: the whole shipped universe, the most headlines of the longest length,
    and a full research block."""
    caps, universe = settings.extras.token_caps, symbols or settings.universe
    sections = [Section(name, [(("tickers", f"T{i:03}"), {"k": "x" * 40, "v": i}) for i in range(500)]) for name in caps if name != "web_search"]
    extras = fit_extras(sections, caps, settings.extras.max_total_tokens)
    news = Section("web_search", [(("results", str(i)), {"query": "q", "source": "s.test", "text": "y" * 200}) for i in range(100)])
    text = f"{HEADER}\n{json.dumps(fit_extras([news], caps, caps['web_search'])['web_search'], separators=(',', ':'))}" if research else None

    long = headline_chars or settings.features.headline_max_chars
    headlines = [Headline(title="h" * long, source="benzinga", time=datetime(2026, 11, 8, tzinfo=UTC)) for _ in range(settings.features.max_headlines)]
    features = lambda s: TickerFeatures(symbol=s, bar_date=date(2026, 11, 6), last_close=123.4567, ret_1d_pct=-1.2345, ret_5d_pct=2.3456,
        ret_20d_pct=-3.4567, ret_60d_pct=12.3456, vol_20d_ann_pct=23.4567, dist_sma20_pct=-1.2345, dist_sma50_pct=2.3456,
        dist_sma200_pct=-12.3456, volume_vs_avg20=1.2345, headlines=headlines)  # fmt: skip
    snap = make_snapshot(date(2026, 11, 9), universe=universe)
    snap = snap.model_copy(update={"market": features("SPY"), "tickers": {s: features(s) for s in universe}, "extras": extras})
    prompt = load_prompt(PROMPTS, version)
    return estimate_tokens(prompt.system) + estimate_tokens(prompt.render_user(render_snapshot(snap), text)), {k: estimate_tokens(v) for k, v in extras.items()}


def _fits(settings, *, num_ctx=None, **snapshot):
    """Yield (strategy, prompt_tokens, needed, limit) for every shipped Ollama strategy, with ``needed`` =
    prompt + max_tokens + headroom and ``limit`` the context window (the shipped one unless ``num_ctx``)."""
    caps = settings.extras.token_caps
    for strategy in settings.strategies:
        provider = settings.providers.get(strategy.provider or "")
        if not strategy.is_llm or provider is None or provider.type != "ollama":  # num_ctx applies to Ollama only
            continue
        version = "trader_v2" if strategy.type == "llm_trader" else "analyst_v2"
        prompt_tokens, sizes = _prompt_tokens(settings, version, **snapshot)
        assert all(caps[s] - 200 <= sizes[s] <= caps[s] for s in sizes), (sizes, caps)  # really filled to the cap
        assert sum(sizes.values()) <= settings.extras.max_total_tokens
        yield strategy, prompt_tokens, prompt_tokens + strategy.max_tokens + CONTEXT_HEADROOM_TOKENS, num_ctx or provider.num_ctx


def test_worst_case_prompt_with_every_section_full_fits_a_32k_context():
    """The window all six flags need on an Ollama provider; the shipped config must provide it."""
    assert _shipped().providers["ollama_local"].num_ctx >= WORST_CASE_NUM_CTX
    results = list(_fits(_shipped(), num_ctx=WORST_CASE_NUM_CTX))
    assert len(results) >= 2
    for strategy, prompt_tokens, needed, limit in results:
        assert needed <= limit, f"{strategy.name}: {prompt_tokens} prompt + {strategy.max_tokens} reply + {CONTEXT_HEADROOM_TOKENS} headroom > {limit}"


def test_a_typical_snapshot_with_default_sized_sections_fits_the_shipped_context_window():
    settings = _shipped()
    ten_stocks = settings.universe[-10:]  # the shipped universe ends with ten stocks (the first five are funds)
    results = list(_fits(settings, symbols=ten_stocks, headline_chars=90, research=False))
    assert len(results) >= 2
    for strategy, prompt_tokens, needed, limit in results:
        assert needed <= limit, f"{strategy.name}: {prompt_tokens} prompt + {strategy.max_tokens} reply + {CONTEXT_HEADROOM_TOKENS} headroom > shipped num_ctx {limit}"
