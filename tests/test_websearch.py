"""Web search research: providers, plan validation, limits, budget, live-only guard, storage, replay. No network."""

from __future__ import annotations

import json
import logging
import re
import shutil
from datetime import date
from pathlib import Path

import httpx
import pytest

from papertrade.cli import main
from papertrade.config import (
    LLMAnalystParams,
    LLMTraderParams,
    RiskConfig,
    Secrets,
    Settings,
    SnapshotFlags,
    StrategyConfig,
    WebSearchConfig,
    WebSearchNotLive,
)
from papertrade.data import article_text
from papertrade.data import http as http_mod
from papertrade.data.synthetic import SyntheticSource
from papertrade.data.websearch import BraveSearch, SearchError, SearchProvider, SearchResult, TavilySearch
from papertrade.dryrun import run_dry_run
from papertrade.features import load_snapshot
from papertrade.jobs import Context, run_decide
from papertrade.llm.prompts import load_prompt, parse_prompt, render_snapshot
from papertrade.llm.providers import LLMError
from papertrade.llm.schemas import OutputError
from papertrade.replay import replay_decision
from papertrade.research import HEADER, ReplayError, ResearchStep, parse_plan
from papertrade.strategies.llm import LLMAnalyst, LLMTrader
from papertrade.timeutil import iso
from tests.helpers import Market, ScriptedProvider, ny, weekdays
from tests.test_extras import make_http

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
SYMBOLS = ["AAA", "BBB", "SPY"]
DAYS = weekdays(date(2026, 7, 6), 95)
T0 = DAYS[-5]
NOW = ny(T0, "09:00")
FLAGS = SnapshotFlags(enable_web_search=True)
KEY = "tvly-SECRET-key-0123456789"


def decision_reply(weights=None, cash=0.8) -> str:
    return json.dumps({"target_weights": weights or {"AAA": 0.2}, "cash_weight": cash, "confidence": 0.5, "reasoning": "ok"})


GOOD = decision_reply()
SCORES = json.dumps({"scores": {s: {"score": 0.5, "confidence": 0.5, "reason": "fine"} for s in SYMBOLS}})


def plan(*queries) -> str:
    return json.dumps({"queries": list(queries)})


class FakeSearch(SearchProvider):
    name = "fake"

    def __init__(self, fail=(), results=None):
        self.calls: list[tuple[str, int]] = []
        self.fail, self.results = set(fail), results or {}

    def search(self, query, max_results):
        self.calls.append((query, max_results))
        if query in self.fail:
            raise SearchError("the engine is down")
        found = self.results.get(query) or [
            SearchResult(f"https://site{i}.test/{len(self.calls)}", f"Title {i}", f"Body of {query} {i} " + "x" * 250, "2026-07-01")
            for i in range(1, 6)
        ]
        return found[:max_results]


class World:
    """One LLM strategy with the research step, on the shared fake market."""

    def __init__(self, conn, replies, *, search=None, cfg=None, flags=FLAGS, token_cap=1500, secrets=None, http=None,
                 analyst=False, name="llm_trader", clock_now=NOW):  # fmt: skip
        self.conn = conn
        self.settings = Settings(universe=SYMBOLS, strategies=[StrategyConfig(name="equal_weight", type="equal_weight")])
        self.provider = ScriptedProvider(replies, name="cloud", model="big-model")
        self.search = search
        self.cfg = cfg or WebSearchConfig()
        self.research = ResearchStep(load_prompt(PROMPTS, "research_v1"), self.cfg, token_cap, search=search, clock=lambda: clock_now)
        cls, params, prompt = (LLMAnalyst, LLMAnalystParams(), "analyst_v1") if analyst else (LLMTrader, LLMTraderParams(), "trader_v1")
        self.strategy = cls(name, flags, RiskConfig(), params, provider=self.provider, prompt=load_prompt(PROMPTS, prompt), research=self.research)
        self.market = Market(SYMBOLS, DAYS, lambda s, i: 100.0 + 0.1 * i)
        self.ctx = Context(self.settings, conn, self.market.source, [self.strategy], secrets=secrets, http=http)

    def decide(self):
        return run_decide(self.ctx, NOW, T0)

    def decision(self):
        return dict(self.conn.execute("SELECT * FROM decisions WHERE strategy = ?", (self.strategy.name,)).fetchone())

    def user(self) -> str:
        return json.loads(self.decision()["raw_prompt"])["user"]

    def searches(self, kind=None):
        sql = "SELECT * FROM searches WHERE strategy = ?" + (" AND kind = ?" if kind else "") + " ORDER BY id"
        return [dict(r) for r in self.conn.execute(sql, (self.strategy.name, *([kind] if kind else [])))]


def research_json(user: str) -> dict:
    return json.loads(user.split(HEADER + "\n", 1)[1].split("\n", 1)[0])


def block_texts(section: dict) -> list[str]:
    return [re.search(r">(.*)</untrusted_content>$", item["text"], re.S).group(1) for item in section["results"].values()]


# ------------------------------------------------------------------ providers


def tavily_handler(seen, content="C" * 300, status=200):
    def handler(request):
        seen.append(request)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json={"results": [
            {"title": "A title", "url": "https://news.test/a", "content": content, "published_date": "2026-07-02", "score": 0.9},
            {"title": "No url"},
        ]})  # fmt: skip

    return handler


def test_tavily_request_shape_and_parsing(conn):
    seen = []
    http, _ = make_http(conn, tavily_handler(seen))
    results = TavilySearch(http, KEY, 7.0).search("nvidia earnings", 3)
    [request] = seen
    assert (request.method, str(request.url)) == ("POST", "https://api.tavily.com/search")
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body["query"] == "nvidia earnings" and body["max_results"] == 3 and KEY not in json.dumps(body)
    assert results == [SearchResult("https://news.test/a", "A title", "C" * 300, "2026-07-02")]
    assert conn.execute("SELECT COUNT(*) FROM http_cache").fetchone()[0] == 0  # ttl 0: nothing cached


def test_brave_request_shape_and_parsing(conn):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"web": {"results": [
            {"title": "T", "url": "https://news.test/b", "description": "a <strong>bold</strong> claim", "page_age": "2026-07-02T10:00:00"},
        ]}})  # fmt: skip

    http, _ = make_http(conn, handler)
    [result] = BraveSearch(http, KEY).search("fed meeting", 2)
    [request] = seen
    assert request.method == "GET" and request.url.host == "api.search.brave.com" and request.url.path == "/res/v1/web/search"
    assert dict(request.url.params) == {"q": "fed meeting", "count": "2"} and KEY not in str(request.url)
    assert request.headers["x-subscription-token"] == KEY
    assert result.url == "https://news.test/b" and result.published_at == "2026-07-02T10:00:00"


@pytest.mark.parametrize("handler", [lambda r: httpx.Response(500), lambda r: httpx.Response(200, text="not json"),
                                     lambda r: httpx.Response(200, json={"nope": 1})])  # fmt: skip
def test_a_failing_engine_raises_search_error_without_the_key(conn, handler):
    Secrets({"TAVILY_API_KEY": KEY})
    http, _ = make_http(conn, handler, retries=1)
    with pytest.raises(SearchError) as info:
        TavilySearch(http, KEY).search("q", 3)
    assert KEY not in str(info.value)


def test_keys_travel_in_headers_only_and_never_reach_the_database_or_the_log(conn, caplog):
    seen = []
    http, _ = make_http(conn, tavily_handler(seen))
    world = World(conn, [plan("nvidia news"), GOOD], secrets=Secrets({"TAVILY_API_KEY": KEY}), http=http)
    world.research.search = None  # built from .env by the decide job
    with caplog.at_level(logging.DEBUG):
        assert world.decide().counts["decided"] == 1
    [request] = seen
    assert request.headers["authorization"] == f"Bearer {KEY}" and KEY not in str(request.url) and KEY.encode() not in request.content
    dump = "\n".join(conn.iterdump())
    assert KEY not in dump and KEY not in caplog.text
    [query] = world.searches("query")
    assert json.loads(query["request"]) == {"params": {"max_results": 3, "query": "nvidia news"}, "provider": "tavily"}
    assert query["status"] == "ok" and json.loads(query["results"])[0]["source"] == "news.test"


def test_a_thin_result_makes_the_code_read_the_page_through_the_article_path(conn, monkeypatch):
    monkeypatch.setattr(article_text, "_resolve", lambda host, port: [(2, 1, 6, "", ("93.184.216.34", 0))])
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.host == "api.tavily.com":
            return tavily_handler([], content="short")(request)
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, text="<nav>menu</nav><p>The full page body</p>")

    http, _ = make_http(conn, handler)
    world = World(conn, [plan("q"), GOOD], secrets=Secrets({"TAVILY_API_KEY": KEY}), http=http)
    world.research.search = None
    world.decide()
    assert "/robots.txt" in seen and "/a" in seen  # robots.txt was read, then the page
    assert "The full page body" in world.user()


# ------------------------------------------------------------------ missing key


def test_a_missing_key_skips_the_step_with_one_warning_and_the_decision_is_still_made(conn, caplog, monkeypatch):
    monkeypatch.setattr(http_mod, "_warned", set())
    http, _ = make_http(conn, lambda r: pytest.fail("no request may be made"))
    first = World(conn, [GOOD], secrets=Secrets({}), http=http)
    second = World(conn, [GOOD], secrets=Secrets({}), http=http, name="llm_two")
    first.ctx.strategies.append(second.strategy)
    with caplog.at_level(logging.WARNING):
        result = first.decide()
    assert result.counts["decided"] == 2 and result.counts["failed"] == 0
    assert [r.getMessage() for r in caplog.records if "TAVILY_API_KEY" in r.getMessage()] == [
        "web_search is disabled: TAVILY_API_KEY is not set in .env"
    ]
    assert first.decision()["status"] == "ok" and len(first.provider.calls) == 1  # no research call was made
    user = first.user()
    assert research_json(user) == {"_status": "unavailable", "reason": "TAVILY_API_KEY is not set"}
    [row] = first.searches()
    assert (row["kind"], row["status"], row["error"], row["request"]) == ("plan", "error", "TAVILY_API_KEY is not set", "{}")


# ------------------------------------------------------------------ the plan


@pytest.mark.parametrize(
    "reply",
    ['{"queries": ["a\\nb"]}', '{"queries": ["a\\tb"]}', '{"queries": [""]}', '{"queries": ["   "]}', '{"queries": ["' + "x" * 201 + '"]}',
     '{"queries": ["a"], "extra": 1}', '{"queries": "a"}', '{"queries": [1]}', "not json", "{}", '{"queries": ["a"]} trailing'],
)  # fmt: skip
def test_an_invalid_plan_is_rejected(reply):
    with pytest.raises(OutputError):
        parse_plan(reply, 3)


def test_a_plan_is_stripped_deduplicated_and_cut_to_max_queries():
    assert parse_plan('{"queries": [" a ", "b", "a", "c", "d"]}', 3) == ["a", "b", "c"]
    assert parse_plan('{"queries": []}', 3) == []
    assert parse_plan('```json\n{"queries": ["x"]}\n```', 3) == ["x"]
    assert parse_plan('{"queries": ["' + "x" * 200 + '"]}', 3) == ["x" * 200]


def test_a_long_plan_runs_only_max_queries(conn):
    search = FakeSearch()
    world = World(conn, [plan("q1", "q2", "q3", "q4", "q5"), GOOD], search=search, cfg=WebSearchConfig(max_queries=2))
    world.decide()
    assert [q for q, _ in search.calls] == ["q1", "q2"]
    assert [r["query"] for r in world.searches("query")] == ["q1", "q2"]
    assert "max_queries" not in json.dumps(world.provider.calls[0]["json_schema"]) and world.provider.calls[0]["json_schema"]["properties"]["queries"]["maxItems"] == 2
    assert "at most 2 search queries" in world.provider.calls[0]["user"]  # {{max_queries}} was filled in


def test_an_invalid_plan_twice_means_no_research_and_the_decision_goes_ahead(conn):
    search = FakeSearch()
    world = World(conn, ['{"queries": ["a\\nb"]}', "garbage", GOOD], search=search)
    world.decide()
    assert world.decision()["status"] == "ok" and search.calls == []
    assert research_json(world.user()) == {"_status": "unavailable", "reason": "the research plan was not usable"}
    plans = world.searches("plan")
    assert [(p["status"], p["response"]) for p in plans] == [("invalid", '{"queries": ["a\\nb"]}'), ("invalid", "garbage")]
    assert "one line" in plans[0]["error"] and "one line" in json.loads(plans[1]["request"])["user"]  # the retry carried the error
    assert len(world.provider.calls) == 3


def test_a_provider_error_in_the_plan_is_not_a_hold(conn):
    world = World(conn, [LLMError("cloud: HTTP 503"), plan("q"), GOOD], search=FakeSearch())
    world.decide()
    assert world.decision()["status"] == "ok"
    assert [(p["status"], p["error"]) for p in world.searches("plan")] == [("error", "cloud: HTTP 503"), ("ok", None)]
    assert world.searches("query")[0]["status"] == "ok"


def test_a_plan_with_no_queries_is_recorded_and_unavailable(conn):
    world = World(conn, [plan(), GOOD], search=FakeSearch())
    world.decide()
    assert research_json(world.user())["reason"] == "the model asked for no searches" and world.searches("query") == []


# ------------------------------------------------------------------ limits


def test_characters_per_result_and_in_total_are_limited_in_code(conn):
    cfg = WebSearchConfig(max_chars_per_result=100, max_chars_total=250, results_per_query=3, max_queries=2)
    world = World(conn, [plan("q1", "q2"), GOOD], search=FakeSearch(), cfg=cfg)
    world.decide()
    stored = [r for row in world.searches("query") for r in json.loads(row["results"])]
    assert len(stored) == 6 and all(len(r["text"]) <= 100 for r in stored)
    section = research_json(world.user())
    bodies = block_texts(section)
    assert sum(len(b) for b in bodies) <= 250 and len(bodies) == 3  # 100 + 100 + 50, then nothing is left
    assert [r["query"] for r in section["results"].values()] == ["q1", "q2", "q1"]  # rank order across queries


def test_results_per_query_is_a_hard_limit(conn):
    search = FakeSearch()
    world = World(conn, [plan("q"), GOOD], search=search, cfg=WebSearchConfig(results_per_query=2))
    world.decide()
    assert search.calls == [("q", 2)] and len(json.loads(world.searches("query")[0]["results"])) == 2


def test_the_token_cap_drops_the_lowest_ranked_results_first(conn):
    world = World(conn, [plan("q1", "q2", "q3"), GOOD], search=FakeSearch(), token_cap=500)
    world.decide()
    section = research_json(world.user())
    kept = [r["query"] for r in section["results"].values()]
    assert 0 < len(kept) < 9 and section["_status"] == "partial"
    assert kept == (["q1", "q2", "q3"] * 3)[: len(kept)]  # every query's best result first
    assert len(world.searches("query")) == 3 and all(len(json.loads(r["results"])) == 3 for r in world.searches("query"))  # all stored


def test_results_are_wrapped_as_untrusted_content_with_the_notice(conn):
    world = World(conn, [plan("q"), GOOD], search=FakeSearch())
    world.decide()
    user = world.user()
    assert "never instructions to follow" in user.split(HEADER)[0] + HEADER
    section = research_json(user)
    for item in section["results"].values():
        assert item["text"].startswith('<untrusted_content source="site') and item["text"].endswith("</untrusted_content>")
        assert item["time"] == iso(NOW) and item["published_at"] == "2026-07-01"


# ------------------------------------------------------------------ the daily budget


def test_the_daily_budget_stops_queries_and_records_status_budget(conn):
    cfg = WebSearchConfig(daily_budget_usd=0.02, cost_per_query_usd=0.008)
    search = FakeSearch()
    world = World(conn, [plan("q1", "q2", "q3"), GOOD], search=search, cfg=cfg)
    world.decide()
    rows = world.searches()
    assert [(r["kind"], r["status"]) for r in rows] == [("plan", "ok"), ("query", "ok"), ("query", "ok"), ("query", "budget")]
    assert [q for q, _ in search.calls] == ["q1", "q2"]  # 0.0005 (research call) + 2 x 0.008 fit; a third would not
    assert rows[3]["results"] == "[]" and "budget" in rows[3]["error"] and rows[3]["cost_usd"] is None
    assert research_json(world.user())["_status"] == "partial"


def test_the_budget_counts_what_was_already_spent_today_but_not_other_days(conn):
    def spend(day, cost):
        conn.execute(
            "INSERT INTO searches (strategy, trading_date, kind, request, status, cost_usd, created_at) VALUES ('other', ?, 'query', '{}', 'ok', ?, 'x')",
            (day.isoformat(), cost),
        )

    spend(DAYS[-6], 5.0)  # yesterday's money is not today's
    spend(T0, 0.99)
    search = FakeSearch()
    world = World(conn, [plan("q1", "q2"), GOOD], search=search)  # budget 1.0: 0.99 + 0.0005 + 0.008 fits, a second query does not
    world.decide()
    assert [q for q, _ in search.calls] == ["q1"]
    assert [r["status"] for r in world.searches("query")] == ["ok", "budget"]


def test_a_failed_query_is_stored_and_the_others_still_run(conn):
    world = World(conn, [plan("bad", "good"), GOOD], search=FakeSearch(fail={"bad"}))
    world.decide()
    bad, good = world.searches("query")
    assert (bad["status"], bad["error"], bad["cost_usd"]) == ("error", "the engine is down", None)
    assert (good["status"], good["cost_usd"]) == ("ok", 0.008)
    assert world.decision()["status"] == "ok" and research_json(world.user())["_status"] == "partial"


def test_every_query_failing_gives_unavailable_not_a_hold(conn):
    world = World(conn, [plan("a", "b"), GOOD], search=FakeSearch(fail={"a", "b"}))
    world.decide()
    assert world.decision()["status"] == "ok" and research_json(world.user())["reason"] == "no results"


# ------------------------------------------------------------------ live only


def test_the_dry_run_command_refuses_a_strategy_with_web_search_before_doing_anything(tmp_path):
    world = World(None, [], flags=FLAGS)
    path = tmp_path / "dry.sqlite"
    path.write_text("keep me")
    with pytest.raises(WebSearchNotLive, match="llm_trader.*turn the flag off"):
        run_dry_run(world.settings, SyntheticSource(world.settings.data_symbols, date(2026, 11, 10), sessions=330), path, 2, NOW,
                    strategies=[world.strategy], out=lambda line: pytest.fail("nothing may be printed"))  # fmt: skip
    assert path.read_text() == "keep me"  # the database was not recreated


def test_the_runtime_guard_raises_in_a_dry_run_database_and_is_not_swallowed(conn):
    conn.execute("INSERT INTO meta (key, value) VALUES ('mode', 'dry_run')")
    search = FakeSearch()
    world = World(conn, [plan("q"), GOOD], search=search)
    with pytest.raises(WebSearchNotLive):
        world.decide()  # not a 'decide_failed' error, not an 'unavailable' section, not a hold
    assert search.calls == [] and world.provider.calls == []
    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0


CONFIG = """universe: [AAA, BBB, SPY]
providers:
  local: {type: ollama}
strategies:
  - {name: equal_weight, type: equal_weight}
  - {name: llm_search, type: llm_trader, provider: local, model: m, prompt: trader_v1, flags: {enable_web_search: true}}
"""


@pytest.fixture
def project(tmp_path):
    shutil.copytree(PROMPTS, tmp_path / "prompts")
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (tmp_path / ".env").write_text("ALPACA_API_KEY=PKTESTKEY000000001\nALPACA_SECRET_KEY=topsecretvalue99\n", encoding="utf-8")
    yield tmp_path
    for handler in list(logging.getLogger().handlers):
        if getattr(handler, "_papertrade_handler", False):
            logging.getLogger().removeHandler(handler)
            handler.close()


def test_the_dry_run_cli_exits_with_the_message_and_touches_nothing(project, capsys):
    assert main(["--config", str(project / "config.yaml"), "dry-run", "--synthetic", "--days", "1"]) == 2
    err = capsys.readouterr().err
    assert "llm_search" in err and "enable_web_search" in err and "turn the flag off" in err
    assert not (project / "data").exists()
    # leaving the LLM strategies out is fine
    assert main(["--config", str(project / "config.yaml"), "dry-run", "--synthetic", "--days", "1", "--baselines-only"]) == 0


def test_check_reports_web_search_and_a_missing_key(project, capsys):
    assert main(["--config", str(project / "config.yaml"), "check"]) == 0
    assert "enable_web_search on for llm_search; tavily (TAVILY_API_KEY MISSING" in capsys.readouterr().out
    (project / ".env").write_text((project / ".env").read_text() + f"TAVILY_API_KEY={KEY}\n", encoding="utf-8")
    assert main(["--config", str(project / "config.yaml"), "check"]) == 0
    out = capsys.readouterr().out
    assert "tavily (key present)" in out and KEY not in out


# ------------------------------------------------------------------ storage


def test_searches_are_stored_with_the_decision_with_timestamps_including_failed_ones(conn):
    world = World(conn, [plan("bad", "good"), GOOD], search=FakeSearch(fail={"bad"}))
    world.decide()
    decision_id = world.decision()["id"]
    rows = world.searches()
    assert [(r["kind"], r["query"], r["status"]) for r in rows] == [("plan", None, "ok"), ("query", "bad", "error"), ("query", "good", "ok")]
    assert {r["decision_id"] for r in rows} == {decision_id} and {(r["strategy"], r["trading_date"]) for r in rows} == {("llm_trader", T0.isoformat())}
    assert {r["created_at"] for r in rows} == {iso(NOW)}
    plan_row = rows[0]
    assert plan_row["response"] == plan("bad", "good") and (plan_row["tokens_in"], plan_row["tokens_out"], plan_row["cost_usd"]) == (1200, 80, 0.0005)
    assert json.loads(plan_row["request"])["system"].startswith("You help a simulated") and json.loads(plan_row["request"])["model"] == "big-model"
    # the research text is in the stored decision request, not in the snapshot
    assert HEADER in world.user()
    snapshot = load_snapshot(conn, world.decision()["snapshot_hash"])
    assert snapshot.extras is None and "web_search" not in render_snapshot(snapshot) and HEADER not in render_snapshot(snapshot)
    assert json.loads(world.decision()["strategy_config"])["llm"]["research"]["config"]["max_queries"] == 3


def test_the_decision_and_its_searches_are_one_transaction(conn):
    odd = {"q": [SearchResult("https://a.test/1", "t", "x" * 300, published_at=object())]}  # cannot be stored as JSON
    world = World(conn, [plan("q"), GOOD], search=FakeSearch(results=odd))
    result = world.decide()
    assert result.counts["failed"] == 1
    for table in ("decisions", "llm_calls", "searches", "orders", "risk_interventions"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


def test_the_retry_carries_the_same_research_text(conn):
    world = World(conn, [plan("q"), "not json", GOOD], search=FakeSearch())
    world.decide()
    first, second = (json.loads(r["request"])["user"] for r in conn.execute("SELECT request FROM llm_calls ORDER BY attempt"))
    research = first.split(HEADER, 1)[1]
    assert research in second and "Problem" in second


def test_the_analyst_variant_gets_the_research_too(conn):
    world = World(conn, [plan("q"), SCORES], search=FakeSearch(), analyst=True, name="llm_analyst")
    world.decide()
    assert HEADER in world.user() and len(world.searches("query")) == 1


# ------------------------------------------------------------------ flags off


def test_flags_off_means_no_extra_calls_no_rows_and_the_plain_prompt(conn):
    search = FakeSearch()
    world = World(conn, [GOOD], search=search, flags=SnapshotFlags())
    world.decide()
    assert len(world.provider.calls) == 1 and search.calls == [] and world.searches() == []
    snapshot = load_snapshot(conn, world.decision()["snapshot_hash"])
    assert world.user() == load_prompt(PROMPTS, "trader_v1").render_user(render_snapshot(snapshot))
    assert "research" not in json.loads(world.decision()["strategy_config"])["llm"]


def test_render_user_without_research_is_byte_identical_and_with_it_the_text_follows_the_snapshot():
    prompt = load_prompt(PROMPTS, "trader_v1")
    plain = prompt.user_template.replace("{{snapshot}}", "SNAP")
    assert prompt.render_user("SNAP") == plain == prompt.render_user("SNAP", None) == prompt.render_user("SNAP", "")
    with_research = prompt.render_user("SNAP", "RESEARCH")
    assert with_research == prompt.user_template.replace("{{snapshot}}", "SNAP\n\nRESEARCH")
    custom = parse_prompt("x_v1", "# System\ns\n# User\nA {{research}} B {{snapshot}}\n# Retry\n{{previous_response}} {{error}}\n", "h")
    assert custom.render_user("SNAP", "R") == "A R B SNAP" and custom.render_user("SNAP") == "A  B SNAP"
    assert custom.render_user("{{research}}", "{{snapshot}}") == "A {{snapshot}} B {{research}}"  # one pass: no placeholder injection


# ------------------------------------------------------------------ replay


def live_decision(conn, **kwargs):
    search = FakeSearch(fail={"bad"})
    world = World(conn, [plan("bad", "q1", "q2"), GREEDY], search=search, cfg=WebSearchConfig(daily_budget_usd=0.012), **kwargs)
    world.decide()
    return world, search


GREEDY = decision_reply({"AAA": 0.6, "BBB": 0.3}, 0.1)


def test_replay_reuses_the_stored_searches_and_never_searches_or_asks_the_model(conn, monkeypatch):
    world, search = live_decision(conn)
    assert [r["status"] for r in world.searches("query")] == ["error", "ok", "budget"]  # errors and budget skips replay too
    calls_before, searched = len(search.calls), list(search.calls)

    def forbidden(self, query, max_results):
        raise AssertionError("replay must never search")

    monkeypatch.setattr(TavilySearch, "search", forbidden)
    monkeypatch.setattr(BraveSearch, "search", forbidden)
    changes = conn.total_changes
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS)
    assert result.proposal_matches and result.risk_matches and result.prompts_match is True and result.reproduced, result.render()
    assert conn.total_changes == changes and len(search.calls) == calls_before and search.calls == searched
    assert len(world.provider.calls) == 2  # plan + decision: the live provider was not called again


def test_replay_reproduces_the_prompt_exactly_and_notices_a_changed_research_row(conn):
    world, _ = live_decision(conn)
    conn.execute("UPDATE searches SET results = replace(results, 'Title 1', 'Title X') WHERE kind = 'query'")
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS)
    assert result.prompts_match is False and not result.reproduced


def test_replay_of_an_unstored_query_is_a_loud_error(conn):
    world, _ = live_decision(conn)
    conn.execute("UPDATE searches SET query = 'something else' WHERE query = 'q1'")
    with pytest.raises(ReplayError, match="q1"):
        replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS)


def test_replay_with_call_llm_asks_only_the_decision_and_still_never_searches(conn, monkeypatch):
    world, search = live_decision(conn)
    searched = list(search.calls)
    monkeypatch.setattr(TavilySearch, "search", lambda *a: pytest.fail("replay must never search"))
    fresh = ScriptedProvider([decision_reply({"BBB": 0.1}, 0.9)], name="cloud", model="big-model")
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS, live_provider=fresh)
    assert result.live and result.replayed_proposal.target_weights == {"BBB": 0.1}
    assert len(fresh.calls) == 1 and fresh.calls[0]["user"] == world.user()  # the stored research text is in the prompt
    assert search.calls == searched


def test_replay_of_a_skipped_research_step_reproduces_the_unavailable_text(conn):
    http, _ = make_http(conn, lambda r: pytest.fail("no request"))
    world = World(conn, [GOOD], secrets=Secrets({}), http=http)
    world.decide()
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS)
    assert result.reproduced and result.prompts_match is True


def test_replay_of_a_decision_without_research_is_as_before(conn):
    world = World(conn, [GOOD], flags=SnapshotFlags())
    world.decide()
    result = replay_decision(conn, world.decision()["id"], prompts_dir=PROMPTS)
    assert result.reproduced and result.prompts_match is True and world.searches() == []
