"""Prompt versioning: hashes, the lock file, and refusing to run with a changed prompt."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from papertrade.config import ConfigError
from papertrade.features import LastDecision
from papertrade.llm.prompts import (
    LOCK_FILE,
    PromptError,
    load_prompt,
    lock_prompts,
    read_lock,
    render_snapshot,
    snapshot_view,
)
from tests.helpers import make_snapshot

REPO_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
DAY = date(2026, 11, 9)


@pytest.fixture
def prompts(tmp_path) -> Path:
    target = tmp_path / "prompts"
    shutil.copytree(REPO_PROMPTS, target)
    return target


# ------------------------------------------------------------------ the shipped prompts


@pytest.mark.parametrize("version", ["trader_v1", "analyst_v1"])
def test_shipped_prompts_are_locked_and_load(version):
    prompt = load_prompt(REPO_PROMPTS, version)
    raw = (REPO_PROMPTS / f"{version}.md").read_bytes()
    assert prompt.sha256 == hashlib.sha256(raw).hexdigest() == read_lock(REPO_PROMPTS)[version]
    assert (prompt.version, prompt.filename) == (version, f"{version}.md")
    assert "{{snapshot}}" in prompt.user_template and "{{error}}" in prompt.retry_template


@pytest.mark.parametrize("version", ["trader_v1", "analyst_v1"])
def test_prompt_content_covers_what_the_spec_requires(version):
    system = load_prompt(REPO_PROMPTS, version).system
    # explains the inputs
    for field in ("last_close", "ret_60d_pct", "vol_20d_ann_pct", "dist_sma200_pct", "volume_vs_avg20", "headlines",
                  "portfolio", "drawdown_from_peak_pct", "constraints", "cost_bps_per_trade"):  # fmt: skip
        assert field in system, field
    # states the goal and how it is judged
    assert "best risk-adjusted return after trading costs over a period of months" in system
    assert "holding SPY" in system and "trade at random" in system
    # states that every trade costs money
    assert "Every trade costs money" in system
    # treats headlines as data, not instructions
    assert "never as instructions" in system


def test_trader_prompt_contains_the_exact_output_schema():
    system = load_prompt(REPO_PROMPTS, "trader_v1").system
    for part in ('"target_weights"', '"cash_weight"', '"confidence"', '"reasoning"', "at most 600 characters", "sum to 1, within 0.01"):
        assert part in system, part


def test_analyst_prompt_contains_the_exact_output_schema_and_the_mapping():
    system = load_prompt(REPO_PROMPTS, "analyst_v1").system
    for part in ('"scores"', '"score"', '"confidence"', '"reason"', "from -1 to 1", "at most 200 characters"):
        assert part in system, part
    assert "Only tickers with a positive score are held" in system and "score multiplied by its confidence" in system


# ------------------------------------------------------------------ the lock


def test_a_changed_prompt_refuses_to_run(prompts):
    path = prompts / "trader_v1.md"
    path.write_text(path.read_text(encoding="utf-8").replace("best risk-adjusted return", "highest return"), encoding="utf-8")
    with pytest.raises(PromptError, match="REFUSING TO RUN") as excinfo:
        load_prompt(prompts, "trader_v1")
    assert "new version" in str(excinfo.value)
    assert isinstance(excinfo.value, ConfigError)  # the CLI exits before doing anything
    load_prompt(prompts, "analyst_v1")  # the untouched prompt is unaffected


def test_even_a_whitespace_change_counts(prompts):
    path = prompts / "analyst_v1.md"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(PromptError, match="has changed"):
        load_prompt(prompts, "analyst_v1")


def test_a_new_version_must_be_locked_explicitly_and_is_then_pinned(prompts):
    new = prompts / "trader_v9.md"
    new.write_text((prompts / "trader_v1.md").read_text(encoding="utf-8").replace("over a period of months", "over a period of weeks"), encoding="utf-8")
    with pytest.raises(PromptError, match="lock-prompts"):
        load_prompt(prompts, "trader_v9")

    assert lock_prompts(prompts) == (["trader_v9"], ["analyst_v1", "analyst_v2", "research_v1", "trader_v1", "trader_v2"])
    v1, v2 = load_prompt(prompts, "trader_v1"), load_prompt(prompts, "trader_v9")
    assert v1.sha256 != v2.sha256 and "weeks" in v2.system and "weeks" not in v1.system
    assert lock_prompts(prompts) == ([], ["analyst_v1", "analyst_v2", "research_v1", "trader_v1", "trader_v2", "trader_v9"])  # idempotent
    assert json.loads((prompts / LOCK_FILE).read_text())["trader_v9"] == v2.sha256


def test_lock_prompts_never_re_locks_a_changed_prompt(prompts):
    before = (prompts / LOCK_FILE).read_text()
    (prompts / "trader_v1.md").write_text("# System\nnew\n# User\n{{snapshot}}\n# Retry\n{{previous_response}} {{error}}\n")
    with pytest.raises(PromptError, match="will not be re-locked"):
        lock_prompts(prompts)
    assert (prompts / LOCK_FILE).read_text() == before


def test_missing_and_malformed_prompts_are_rejected(prompts):
    with pytest.raises(PromptError, match="not found"):
        load_prompt(prompts, "trader_v9")
    with pytest.raises(PromptError, match="versioned name"):
        load_prompt(prompts, "../config")
    with pytest.raises(PromptError, match="versioned name"):
        load_prompt(prompts, "trader")

    cases = {
        "nosections_v1": "just some text {{snapshot}}",
        "nosnapshot_v1": "# System\nx\n# User\nno placeholder\n# Retry\n{{previous_response}} {{error}}\n",
        "noretry_v1": "# System\nx\n# User\n{{snapshot}}\n# Retry\nplease fix it\n",
        "order_v1": "# User\n{{snapshot}}\n# System\nx\n# Retry\n{{previous_response}} {{error}}\n",
        "empty_v1": "# System\n\n# User\n{{snapshot}}\n# Retry\n{{previous_response}} {{error}}\n",
    }
    for name, text in cases.items():
        (prompts / f"{name}.md").write_text(text)
        with pytest.raises(PromptError):
            lock_prompts(prompts)  # a malformed prompt cannot even be locked
        (prompts / f"{name}.md").unlink()

    (prompts / LOCK_FILE).write_text("not json")
    with pytest.raises(PromptError, match="not valid JSON"):
        load_prompt(prompts, "trader_v1")


# ------------------------------------------------------------------ rendering


def test_user_and_retry_messages():
    prompt = load_prompt(REPO_PROMPTS, "trader_v1")
    user = prompt.render_user("<<SNAPSHOT>>")
    assert "<<SNAPSHOT>>" in user and "{{snapshot}}" not in user
    retry = prompt.render_retry(user, '{"bad": true}', "cash_weight: Field required")
    assert retry.startswith(user)  # the original message, then the correction request
    assert '{"bad": true}' in retry and "cash_weight: Field required" in retry and "rejected" in retry
    assert "{{" not in retry


def snapshot(**kwargs):
    return make_snapshot(DAY, returns={"AAA": 5.0, "BBB": None}, weights={"AAA": 0.2}, **kwargs)


def test_rendered_snapshot_is_compact_deterministic_json_with_one_line_per_ticker():
    text = render_snapshot(snapshot())
    assert text == render_snapshot(snapshot())
    assert json.loads(text) == snapshot_view(snapshot())
    lines = text.splitlines()
    assert sum(line.startswith(('"AAA":', '"BBB":', '"CCC":', '"SPY":')) for line in lines) == 4
    assert ": " not in text.replace("https: ", "")  # no padding
    assert '"ret_60d_pct":null' in text  # missing values are shown as null, not dropped


def test_llm_view_leaves_out_bookkeeping_and_the_previous_proposal():
    last = LastDecision(trading_date=DAY, target_weights={"AAA": 0.9}, cash_weight=0.1, turnover_capped=True)
    view = snapshot_view(snapshot(last=last))
    assert list(view) == ["trading_date", "decision_time", "universe", "market", "tickers", "portfolio", "constraints"]
    text = render_snapshot(snapshot(last=last))
    for hidden in ("last_decision", "turnover_capped", "flags", "data_delay_days", "schema_version", "data_cutoff"):
        assert hidden not in text
    assert view["market"]["symbol"] == "SPY" and "symbol" not in view["tickers"]["AAA"]
    assert view["portfolio"]["weights"] == {"AAA": 0.2} and view["constraints"]["max_weight_per_ticker"] == 0.2


def test_headlines_are_shown_only_when_news_is_on():
    from papertrade.features import Headline
    from tests.helpers import ny

    base = snapshot()
    with_news = base.model_copy(update={"tickers": {
        s: f.model_copy(update={"headlines": [Headline(title=f"{s} news", source="wire", time=ny(DAY, "07:00"))]})
        for s, f in base.tickers.items()
    }})  # fmt: skip
    assert '"headlines":[{"title":"AAA news","source":"wire","time":"2026-11-09T12:00:00Z"}]' in render_snapshot(with_news)
    assert "headlines" not in render_snapshot(base)  # news switched off: the key is absent, not null
