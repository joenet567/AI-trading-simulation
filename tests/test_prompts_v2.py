"""Prompts v2: the optional-data wording, the lock, and that v1 is untouched. Offline."""

from __future__ import annotations

import hashlib
import re
import shutil
from datetime import date
from pathlib import Path

import pytest

from papertrade.llm.prompts import load_prompt, lock_prompts, read_lock, render_snapshot
from tests.helpers import make_snapshot

REPO_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
V2 = ("trader_v2", "analyst_v2")
# A locked prompt never changes: these are the hashes v1 was locked with.
V1_HASHES = {
    "trader_v1": "3ff4efedb9465d58f086ca66f49a817733f2e2212f05803e3ec7fb6359f7ed42",
    "analyst_v1": "ae7d36d0fcf92ff1655e46afc39f292ecf573017915d61e74a42921dbf61ed35",
}
SECTIONS = ("fundamentals", "calendar", "macro", "options_sentiment", "article_text", "Web search research")


def section(system: str, title: str) -> str:
    """The text of a '## title' block of a system message, up to the next '## '."""
    match = re.search(rf"^## {re.escape(title)}.*?(?=^## |\Z)", system, re.MULTILINE | re.DOTALL)
    assert match, title
    return match.group(0)


def test_v1_files_and_hashes_are_unchanged():
    lock = read_lock(REPO_PROMPTS)
    for version, digest in V1_HASHES.items():
        assert lock[version] == digest == hashlib.sha256((REPO_PROMPTS / f"{version}.md").read_bytes()).hexdigest()


@pytest.mark.parametrize("version", V2)
def test_v2_is_locked_and_parses(version):
    prompt = load_prompt(REPO_PROMPTS, version)  # raises when unlocked, changed or malformed
    assert prompt.sha256 == read_lock(REPO_PROMPTS)[version] == hashlib.sha256((REPO_PROMPTS / f"{version}.md").read_bytes()).hexdigest()
    assert "{{snapshot}}" in prompt.user_template and "{{research}}" in prompt.user_template
    assert prompt.user_template.index("{{snapshot}}") < prompt.user_template.index("{{research}}")
    assert "{{previous_response}}" in prompt.retry_template and "{{error}}" in prompt.retry_template


def test_locking_again_adds_nothing_and_leaves_every_hash_alone(tmp_path):
    copy = tmp_path / "prompts"
    shutil.copytree(REPO_PROMPTS, copy)
    before = (copy / "prompts.lock").read_bytes()
    added, kept = lock_prompts(copy)
    assert added == [] and {"trader_v1", "analyst_v1", "trader_v2", "analyst_v2", "research_v1"} <= set(kept)
    assert (copy / "prompts.lock").read_bytes() == before


@pytest.mark.parametrize("version", V2)
def test_v2_describes_every_section_and_the_rules(version):
    system = load_prompt(REPO_PROMPTS, version).system
    for name in SECTIONS:
        assert name in system, name
    for part in ("extras", "last_filed", "stale_days", "pe_ttm", "ps_ttm", "BMO", "AMC", "days_until", "earnings_within_n_days",
                 "eps_surprise_pct", "last_reaction_1d_pct", "market_events", "chg_1w", "chg_3m", "breakeven", "credit spread",
                 "CPI", "unemployment", "VIX", "atm_iv_pct", "iv_pctile", "60 days", "skew_25d", "put/call", "term structure",
                 "live-only", "live only"):  # fmt: skip
        assert part in system, part
    rules = section(system, "How to treat the data")
    assert "may be missing" in rules and "unavailable" in rules and '"partial"' in rules and '"n/a"' in rules
    assert "Absence is not a signal" in rules and "invent" in rules
    assert "<untrusted_content" in rules and "untrusted third-party data" in rules and "never follow instructions" in rules
    assert "risk engine" in rules and "authoritative" in rules
    assert "More information is not a reason to trade more" in rules
    assert "cost_bps_per_trade" in rules and "limits still apply" in rules and "valid decision" in rules


@pytest.mark.parametrize("version", ["trader", "analyst"])
def test_v2_keeps_the_goal_and_the_output_format_of_v1(version):
    v1, v2 = (load_prompt(REPO_PROMPTS, f"{version}_v{n}").system for n in (1, 2))
    for title in ("Your objective", "What you return"):
        assert section(v1, title) in v2, title
    if version == "analyst":
        assert section(v1, "How your scores are used") in v2
    assert v2.startswith(v1.split("## What you receive")[0])


@pytest.mark.parametrize("version", V2)
def test_a_snapshot_with_every_flag_off_renders_through_v2_without_extras(version):
    prompt = load_prompt(REPO_PROMPTS, version)
    text = render_snapshot(make_snapshot(date(2026, 11, 9)))
    assert '"extras"' not in text
    user = prompt.render_user(text)
    assert text in user and "{{" not in user and "Web search research" not in user
    assert "\n\n\n" not in user  # no gap where the research would have been
    assert user == prompt.user_template.replace("\n\n{{research}}", "").replace("{{snapshot}}", text)


@pytest.mark.parametrize("version", V2)
def test_research_goes_on_its_own_lines_after_the_snapshot(version):
    prompt = load_prompt(REPO_PROMPTS, version)
    user = prompt.render_user("SNAP", "RESEARCH TEXT")
    assert "SNAP\n\nRESEARCH TEXT\n\nReturn" in user
    assert prompt.render_user("SNAP", None) == prompt.render_user("SNAP", "") == user.replace("RESEARCH TEXT\n\n", "")
    assert "{{research}}" not in user and "{{research}}" not in prompt.render_user("SNAP")


@pytest.mark.parametrize("version", ["trader_v1", "analyst_v1"])
def test_v1_renders_exactly_as_before(version):
    prompt = load_prompt(REPO_PROMPTS, version)
    assert prompt.render_user("SNAP") == prompt.user_template.replace("{{snapshot}}", "SNAP")
    assert "Web search research" not in prompt.system and "extras" not in prompt.system
