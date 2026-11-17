"""Versioned prompts.

A prompt is a markdown file ``prompts/<version>.md`` with three sections::

    # System      the system message
    # User        the user message; must contain {{snapshot}}; may contain {{research}}
                  (web-search results; without it they are appended after the snapshot)
    # Retry       appended to the user message on the retry; must contain
                  {{previous_response}} and {{error}}

``prompts/prompts.lock`` maps each version to the SHA-256 of its file. If a file's content
no longer matches its locked hash, the app refuses to run: changing a prompt means saving
it under a new version name. New versions are added to the lock with ``lock-prompts``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ConfigError
from ..features import Snapshot

LOCK_FILE = "prompts.lock"
_SECTION_RE = re.compile(r"^# (System|User|Retry)[ \t]*$", re.MULTILINE)
_VERSION_RE = re.compile(r"^[a-z][a-z0-9_]*_v[0-9]+$")


class PromptError(ConfigError):
    """A prompt is missing, malformed, unlocked or changed. The app must not run."""


@dataclass(frozen=True)
class Prompt:
    version: str  # e.g. "trader_v1"
    filename: str  # e.g. "trader_v1.md"
    sha256: str  # of the file's exact bytes
    system: str
    user_template: str
    retry_template: str

    def render_user(self, snapshot_text: str, research_text: str | None = None) -> str:
        """The user message. Optional web-search research goes where ``{{research}}`` is, else right
        after the snapshot; with no research the result is the plain template (v1 prompts unchanged)."""
        if "{{research}}" in self.user_template:  # one pass: neither text can inject a placeholder into the other
            template = self.user_template
            if not research_text:  # drop the placeholder with the blank line before it: no junk gap without research
                template = re.sub(r"\n*\{\{research\}\}", "", template)
            values = {"snapshot": snapshot_text, "research": research_text or ""}
            return re.sub(r"\{\{(snapshot|research)\}\}", lambda m: values[m.group(1)], template)
        if research_text:
            snapshot_text = f"{snapshot_text}\n\n{research_text}"
        return self.user_template.replace("{{snapshot}}", snapshot_text)

    def render_retry(self, user: str, previous_response: str, error: str) -> str:
        retry = self.retry_template.replace("{{previous_response}}", previous_response).replace("{{error}}", error)
        return f"{user}\n\n{retry}"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_prompt(version: str, text: str, sha256: str) -> Prompt:
    matches = list(_SECTION_RE.finditer(text))
    names = [m.group(1) for m in matches]
    if names != ["System", "User", "Retry"]:
        raise PromptError(
            f"prompt {version}: expected the sections '# System', '# User', '# Retry' in that order, found {names}"
        )
    bodies = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        bodies.append(text[match.end() : end].strip())
    system, user, retry = bodies
    if not system:
        raise PromptError(f"prompt {version}: the System section is empty")
    if "{{snapshot}}" not in user:
        raise PromptError(f"prompt {version}: the User section must contain {{{{snapshot}}}}")
    for placeholder in ("{{previous_response}}", "{{error}}"):
        if placeholder not in retry:
            raise PromptError(f"prompt {version}: the Retry section must contain {placeholder}")
    return Prompt(version, f"{version}.md", sha256, system, user, retry)


def read_lock(prompts_dir: Path) -> dict[str, str]:
    path = prompts_dir / LOCK_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise PromptError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise PromptError(f"{path} must map prompt versions to SHA-256 hashes")
    return data


def load_prompt(prompts_dir: Path, version: str) -> Prompt:
    """Load a prompt and verify it against the lock file. Raises :class:`PromptError`."""
    if not _VERSION_RE.match(version):
        raise PromptError(f"invalid prompt name {version!r}: use a versioned name like 'trader_v1'")
    path = prompts_dir / f"{version}.md"
    if not path.is_file():
        raise PromptError(f"prompt file not found: {path}")
    digest = file_sha256(path)
    locked = read_lock(prompts_dir).get(version)
    if locked is None:
        raise PromptError(
            f"prompt {version} is not in {LOCK_FILE}. Run `python -m papertrade lock-prompts` to register it."
        )
    if locked != digest:
        raise PromptError(
            f"REFUSING TO RUN: prompts/{version}.md has changed since it was locked "
            f"(locked {locked[:12]}..., now {digest[:12]}...). A prompt's content must not change under the "
            f"same version name: restore the file, or save the new text as a new version and point the strategy at it."
        )
    return parse_prompt(version, path.read_text(encoding="utf-8"), digest)


def lock_prompts(prompts_dir: Path) -> tuple[list[str], list[str]]:
    """Add every unlocked ``*_vN.md`` to the lock file. Existing entries are never changed.

    Returns (added, already_locked). Raises if a locked prompt's content has changed or a
    new prompt is malformed.
    """
    lock = read_lock(prompts_dir)
    added, kept = [], []
    for path in sorted(prompts_dir.glob("*.md")):
        version = path.stem
        if not _VERSION_RE.match(version):
            continue
        digest = file_sha256(path)
        if version in lock:
            if lock[version] != digest:
                raise PromptError(
                    f"prompts/{path.name} has changed since it was locked; it will not be re-locked. "
                    "Restore it or save the new text under a new version name."
                )
            kept.append(version)
            continue
        parse_prompt(version, path.read_text(encoding="utf-8"), digest)  # refuse to lock a malformed prompt
        lock[version] = digest
        added.append(version)
    if added:
        (prompts_dir / LOCK_FILE).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return added, kept


# --------------------------------------------------------------------------- snapshot rendering


def snapshot_view(snapshot: Snapshot) -> dict[str, Any]:
    """The part of the snapshot an LLM sees.

    Left out: bookkeeping (schema version, ablation flags, data cutoff) and the strategy's
    previous proposal. Headlines are omitted entirely when news is switched off.
    """
    data = snapshot.model_dump(mode="json")

    def ticker(features: dict[str, Any], keep_symbol: bool) -> dict[str, Any]:
        out = dict(features)
        if not keep_symbol:
            out.pop("symbol", None)
        if out.get("headlines") is None:
            out.pop("headlines", None)
        return out

    view = {
        "trading_date": data["trading_date"],
        "decision_time": data["decision_time"],
        "universe": data["universe"],
        "market": ticker(data["market"], keep_symbol=True),
        "tickers": {symbol: ticker(data["tickers"][symbol], keep_symbol=False) for symbol in data["universe"]},
        "portfolio": data["portfolio"],
        "constraints": data["constraints"],
    }
    if data.get("extras"):  # optional data modules; absent unless a flag is on
        # Sorted at every level like the stored canonical JSON, so a replayed snapshot renders as the live one did.
        view["extras"] = json.loads(json.dumps(data["extras"], sort_keys=True))
    return view


def render_snapshot(snapshot: Snapshot) -> str:
    """Deterministic, compact JSON: one line per top-level field and one line per ticker."""
    view = snapshot_view(snapshot)

    def compact(value: Any) -> str:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    lines = ["{"]
    for key in ("trading_date", "decision_time", "universe", "market"):
        lines.append(f"{compact(key)}:{compact(view[key])},")
    lines.append('"tickers":{')
    symbols = list(view["tickers"])
    for i, symbol in enumerate(symbols):
        comma = "," if i < len(symbols) - 1 else ""
        lines.append(f"{compact(symbol)}:{compact(view['tickers'][symbol])}{comma}")
    lines.append("},")
    lines.append(f'"portfolio":{compact(view["portfolio"])},')
    if "extras" in view:
        lines.append(f'"extras":{compact(view["extras"])},')
    lines.append(f'"constraints":{compact(view["constraints"])}')
    lines.append("}")
    return "\n".join(lines)
