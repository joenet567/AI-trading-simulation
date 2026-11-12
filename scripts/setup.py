#!/usr/bin/env python3
"""Set the harness up on your own computer in one command.

    python3 scripts/setup.py

It is safe to run again; each step skips what is already done. In order, it:

1. checks that this Python is 3.11 or newer;
2. creates a virtual environment in .venv and installs the package into it;
3. asks for your Alpaca PAPER keys (and, optionally, a Discord webhook) with hidden input
   and writes them to .env, readable only by you; existing values can be kept;
4. runs the test suite, then `check`;
5. loads market data (`ingest`) and runs two dry runs into data/dryrun.sqlite: one on
   made-up prices, one on real Alpaca data. Neither calls a model or places an order.

Keys are never passed on the command line, so they do not end up in your shell history.
Only the standard library is used, so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
ENV_FILE = ROOT / ".env"
WEBHOOK_PREFIXES = ("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/")


class SetupError(Exception):
    pass


# --------------------------------------------------------------------------- .env handling


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def update_env(path: Path, updates: dict[str, str], template: Path | None = None) -> None:
    """Set KEY=value lines, keeping every other line (and comments) as they are.

    A new file starts from the template (.env.example) when there is one. The file is
    made readable by the owner only.
    """
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif template is not None and template.is_file():
        lines = template.read_text(encoding="utf-8").splitlines()
    else:
        lines = []
    remaining = dict(updates)
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            continue
        key = stripped.partition("=")[0].strip()
        if key in remaining:
            lines[i] = f"{key}={remaining.pop(key)}"
    lines.extend(f"{key}={value}" for key, value in remaining.items())
    # Create the file with owner-only permissions before any secret is written to it.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    if os.name != "nt":
        os.chmod(path, 0o600)


def check_key_id(key_id: str) -> str:
    """Return a warning (or '' if fine). Raise SetupError for a key that must not be used."""
    key_id = key_id.strip()
    if not key_id:
        raise SetupError("the key ID is empty")
    if key_id.upper().startswith("AK"):
        raise SetupError("this looks like a LIVE key (live key IDs start with AK). Use your PAPER account's keys.")
    if not key_id.upper().startswith("PK"):
        return "Paper key IDs normally start with PK. Continuing, but check this is your paper account's key."
    return ""


def check_webhook(url: str) -> None:
    if url and not url.startswith(WEBHOOK_PREFIXES):
        raise SetupError("that does not look like a Discord webhook URL (it should start with https://discord.com/api/webhooks/)")


# --------------------------------------------------------------------------- steps


def say(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(args: list[str | Path], what: str) -> None:
    """Run a command (args[0] is the virtual environment's Python) and stop setup if it fails."""
    print("$ python " + " ".join(str(a) for a in args[1:]), flush=True)
    if subprocess.run([str(a) for a in args], cwd=ROOT).returncode != 0:
        raise SetupError(f"{what} failed (see the output above)")


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_venv() -> Path:
    python = venv_python()
    if python.exists():
        print(f"Using the existing virtual environment in {VENV}")
    else:
        print(f"Creating a virtual environment in {VENV}")
        venv.EnvBuilder(with_pip=True).create(VENV)
    run([python, "-m", "pip", "install", "--quiet", "--upgrade", "pip"], "Upgrading pip")
    run([python, "-m", "pip", "install", "--quiet", "-e", ".[dev]"], "Installing the package")
    return python


def ask_secrets() -> None:
    existing = read_env(ENV_FILE)
    updates: dict[str, str] = {}
    if existing.get("ALPACA_API_KEY") and existing.get("ALPACA_SECRET_KEY"):
        answer = input(f"Alpaca keys are already in .env (key ID {existing['ALPACA_API_KEY'][:4]}…). Keep them? [Y/n] ").strip().lower()
        replace = answer in ("n", "no")
    else:
        replace = True
    if replace:
        print("Paste your Alpaca PAPER keys. Input is hidden; nothing is shown as you paste.")
        key_id = getpass.getpass("  API key ID: ").strip()
        warning = check_key_id(key_id)
        if warning:
            print(f"  Note: {warning}")
        secret = getpass.getpass("  Secret key: ").strip()
        if not secret:
            raise SetupError("the secret key is empty")
        updates.update(ALPACA_API_KEY=key_id, ALPACA_SECRET_KEY=secret)

    if not existing.get("DISCORD_WEBHOOK_URL"):
        webhook = getpass.getpass("Discord webhook URL for the daily report and alerts (optional, Enter to skip): ").strip()
        check_webhook(webhook)
        if webhook:
            updates["DISCORD_WEBHOOK_URL"] = webhook

    if updates:
        update_env(ENV_FILE, updates, template=ROOT / ".env.example")
        print(f"Saved to {ENV_FILE} (readable by you only). It is in .gitignore and is never committed.")
    else:
        print("Keeping .env as it is.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set the paper-trading harness up on this computer.")
    parser.add_argument("--skip-tests", action="store_true", help="do not run the test suite")
    parser.add_argument("--skip-dry-runs", action="store_true", help="stop after `check`")
    args = parser.parse_args(argv)

    try:
        say("1. Python")
        if sys.version_info < (3, 11):
            raise SetupError(
                f"Python 3.11 or newer is needed; this is {sys.version.split()[0]}. "
                "Install a newer Python (python.org, Homebrew or your package manager) and run this again with it."
            )
        print(f"Python {sys.version.split()[0]} at {sys.executable}")

        say("2. Virtual environment and packages")
        python = ensure_venv()

        say("3. Keys")
        ask_secrets()

        if not args.skip_tests:
            say("4. Tests (no network, about a minute)")
            run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider"], "The test suite")

        say("5. Configuration check")
        run([python, "-m", "papertrade", "check"], "`check`")

        if not args.skip_dry_runs:
            say("6. Rehearsal on made-up prices (no keys used)")
            run([python, "-m", "papertrade", "--log-level", "WARNING", "dry-run", "--synthetic", "--days", "5", "--baselines-only"], "The synthetic dry run")

            say("7. Real market data from Alpaca")
            try:
                run([python, "-m", "papertrade", "ingest"], "Loading market data")
            except SetupError as exc:
                raise SetupError(
                    f"{exc}. Check that the keys are your PAPER account's keys and that this computer can reach "
                    "data.alpaca.markets and paper-api.alpaca.markets."
                ) from None
            run([python, "-m", "papertrade", "--log-level", "WARNING", "dry-run", "--days", "5", "--baselines-only"], "The real-data dry run")
    except SetupError as exc:
        print(f"\nSetup stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nSetup cancelled.", file=sys.stderr)
        return 130

    activate = r".venv\Scripts\activate" if os.name == "nt" else "source .venv/bin/activate"
    print(
        f"""
== Done. Nothing has been traded: dry runs use their own database.

Next steps (docs/USAGE.md has the details):
  {activate}
  python -m papertrade dashboard --db data/dryrun.sqlite   # look at the dry run: http://127.0.0.1:8050/
  # turn on the LLM strategies in config.yaml (section 5 of the guide), then rehearse once with them:
  python -m papertrade dry-run --days 3
  # when you are ready to start the experiment (section 9 of the guide):
  python -m papertrade scheduler
"""
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
