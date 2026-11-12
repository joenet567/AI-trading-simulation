"""scripts/setup.py: the parts that handle keys. (The install steps are not run in tests.)"""

from __future__ import annotations

import importlib.util
import os
import stat
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup.py"
spec = importlib.util.spec_from_file_location("papertrade_setup_script", SCRIPT)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)

TEMPLATE = Path(__file__).resolve().parents[1] / ".env.example"


def test_live_keys_are_refused_and_paper_keys_accepted():
    assert setup.check_key_id("PKABCDEF123") == ""
    assert setup.check_key_id("  pkabcdef123 ") == ""
    with pytest.raises(setup.SetupError, match="LIVE key"):
        setup.check_key_id("AKABCDEF123")
    with pytest.raises(setup.SetupError, match="empty"):
        setup.check_key_id("   ")
    assert "normally start with PK" in setup.check_key_id("XYZ123")


def test_webhook_check():
    setup.check_webhook("")
    setup.check_webhook("https://discord.com/api/webhooks/1/abc")
    with pytest.raises(setup.SetupError):
        setup.check_webhook("https://example.com/hook")


def test_new_env_file_starts_from_the_template_and_is_private(tmp_path):
    env = tmp_path / ".env"
    setup.update_env(env, {"ALPACA_API_KEY": "PKNEW0001", "ALPACA_SECRET_KEY": "s3cret"}, template=TEMPLATE)
    text = env.read_text()
    assert "ALPACA_API_KEY=PKNEW0001\n" in text and "ALPACA_SECRET_KEY=s3cret\n" in text
    assert "# Copy to .env and fill in." in text and "DISCORD_WEBHOOK_URL=" in text  # template kept
    assert setup.read_env(env)["ALPACA_SECRET_KEY"] == "s3cret"
    if os.name != "nt":
        assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_updating_keeps_other_lines_and_tightens_permissions(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# my notes\nALPACA_API_KEY=PKOLD\nOPENAI_API_KEY=sk-keep\nALPACA_SECRET_KEY=old\n")
    if os.name != "nt":
        env.chmod(0o644)
    setup.update_env(env, {"ALPACA_API_KEY": "PKNEW", "ALPACA_SECRET_KEY": "new", "DISCORD_WEBHOOK_URL": "https://discord.com/api/webhooks/1/x"})
    assert env.read_text().splitlines() == [
        "# my notes",
        "ALPACA_API_KEY=PKNEW",
        "OPENAI_API_KEY=sk-keep",
        "ALPACA_SECRET_KEY=new",
        "DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/1/x",
    ]
    if os.name != "nt":
        assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_ask_secrets_writes_hidden_input_and_never_prints_the_secret(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    answers = iter(["PKPAPER0000001", "very-secret-value", ""])
    monkeypatch.setattr(setup.getpass, "getpass", lambda prompt="": next(answers))
    setup.ask_secrets()
    values = setup.read_env(tmp_path / ".env")
    assert (values["ALPACA_API_KEY"], values["ALPACA_SECRET_KEY"]) == ("PKPAPER0000001", "very-secret-value")
    assert "very-secret-value" not in capsys.readouterr().out

    # Run again and keep the existing keys.
    prompts: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or "")
    monkeypatch.setattr(setup.getpass, "getpass", lambda prompt="": "")
    setup.ask_secrets()
    out = capsys.readouterr().out
    assert len(prompts) == 1 and "PKPA…" in prompts[0] and "PKPAPER0000001" not in prompts[0]
    assert "Keeping .env as it is." in out and "PKPAPER0000001" not in out
    assert setup.read_env(tmp_path / ".env")["ALPACA_SECRET_KEY"] == "very-secret-value"


def test_ask_secrets_refuses_a_live_key(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(setup.getpass, "getpass", lambda prompt="": "AKLIVE000001")
    with pytest.raises(setup.SetupError, match="LIVE key"):
        setup.ask_secrets()
    assert not (tmp_path / ".env").exists()


def test_main_stops_cleanly_on_an_old_python(monkeypatch, capsys):
    monkeypatch.setattr(setup.sys, "version_info", (3, 9, 18))
    assert setup.main([]) == 1
    assert "Python 3.11 or newer is needed" in capsys.readouterr().err
