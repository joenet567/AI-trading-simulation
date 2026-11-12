"""Discord notifier against a mocked transport: splitting, retry, failure handling, secrets."""

from __future__ import annotations

import json
import logging

import httpx

from papertrade.discord import MESSAGE_LIMIT, DiscordNotifier, split_message
from papertrade.redact import register_secrets

WEBHOOK = "https://discord.com/api/webhooks/123456789/super-secret-webhook-token"


def notifier(responses):
    """A notifier whose transport answers with the given responses in order."""
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0) if queue else httpx.Response(204)
        if isinstance(item, Exception):
            raise item
        return item

    slept: list[float] = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return DiscordNotifier(WEBHOOK, client, sleep=slept.append), seen, slept


def contents(seen) -> list[str]:
    return [json.loads(r.content)["content"] for r in seen]


def test_send_posts_the_text_to_the_webhook():
    discord, seen, _ = notifier([httpx.Response(204)])
    assert discord.send("hello") is True
    assert (seen[0].method, str(seen[0].url)) == ("POST", WEBHOOK) and contents(seen) == ["hello"]


def test_long_reports_are_split_and_code_blocks_stay_closed():
    table = "```\n" + "\n".join(f"strategy_{i:03d}  100,000.00  +0.10%" for i in range(200)) + "\n```"
    text = "**Report**\n" + table + "\n**Errors**\nnone"
    parts = split_message(text)
    assert len(parts) > 3 and all(len(p) <= 2000 for p in parts)
    assert all(p.count("```") % 2 == 0 for p in parts)  # every part opens and closes its own block
    rejoined = "\n".join(parts).replace("```", "")
    for needle in ("strategy_000", "strategy_199", "**Report**", "**Errors**"):
        assert needle in rejoined

    discord, seen, _ = notifier([])
    assert discord.send(text) is True and len(seen) == len(parts)
    assert split_message("short") == ["short"]
    assert all(len(p) <= MESSAGE_LIMIT for p in split_message("x" * 5000))


def test_rate_limit_is_retried_once_after_the_requested_wait():
    discord, seen, slept = notifier([httpx.Response(429, json={"retry_after": 0.7}), httpx.Response(204)])
    assert discord.send("hello") is True and len(seen) == 2 and slept == [0.7]

    discord, seen, slept = notifier([httpx.Response(429, json={"retry_after": 99}), httpx.Response(429, json={"retry_after": 99})])
    assert discord.send("hello") is False and len(seen) == 2 and slept == [10.0]  # the wait is capped


def test_failures_return_false_never_raise_and_never_log_the_webhook_url(caplog):
    register_secrets([WEBHOOK])
    with caplog.at_level(logging.ERROR):
        discord, _, _ = notifier([httpx.Response(404, text="Unknown Webhook")])
        assert discord.send("hello") is False
        discord, _, _ = notifier([httpx.ConnectError(f"cannot reach {WEBHOOK}")])
        assert discord.send("hello") is False
    assert len(caplog.records) == 2
    from papertrade.redact import RedactingFormatter

    rendered = " ".join(RedactingFormatter("%(message)s").format(r) for r in caplog.records)
    assert "super-secret-webhook-token" not in rendered and "HTTP 404" in rendered


def test_secrets_are_masked_in_outgoing_messages_and_alerts_are_marked():
    register_secrets(["sk-live-model-key-000111"])
    discord, seen, _ = notifier([])
    discord.alert("decide [llm] strategy_error: 401 for key sk-live-model-key-000111")
    [sent] = contents(seen)
    assert sent.startswith("**papertrade alert**") and "sk-live-model-key-000111" not in sent and "REDACTED" in sent


def test_one_failed_part_makes_the_whole_send_fail_but_the_rest_is_still_tried():
    discord, seen, _ = notifier([httpx.Response(500), httpx.Response(204), httpx.Response(204)])
    text = "\n".join("line " + "x" * 90 for _ in range(50))
    assert len(split_message(text)) == 3
    assert discord.send(text) is False and len(seen) == 3
