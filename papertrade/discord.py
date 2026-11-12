"""Discord webhook notifications: the daily report and immediate error alerts.

The webhook URL is a secret (it comes from .env and is never logged). Sending never
raises: a notification that cannot be delivered is logged and reported as False.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import httpx

from .redact import redact

log = logging.getLogger(__name__)

MESSAGE_LIMIT = 1900  # Discord allows 2000 characters per message


def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split on line boundaries into chunks Discord accepts, keeping code blocks closed."""
    chunks, current, in_code = [], "", False
    for line in text.split("\n"):
        while len(line) > limit:  # a single over-long line: hard split
            head, line = line[:limit], line[limit:]
            if current:
                chunks.append(current + ("\n```" if in_code else ""))
                current = "```" if in_code else ""
            chunks.append(head)
        addition = line if not current else "\n" + line
        if len(current) + len(addition) + (4 if in_code else 0) > limit and current:
            chunks.append(current + ("\n```" if in_code else ""))
            current = ("```\n" if in_code else "") + line
        else:
            current += addition
        if line.strip().startswith("```"):
            in_code = not in_code
    if current.strip():
        chunks.append(current)
    return [c for c in chunks if c.strip()]


class DiscordNotifier:
    def __init__(
        self,
        webhook_url: str,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._url = webhook_url
        self._client = client or httpx.Client(timeout=15.0)
        self._sleep = sleep

    def send(self, text: str) -> bool:
        """Post ``text`` (split if long). Returns True only if every part was accepted."""
        delivered = True
        for chunk in split_message(redact(text)):
            delivered = self._post(chunk) and delivered
        return delivered

    def _post(self, content: str) -> bool:
        for attempt in (1, 2):
            try:
                response = self._client.post(self._url, json={"content": content})
            except httpx.HTTPError as exc:
                log.error("discord: request failed: %s", redact(f"{type(exc).__name__}: {exc}"))
                return False
            if response.status_code == 429 and attempt == 1:
                try:
                    wait = float(response.json().get("retry_after", 1.0))
                except (ValueError, AttributeError):
                    wait = 1.0
                self._sleep(min(max(wait, 0.0), 10.0))
                continue
            if response.status_code >= 300:
                log.error("discord: HTTP %s: %s", response.status_code, redact(response.text[:200]))
                return False
            return True
        return False

    def alert(self, message: str) -> None:
        self.send(f"**papertrade alert**\n{message[:1500]}")
