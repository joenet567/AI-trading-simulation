"""Keep secrets out of logs, the errors table and Discord messages.

Every value loaded from ``.env`` is registered here. Anything that leaves the process as
text (log lines, stored error messages, alerts) passes through :func:`redact` first. This
matters because third-party exceptions often embed URLs, and the Discord webhook URL is
itself a secret.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

_MIN_SECRET_LEN = 6
_secrets: set[str] = set()

MASK = "***REDACTED***"


def register_secrets(values: Iterable[str]) -> None:
    for value in values:
        if value and len(value) >= _MIN_SECRET_LEN:
            _secrets.add(value)


def clear_secrets() -> None:
    _secrets.clear()


def redact(text: str) -> str:
    if not text:
        return text
    # Longest first so a secret that contains another one is fully masked.
    for secret in sorted(_secrets, key=len, reverse=True):
        if secret in text:
            text = text.replace(secret, MASK)
    return text


class RedactingFormatter(logging.Formatter):
    """Formatter that masks registered secrets in the fully rendered record."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))
