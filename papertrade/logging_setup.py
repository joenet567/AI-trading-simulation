"""Logging to stderr and a rotating file, with secrets masked in every record."""

from __future__ import annotations

import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .redact import RedactingFormatter

_FORMAT = "%(asctime)sZ %(levelname)-7s %(name)s: %(message)s"
_OURS = "_papertrade_handler"


def setup_logging(log_dir: Path | None = None, level: str = "INFO") -> None:
    formatter = RedactingFormatter(_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime  # log in UTC, like everything stored

    root = logging.getLogger()
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        if getattr(handler, _OURS, False):  # replace our own handlers only
            root.removeHandler(handler)
            handler.close()

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(log_dir / "papertrade.log", maxBytes=5_000_000, backupCount=5))
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _OURS, True)
        root.addHandler(handler)

    # Request-level logging in HTTP libraries can include full URLs and headers.
    for noisy in ("httpx", "httpcore", "urllib3", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
