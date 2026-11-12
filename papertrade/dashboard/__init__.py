"""Read-only monitoring dashboard: ``python -m papertrade dashboard``.

It never writes to the database and never calls Alpaca, an LLM or Discord. The trading
jobs do not depend on it: it can be started, stopped or left off at any time.
"""
