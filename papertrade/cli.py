"""Command-line entry point: ``python -m papertrade <command>``.

Milestone 1 commands: check, init-db, ingest, snapshot. The trading jobs (decide, settle,
mark, report, replay, reset-killswitch, dry-run) are added in later milestones.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from collections.abc import Sequence
from datetime import date, datetime

from .config import ConfigError, Runtime, load_runtime
from .db import open_db
from .logging_setup import setup_logging
from .redact import redact
from .timeutil import ny_date, ny_datetime, utcnow

log = logging.getLogger("papertrade")


def _load(args: argparse.Namespace) -> Runtime:
    runtime = load_runtime(args.config, args.env_file)
    setup_logging(runtime.log_dir, args.log_level)
    return runtime


def cmd_check(args: argparse.Namespace) -> int:
    runtime = _load(args)
    s = runtime.settings
    print("Configuration OK (paper trading only).")
    print(f"  alpaca endpoint : {s.alpaca.base_url}  feed={s.alpaca.feed}")
    print(f"  database        : {runtime.db_path}")
    print(f"  universe ({len(s.universe)})   : {', '.join(s.universe)}")
    print(f"  market symbol   : {s.market_symbol}")
    print(f"  job times (ET)  : decide {s.schedule.decide_time}, settle {s.schedule.settle_time}, mark {s.schedule.mark_time}")
    print(f"  secrets present : {', '.join(runtime.secrets.names()) or '(none)'}  (values hidden)")
    return 0


def cmd_init_db(args: argparse.Namespace) -> int:
    runtime = _load(args)
    open_db(runtime.db_path).close()
    print(f"database ready: {runtime.db_path}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .data.alpaca_source import AlpacaSource
    from .data.ingest import refresh_market_data

    runtime = _load(args)
    conn = open_db(runtime.db_path)
    try:
        summary = refresh_market_data(
            conn, AlpacaSource(runtime), runtime.settings, utcnow(), backfill_days=args.days
        )
    finally:
        conn.close()
    print(f"ingested: {summary}")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    """Print the snapshot an all-cash account would see. Reads the database only."""
    import json

    from .features import SnapshotFlags, all_cash_portfolio, build_snapshot

    runtime = _load(args)
    settings = runtime.settings
    conn = open_db(runtime.db_path)
    try:
        if args.date:
            trading_date = date.fromisoformat(args.date)
            decision_time: datetime = ny_datetime(trading_date, settings.schedule.decide_time)
        else:
            decision_time = utcnow()
            trading_date = ny_date(decision_time)
        snapshot = build_snapshot(
            conn,
            settings,
            trading_date=trading_date,
            decision_time=decision_time,
            portfolio=all_cash_portfolio(settings.experiment.initial_cash),
            flags=SnapshotFlags(include_news=not args.no_news, data_delay_days=args.delay),
        )
    finally:
        conn.close()
    print(json.dumps(snapshot.model_dump(mode="json"), indent=2))
    print(f"sha256: {snapshot.sha256()}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="papertrade",
        description="Paper-trading harness for LLM trading agents. Simulated money only.",
    )
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument("--env-file", default=None, help="path to .env (default: next to the config file)")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="validate config.yaml and .env, then exit").set_defaults(func=cmd_check)
    sub.add_parser("init-db", help="create the SQLite database").set_defaults(func=cmd_init_db)

    ingest = sub.add_parser("ingest", help="fetch calendar, daily bars, news and corporate actions")
    ingest.add_argument("--days", type=int, default=None, help="calendar days of daily bars (default: data.backfill_days)")
    ingest.set_defaults(func=cmd_ingest)

    snapshot = sub.add_parser("snapshot", help="print the feature snapshot for an all-cash account")
    snapshot.add_argument("--date", default=None, help="trading date YYYY-MM-DD (default: now)")
    snapshot.add_argument("--no-news", action="store_true", help="ablation: leave headlines out")
    snapshot.add_argument("--delay", type=int, default=0, help="ablation: data_delay_days")
    snapshot.set_defaults(func=cmd_snapshot)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        # Raised before logging is configured; the message never contains secret values.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception:
        print(redact(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
