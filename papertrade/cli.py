"""Command-line entry point: ``python -m papertrade <command>``.

Every command loads the configuration first, so every command refuses to start with a
non-paper Alpaca URL.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from typing import Any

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


def _trading_date(args: argparse.Namespace) -> date | None:
    return date.fromisoformat(args.date) if getattr(args, "date", None) else None


def _strategies(runtime: Runtime, baselines_only: bool = False) -> list:
    """Build the configured strategies. Fails here if a prompt changed under its version name."""
    from .strategies import build_strategies

    return build_strategies(
        runtime.settings, secrets=runtime.secrets, prompts_dir=runtime.prompts_dir, baselines_only=baselines_only
    )


# --------------------------------------------------------------------------- setup and data


def cmd_check(args: argparse.Namespace) -> int:
    runtime = _load(args)
    s = runtime.settings
    strategies = _strategies(runtime)
    print("Configuration OK (paper trading only).")
    print(f"  alpaca endpoint : {s.alpaca.base_url}  feed={s.alpaca.feed}")
    print(f"  database        : {runtime.db_path}")
    print(f"  universe ({len(s.universe)})   : {', '.join(s.universe)}")
    print(f"  market symbol   : {s.market_symbol}")
    print(f"  job times (ET)  : decide {s.schedule.decide_time}, settle {s.schedule.settle_time}, mark {s.schedule.mark_time}")
    print(f"  strategies ({len(strategies)}) : {', '.join(st.name for st in strategies)}")
    for st in strategies:
        llm = st.describe().get("llm")
        if llm:
            print(f"    {st.name}: {llm['provider']} / {llm['model']} / prompt {llm['prompt']} ({llm['prompt_hash'][:12]})")
    print(f"  secrets present : {', '.join(runtime.secrets.names()) or '(none)'}  (values hidden)")
    have = set(runtime.secrets.names())
    searching = [st.name for st in strategies if st.flags.enable_web_search]
    if searching:
        from .data.websearch import KEY_NAMES

        provider = s.extras.web_search.provider
        state = "key present" if KEY_NAMES[provider] in have else f"{KEY_NAMES[provider]} MISSING: the research step will be skipped"
        print(f"  web search      : enable_web_search on for {', '.join(searching)}; {provider} ({state}); live only, refused by dry-run")
    if not {"ALPACA_API_KEY", "ALPACA_SECRET_KEY"} <= have:
        print("  note            : Alpaca keys are missing from .env; only `dry-run --synthetic`, `report`, `status` and `replay` will work")
    if "DISCORD_WEBHOOK_URL" not in have:
        print("  note            : DISCORD_WEBHOOK_URL is not set; no daily report or error alerts will be sent")
    if s.mirror.enabled:
        print(f"  mirror          : fills of {s.mirror.strategy} are copied to the Alpaca PAPER account")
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
    from .config import SnapshotFlags
    from .features import all_cash_portfolio, build_snapshot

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


# --------------------------------------------------------------------------- daily jobs


def _notifier(runtime: Runtime):
    """The Discord notifier, or None when no webhook URL is configured in .env."""
    from .config import Secrets
    from .discord import DiscordNotifier

    url = runtime.secrets.get(Secrets.DISCORD_WEBHOOK_URL)
    return DiscordNotifier(url) if url else None


def _mirror(runtime: Runtime):
    """The paper-account mirror for the one configured strategy, or None when it is off."""
    if not runtime.settings.mirror.enabled:
        return None
    from .data.alpaca_source import make_trading_client
    from .mirror import Mirror

    return Mirror(runtime.settings.mirror.strategy or "", make_trading_client(runtime))


def execute_job(
    runtime: Runtime, job_name: str, now: datetime, trading_date: date | None = None, transport: Any = None
) -> tuple[str, int]:
    """Run one daily job with a fresh database connection. Returns (summary, errors logged).

    Strategies are rebuilt on every run, so a prompt that changed under its version name
    stops the job here, before anything is decided. ``transport`` replaces the network for the
    optional data modules (tests).
    """
    from . import jobs
    from .data.alpaca_source import AlpacaSource
    from .data.http import default_http

    settings = runtime.settings
    strategies = _strategies(runtime)
    notifier = _notifier(runtime)
    conn = open_db(runtime.db_path)
    http = default_http(conn, transport)
    try:
        ctx = jobs.Context(
            settings, conn, AlpacaSource(runtime), strategies, mirror=_mirror(runtime), secrets=runtime.secrets,
            http=http,
        )
        if notifier is not None and settings.reporting.discord_error_alerts:
            ctx.alert = notifier.alert
        if notifier is not None and settings.reporting.discord_daily_report:
            ctx.send_report = notifier.send
        errors_before = conn.execute("SELECT COALESCE(MAX(id), 0) FROM errors").fetchone()[0]
        job: Callable[..., jobs.JobResult] = {"decide": jobs.run_decide, "settle": jobs.run_settle, "mark": jobs.run_mark}[job_name]
        result = job(ctx, now, trading_date)
        new_errors = conn.execute("SELECT COUNT(*) FROM errors WHERE id > ?", (errors_before,)).fetchone()[0]
    finally:
        http.client.close()
        conn.close()
    return str(result), new_errors


def _run_job(args: argparse.Namespace, job_name: str) -> int:
    runtime = _load(args)
    summary, new_errors = execute_job(runtime, job_name, utcnow(), _trading_date(args))
    print(summary)
    if new_errors:
        print(f"{new_errors} error(s) logged; see the errors table", file=sys.stderr)
        return 1
    return 0


def cmd_scheduler(args: argparse.Namespace) -> int:
    """Run decide, settle and mark on New York time until interrupted."""
    from .llm.providers import warm_up_local_models
    from .scheduler import acquire_single_instance, job_times, lock_holder, run_forever

    from .config import Secrets

    runtime = _load(args)  # fail fast on a bad configuration
    lock_path = runtime.db_path.with_name(runtime.db_path.name + ".scheduler.lock")
    lock = acquire_single_instance(lock_path)  # held until this process exits
    if lock is None:
        message = f"another scheduler is already running ({lock_holder(lock_path)}); this one exits"
        log.warning(message)
        print(message, file=sys.stderr)
        return 0
    _strategies(runtime)  # ...or on a prompt that does not match its lock
    for name in (Secrets.ALPACA_API_KEY, Secrets.ALPACA_SECRET_KEY):
        runtime.secrets.require(name)  # ...or on missing Alpaca keys
    notifier = _notifier(runtime)

    def run_job(name: str) -> None:
        try:
            fresh = load_runtime(args.config, args.env_file)  # pick up config edits; re-check the paper-only guard
            if name == "warmup":  # not a job_runs job: just load the local models
                log.info("warm-up: %s", "; ".join(warm_up_local_models(fresh.settings)) or "no local models to warm")
                return
            summary, new_errors = execute_job(fresh, name, utcnow())
            log.info("%s%s", summary, f" ({new_errors} error(s) logged)" if new_errors else "")
        except Exception as exc:  # a failing job must not stop the scheduler
            message = redact(f"{name} job could not run: {type(exc).__name__}: {exc}")
            log.error("%s\n%s", message, redact(traceback.format_exc()))
            if notifier is not None:
                notifier.alert(message)

    times = {**job_times(runtime.settings.schedule), "warmup": runtime.settings.schedule.warmup_time}
    print("Scheduler running on America/New_York time: " + ", ".join(f"{name} {hhmm}" for name, hhmm in times.items()))
    print("Weekdays only; holidays are skipped by each job. Stop with Ctrl-C.")
    run_forever(runtime.settings.schedule, run_job, utcnow())
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Metrics table for a date range, or the daily report for one date."""
    from . import reporting

    runtime = _load(args)
    db_path = runtime.resolve(args.db) if args.db else runtime.db_path
    if not db_path.is_file():
        print(f"error: database not found: {db_path}", file=sys.stderr)
        return 2
    conn = open_db(db_path)
    try:
        if args.daily:
            text = reporting.daily_report(conn, date.fromisoformat(args.daily))
            print(text)
            if args.send:
                notifier = _notifier(runtime)
                if notifier is None:
                    print("error: DISCORD_WEBHOOK_URL is not set in .env", file=sys.stderr)
                    return 2
                if not notifier.send(text):
                    print("error: the report could not be delivered to Discord", file=sys.stderr)
                    return 1
                print("sent to Discord", file=sys.stderr)
            return 0

        start = date.fromisoformat(args.start) if args.start else None
        end = date.fromisoformat(args.end) if args.end else None
        metrics = reporting.compute_metrics(conn, start, end, runtime.settings.reporting.risk_free_rate)
        if args.format == "json":
            print(json.dumps(reporting.metrics_as_dicts(metrics), indent=2))
        elif args.format == "csv":
            import csv

            rows = reporting.metrics_as_dicts(metrics)
            if rows:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            print(reporting.format_metrics(metrics, dry_run=reporting.is_dry_run(conn)))
    finally:
        conn.close()
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    return _run_job(args, "decide")


def cmd_settle(args: argparse.Namespace) -> int:
    return _run_job(args, "settle")


def cmd_mark(args: argparse.Namespace) -> int:
    return _run_job(args, "mark")


# --------------------------------------------------------------------------- inspection and control


def cmd_status(args: argparse.Namespace) -> int:
    from .reporting import account_summary, format_summary

    runtime = _load(args)
    conn = open_db(runtime.db_path)
    try:
        print(format_summary(account_summary(conn)))
    finally:
        conn.close()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from .replay import replay_decision

    runtime = _load(args)
    conn = open_db(runtime.db_path)
    try:
        before = conn.total_changes
        live_provider = _live_provider(runtime, conn, args.decision_id) if args.call_llm else None
        result = replay_decision(conn, args.decision_id, prompts_dir=runtime.prompts_dir, live_provider=live_provider)
        assert conn.total_changes == before, "replay must not write to the database"
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    finally:
        conn.close()
    print(result.render())
    return 0 if (result.live or result.reproduced) else 1


def _live_provider(runtime: Runtime, conn, decision_id: int):
    """The real provider for an LLM decision, with the model and settings stored with it."""
    from .llm.providers import build_provider
    from .strategies import provider_config_for

    row = conn.execute("SELECT strategy_config FROM decisions WHERE id = ?", (decision_id,)).fetchone()
    if row is None:
        raise KeyError(f"no decision with id {decision_id}")
    llm = json.loads(row["strategy_config"]).get("llm")
    if llm is None:
        raise ConfigError("--call-llm only applies to decisions made by an LLM strategy")
    config = provider_config_for(runtime.settings, llm["provider"])
    return build_provider(llm["provider"], config, runtime.secrets, llm["model"], llm["temperature"], llm["max_tokens"])


def cmd_lock_prompts(args: argparse.Namespace) -> int:
    from .llm.prompts import LOCK_FILE, lock_prompts

    runtime = _load(args)
    added, kept = lock_prompts(runtime.prompts_dir)
    for version in added:
        print(f"locked   {version}")
    for version in kept:
        print(f"unchanged {version}")
    print(f"{len(added)} added, {len(kept)} already locked in {runtime.prompts_dir / LOCK_FILE}")
    return 0


def cmd_reset_killswitch(args: argparse.Namespace) -> int:
    from . import ledger

    runtime = _load(args)
    conn = open_db(runtime.db_path)
    try:
        equity = ledger.reset_killswitch(conn, args.strategy, utcnow())
    except (KeyError, ValueError) as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    finally:
        conn.close()
    print(f"{args.strategy}: kill switch reset. High-water mark restarted at {equity:,.2f}; it trades again at the next decide.")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Serve the read-only monitoring dashboard. Needs no API keys."""
    from .dashboard.server import serve

    runtime = _load(args)
    db_path = runtime.resolve(args.db) if args.db else runtime.db_path
    # Open a browser tab on desktops; never on Linux, where this may be a headless server.
    open_browser = not args.no_browser and sys.platform in ("win32", "darwin")
    return serve(runtime, db_path, args.host, args.port, args.allow_host, open_browser=open_browser)


def cmd_dry_run(args: argparse.Namespace) -> int:
    from .dryrun import run_dry_run

    runtime = _load(args)
    settings = runtime.settings
    now = utcnow()
    db_path = runtime.resolve(args.db)
    if db_path.resolve() == runtime.db_path.resolve():
        print("error: the dry run must not use the experiment database", file=sys.stderr)
        return 2
    if args.synthetic:
        from .data.synthetic import SyntheticSource

        print("SYNTHETIC DATA: prices are random walks, not market data.")
        end = ny_date(now) - timedelta(days=1)
        source = SyntheticSource(settings.data_symbols, end, sessions=args.days + 320)
    else:
        from .data.alpaca_source import AlpacaSource

        source = AlpacaSource(runtime)
    run_dry_run(
        settings, source, db_path, args.days, now,
        strategies=_strategies(runtime, args.baselines_only), secrets=runtime.secrets,
    )
    return 0


# --------------------------------------------------------------------------- parser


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

    for name, func, text in (
        ("decide", cmd_decide, "pre-open: run all strategies, apply risk checks, queue orders"),
        ("settle", cmd_settle, "after the open: fill queued orders"),
        ("mark", cmd_mark, "after the close: mark to market and update equity curves"),
    ):
        job = sub.add_parser(name, help=text + " (idempotent per trading date)")
        job.add_argument("--date", default=None, help="trading date YYYY-MM-DD (default: today in New York)")
        job.set_defaults(func=func)

    sub.add_parser("status", help="one line per strategy account").set_defaults(func=cmd_status)

    replay = sub.add_parser("replay", help="re-run a stored decision without touching any ledger")
    replay.add_argument("decision_id", type=int)
    replay.add_argument("--call-llm", action="store_true", help="LLM decisions: call the model again instead of using the stored reply")
    replay.set_defaults(func=cmd_replay)

    sub.add_parser("lock-prompts", help="register new prompt versions in prompts/prompts.lock").set_defaults(func=cmd_lock_prompts)

    reset = sub.add_parser("reset-killswitch", help="un-halt a strategy stopped by the kill switch")
    reset.add_argument("strategy")
    reset.set_defaults(func=cmd_reset_killswitch)

    sub.add_parser("scheduler", help="run decide/settle/mark unattended on New York time").set_defaults(func=cmd_scheduler)

    report = sub.add_parser("report", help="metrics table for a date range, or the daily report for one date")
    report.add_argument("--start", default=None, help="first trading date YYYY-MM-DD (default: the beginning)")
    report.add_argument("--end", default=None, help="last trading date YYYY-MM-DD (default: the latest)")
    report.add_argument("--format", choices=["table", "csv", "json"], default="table")
    report.add_argument("--db", default=None, help="another database file, e.g. data/dryrun.sqlite")
    report.add_argument("--daily", default=None, metavar="DATE", help="print the daily report for one date instead")
    report.add_argument("--send", action="store_true", help="with --daily: also post it to Discord")
    report.set_defaults(func=cmd_report)

    dash = sub.add_parser("dashboard", help="read-only monitoring dashboard in the browser")
    dash.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this machine only)")
    dash.add_argument("--port", type=int, default=8050)
    dash.add_argument("--db", default=None, help="another database file, e.g. data/dryrun.sqlite")
    dash.add_argument("--allow-host", action="append", default=[], metavar="NAME", help="extra host name the browser may use (repeatable)")
    dash.add_argument("--no-browser", action="store_true", help="do not open a browser tab (Windows and macOS open one by default)")
    dash.set_defaults(func=cmd_dashboard)

    dry = sub.add_parser("dry-run", help="replay the last N sessions to test the plumbing (NOT a valid evaluation)")
    dry.add_argument("--days", type=int, default=5)
    dry.add_argument("--db", default="data/dryrun.sqlite", help="separate database file, recreated on every dry run")
    dry.add_argument("--synthetic", action="store_true", help="use made-up prices instead of Alpaca (no keys needed)")
    dry.add_argument("--baselines-only", action="store_true", help="skip LLM strategies (no model calls, no cost)")
    dry.set_defaults(func=cmd_dry_run)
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
