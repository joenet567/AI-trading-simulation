"""Run the three daily jobs unattended, on New York time.

The schedule is defined in America/New_York, never in the host's local zone: the US and
Australia change daylight saving on different dates, so a Sydney-local schedule would
drift by an hour twice a year (and by two hours for a few weeks).

Jobs fire Monday to Friday. Holidays need no special handling: each job checks Alpaca's
calendar and skips a closed day. Because every job is idempotent, the scheduler also runs
a catch-up pass when it starts, so a restart during the trading day loses nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from .config import ScheduleConfig
from .timeutil import NY, ny_date, ny_datetime, parse_hhmm

log = logging.getLogger(__name__)

JOBS = ("decide", "settle", "mark")
# How late a job may still start if the process was busy or the machine was asleep.
GRACE_SECONDS = {"decide": 3 * 3600, "settle": 4 * 3600, "mark": 6 * 3600}


def job_times(schedule: ScheduleConfig) -> dict[str, str]:
    return {"decide": schedule.decide_time, "settle": schedule.settle_time, "mark": schedule.mark_time}


def build_scheduler(schedule: ScheduleConfig, run_job: Callable[[str], None]) -> BlockingScheduler:
    """A scheduler with one weekday cron trigger per job, all in America/New_York."""
    scheduler = BlockingScheduler(timezone=NY)
    for name, hhmm in job_times(schedule).items():
        hour, minute = parse_hhmm(hhmm)
        scheduler.add_job(
            run_job,
            CronTrigger(day_of_week="mon-fri", hour=hour, minute=minute, timezone=NY),
            args=[name],
            id=name,
            name=f"{name} at {hhmm} New York",
            misfire_grace_time=GRACE_SECONDS[name],
            coalesce=True,
            max_instances=1,
        )
    return scheduler


def due_today(schedule: ScheduleConfig, now: datetime) -> list[str]:
    """Jobs whose New York time has already passed today, in running order (weekdays only)."""
    today = ny_date(now)
    if today.weekday() >= 5:
        return []
    return [name for name, hhmm in job_times(schedule).items() if now >= ny_datetime(today, hhmm)]


def run_forever(schedule: ScheduleConfig, run_job: Callable[[str], None], now: datetime) -> None:
    """Catch up on today's jobs, then block and run the schedule until interrupted."""
    for name in due_today(schedule, now):
        log.info("catch-up: running %s (idempotent; does nothing if it already ran)", name)
        run_job(name)
    scheduler = build_scheduler(schedule, run_job)
    for job in scheduler.get_jobs():
        log.info("scheduled: %s", job.name)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("scheduler stopped")
