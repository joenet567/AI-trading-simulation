"""The scheduler runs on New York time, whatever the host's timezone is."""

from __future__ import annotations

import os
import time
from datetime import UTC, date, datetime

import pytest

from papertrade.config import ScheduleConfig
from papertrade.scheduler import build_scheduler, due_today, job_times, run_forever
from tests.helpers import ny

SCHEDULE = ScheduleConfig()


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def triggers():
    scheduler = build_scheduler(SCHEDULE, lambda name: None)
    return {job.id: job for job in scheduler.get_jobs()}


def next_fire(job, after: datetime) -> datetime:
    return job.trigger.get_next_fire_time(None, after).astimezone(UTC)


def test_jobs_at_the_configured_new_york_times():
    jobs = triggers()
    assert list(jobs) == ["decide", "settle", "mark", "warmup"]
    assert job_times(SCHEDULE) == {"decide": "09:00", "settle": "09:35", "mark": "16:15"}
    for job in jobs.values():
        assert str(job.trigger.timezone) == "America/New_York"
        assert job.coalesce is True and job.max_instances == 1 and job.misfire_grace_time >= 1800

    monday = utc(2026, 11, 9, 5)  # midnight New York
    assert next_fire(jobs["decide"], monday) == ny(date(2026, 11, 9), "09:00")
    assert next_fire(jobs["settle"], monday) == ny(date(2026, 11, 9), "09:35")
    assert next_fire(jobs["mark"], monday) == ny(date(2026, 11, 9), "16:15")
    assert next_fire(jobs["warmup"], monday) == ny(date(2026, 11, 9), "08:45")
    assert next_fire(jobs["warmup"], ny(date(2026, 11, 6), "17:00")) == ny(date(2026, 11, 9), "08:45")  # weekdays only


def test_times_follow_us_daylight_saving_not_australian():
    decide = triggers()["decide"]
    # US clocks spring forward on Sun 8 Mar 2026: 09:00 New York moves from 14:00 UTC to 13:00 UTC.
    assert next_fire(decide, utc(2026, 3, 6, 0)) == utc(2026, 3, 6, 14, 0)
    assert next_fire(decide, utc(2026, 3, 9, 0)) == utc(2026, 3, 9, 13, 0)
    # Australia ends daylight saving on Sun 5 Apr 2026: nothing changes for the schedule.
    assert next_fire(decide, utc(2026, 4, 3, 0)) == utc(2026, 4, 3, 13, 0)
    assert next_fire(decide, utc(2026, 4, 6, 0)) == utc(2026, 4, 6, 13, 0)
    # Australia starts daylight saving on Sun 4 Oct 2026: still nothing changes.
    assert next_fire(decide, utc(2026, 10, 2, 0)) == utc(2026, 10, 2, 13, 0)
    assert next_fire(decide, utc(2026, 10, 5, 0)) == utc(2026, 10, 5, 13, 0)
    # US clocks fall back on Sun 1 Nov 2026: back to 14:00 UTC.
    assert next_fire(decide, utc(2026, 10, 30, 0)) == utc(2026, 10, 30, 13, 0)
    assert next_fire(decide, utc(2026, 11, 2, 0)) == utc(2026, 11, 2, 14, 0)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs tzset")
def test_schedule_does_not_depend_on_the_host_timezone():
    reference = {name: next_fire(job, utc(2026, 11, 9, 5)) for name, job in triggers().items()}
    saved = os.environ.get("TZ")
    try:
        for zone in ("Australia/Sydney", "UTC", "Asia/Tokyo"):
            os.environ["TZ"] = zone
            time.tzset()
            assert {name: next_fire(job, utc(2026, 11, 9, 5)) for name, job in triggers().items()} == reference, zone
            assert due_today(SCHEDULE, ny(date(2026, 11, 9), "10:00")) == ["decide", "settle"]
    finally:
        if saved is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = saved
        time.tzset()


def test_weekends_are_skipped():
    decide = triggers()["decide"]
    friday_evening = ny(date(2026, 11, 6), "17:00")
    assert next_fire(decide, friday_evening) == ny(date(2026, 11, 9), "09:00")  # Monday


def test_custom_times():
    scheduler = build_scheduler(ScheduleConfig(decide_time="08:45", settle_time="09:40", mark_time="16:30"), lambda name: None)
    jobs = {job.id: job for job in scheduler.get_jobs()}
    assert next_fire(jobs["decide"], utc(2026, 11, 9, 5)) == ny(date(2026, 11, 9), "08:45")
    assert next_fire(jobs["mark"], utc(2026, 11, 9, 5)) == ny(date(2026, 11, 9), "16:30")


def test_due_today_lists_jobs_whose_time_has_passed():
    monday = date(2026, 11, 9)
    assert due_today(SCHEDULE, ny(monday, "08:59")) == []
    assert due_today(SCHEDULE, ny(monday, "09:00")) == ["decide"]
    assert due_today(SCHEDULE, ny(monday, "10:00")) == ["decide", "settle"]
    assert due_today(SCHEDULE, ny(monday, "18:00")) == ["decide", "settle", "mark"]  # never "warmup": pointless after a restart
    assert due_today(SCHEDULE, ny(monday, "08:50")) == []
    assert due_today(SCHEDULE, ny(date(2026, 11, 7), "18:00")) == []  # Saturday
    # 20:00 New York on Monday is already Tuesday in UTC (and in Sydney): still Monday's jobs.
    assert due_today(SCHEDULE, utc(2026, 11, 10, 1, 0)) == ["decide", "settle", "mark"]
    # 20:00 New York on Friday is Saturday in UTC: Friday's jobs are still due, not "weekend, nothing".
    assert due_today(SCHEDULE, utc(2026, 11, 7, 1, 0)) == ["decide", "settle", "mark"]
    # 19:00 New York on Sunday is Monday in UTC: it is still the weekend.
    assert due_today(SCHEDULE, utc(2026, 11, 9, 0, 0)) == []


def test_start_runs_a_catch_up_pass_then_the_schedule(monkeypatch):
    ran: list[str] = []
    started = []
    monkeypatch.setattr("papertrade.scheduler.BlockingScheduler.start", lambda self: started.append(len(self.get_jobs())))
    run_forever(SCHEDULE, ran.append, ny(date(2026, 11, 9), "10:00"))
    assert ran == ["decide", "settle"] and started == [4]

    def interrupted(self):
        raise KeyboardInterrupt

    monkeypatch.setattr("papertrade.scheduler.BlockingScheduler.start", interrupted)
    run_forever(SCHEDULE, ran.append, ny(date(2026, 11, 7), "10:00"))  # Saturday: nothing to catch up; Ctrl-C exits cleanly
    assert ran == ["decide", "settle"]
