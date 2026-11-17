"""Time helpers.

Everything stored in SQLite is UTC, formatted as ``YYYY-MM-DDTHH:MM:SSZ``. The fixed width
means plain string comparison in SQL orders timestamps correctly. Market wall-clock logic
(session dates, job times) is always done in America/New_York, never in the host's zone.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"


def to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("naive datetime is not allowed; attach a timezone first")
    return dt.astimezone(UTC)


def floor_seconds(dt: datetime) -> datetime:
    return to_utc(dt).replace(microsecond=0)


def iso(dt: datetime) -> str:
    """UTC ISO-8601 string at second precision (sub-seconds are floored)."""
    return floor_seconds(dt).strftime(ISO_FMT)


def parse_iso(text: str) -> datetime:
    return datetime.strptime(text, ISO_FMT).replace(tzinfo=UTC)


def day_start_utc(day: str, plus_days: int = 0) -> str:
    """Midnight UTC, ``plus_days`` after the ISO date ``day`` (``available_at`` of date-only data)."""
    return iso(datetime.fromisoformat(day).replace(tzinfo=UTC) + timedelta(days=plus_days))


def utcnow() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def ny_date(dt: datetime) -> date:
    """The New York calendar date of an instant."""
    return to_utc(dt).astimezone(NY).date()


def parse_hhmm(text: str) -> tuple[int, int]:
    try:
        hh, mm = text.split(":")
        hour, minute = int(hh), int(mm)
    except ValueError as exc:
        raise ValueError(f"expected HH:MM, got {text!r}") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"expected HH:MM, got {text!r}")
    return hour, minute


def ny_datetime(day: date, hhmm: str) -> datetime:
    """A New York wall-clock time on ``day``, returned as a UTC instant."""
    hour, minute = parse_hhmm(hhmm)
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY).astimezone(UTC)


def ny_naive_to_utc(naive: datetime) -> datetime:
    """Interpret a naive datetime as New York wall-clock time (Alpaca's calendar format)."""
    if naive.tzinfo is not None:
        return to_utc(naive)
    return naive.replace(tzinfo=NY).astimezone(UTC)
