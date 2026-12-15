"""Date parsing and formatting utilities for Canvas API.

Date/Time Formatting Standard
---------------------------
This module standardizes all date/time values to ISO 8601 format with the
following conventions:
- All dates include time components (even if they're 00:00:00)
- All dates include timezone information (Z for UTC or +/-HH:MM offset)
- Canvas returns UTC; internal datetime comparisons stay in UTC
- User-facing output is converted to the configured TIMEZONE (default UTC)
  so models surface a wall-clock time the user recognizes. Output remains
  ISO 8601 (e.g. ``2026-05-28T18:59:59-05:00``) so downstream parsers that
  use ``fromisoformat`` continue to work.
- Dates from Canvas without timezone information are assumed to be in UTC
- Dates a person types go through ``parse_local_date``: without a zone they are
  wall-clock time in the configured TIMEZONE, the zone the output uses
"""

import datetime
import re
import sys
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_tz_cache: dict[str, datetime.tzinfo] = {}
_tz_warned: set[str] = set()


def _output_tz() -> datetime.tzinfo:
    """Resolve the configured output timezone, falling back to UTC."""
    from .config import get_config

    name = (get_config().timezone or "UTC").strip()
    if name in _tz_cache:
        return _tz_cache[name]

    if name.upper() == "UTC":
        tz: datetime.tzinfo = datetime.UTC
    else:
        try:
            tz = ZoneInfo(name)
        except ZoneInfoNotFoundError:
            if name not in _tz_warned:
                print(
                    f"Warning: TIMEZONE='{name}' not found; falling back to UTC. "
                    "On Windows, install the 'tzdata' package.",
                    file=sys.stderr,
                )
                _tz_warned.add(name)
            tz = datetime.UTC

    _tz_cache[name] = tz
    return tz


def output_timezone() -> datetime.tzinfo:
    """The configured ``TIMEZONE`` (``datetime.UTC`` when unset or unknown)."""
    return _output_tz()


def parse_date(date_str: str | None) -> datetime.datetime | None:
    """Parse a date string into a datetime object.

    Attempts to parse various date formats into a standard datetime object.
    If timezone information is present, it's preserved; otherwise, UTC is assumed.

    Args:
        date_str: The date string to parse

    Returns:
        datetime object or None if parsing fails
    """
    if not date_str:
        return None

    # Remove any surrounding whitespace
    date_str = date_str.strip()

    # Try different date formats
    formats = [
        # ISO 8601 formats
        '%Y-%m-%dT%H:%M:%SZ',  # 2023-01-15T14:30:00Z
        '%Y-%m-%dT%H:%M:%S.%fZ',  # 2023-01-15T14:30:00.000Z
        '%Y-%m-%dT%H:%M:%S%z',  # 2023-01-15T14:30:00+0000
        '%Y-%m-%dT%H:%M:%S.%f%z',  # 2023-01-15T14:30:00.000+0000

        # Common date formats
        '%Y-%m-%d %H:%M:%S',  # 2023-01-15 14:30:00
        '%Y-%m-%d',  # 2023-01-15
        '%m/%d/%Y %H:%M:%S',  # 01/15/2023 14:30:00
        '%m/%d/%Y',  # 01/15/2023
    ]

    for fmt in formats:
        try:
            dt = datetime.datetime.strptime(date_str, fmt)

            # If no timezone info, assume UTC
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.UTC)

            return dt
        except ValueError:
            continue

    # If all parsing attempts fail, return None
    print(f"Warning: Could not parse date string: {date_str}", file=sys.stderr)
    return None


_DATE_ONLY = ("%Y-%m-%d", "%m/%d/%Y")
_US_DATE_TIME = ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M")
_ISO_DATE_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def parse_local_date(value: str | None, *, end_of_day: bool = False) -> datetime.datetime | None:
    """Parse a date a person typed, to send to Canvas. See ``typed_date`` for tools.

    An explicit zone is kept. Without one, the value is wall-clock time in the
    configured ``TIMEZONE``; ``parse_date`` would read it as UTC, which turns
    "due 2026-12-18" into Dec 17, 4 PM in Los Angeles. A date alone means the
    end of that day for a deadline and its start otherwise. A deadline in a
    minute ending in :59 gets :59 seconds, as Canvas's own date form does:
    Canvas marks work handed in at 11:59:30 late against an 11:59:00 due date.

    Returns None when the value can't be read; callers must refuse it.
    """
    text = (value or "").strip()
    for fmt in _DATE_ONLY:
        try:
            day = datetime.datetime.strptime(text, fmt)
        except ValueError:
            continue
        time = datetime.time(23, 59, 59) if end_of_day else datetime.time(0, 0)
        return datetime.datetime.combine(day.date(), time, tzinfo=_output_tz())

    parsed: datetime.datetime | None = None
    if _ISO_DATE_TIME.match(text):
        try:
            parsed = datetime.datetime.fromisoformat(text)
        except ValueError:
            return None
    for fmt in _US_DATE_TIME:
        if parsed is None:
            try:
                parsed = datetime.datetime.strptime(text, fmt)
            except ValueError:
                continue
    if parsed is None:
        return None
    parsed = parsed.replace(microsecond=0)  # Canvas stores whole seconds
    if end_of_day and parsed.minute == 59 and parsed.second == 0:
        parsed = parsed.replace(second=59)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=_output_tz())


# Deadlines: a date alone means the end of that day, and midnight is refused.
_DEADLINE_FIELDS = frozenset({"due_at", "lock_at"})


def typed_date(field: str, value: str) -> tuple[datetime.datetime | None, str | None]:
    """The date to send for ``field``, or the error to return before any write."""
    deadline = field in _DEADLINE_FIELDS
    parsed = parse_local_date(value, end_of_day=deadline)
    if parsed is None:
        return None, (
            f"Invalid date format for {field}: '{value}'. Use ISO 8601 (e.g. '2026-01-26T23:59:59-08:00', or "
            "'2026-01-26' for the whole day). Nothing was written."
        )
    local = parsed.astimezone(_output_tz())
    if deadline and (local.hour, local.minute, local.second) == (0, 0, 0):
        day, before = local.date(), local.date() - datetime.timedelta(days=1)
        return None, (
            f"Invalid date for {field}: '{value}' is midnight at the start of {day}, which is easy to misread, and "
            f"Canvas moves it to the end of {day} for assignments and discussions. Use '{before}' to end "
            f"with {before}, or '{day}' to include all of {day}. Nothing was written."
        )
    return parsed, None


def format_date(date_str: str | None) -> str:
    """Format a date string to ISO 8601 in the configured output timezone.

    Converts the parsed datetime to the timezone specified by the ``TIMEZONE``
    environment variable (default ``UTC``) and emits ISO 8601. UTC is rendered
    with the ``Z`` suffix for backward compatibility; other zones use a
    numeric offset (e.g. ``2026-05-28T18:59:59-05:00``).

    Args:
        date_str: The date string to format

    Returns:
        Formatted date string in ISO 8601 format or 'N/A' if None
    """
    if not date_str:
        return "N/A"

    dt = parse_date(date_str)
    if not dt:
        return date_str  # Return original if parsing fails

    tz = _output_tz()
    local_dt = dt.astimezone(tz)

    iso = local_dt.isoformat(timespec="seconds")
    if local_dt.utcoffset() == datetime.timedelta(0):
        return iso.replace("+00:00", "Z")
    return iso


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text to a maximum length and add ellipsis if needed."""
    if not text or len(text) <= max_length:
        return text

    return text[:max_length - 3] + "..."
