"""Tests for canvas_mcp.core.dates.

Covers the TIMEZONE-aware behavior of format_date(): the function must
honor the configured output timezone while preserving ISO 8601 and
keeping the historical ``Z`` suffix when the resolved zone is UTC.
"""

import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from canvas_mcp.core import dates


def _require_zone(name: str) -> None:
    """Skip only when this machine truly cannot resolve the zone.

    Linux and macOS resolve IANA zones from the system database; Windows needs
    the tzdata package (a Windows-only dependency). Skipping on a missing
    ``tzdata`` import instead would skip these tests on every Linux runner.
    """
    try:
        ZoneInfo(name)
    except ZoneInfoNotFoundError:
        pytest.skip(f"no time zone data for {name} on this machine")


@pytest.fixture(autouse=True)
def reset_tz_state(monkeypatch):
    """Clear the module-level tz cache and force a fresh Config each test."""
    monkeypatch.setattr(dates, "_tz_cache", {})
    monkeypatch.setattr(dates, "_tz_warned", set())
    # Force get_config() to rebuild from the (possibly monkeypatched) env
    from canvas_mcp.core import config as config_module
    monkeypatch.setattr(config_module, "_config", None)
    yield


def test_format_date_returns_na_for_none():
    assert dates.format_date(None) == "N/A"
    assert dates.format_date("") == "N/A"


def test_format_date_defaults_to_utc_with_z_suffix(monkeypatch):
    monkeypatch.delenv("TIMEZONE", raising=False)
    assert dates.format_date("2026-05-28T23:59:00Z") == "2026-05-28T23:59:00Z"


def test_format_date_uses_z_when_timezone_explicitly_utc(monkeypatch):
    monkeypatch.setenv("TIMEZONE", "UTC")
    assert dates.format_date("2026-05-28T23:59:00Z") == "2026-05-28T23:59:00Z"


def test_output_timezone_is_utc_when_unset(monkeypatch):
    monkeypatch.delenv("TIMEZONE", raising=False)
    assert dates.output_timezone() is datetime.UTC


def test_output_timezone_is_the_configured_zone(monkeypatch):
    pytest.importorskip("tzdata")  # Windows requires the tzdata package
    monkeypatch.setenv("TIMEZONE", "America/Chicago")
    assert str(dates.output_timezone()) == "America/Chicago"


def test_format_date_converts_to_configured_timezone(monkeypatch):
    _require_zone("America/Chicago")
    monkeypatch.setenv("TIMEZONE", "America/Chicago")
    # 23:59 UTC on 2026-05-28 == 18:59 CDT (UTC-5)
    result = dates.format_date("2026-05-28T23:59:00Z")
    assert result == "2026-05-28T18:59:00-05:00"


def test_format_date_preserves_existing_offset_then_converts(monkeypatch):
    _require_zone("America/Chicago")
    monkeypatch.setenv("TIMEZONE", "America/Chicago")
    # Same instant expressed with an explicit offset
    result = dates.format_date("2026-05-29T00:59:00+0100")
    assert result == "2026-05-28T18:59:00-05:00"


def test_format_date_unknown_timezone_falls_back_to_utc(monkeypatch, capsys):
    monkeypatch.setenv("TIMEZONE", "Not/AZone")
    result = dates.format_date("2026-05-28T23:59:00Z")
    assert result == "2026-05-28T23:59:00Z"
    assert "Not/AZone" in capsys.readouterr().err


def test_format_date_returns_original_when_unparseable():
    assert dates.format_date("not-a-date") == "not-a-date"


def test_parse_date_assumes_utc_for_naive_strings():
    # The "%Y-%m-%d %H:%M:%S" format has no tzinfo; parser should backfill UTC
    dt = dates.parse_date("2026-05-28 23:59:00")
    assert dt is not None
    assert dt.tzinfo == datetime.UTC


def test_parse_date_preserves_explicit_offset():
    dt = dates.parse_date("2026-05-28T18:59:00-0500")
    assert dt is not None
    assert dt.utcoffset() == datetime.timedelta(hours=-5)


# ---------------------------------------------------------------------------
# parse_local_date: dates a person typed, as opposed to dates Canvas returned
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("typed, end_of_day, expected", [
    # A date alone is the whole day in the configured zone.
    ("2026-12-18", True, "2026-12-18T23:59:59-08:00"),
    ("2026-12-18", False, "2026-12-18T00:00:00-08:00"),
    ("12/18/2026", True, "2026-12-18T23:59:59-08:00"),
    (" 2026-12-18 ", True, "2026-12-18T23:59:59-08:00"),
    # A time without a zone is wall-clock time there, winter and summer.
    ("2026-12-18 17:30:00", True, "2026-12-18T17:30:00-08:00"),
    ("2026-12-18T17:30:00", True, "2026-12-18T17:30:00-08:00"),
    ("2026-12-18T17:30", True, "2026-12-18T17:30:00-08:00"),
    ("2026-07-01T17:30", True, "2026-07-01T17:30:00-07:00"),
    ("2026-12-18T00:00:00", True, "2026-12-18T00:00:00-08:00"),
    # An explicit zone always wins.
    ("2026-12-19T07:30:00Z", True, "2026-12-19T07:30:00+00:00"),
    ("2026-12-18T23:30:00-05:00", True, "2026-12-18T23:30:00-05:00"),
    ("2026-12-18T23:30:00+0000", True, "2026-12-18T23:30:00+00:00"),
    # A deadline at :59 gets :59 seconds, as in Canvas's own date form.
    ("2026-12-18T23:59", True, "2026-12-18T23:59:59-08:00"),
    ("2026-12-19T07:59:00Z", True, "2026-12-19T07:59:59+00:00"),
    ("2026-12-18T23:59", False, "2026-12-18T23:59:00-08:00"),
    # Canvas stores whole seconds. Never round up into the next day.
    ("2026-12-18T23:59:59.999Z", True, "2026-12-18T23:59:59+00:00"),
])
def test_parse_local_date_reads_typed_dates_in_the_configured_zone(monkeypatch, typed, end_of_day, expected):
    _require_zone("America/Los_Angeles")
    monkeypatch.setenv("TIMEZONE", "America/Los_Angeles")
    parsed = dates.parse_local_date(typed, end_of_day=end_of_day)
    assert parsed is not None and parsed.isoformat() == expected


@pytest.mark.parametrize("typed", ["", None, "next friday", "2026-13-40", "2026-12-18T25:00", "20261218", "2026-W51-5", "12"])
def test_parse_local_date_refuses_what_it_cannot_read(typed):
    assert dates.parse_local_date(typed) is None


def test_parse_local_date_is_utc_when_no_zone_is_configured(monkeypatch):
    monkeypatch.delenv("TIMEZONE", raising=False)
    assert dates.parse_local_date("2026-12-18T10:00:00").isoformat() == "2026-12-18T10:00:00+00:00"


def test_parse_date_still_reads_canvas_values_as_utc(monkeypatch):
    monkeypatch.setenv("TIMEZONE", "America/Los_Angeles")
    assert dates.parse_date("2026-12-18 10:00:00").isoformat() == "2026-12-18T10:00:00+00:00"


@pytest.mark.parametrize("midnight", ["2026-12-19T00:00:00", "2026-12-19T00:00", "2026-12-19T08:00:00Z"])
def test_midnight_deadlines_are_refused_but_midnight_openings_are_not(monkeypatch, midnight):
    """Canvas moves a midnight due date to the END of that day, 24 hours later."""
    _require_zone("America/Los_Angeles")
    monkeypatch.setenv("TIMEZONE", "America/Los_Angeles")
    for field in ("due_at", "lock_at"):
        parsed, error = dates.typed_date(field, midnight)
        assert parsed is None and "2026-12-18" in error and "2026-12-19" in error and field in error
    for field in ("unlock_at", "delayed_post_at"):
        parsed, error = dates.typed_date(field, midnight)
        assert error is None and parsed is not None
