"""Pluggable holiday calendars and business-day adjustment rules."""

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Protocol, runtime_checkable

from models.enums import BusinessDayConvention
from models.errors import ScheduleError


@runtime_checkable
class HolidayCalendar(Protocol):
    """Protocol for pluggable business-day calendars."""

    @property
    def name(self) -> str:
        """Unique calendar identifier."""

    def is_business_day(self, d: date) -> bool:
        """Return True if ``d`` is a business day."""

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust ``d`` according to ``convention``."""


def _is_weekend(d: date) -> bool:
    return d.weekday() >= 5


def adjust_date(calendar: HolidayCalendar, d: date, convention: BusinessDayConvention) -> date:
    """Adjust date ``d`` using ``calendar`` and ``convention``."""
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    max_step = 366
    if convention == BusinessDayConvention.FOLLOWING:
        cur = d
        for _ in range(max_step):
            if calendar.is_business_day(cur):
                return cur
            cur += timedelta(days=1)
        raise ScheduleError(f"No business day found within {max_step} days after {d}.")

    if convention == BusinessDayConvention.PRECEDING:
        cur = d
        for _ in range(max_step):
            if calendar.is_business_day(cur):
                return cur
            cur -= timedelta(days=1)
        raise ScheduleError(f"No business day found within {max_step} days before {d}.")

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        fwd = adjust_date(calendar, d, BusinessDayConvention.FOLLOWING)
        if fwd.month != d.month:
            return adjust_date(calendar, d, BusinessDayConvention.PRECEDING)
        return fwd

    raise ScheduleError(f"Unsupported business-day convention: {convention}")


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian Easter computus."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_us(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = next_month - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


@lru_cache(maxsize=256)
def _us_sifma_holidays(year: int) -> frozenset[date]:
    easter = _easter_sunday(year)
    holidays = {
        _observed_us(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),  # MLK
        _nth_weekday(year, 2, 0, 3),  # Presidents' Day
        easter - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial Day
        _observed_us(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 10, 0, 2),  # Columbus Day
        _observed_us(date(year, 11, 11)),
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed_us(date(year, 12, 25)),
    }
    if year >= 2021:
        holidays.add(_observed_us(date(year, 6, 19)))
    return frozenset(holidays)


@lru_cache(maxsize=256)
def _target_holidays(year: int) -> frozenset[date]:
    easter = _easter_sunday(year)
    return frozenset(
        {
            date(year, 1, 1),
            easter - timedelta(days=2),
            easter + timedelta(days=1),
            date(year, 5, 1),
            date(year, 12, 25),
            date(year, 12, 26),
        }
    )


@dataclass(frozen=True, slots=True)
class WeekendOnlyCalendar:
    """Business-day calendar excluding Saturdays and Sundays only."""

    name: str = "WEEKEND"

    def is_business_day(self, d: date) -> bool:
        return not _is_weekend(d)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        return adjust_date(self, d, convention)


@dataclass(frozen=True, slots=True)
class USSifmaCalendar:
    """Algorithmic US SIFMA fixed-income holiday calendar for any year."""

    name: str = "US_SIFMA"

    def is_business_day(self, d: date) -> bool:
        if _is_weekend(d):
            return False
        return d not in _us_sifma_holidays(d.year)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        return adjust_date(self, d, convention)


@dataclass(frozen=True, slots=True)
class TargetCalendar:
    """Algorithmic Eurozone TARGET2 holiday calendar for any year."""

    name: str = "TARGET"

    def is_business_day(self, d: date) -> bool:
        if _is_weekend(d):
            return False
        return d not in _target_holidays(d.year)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        return adjust_date(self, d, convention)


@dataclass(frozen=True, slots=True)
class StaticHolidayCalendar:
    """User-supplied holiday calendar backed by an immutable frozenset of dates."""

    name: str
    holidays: frozenset[date]

    def is_business_day(self, d: date) -> bool:
        return not _is_weekend(d) and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        return adjust_date(self, d, convention)


_BUILTIN_CALENDARS: dict[str, HolidayCalendar] = {
    "WEEKEND": WeekendOnlyCalendar(),
    "US_SIFMA": USSifmaCalendar(),
    "TARGET": TargetCalendar(),
}


def get_calendar(
    calendar_id: str,
    custom_calendars: dict[str, HolidayCalendar] | None = None,
) -> HolidayCalendar:
    """Resolve a calendar by ID from custom overrides or built-in calendars."""
    key = calendar_id.upper()
    if custom_calendars and key in custom_calendars:
        return custom_calendars[key]
    if custom_calendars and calendar_id in custom_calendars:
        return custom_calendars[calendar_id]
    if key in _BUILTIN_CALENDARS:
        return _BUILTIN_CALENDARS[key]
    raise ScheduleError(f"Unknown calendar_id: {calendar_id!r}")
