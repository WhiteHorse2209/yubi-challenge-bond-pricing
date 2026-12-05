"""Exact ISDA / SIA day-count fraction implementations using Decimal math."""

import calendar
from datetime import date
from decimal import Decimal

from models.enums import DayCountConvention
from models.errors import DayCountError
from models.numerics import DECIMAL_CONTEXT, ZERO

_DAYS_365 = Decimal(365)
_DAYS_366 = Decimal(366)
_DAYS_360 = Decimal(360)


def _is_last_day_of_feb(d: date) -> bool:
    last_day = 29 if calendar.isleap(d.year) else 28
    return d.month == 2 and d.day == last_day


def _act_act_isda(start_date: date, end_date: date) -> Decimal:
    if start_date.year == end_date.year:
        basis = _DAYS_366 if calendar.isleap(start_date.year) else _DAYS_365
        return DECIMAL_CONTEXT.divide(Decimal((end_date - start_date).days), basis)

    total = ZERO
    for year in range(start_date.year, end_date.year + 1):
        seg_start = start_date if year == start_date.year else date(year, 1, 1)
        seg_end = end_date if year == end_date.year else date(year + 1, 1, 1)
        if seg_start == start_date or seg_end == end_date:
            basis = _DAYS_366 if calendar.isleap(year) else _DAYS_365
            part = DECIMAL_CONTEXT.divide(Decimal((seg_end - seg_start).days), basis)
            total = DECIMAL_CONTEXT.add(total, part)
        else:
            # Full intermediate calendar year contributes 365/365 or 366/366 == 1 exactly.
            total = DECIMAL_CONTEXT.add(total, Decimal(1))
    return total


def _thirty_360_us(start_date: date, end_date: date) -> Decimal:
    d1 = start_date.day
    d2 = end_date.day

    if _is_last_day_of_feb(start_date):
        if _is_last_day_of_feb(end_date):
            d2 = 30
        d1 = 30

    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    days = (
        360 * (end_date.year - start_date.year)
        + 30 * (end_date.month - start_date.month)
        + (d2 - d1)
    )
    return DECIMAL_CONTEXT.divide(Decimal(days), _DAYS_360)


def _thirty_e_360(start_date: date, end_date: date) -> Decimal:
    d1 = 30 if start_date.day == 31 else start_date.day
    d2 = 30 if end_date.day == 31 else end_date.day

    days = (
        360 * (end_date.year - start_date.year)
        + 30 * (end_date.month - start_date.month)
        + (d2 - d1)
    )
    return DECIMAL_CONTEXT.divide(Decimal(days), _DAYS_360)


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention,
) -> Decimal:
    """Compute the exact year fraction between ``start_date`` and ``end_date``.

    Args:
        start_date: Period start date (inclusive).
        end_date: Period end date (exclusive).
        convention: Day-count convention specification.

    Returns:
        Exact ``Decimal`` year fraction under ``DECIMAL_CONTEXT``.

    Raises:
        DayCountError: If ``end_date < start_date`` or convention is unsupported.
    """
    if end_date < start_date:
        raise DayCountError(f"end_date ({end_date}) cannot precede start_date ({start_date}).")
    if end_date == start_date:
        return ZERO

    if convention == DayCountConvention.ACT_365F:
        return DECIMAL_CONTEXT.divide(Decimal((end_date - start_date).days), _DAYS_365)
    if convention == DayCountConvention.ACT_360:
        return DECIMAL_CONTEXT.divide(Decimal((end_date - start_date).days), _DAYS_360)
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start_date, end_date)
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(start_date, end_date)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start_date, end_date)

    raise DayCountError(f"Unsupported day-count convention: {convention}")
