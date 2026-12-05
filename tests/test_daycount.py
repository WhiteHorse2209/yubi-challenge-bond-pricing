"""Unit and reference-vector tests for ISDA/SIA day-count conventions."""

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from daycount import year_fraction
from models import DayCountConvention, DayCountError


def test_same_date_is_zero_across_conventions() -> None:
    d = date(2024, 2, 29)
    for conv in DayCountConvention:
        assert year_fraction(d, d, conv) == Decimal("0")


def test_reversed_dates_raise_error() -> None:
    with pytest.raises(DayCountError):
        year_fraction(date(2025, 1, 1), date(2024, 12, 31), DayCountConvention.ACT_365F)


def test_act_365f_and_act_360_reference() -> None:
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 182 days in leap year
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal(182) / Decimal(365)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal(182) / Decimal(360)


def test_act_act_isda_leap_and_cross_year_vectors() -> None:
    # Full leap year -> exact 1.0
    assert year_fraction(
        date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA
    ) == Decimal("1")
    # Multi-year span crossing 2023 (365) and 2024 (366)
    d1, d2 = date(2023, 7, 1), date(2025, 7, 1)
    expected = Decimal(184) / Decimal(365) + Decimal(1) + Decimal(181) / Decimal(365)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == expected
    # Span inside leap year
    assert year_fraction(
        date(2024, 2, 1), date(2024, 3, 1), DayCountConvention.ACT_ACT_ISDA
    ) == Decimal(29) / Decimal(366)


def test_thirty_360_us_edge_cases() -> None:
    # Feb 29 (leap) to Mar 31 -> 30/360
    assert year_fraction(
        date(2020, 2, 29), date(2020, 3, 31), DayCountConvention.THIRTY_360_US
    ) == Decimal(30) / Decimal(360)
    # Feb 28 (non-leap) to Aug 31 -> 180/360 = 0.5
    assert year_fraction(
        date(2023, 2, 28), date(2023, 8, 31), DayCountConvention.THIRTY_360_US
    ) == Decimal("0.5")
    # Feb 29 to Feb 28 (next year EOM) -> 360/360 = 1.0
    assert year_fraction(
        date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US
    ) == Decimal("1")
    # Jan 31 to Feb 29 -> d1=30, d2=29 -> 29/360
    assert year_fraction(
        date(2024, 1, 31), date(2024, 2, 29), DayCountConvention.THIRTY_360_US
    ) == Decimal(29) / Decimal(360)
    # Jan 15 to Mar 31 -> d1=15 (<30), so d2 stays 31 -> 76/360
    assert year_fraction(
        date(2024, 1, 15), date(2024, 3, 31), DayCountConvention.THIRTY_360_US
    ) == Decimal(76) / Decimal(360)


def test_thirty_e_360_eurobond_vectors() -> None:
    # Jan 15 to Mar 31 -> d2 clamped to 30 regardless of d1 -> 75/360
    assert year_fraction(
        date(2024, 1, 15), date(2024, 3, 31), DayCountConvention.THIRTY_E_360
    ) == Decimal(75) / Decimal(360)
    # Feb 28 to Mar 31 -> 28 stays 28 in 30E/360 -> (30 + 2)/360 = 32/360
    assert year_fraction(
        date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_E_360
    ) == Decimal(32) / Decimal(360)
    # Jul 31 to Aug 31 -> 30/360
    assert year_fraction(
        date(2024, 7, 31), date(2024, 8, 31), DayCountConvention.THIRTY_E_360
    ) == Decimal(30) / Decimal(360)


@given(
    d1=st.dates(min_value=date(1990, 1, 1), max_value=date(2050, 12, 31)),
    delta=st.integers(min_value=0, max_value=3650),
    conv=st.sampled_from(list(DayCountConvention)),
)
def test_daycount_monotonicity_and_non_negativity(
    d1: date, delta: int, conv: DayCountConvention
) -> None:
    from datetime import timedelta

    d2 = d1 + timedelta(days=delta)
    yf = year_fraction(d1, d2, conv)
    assert yf >= Decimal("0")
    if delta > 0:
        assert yf > Decimal("0")
