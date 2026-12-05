"""Unit, edge-case, and property tests for calendars and schedule generation."""

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from models import (
    AmortizationType,
    BondStructure,
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    ScheduleError,
    StubType,
    ValidationError,
)
from schedule import (
    StaticHolidayCalendar,
    TargetCalendar,
    USSifmaCalendar,
    WeekendOnlyCalendar,
    clear_schedule_cache,
    generate_schedule,
    get_calendar,
    schedule_cache_info,
)


def test_validation_rejects_bad_dates_and_amounts() -> None:
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="BAD_DATES",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 1),
        )

    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="MAT_BEFORE_ISSUE",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2025, 1, 1),
        )

    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="ZERO_WITH_COUPON",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ZERO,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2028, 1, 1),
        )


def test_business_day_adjustments_and_holiday_cluster() -> None:
    # 5-day holiday cluster from Mon Jul 1 to Fri Jul 5, 2024
    cluster = frozenset(date(2024, 7, d) for d in range(1, 6))
    cal = StaticHolidayCalendar(name="CLUSTER", holidays=cluster)
    # Jun 29 (Sat) following -> skips Sun Jun 30 + Mon..Fri cluster -> Mon Jul 8
    assert cal.adjust(date(2024, 6, 29), BusinessDayConvention.FOLLOWING) == date(2024, 7, 8)
    # Modified Following rolls across month boundary Jun -> Jul, so falls back to Fri Jun 28
    assert cal.adjust(date(2024, 6, 29), BusinessDayConvention.MODIFIED_FOLLOWING) == date(
        2024, 6, 28
    )
    assert cal.adjust(date(2024, 7, 3), BusinessDayConvention.PRECEDING) == date(2024, 6, 28)


def test_feb29_and_month_end_backward_roll() -> None:
    bond = BondTermSheet(
        bond_id="FEB29_EOM",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(bond)
    ends = [cf.accrual_end_unadjusted for cf in sched.cash_flows]
    assert ends == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    ]
    assert all(cf.accrual_fraction == Decimal("0.5") for cf in sched.cash_flows)


def test_stub_periods_short_and_long() -> None:
    short_first = BondTermSheet(
        bond_id="SHORT_FIRST",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 3, 15),
        maturity_date=date(2025, 6, 15),
        stub_type=StubType.SHORT_FIRST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sf_sched = generate_schedule(short_first)
    assert [
        (cf.accrual_start_unadjusted, cf.accrual_end_unadjusted) for cf in sf_sched.cash_flows
    ] == [
        (date(2024, 3, 15), date(2024, 6, 15)),
        (date(2024, 6, 15), date(2024, 12, 15)),
        (date(2024, 12, 15), date(2025, 6, 15)),
    ]

    long_first = BondTermSheet(
        bond_id="LONG_FIRST",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 3, 15),
        maturity_date=date(2025, 6, 15),
        stub_type=StubType.LONG_FIRST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    lf_sched = generate_schedule(long_first)
    assert [
        (cf.accrual_start_unadjusted, cf.accrual_end_unadjusted) for cf in lf_sched.cash_flows
    ] == [
        (date(2024, 3, 15), date(2024, 12, 15)),
        (date(2024, 12, 15), date(2025, 6, 15)),
    ]

    short_last = BondTermSheet(
        bond_id="SHORT_LAST",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 4, 15),
        stub_type=StubType.SHORT_LAST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sl_sched = generate_schedule(short_last)
    assert [
        (cf.accrual_start_unadjusted, cf.accrual_end_unadjusted) for cf in sl_sched.cash_flows
    ] == [
        (date(2024, 1, 15), date(2024, 7, 15)),
        (date(2024, 7, 15), date(2025, 1, 15)),
        (date(2025, 1, 15), date(2025, 4, 15)),
    ]


def test_amortizing_and_floating_rate_schedules() -> None:
    amort = BondTermSheet(
        bond_id="AMORT_LINEAR",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.QUARTERLY,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 1, 15),
        amortization=AmortizationType.LINEAR,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(amort)
    assert len(sched.cash_flows) == 4
    assert sum(cf.principal_amount for cf in sched.cash_flows) == Decimal("1000")
    assert sched.cash_flows[0].coupon_amount == Decimal("20")
    assert sched.cash_flows[1].coupon_amount == Decimal("15")
    assert sched.cash_flows[-1].remaining_principal == Decimal("0")

    frn = BondTermSheet(
        bond_id="FRN_TEST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=Frequency.QUARTERLY,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 1, 15),
        structure=BondStructure.FLOATING,
        reference_rate=Decimal("0.045"),
        spread=Decimal("0.015"),
        day_count=DayCountConvention.ACT_360,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    frn_sched = generate_schedule(frn)
    assert all(cf.coupon_rate == Decimal("0.060") for cf in frn_sched.cash_flows)


def test_schedule_cache_hits_and_builtin_calendars() -> None:
    clear_schedule_cache()
    bond = BondTermSheet(
        bond_id="CACHE_TEST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        calendar_id="US_SIFMA",
    )
    s1 = generate_schedule(bond)
    s2 = generate_schedule(bond)
    assert s1 is s2
    assert schedule_cache_info()["hits"] >= 1
    assert isinstance(get_calendar("WEEKEND"), WeekendOnlyCalendar)
    assert isinstance(get_calendar("US_SIFMA"), USSifmaCalendar)
    assert isinstance(get_calendar("TARGET"), TargetCalendar)
    with pytest.raises(ScheduleError):
        get_calendar("NON_EXISTENT")


@given(
    freq=st.sampled_from(
        [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    ),
    years=st.integers(min_value=1, max_value=15),
    amort=st.sampled_from([AmortizationType.BULLET, AmortizationType.LINEAR]),
)
def test_schedule_invariants_property(freq: Frequency, years: int, amort: AmortizationType) -> None:
    issue = date(2025, 3, 17)  # Monday
    maturity = date(2025 + years, 3, 17)
    cal = USSifmaCalendar()
    # Pick business-day maturity
    maturity = cal.adjust(maturity, BusinessDayConvention.MODIFIED_FOLLOWING)
    bond = BondTermSheet(
        bond_id="PROP_BOND",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.0525"),
        frequency=freq,
        issue_date=issue,
        maturity_date=maturity,
        calendar_id="US_SIFMA",
        amortization=amort,
    )
    sched = generate_schedule(bond)
    pay_dates = [cf.payment_date for cf in sched.cash_flows]
    assert pay_dates == sorted(pay_dates)
    assert len(set(pay_dates)) == len(pay_dates)
    assert all(cal.is_business_day(d) for d in pay_dates)
    assert sched.cash_flows[-1].payment_date == maturity
    assert sum(cf.principal_amount for cf in sched.cash_flows) == bond.face_value
    assert sched.cash_flows[-1].remaining_principal == Decimal("0")
    assert timedelta(days=0) <= (pay_dates[-1] - pay_dates[0])


def test_long_last_first_penultimate_and_custom_amortization() -> None:
    long_last = BondTermSheet(
        bond_id="LONG_LAST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 4, 15),
        stub_type=StubType.LONG_LAST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    ll_sched = generate_schedule(long_last)
    assert [
        (cf.accrual_start_unadjusted, cf.accrual_end_unadjusted) for cf in ll_sched.cash_flows
    ] == [
        (date(2024, 1, 15), date(2024, 7, 15)),
        (date(2024, 7, 15), date(2025, 4, 15)),
    ]

    explicit = BondTermSheet(
        bond_id="EXPLICIT_STUBS",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 2, 1),
        maturity_date=date(2025, 8, 1),
        first_coupon_date=date(2024, 5, 1),
        penultimate_coupon_date=date(2025, 5, 1),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    ex_sched = generate_schedule(explicit)
    assert ex_sched.cash_flows[0].accrual_end_unadjusted == date(2024, 5, 1)
    assert ex_sched.cash_flows[-2].accrual_end_unadjusted == date(2025, 5, 1)

    custom = BondTermSheet(
        bond_id="CUSTOM_AMORT",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.ANNUAL,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        amortization=AmortizationType.CUSTOM,
        custom_amortization=(
            (date(2026, 1, 15), Decimal("40")),
            (date(2027, 1, 15), Decimal("60")),
        ),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        accrual_adjusted=True,
    )
    c_sched = generate_schedule(custom)
    assert [cf.principal_amount for cf in c_sched.cash_flows] == [Decimal("40"), Decimal("60")]

    bad_custom = BondTermSheet(
        bond_id="BAD_CUSTOM_DATE",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.ANNUAL,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        amortization=AmortizationType.CUSTOM,
        custom_amortization=(
            (date(2026, 2, 15), Decimal("40")),
            (date(2027, 1, 15), Decimal("60")),
        ),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    with pytest.raises(ScheduleError):
        generate_schedule(bad_custom)
