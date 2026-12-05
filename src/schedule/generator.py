"""Deterministic backward-from-maturity cash-flow schedule generator."""

import calendar as pycal
from datetime import date
from decimal import Decimal
from functools import lru_cache

from daycount import year_fraction
from models.bond import BondSchedule, BondTermSheet, CashFlow
from models.enums import (
    AmortizationType,
    BusinessDayConvention,
    Frequency,
    StubType,
)
from models.errors import ScheduleError
from models.numerics import DECIMAL_CONTEXT, ONE, ZERO
from schedule.calendars import (
    HolidayCalendar,
    StaticHolidayCalendar,
    TargetCalendar,
    USSifmaCalendar,
    WeekendOnlyCalendar,
    get_calendar,
)


def _is_month_end(d: date) -> bool:
    return d.day == pycal.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, *, preserve_eom: bool = False) -> date:
    """Shift ``d`` by ``months`` (positive or negative), clamping to valid month days."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    if year < 1:
        raise ScheduleError(f"Date arithmetic underflowed year < 1 from {d} by {months} months.")
    last_day = pycal.monthrange(year, month)[1]
    day = last_day if (preserve_eom and _is_month_end(d)) else min(d.day, last_day)
    return date(year, month, day)


def _build_unadjusted_dates(term_sheet: BondTermSheet) -> list[tuple[date, bool]]:
    """Build ordered (date, is_regular_boundary) boundary points from issue to maturity.

    Returns dates strictly increasing starting at ``issue_date`` and ending at
    ``maturity_date``. Each internal period ``(d_k, d_{k+1})`` is regular if it
    spans exactly one full coupon step (or both endpoints align on the regular roll).
    """
    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date
    freq = term_sheet.frequency

    if freq == Frequency.ZERO:
        return [(issue, False), (maturity, False)]

    step_months = 12 // int(freq)
    stub = term_sheet.stub_type

    if stub in (StubType.SHORT_LAST, StubType.LONG_LAST):
        anchor_start = term_sheet.first_coupon_date or issue
        preserve_eom = _is_month_end(anchor_start)
        dates: list[date] = [issue]
        if term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date > issue:
            dates.append(term_sheet.first_coupon_date)
        k = 1
        while True:
            nxt = add_months(anchor_start, k * step_months, preserve_eom=preserve_eom)
            if term_sheet.penultimate_coupon_date is not None:
                if nxt >= term_sheet.penultimate_coupon_date:
                    break
            elif nxt >= maturity:
                break
            dates.append(nxt)
            k += 1
        if term_sheet.penultimate_coupon_date is not None:
            if dates[-1] < term_sheet.penultimate_coupon_date:
                dates.append(term_sheet.penultimate_coupon_date)
        elif (
            stub == StubType.LONG_LAST
            and len(dates) >= 2
            and dates[-1] < maturity
            and add_months(dates[-1], step_months, preserve_eom=preserve_eom) != maturity
        ):
            # Merge final short tail with previous regular period if penultimate wasn't explicit.
            dates.pop()
        dates.append(maturity)
        return [(dt, True) for dt in dates]

    # Default: backward-from-maturity roll (NONE, SHORT_FIRST, LONG_FIRST)
    preserve_eom = _is_month_end(maturity)
    anchor_end = term_sheet.penultimate_coupon_date or maturity
    rev_dates: list[date] = [maturity]
    if (
        term_sheet.penultimate_coupon_date is not None
        and term_sheet.penultimate_coupon_date < maturity
    ):
        rev_dates.append(term_sheet.penultimate_coupon_date)

    lower_bound = term_sheet.first_coupon_date or issue
    k = 1
    while True:
        prev = add_months(anchor_end, -k * step_months, preserve_eom=preserve_eom)
        if prev <= lower_bound:
            break
        rev_dates.append(prev)
        k += 1

    if term_sheet.first_coupon_date is not None:
        if term_sheet.first_coupon_date < rev_dates[-1]:
            rev_dates.append(term_sheet.first_coupon_date)
        rev_dates.append(issue)
    else:
        exact_hit = add_months(anchor_end, -k * step_months, preserve_eom=preserve_eom) == issue
        if exact_hit:
            rev_dates.append(issue)
        else:
            if stub == StubType.LONG_FIRST and len(rev_dates) >= 2:
                rev_dates.pop()
            rev_dates.append(issue)

    rev_dates.reverse()
    return [(dt, True) for dt in rev_dates]


def _is_regular_period(
    start: date,
    end: date,
    step_months: int,
) -> bool:
    """Check whether ``(start, end)`` is a full regular coupon interval."""
    preserve_eom = _is_month_end(end)
    return add_months(end, -step_months, preserve_eom=preserve_eom) == start


def _compute_principal_schedule(
    term_sheet: BondTermSheet,
    payment_dates: list[date],
    unadjusted_ends: list[date],
) -> list[Decimal]:
    n = len(payment_dates)
    if term_sheet.amortization == AmortizationType.BULLET:
        principals = [ZERO] * n
        principals[-1] = term_sheet.face_value
        return principals

    if term_sheet.amortization == AmortizationType.LINEAR:
        per_period = DECIMAL_CONTEXT.divide(term_sheet.face_value, Decimal(n))
        # Quantize each step cleanly to 8 decimals and absorb residual in final redemption
        quant_step = per_period.quantize(Decimal("0.00000001"))
        principals = [quant_step] * n
        prior_sum = quant_step * Decimal(n - 1)
        principals[-1] = term_sheet.face_value - prior_sum
        return principals

    # CUSTOM amortization: match each step to payment_date or unadjusted_end
    principals = [ZERO] * n
    remaining_map = dict(term_sheet.custom_amortization)
    for idx, (pay_dt, unadj_end) in enumerate(zip(payment_dates, unadjusted_ends, strict=True)):
        if unadj_end in remaining_map:
            principals[idx] = remaining_map.pop(unadj_end)
        elif pay_dt in remaining_map:
            principals[idx] = remaining_map.pop(pay_dt)
    if remaining_map:
        unmatched = sorted(remaining_map.keys())
        raise ScheduleError(
            f"Custom amortization dates {unmatched} do not align with schedule payment dates."
        )
    return principals


def _build_schedule_impl(term_sheet: BondTermSheet, cal: HolidayCalendar) -> BondSchedule:
    boundaries = _build_unadjusted_dates(term_sheet)
    unadj_dates = [b[0] for b in boundaries]

    if len(unadj_dates) < 2:
        raise ScheduleError("Schedule must contain at least one cash-flow period.")

    bdc = term_sheet.business_day_convention
    adj_dates = [
        unadj_dates[0]
        if bdc == BusinessDayConvention.UNADJUSTED
        else cal.adjust(unadj_dates[0], bdc)
    ]
    for dt in unadj_dates[1:]:
        adj = dt if bdc == BusinessDayConvention.UNADJUSTED else cal.adjust(dt, bdc)
        if adj <= adj_dates[-1]:
            raise ScheduleError(
                f"Adjusted payment dates are not strictly increasing around {dt} -> {adj}."
            )
        adj_dates.append(adj)

    n_periods = len(unadj_dates) - 1
    payment_dates = adj_dates[1:]
    unadj_ends = unadj_dates[1:]
    principals = _compute_principal_schedule(term_sheet, payment_dates, unadj_ends)

    eff_rate = term_sheet.effective_coupon_rate
    step_months = 0 if term_sheet.frequency == Frequency.ZERO else 12 // int(term_sheet.frequency)
    flows: list[CashFlow] = []
    remaining = term_sheet.face_value

    for idx in range(n_periods):
        u_start = unadj_dates[idx]
        u_end = unadj_dates[idx + 1]
        a_start = adj_dates[idx]
        a_end = adj_dates[idx + 1]

        acc_start = a_start if term_sheet.accrual_adjusted else u_start
        acc_end = a_end if term_sheet.accrual_adjusted else u_end

        if term_sheet.frequency == Frequency.ZERO:
            alpha = ZERO
            coupon_amt = ZERO
        else:
            if (
                not term_sheet.accrual_adjusted
                and term_sheet.is_par_coupon_periodic
                and _is_regular_period(u_start, u_end, step_months)
            ):
                alpha = DECIMAL_CONTEXT.divide(ONE, Decimal(int(term_sheet.frequency)))
            else:
                alpha = year_fraction(acc_start, acc_end, term_sheet.day_count)
            coupon_amt = DECIMAL_CONTEXT.multiply(
                DECIMAL_CONTEXT.multiply(remaining, eff_rate), alpha
            )

        prin_amt = principals[idx]
        total_amt = DECIMAL_CONTEXT.add(coupon_amt, prin_amt)
        next_remaining = DECIMAL_CONTEXT.subtract(remaining, prin_amt)

        flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start_unadjusted=u_start,
                accrual_end_unadjusted=u_end,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=a_end,
                accrual_fraction=alpha,
                coupon_rate=eff_rate,
                coupon_amount=coupon_amt,
                principal_amount=prin_amt,
                total_amount=total_amt,
                remaining_principal=next_remaining,
            )
        )
        remaining = next_remaining

    return BondSchedule(bond_id=term_sheet.bond_id, cash_flows=tuple(flows))


@lru_cache(maxsize=4096)
def _generate_schedule_cached(
    term_sheet: BondTermSheet,
    cal: WeekendOnlyCalendar | USSifmaCalendar | TargetCalendar | StaticHolidayCalendar,
) -> BondSchedule:
    return _build_schedule_impl(term_sheet, cal)


def generate_schedule(
    term_sheet: BondTermSheet,
    calendar: HolidayCalendar | None = None,
) -> BondSchedule:
    """Generate a deterministic cash-flow schedule for ``term_sheet``.

    Built-in and static hashable calendars use a thread-safe bounded LRU cache.
    """
    cal = calendar if calendar is not None else get_calendar(term_sheet.calendar_id)
    if isinstance(
        cal,
        (WeekendOnlyCalendar, USSifmaCalendar, TargetCalendar, StaticHolidayCalendar),
    ):
        return _generate_schedule_cached(term_sheet, cal)
    return _build_schedule_impl(term_sheet, cal)


def schedule_cache_info() -> dict[str, int]:
    """Return schedule LRU cache hits, misses, and current size."""
    info = _generate_schedule_cached.cache_info()
    return {
        "hits": info.hits,
        "misses": info.misses,
        "maxsize": info.maxsize or 0,
        "currsize": info.currsize,
    }


def clear_schedule_cache() -> None:
    """Clear the schedule LRU cache (useful for benchmarks)."""
    _generate_schedule_cached.cache_clear()
