"""Unit, edge-case, and Hypothesis invariant tests for bond pricing, YTM, and risk."""

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from curves import CurvePoint, YieldCurve
from models import (
    AmortizationType,
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
    PricingError,
    SolverConvergenceError,
)
from pricing import (
    prepare_settlement,
    price_from_curve,
    price_from_yield,
    risk_metrics,
    spreads_from_price,
    yield_from_price,
)
from pricing.engine import _brent_root, _solve_scalar_root


def _sample_bond(
    *,
    face: Decimal = Decimal("100"),
    coupon: Decimal = Decimal("0.06"),
    freq: Frequency = Frequency.SEMI_ANNUAL,
    issue: date = date(2025, 1, 15),
    maturity: date = date(2030, 1, 15),
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US,
    amort: AmortizationType = AmortizationType.BULLET,
) -> BondTermSheet:
    return BondTermSheet(
        bond_id="TEST_BOND",
        face_value=face,
        coupon_rate=coupon,
        frequency=freq,
        issue_date=issue,
        maturity_date=maturity,
        day_count=day_count,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        amortization=amort,
    )


def test_par_bond_invariant_on_coupon_date() -> None:
    for freq in (Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY):
        coupon = Decimal("0.0525")
        bond = _sample_bond(face=Decimal("100"), coupon=coupon, freq=freq)
        res = price_from_yield(bond, bond.issue_date, coupon)
        assert res.accrued_interest == Decimal("0")
        assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")
        assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-12")


def test_accrued_interest_bounds_and_coupon_date_zero() -> None:
    bond = _sample_bond(coupon=Decimal("0.08"), freq=Frequency.SEMI_ANNUAL)
    # On coupon date -> 0 accrued
    res_cpn = price_from_yield(bond, date(2025, 7, 15), Decimal("0.06"))
    assert res_cpn.accrued_interest == Decimal("0")

    # Mid-period -> 0 < accrued < semi-annual coupon (4.0)
    res_mid = price_from_yield(bond, date(2025, 10, 15), Decimal("0.06"))
    assert Decimal("0") < res_mid.accrued_interest < Decimal("4")


def test_edge_cases_zero_coupon_one_period_extreme_yields_100y_and_huge_notional() -> None:
    # Zero-coupon bond
    zcb = _sample_bond(
        coupon=Decimal("0"),
        freq=Frequency.ZERO,
        issue=date(2025, 1, 15),
        maturity=date(2035, 1, 15),
    )
    res_z = price_from_yield(zcb, date(2025, 1, 15), Decimal("0.05"))
    y_rt = yield_from_price(zcb, date(2025, 1, 15), res_z.clean_price)
    assert abs(y_rt - Decimal("0.05")) < Decimal("1e-10")

    # One period to maturity
    one_p = _sample_bond(issue=date(2025, 1, 15), maturity=date(2025, 7, 15))
    res_1p = price_from_yield(one_p, date(2025, 4, 15), Decimal("0.07"))
    p_rt = price_from_yield(
        one_p, date(2025, 4, 15), yield_from_price(one_p, date(2025, 4, 15), res_1p.clean_price)
    )
    assert abs(p_rt.clean_price - res_1p.clean_price) < Decimal("1e-8")

    # Negative yield (-50%) and extreme positive yield (+50%)
    for extreme_y in (Decimal("-0.50"), Decimal("-0.05"), Decimal("0.50")):
        res_ext = price_from_yield(one_p, date(2025, 1, 15), extreme_y)
        solved_y = yield_from_price(one_p, date(2025, 1, 15), res_ext.clean_price)
        assert abs(solved_y - extreme_y) < Decimal("1e-9")

    # Negative coupon bond
    neg_cpn = _sample_bond(coupon=Decimal("-0.01"))
    res_nc = price_from_yield(neg_cpn, date(2025, 1, 15), Decimal("0.02"))
    assert res_nc.clean_price < Decimal("100")

    # 100-year maturity
    century = _sample_bond(issue=date(2025, 1, 15), maturity=date(2125, 1, 15))
    res_100 = price_from_yield(century, date(2025, 1, 15), Decimal("0.055"))
    y_100 = yield_from_price(century, date(2025, 1, 15), res_100.clean_price)
    assert abs(y_100 - Decimal("0.055")) < Decimal("1e-9")

    # Huge notional (1 trillion) - check no float drift in PV parity
    huge = _sample_bond(face=Decimal("1000000000000"))
    res_huge = price_from_yield(huge, date(2025, 4, 15), Decimal("0.055"))
    assert res_huge.dirty_price == res_huge.present_value_check
    y_huge = yield_from_price(huge, date(2025, 4, 15), res_huge.clean_price)
    p_huge = price_from_yield(huge, date(2025, 4, 15), y_huge)
    assert abs(p_huge.clean_price - res_huge.clean_price) / huge.face_value < Decimal("1e-10")


def test_invalid_pricing_inputs_raise_explicit_errors() -> None:
    bond = _sample_bond()
    with pytest.raises(PricingError):
        price_from_yield(bond, date(2024, 12, 31), Decimal("0.05"))
    with pytest.raises(PricingError):
        price_from_yield(bond, bond.maturity_date, Decimal("0.05"))
    with pytest.raises(PricingError):
        price_from_yield(bond, bond.issue_date, Decimal("-2.0"))
    with pytest.raises(PricingError):
        yield_from_price(bond, bond.issue_date, Decimal("-10"))


def test_g_spread_and_z_spread_round_trip() -> None:
    curve = YieldCurve(
        [
            CurvePoint(Decimal("1"), Decimal("0.04")),
            CurvePoint(Decimal("5"), Decimal("0.048")),
            CurvePoint(Decimal("10"), Decimal("0.052")),
        ],
        interpolation=InterpolationMethod.LINEAR,
    )
    bond = _sample_bond(coupon=Decimal("0.06"), maturity=date(2032, 1, 15))
    z_in = Decimal("0.0125")
    priced = price_from_curve(bond, bond.issue_date, curve, z_spread=z_in)
    spreads = spreads_from_price(bond, bond.issue_date, priced.clean_price, curve)
    assert abs(spreads.z_spread - z_in) < Decimal("1e-9")
    assert spreads.g_spread == spreads.yield_to_maturity - spreads.benchmark_yield


@settings(max_examples=60, deadline=None)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    yield_bps=st.integers(min_value=-400, max_value=1800),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    settle_offset=st.integers(min_value=0, max_value=1400),
    amort=st.sampled_from([AmortizationType.BULLET, AmortizationType.LINEAR]),
    day_count=st.sampled_from([DayCountConvention.THIRTY_360_US, DayCountConvention.ACT_365F]),
)
def test_pricing_invariants_property(
    coupon_bps: int,
    yield_bps: int,
    freq: Frequency,
    settle_offset: int,
    amort: AmortizationType,
    day_count: DayCountConvention,
) -> None:
    issue = date(2025, 1, 15)
    maturity = date(2030, 1, 15)
    settle = issue + timedelta(days=settle_offset)
    coupon = Decimal(coupon_bps) / Decimal(10000)
    ytm = Decimal(yield_bps) / Decimal(10000)

    bond = _sample_bond(
        face=Decimal("100"),
        coupon=coupon,
        freq=freq,
        issue=issue,
        maturity=maturity,
        day_count=day_count,
        amort=amort,
    )
    ctx = prepare_settlement(bond, settle)
    res = price_from_yield(bond, settle, ytm, _context=ctx)

    # 1. Exact Decimal PV parity: dirty_price == sum(CF_i * DF_i)
    assert res.dirty_price == res.present_value_check
    assert res.clean_price + res.accrued_interest == res.dirty_price

    # 2. Accrued interest bounds
    next_coupon = ctx.future_flows[0].coupon_amount
    assert Decimal("0") <= res.accrued_interest <= next_coupon

    # 3. Round-trip parity Price(yield(price)) == price within 1e-8
    solved_y = yield_from_price(bond, settle, res.clean_price)
    res_rt = price_from_yield(bond, settle, solved_y, _context=ctx)
    assert abs(res_rt.clean_price - res.clean_price) < Decimal("1e-8")

    # 4. Strict price-yield monotonicity + positive duration + non-negative convexity
    res_higher = price_from_yield(bond, settle, ytm + Decimal("0.001"), _context=ctx)
    assert res_higher.dirty_price < res.dirty_price

    risk = risk_metrics(bond, settle, ytm, _context=ctx)
    assert risk.macaulay_duration > Decimal("0")
    assert risk.modified_duration > Decimal("0")
    assert risk.convexity >= Decimal("0")
    assert risk.dv01 > Decimal("0")


def test_brent_fallback_and_solver_non_convergence() -> None:
    # Force Brent fallback on a steep non-linear function where Newton overshoots domain
    root, iters, method = _solve_scalar_root(
        fn=lambda x: (1.0 + x) ** (-20) - 0.5,
        dfn=lambda x: -20.0 * (1.0 + x) ** (-21),
        initial_guess=10.0,  # far out in flat tail where Newton steps below -1
        lower_domain=-1.0,
        scale_tol=1.0,
    )
    assert method == "brent"
    assert iters > 0
    assert abs((1.0 + root) ** (-20) - 0.5) < 1e-12

    # Direct Brent check + unbracketed error
    r2, _ = _brent_root(lambda x: x**3 - 2.0, 1.0, 2.0)
    assert abs(r2 - 2.0 ** (1.0 / 3.0)) < 1e-12
    with pytest.raises(SolverConvergenceError):
        _brent_root(lambda x: x**2 + 1.0, -1.0, 1.0)

    # Impossible price exceeding domain / non-convergence
    with pytest.raises(SolverConvergenceError):
        _solve_scalar_root(
            fn=lambda x: 1.0,
            dfn=lambda x: 0.0,
            initial_guess=0.05,
            lower_domain=-1.0,
            scale_tol=1.0,
        )


def test_holiday_adjusted_maturity_and_stub_pricing() -> None:
    # Maturity falls on Saturday 2027-01-16 -> adjusted to Mon 2027-01-18 (or Tue 19 if MLK)
    bond = BondTermSheet(
        bond_id="HOL_MAT",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2025, 3, 10),
        maturity_date=date(2027, 1, 16),
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        calendar_id="US_SIFMA",
    )
    # Settle between unadjusted maturity (Sat Jan 16) and adjusted payment date (Tue Jan 19)
    res = price_from_yield(bond, date(2027, 1, 17), Decimal("0.05"))
    assert res.dirty_price > Decimal("0")
    y_rt = yield_from_price(bond, date(2027, 1, 17), res.clean_price)
    assert abs(y_rt - Decimal("0.05")) < Decimal("1e-8")


def test_long_maturity_negative_yield_no_overflow() -> None:
    bond = _sample_bond(
        freq=Frequency.QUARTERLY,
        issue=date(2024, 1, 15),
        maturity=date(2054, 1, 15),
    )
    settle = date(2024, 6, 1)
    for y in (Decimal("-0.20"), Decimal("-0.45")):
        res = price_from_yield(bond, settle, y)
        y_rt = yield_from_price(bond, settle, res.clean_price)
        assert abs(y_rt - y) < Decimal("1e-8")
