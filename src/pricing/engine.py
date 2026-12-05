"""Deterministic scalar bond pricing, YTM solver, risk metrics, and curve spreads."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from curves import YieldCurve
from daycount import year_fraction
from models.bond import (
    BondTermSheet,
    CashFlow,
    PricingResult,
    RiskMetrics,
    SpreadMetrics,
)
from models.enums import Frequency
from models.errors import PricingError, SolverConvergenceError
from models.numerics import (
    DECIMAL_CONTEXT,
    HUNDRED,
    ONE,
    ZERO,
    d_exp,
    d_pow,
    quantize_rate,
    to_decimal,
)
from schedule import HolidayCalendar, add_months, generate_schedule


@dataclass(frozen=True, slots=True)
class SettlementContext:
    """Precomputed Decimal cash-flow vectors relative to a settlement date."""

    term_sheet: BondTermSheet
    settlement_date: date
    future_flows: tuple[CashFlow, ...]
    accrued_interest: Decimal
    remaining_face: Decimal
    taus: tuple[Decimal, ...]
    years: tuple[Decimal, ...]
    compounding_freq: int


@dataclass(frozen=True, slots=True)
class YieldSolveDetails:
    """Yield-to-maturity solver result with convergence telemetry."""

    yield_to_maturity: Decimal
    iterations: int
    method: str


def _is_regular_cf(cf: CashFlow, term_sheet: BondTermSheet) -> bool:
    if term_sheet.frequency == Frequency.ZERO:
        return False
    step_months = 12 // int(term_sheet.frequency)
    u_start = cf.accrual_start_unadjusted
    u_end = cf.accrual_end_unadjusted
    is_eom = u_end.day in (28, 29, 30, 31) and (u_end.month == 2 or u_end.day >= 30)
    return add_months(u_end, -step_months, preserve_eom=is_eom) == u_start


def prepare_settlement(
    term_sheet: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> SettlementContext:
    """Build exact Decimal cash-flow timing and accrued interest for ``settlement_date``."""
    if settlement_date < term_sheet.issue_date:
        raise PricingError(
            f"settlement_date ({settlement_date}) cannot precede issue_date "
            f"({term_sheet.issue_date})."
        )
    schedule = generate_schedule(term_sheet, calendar=calendar)
    future_flows = tuple(cf for cf in schedule.cash_flows if cf.payment_date > settlement_date)
    if not future_flows:
        raise PricingError(
            f"Bond {term_sheet.bond_id} has matured (maturity={term_sheet.maturity_date}, "
            f"settlement_date={settlement_date})."
        )

    cf0 = future_flows[0]
    remaining_face = DECIMAL_CONTEXT.add(cf0.remaining_principal, cf0.principal_amount)
    if remaining_face <= ZERO:
        raise PricingError("Remaining principal at settlement must be positive.")

    acc_start = cf0.accrual_start if term_sheet.accrual_adjusted else cf0.accrual_start_unadjusted
    acc_end = cf0.accrual_end if term_sheet.accrual_adjusted else cf0.accrual_end_unadjusted

    if term_sheet.frequency == Frequency.ZERO or settlement_date <= acc_start:
        accrued = ZERO
    else:
        elapsed_end = min(settlement_date, acc_end)
        elapsed_alpha = year_fraction(acc_start, elapsed_end, term_sheet.day_count)
        if cf0.accrual_fraction > ZERO:
            ratio = min(DECIMAL_CONTEXT.divide(elapsed_alpha, cf0.accrual_fraction), ONE)
            accrued = quantize_rate(DECIMAL_CONTEXT.multiply(cf0.coupon_amount, ratio))
        else:
            accrued = ZERO

    f_int = term_sheet.compounding_frequency
    f_dec = Decimal(f_int)

    taus: list[Decimal] = []
    if term_sheet.frequency == Frequency.ZERO:
        rem_alpha0 = year_fraction(settlement_date, cf0.payment_date, term_sheet.day_count)
        tau0 = DECIMAL_CONTEXT.multiply(f_dec, rem_alpha0)
    else:
        target_end = acc_end if settlement_date < acc_end else cf0.payment_date
        rem_alpha0 = year_fraction(settlement_date, target_end, term_sheet.day_count)
        if _is_regular_cf(cf0, term_sheet) and cf0.accrual_fraction > ZERO:
            tau0 = DECIMAL_CONTEXT.divide(rem_alpha0, cf0.accrual_fraction)
        else:
            tau0 = DECIMAL_CONTEXT.multiply(f_dec, rem_alpha0)
    taus.append(tau0)

    for cf_k in future_flows[1:]:
        step = (
            ONE
            if _is_regular_cf(cf_k, term_sheet)
            else DECIMAL_CONTEXT.multiply(f_dec, cf_k.accrual_fraction)
        )
        taus.append(DECIMAL_CONTEXT.add(taus[-1], step))

    years = tuple(DECIMAL_CONTEXT.divide(tau, f_dec) for tau in taus)
    return SettlementContext(
        term_sheet=term_sheet,
        settlement_date=settlement_date,
        future_flows=future_flows,
        accrued_interest=accrued,
        remaining_face=remaining_face,
        taus=tuple(taus),
        years=years,
        compounding_freq=f_int,
    )


def _pv_from_yield_decimal(ctx: SettlementContext, y: Decimal) -> Decimal:
    """Compute exact Decimal dirty price = sum(CF_i * (1 + y/f)^(-tau_i))."""
    f_dec = Decimal(ctx.compounding_freq)
    base = DECIMAL_CONTEXT.add(ONE, DECIMAL_CONTEXT.divide(y, f_dec))
    if base <= ZERO:
        raise PricingError(
            f"Yield {y} yields non-positive periodic compounding factor (1 + y/f = {base})."
        )

    total_pv = ZERO
    for cf, tau in zip(ctx.future_flows, ctx.taus, strict=True):
        df = d_pow(base, -tau)
        pv_i = DECIMAL_CONTEXT.multiply(cf.total_amount, df)
        total_pv = DECIMAL_CONTEXT.add(total_pv, pv_i)
    return total_pv


def price_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    yield_to_maturity: Decimal | str | int,
    calendar: HolidayCalendar | None = None,
    *,
    _context: SettlementContext | None = None,
) -> PricingResult:
    """Price a bond deterministically from its yield-to-maturity using Decimal math."""
    y = to_decimal(yield_to_maturity)
    ctx = (
        _context
        if _context is not None
        else prepare_settlement(term_sheet, settlement_date, calendar=calendar)
    )
    dirty = _pv_from_yield_decimal(ctx, y)
    clean = DECIMAL_CONTEXT.subtract(dirty, ctx.accrued_interest)
    scale = DECIMAL_CONTEXT.divide(HUNDRED, ctx.remaining_face)
    return PricingResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        yield_to_maturity=y,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=ctx.accrued_interest,
        clean_price_pct=DECIMAL_CONTEXT.multiply(clean, scale),
        dirty_price_pct=DECIMAL_CONTEXT.multiply(dirty, scale),
        accrued_interest_pct=DECIMAL_CONTEXT.multiply(ctx.accrued_interest, scale),
        present_value_check=dirty,
    )


def _brent_root(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> tuple[float, int]:
    """Safeguarded Brent-Dekker root-finder with bisection fallback."""
    fa = fn(a)
    fb = fn(b)
    if fa == 0.0:
        return a, 0
    if fb == 0.0:
        return b, 0
    if fa * fb > 0.0:
        raise SolverConvergenceError("Root is not bracketed on [a, b].")

    c = a
    fc = fa
    d = b - a
    e = d

    for it in range(1, max_iter + 1):
        if fb * fc > 0.0:
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b, it

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            cond1 = 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q))
            if cond1:
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b += d
        else:
            b += tol1 if xm >= 0.0 else -tol1
        fb = fn(b)

    return b, max_iter


def _solve_scalar_root(
    fn: Callable[[float], float],
    dfn: Callable[[float], float],
    initial_guess: float,
    lower_domain: float,
    scale_tol: float,
) -> tuple[float, int, str]:
    """Hybrid Newton-Raphson with bracketed Brent fallback."""
    y = max(initial_guess, lower_domain + 1e-4)
    tol = 1e-13 * max(1.0, scale_tol)

    for it in range(1, 31):
        val = fn(y)
        if abs(val) <= tol:
            return y, it, "newton"
        deriv = dfn(y)
        if not math.isfinite(deriv) or abs(deriv) < 1e-18:
            break
        step = val / deriv
        cand = y - step
        if not math.isfinite(cand) or cand <= lower_domain:
            break
        y = cand
        if abs(step) <= 1e-14 * max(1.0, abs(y)):
            if abs(fn(y)) <= tol * 10.0:
                return y, it, "newton"
            break

    # Dynamic bracketing
    lo = max(lower_domain + 1e-7, min(y, initial_guess) - 0.05)
    hi = max(y, initial_guess) + 0.05
    f_lo = fn(lo)
    f_hi = fn(hi)

    for _ in range(40):
        if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi <= 0.0:
            root, b_iters = _brent_root(fn, lo, hi, tol=1e-14, max_iter=100)
            return root, b_iters, "brent"
        if not math.isfinite(f_lo) or f_lo < 0.0:
            lo = 0.5 * (lower_domain + lo)
            f_lo = fn(lo)
        else:
            hi = hi * 2.0 + 0.25
            if hi > 1000.0:
                break
            f_hi = fn(hi)

    # Full domain sweep fallback
    grid_lo = lower_domain + 1e-7
    for candidate_hi in (0.0, 0.25, 1.0, 5.0, 25.0, 100.0, 500.0):
        if candidate_hi <= grid_lo:
            continue
        fa = fn(grid_lo)
        fb = fn(candidate_hi)
        if math.isfinite(fa) and math.isfinite(fb) and fa * fb <= 0.0:
            root, b_iters = _brent_root(fn, grid_lo, candidate_hi, tol=1e-14, max_iter=100)
            return root, b_iters, "brent"

    raise SolverConvergenceError("Failed to bracket or converge root within valid domain.")


def solve_yield_with_details(
    term_sheet: BondTermSheet,
    settlement_date: date,
    price: Decimal | str | int,
    *,
    is_dirty: bool = False,
    calendar: HolidayCalendar | None = None,
    _context: SettlementContext | None = None,
) -> YieldSolveDetails:
    """Solve yield-to-maturity from clean or dirty price and return convergence stats."""
    target_input = to_decimal(price)
    ctx = (
        _context
        if _context is not None
        else prepare_settlement(term_sheet, settlement_date, calendar=calendar)
    )
    target_dirty = (
        target_input if is_dirty else DECIMAL_CONTEXT.add(target_input, ctx.accrued_interest)
    )
    if target_dirty <= ZERO:
        raise PricingError(f"Target dirty price ({target_dirty}) must be strictly positive.")

    cfs_f = [float(cf.total_amount) for cf in ctx.future_flows]
    taus_f = [float(t) for t in ctx.taus]
    f_int = ctx.compounding_freq
    target_f = float(target_dirty)

    def obj(y_val: float) -> float:
        base = 1.0 + y_val / f_int
        if base <= 0.0:
            return float("nan")
        log_b = math.log(base)
        if -max(taus_f) * log_b > 700.0:
            return float("inf")
        pv = math.fsum(cf * math.exp(-tau * log_b) for cf, tau in zip(cfs_f, taus_f, strict=True))
        return pv - target_f

    def dobj(y_val: float) -> float:
        base = 1.0 + y_val / f_int
        if base <= 0.0:
            return float("nan")
        log_b = math.log(base)
        if -(max(taus_f) + 1.0) * log_b > 700.0:
            return float("-inf")
        return math.fsum(
            -cf * (tau / f_int) * math.exp((-tau - 1.0) * log_b)
            for cf, tau in zip(cfs_f, taus_f, strict=True)
        )

    guess = float(term_sheet.effective_coupon_rate)
    if term_sheet.frequency == Frequency.ZERO and taus_f[-1] > 0.0:
        # Exact closed-form initial guess for zero-coupon bond
        total_cf = sum(cfs_f)
        if total_cf > 0.0:
            guess = f_int * ((total_cf / target_f) ** (1.0 / taus_f[-1]) - 1.0)

    max_tau = max(1.0, max(taus_f))
    safe_lower_domain = -float(f_int) * (1.0 - math.exp(-650.0 / max_tau))

    root_f, iters, method = _solve_scalar_root(
        obj,
        dobj,
        initial_guess=guess,
        lower_domain=safe_lower_domain,
        scale_tol=target_f,
    )
    y_dec = quantize_rate(to_decimal(root_f, allow_float=True))

    # 2-step Decimal Newton polish so round-trip error is minimal at 12-digit yield quantization
    f_dec = Decimal(f_int)
    for _ in range(2):
        base = DECIMAL_CONTEXT.add(ONE, DECIMAL_CONTEXT.divide(y_dec, f_dec))
        if base <= ZERO:
            break
        pv = ZERO
        dpv = ZERO
        for cf, tau in zip(ctx.future_flows, ctx.taus, strict=True):
            df = d_pow(base, -tau)
            pv = DECIMAL_CONTEXT.add(pv, DECIMAL_CONTEXT.multiply(cf.total_amount, df))
            term_d = DECIMAL_CONTEXT.multiply(
                cf.total_amount,
                DECIMAL_CONTEXT.divide(tau, f_dec),
            )
            dpv = DECIMAL_CONTEXT.subtract(
                dpv,
                DECIMAL_CONTEXT.multiply(term_d, d_pow(base, -tau - ONE)),
            )
        err = DECIMAL_CONTEXT.subtract(pv, target_dirty)
        if abs(err) <= Decimal("1e-13") * ctx.remaining_face or dpv == ZERO:
            break
        cand = quantize_rate(DECIMAL_CONTEXT.subtract(y_dec, DECIMAL_CONTEXT.divide(err, dpv)))
        if cand == y_dec:
            break
        y_dec = cand

    return YieldSolveDetails(yield_to_maturity=y_dec, iterations=iters, method=method)


def yield_from_price(
    term_sheet: BondTermSheet,
    settlement_date: date,
    price: Decimal | str | int,
    *,
    is_dirty: bool = False,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute quantized Decimal yield-to-maturity from clean (or dirty) price."""
    return solve_yield_with_details(
        term_sheet,
        settlement_date,
        price,
        is_dirty=is_dirty,
        calendar=calendar,
    ).yield_to_maturity


def risk_metrics(
    term_sheet: BondTermSheet,
    settlement_date: date,
    yield_to_maturity: Decimal | str | int,
    calendar: HolidayCalendar | None = None,
    *,
    _context: SettlementContext | None = None,
) -> RiskMetrics:
    """Compute Macaulay duration, modified duration, convexity, and DV01."""
    y = to_decimal(yield_to_maturity)
    ctx = (
        _context
        if _context is not None
        else prepare_settlement(term_sheet, settlement_date, calendar=calendar)
    )
    f_dec = Decimal(ctx.compounding_freq)
    base = DECIMAL_CONTEXT.add(ONE, DECIMAL_CONTEXT.divide(y, f_dec))
    if base <= ZERO:
        raise PricingError("Yield implies non-positive compounding factor.")

    dirty = ZERO
    weighted_t = ZERO
    conv_sum = ZERO

    for cf, tau, yr in zip(ctx.future_flows, ctx.taus, ctx.years, strict=True):
        df = d_pow(base, -tau)
        pv_i = DECIMAL_CONTEXT.multiply(cf.total_amount, df)
        dirty = DECIMAL_CONTEXT.add(dirty, pv_i)
        weighted_t = DECIMAL_CONTEXT.add(weighted_t, DECIMAL_CONTEXT.multiply(yr, pv_i))
        conv_factor = DECIMAL_CONTEXT.multiply(tau, DECIMAL_CONTEXT.add(tau, ONE))
        conv_sum = DECIMAL_CONTEXT.add(conv_sum, DECIMAL_CONTEXT.multiply(pv_i, conv_factor))

    if dirty <= ZERO:
        raise PricingError("Dirty price must be positive to compute risk metrics.")

    mac_dur = DECIMAL_CONTEXT.divide(weighted_t, dirty)
    mod_dur = DECIMAL_CONTEXT.divide(mac_dur, base)
    denom_conv = DECIMAL_CONTEXT.multiply(
        dirty,
        DECIMAL_CONTEXT.multiply(d_pow(f_dec, Decimal(2)), d_pow(base, Decimal(2))),
    )
    convexity = DECIMAL_CONTEXT.divide(conv_sum, denom_conv)

    bump = Decimal("0.0001")  # 1 bp
    pv_down = _pv_from_yield_decimal(ctx, DECIMAL_CONTEXT.subtract(y, bump))
    pv_up = _pv_from_yield_decimal(ctx, DECIMAL_CONTEXT.add(y, bump))
    dv01 = DECIMAL_CONTEXT.divide(DECIMAL_CONTEXT.subtract(pv_down, pv_up), Decimal(2))
    dv01_pct = DECIMAL_CONTEXT.multiply(dv01, DECIMAL_CONTEXT.divide(HUNDRED, ctx.remaining_face))

    return RiskMetrics(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        yield_to_maturity=y,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        dv01_pct=dv01_pct,
    )


def price_from_curve(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    *,
    z_spread: Decimal | str | int = ZERO,
    calendar: HolidayCalendar | None = None,
) -> PricingResult:
    """Price a bond against a zero curve (with optional constant continuous Z-spread)."""
    z = to_decimal(z_spread)
    ctx = prepare_settlement(term_sheet, settlement_date, calendar=calendar)

    dirty = ZERO
    for cf, yr in zip(ctx.future_flows, ctx.years, strict=True):
        r_t = curve.zero_rate(yr)
        df = d_exp(-DECIMAL_CONTEXT.multiply(DECIMAL_CONTEXT.add(r_t, z), yr))
        pv_i = DECIMAL_CONTEXT.multiply(cf.total_amount, df)
        dirty = DECIMAL_CONTEXT.add(dirty, pv_i)

    clean = DECIMAL_CONTEXT.subtract(dirty, ctx.accrued_interest)
    ytm = solve_yield_with_details(
        term_sheet,
        settlement_date,
        dirty,
        is_dirty=True,
        _context=ctx,
    ).yield_to_maturity
    scale = DECIMAL_CONTEXT.divide(HUNDRED, ctx.remaining_face)

    return PricingResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        yield_to_maturity=ytm,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=ctx.accrued_interest,
        clean_price_pct=DECIMAL_CONTEXT.multiply(clean, scale),
        dirty_price_pct=DECIMAL_CONTEXT.multiply(dirty, scale),
        accrued_interest_pct=DECIMAL_CONTEXT.multiply(ctx.accrued_interest, scale),
        present_value_check=dirty,
    )


def spreads_from_price(
    term_sheet: BondTermSheet,
    settlement_date: date,
    price: Decimal | str | int,
    curve: YieldCurve,
    *,
    is_dirty: bool = False,
    calendar: HolidayCalendar | None = None,
) -> SpreadMetrics:
    """Compute G-spread and Z-spread of a bond priced at ``price`` against ``curve``."""
    target_input = to_decimal(price)
    ctx = prepare_settlement(term_sheet, settlement_date, calendar=calendar)
    target_dirty = (
        target_input if is_dirty else DECIMAL_CONTEXT.add(target_input, ctx.accrued_interest)
    )
    if target_dirty <= ZERO:
        raise PricingError("Target dirty price must be strictly positive.")

    ytm = solve_yield_with_details(
        term_sheet,
        settlement_date,
        target_dirty,
        is_dirty=True,
        _context=ctx,
    ).yield_to_maturity

    mat_years = ctx.years[-1]
    bench_yield = curve.zero_rate(mat_years)
    g_spread = DECIMAL_CONTEXT.subtract(ytm, bench_yield)

    cfs_f = [float(cf.total_amount) for cf in ctx.future_flows]
    yrs_f = [float(yr) for yr in ctx.years]
    zeros_f = [float(curve.zero_rate(yr)) for yr in ctx.years]
    target_f = float(target_dirty)

    def z_obj(z_val: float) -> float:
        return (
            sum(
                cf * math.exp(-(r0 + z_val) * yr)
                for cf, r0, yr in zip(cfs_f, zeros_f, yrs_f, strict=True)
            )
            - target_f
        )

    def z_dobj(z_val: float) -> float:
        return sum(
            -cf * yr * math.exp(-(r0 + z_val) * yr)
            for cf, r0, yr in zip(cfs_f, zeros_f, yrs_f, strict=True)
        )

    z_root_f, _, _ = _solve_scalar_root(
        z_obj,
        z_dobj,
        initial_guess=float(g_spread),
        lower_domain=-5.0,
        scale_tol=target_f,
    )
    z_spread = quantize_rate(to_decimal(z_root_f, allow_float=True))

    return SpreadMetrics(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        yield_to_maturity=ytm,
        benchmark_yield=bench_yield,
        g_spread=g_spread,
        z_spread=z_spread,
    )
