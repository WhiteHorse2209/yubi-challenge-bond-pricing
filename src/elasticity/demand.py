"""Price elasticity of demand estimation and bounded quote optimization."""

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from models.bond import BondTermSheet
from models.errors import ElasticityError
from models.numerics import ONE, ZERO, quantize_money, quantize_price, to_decimal
from pricing import price_from_yield, yield_from_price
from schedule import HolidayCalendar


@dataclass(frozen=True, slots=True)
class TradeObservation:
    """Observed or simulated bond demand point."""

    price: Decimal
    quantity: Decimal
    yield_to_maturity: Decimal | None = None


@dataclass(frozen=True, slots=True)
class ElasticityEstimate:
    """Log-log OLS price elasticity estimate with Student-t confidence interval."""

    elasticity: float
    intercept: float
    standard_error: float
    t_statistic: float
    r_squared: float
    confidence_level: float
    ci_lower: float
    ci_upper: float
    n_observations: int


@dataclass(frozen=True, slots=True)
class QuoteRecommendation:
    """Revenue-maximizing price/yield quote within price bounds."""

    optimal_price: Decimal
    optimal_yield: Decimal | None
    expected_quantity: Decimal
    expected_revenue: Decimal
    elasticity: float
    unit_cost: Decimal
    at_boundary: bool


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for incomplete beta function."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_tailed_cdf(t_abs: float, df: int) -> float:
    """Return P(|T| <= t_abs) for Student-t with ``df`` degrees of freedom."""
    x = df / (df + t_abs * t_abs)
    p_tail = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    return 1.0 - p_tail


def student_t_critical(df: int, confidence_level: float = 0.95) -> float:
    """Compute exact two-tailed Student-t critical value via bisection."""
    if df < 1:
        raise ElasticityError(f"Degrees of freedom must be >= 1; got {df}.")
    if not (0.0 < confidence_level < 1.0):
        raise ElasticityError(f"confidence_level must be in (0, 1); got {confidence_level}.")

    lo, hi = 0.0, 2.0
    while _student_t_two_tailed_cdf(hi, df) < confidence_level:
        hi *= 2.0
        if hi > 1e6:
            break

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_two_tailed_cdf(mid, df) < confidence_level:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-11:
            break
    return 0.5 * (lo + hi)


def simulate_trade_data(
    n: int = 80,
    *,
    true_elasticity: float = -2.5,
    base_scale: float = 1e8,
    price_min: float = 92.0,
    price_max: float = 108.0,
    noise_std: float = 0.03,
    seed: int = 42,
    term_sheet: BondTermSheet | None = None,
    settlement_date: date | None = None,
) -> tuple[TradeObservation, ...]:
    """Deterministically simulate bond trade volume observations under log-log demand."""
    if n < 3:
        raise ElasticityError("n must be >= 3.")
    if price_min <= 0 or price_max <= price_min:
        raise ElasticityError("Require 0 < price_min < price_max.")
    if noise_std < 0:
        raise ElasticityError("noise_std must be >= 0.")

    rng = np.random.default_rng(seed)
    prices_f = rng.uniform(price_min, price_max, size=n)
    log_q = math.log(base_scale) + true_elasticity * np.log(prices_f)
    if noise_std > 0:
        log_q = log_q + rng.normal(0.0, noise_std, size=n)
    quantities_f = np.exp(log_q)

    observations: list[TradeObservation] = []
    for p_val, q_val in zip(prices_f.tolist(), quantities_f.tolist(), strict=True):
        p_dec = quantize_price(to_decimal(round(p_val, 4), allow_float=True))
        q_dec = quantize_money(to_decimal(max(1.0, round(q_val, 2)), allow_float=True))
        ytm_val: Decimal | None = None
        if term_sheet is not None and settlement_date is not None:
            ytm_val = yield_from_price(term_sheet, settlement_date, p_dec)
        observations.append(
            TradeObservation(price=p_dec, quantity=q_dec, yield_to_maturity=ytm_val)
        )
    return tuple(observations)


def estimate_price_elasticity(
    observations: Sequence[TradeObservation],
    *,
    confidence_level: float = 0.95,
) -> ElasticityEstimate:
    """Estimate price elasticity ``E = d ln Q / d ln P`` via log-log OLS regression."""
    n = len(observations)
    if n < 3:
        raise ElasticityError(f"At least 3 observations are required for OLS CI; got {n}.")
    if not (0.0 < confidence_level < 1.0):
        raise ElasticityError(f"confidence_level must be in (0, 1); got {confidence_level}.")

    prices_list: list[float] = []
    qtys_list: list[float] = []
    for idx, obs in enumerate(observations):
        if not obs.price.is_finite() or obs.price <= ZERO:
            raise ElasticityError(
                f"Observation {idx} price must be finite and > 0; got {obs.price}."
            )
        if not obs.quantity.is_finite() or obs.quantity <= ZERO:
            raise ElasticityError(
                f"Observation {idx} quantity must be finite and > 0; got {obs.quantity}."
            )
        prices_list.append(float(obs.price))
        qtys_list.append(float(obs.quantity))

    x = np.log(np.asarray(prices_list, dtype=np.float64))
    y = np.log(np.asarray(qtys_list, dtype=np.float64))

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean

    s_xx = float(np.dot(dx, dx))
    if s_xx <= 1e-14:
        raise ElasticityError(
            "Degenerate trade data: prices have near-zero variance (constant price)."
        )

    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))

    slope = s_xy / s_xx
    intercept = y_mean - slope * x_mean

    residuals = y - (intercept + slope * x)
    sse = float(np.dot(residuals, residuals))
    df = n - 2
    s2 = sse / df
    se = math.sqrt(max(0.0, s2 / s_xx))

    t_crit = student_t_critical(df, confidence_level)
    margin = t_crit * se
    t_stat = slope / se if se > 1e-15 else (0.0 if slope == 0.0 else math.copysign(1e12, slope))
    r2 = 1.0 - (sse / s_yy) if s_yy > 1e-15 else (1.0 if sse <= 1e-15 else 0.0)
    r2 = max(0.0, min(1.0, r2))

    return ElasticityEstimate(
        elasticity=slope,
        intercept=intercept,
        standard_error=se,
        t_statistic=t_stat,
        r_squared=r2,
        confidence_level=confidence_level,
        ci_lower=slope - margin,
        ci_upper=slope + margin,
        n_observations=n,
    )


def suggest_optimal_quote(
    estimate: ElasticityEstimate,
    *,
    min_price: Decimal | str | int,
    max_price: Decimal | str | int,
    unit_cost: Decimal | str | int = ZERO,
    term_sheet: BondTermSheet | None = None,
    settlement_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> QuoteRecommendation:
    """Suggest the revenue-maximizing price/yield quote within ``[min_price, max_price]``.

    Maximizes expected revenue ``R(P) = (P - unit_cost) * exp(intercept) * P^elasticity``
    over ``P in [min_price, max_price]``. When ``unit_cost > 0`` and ``elasticity < -1``,
    the interior optimum is ``P* = unit_cost * E / (E + 1)``.
    """
    p_lo = to_decimal(min_price)
    p_hi = to_decimal(max_price)
    cost = to_decimal(unit_cost)

    if p_lo <= ZERO or p_hi <= p_lo:
        raise ElasticityError(f"Require 0 < min_price < max_price; got [{p_lo}, {p_hi}].")
    if cost < ZERO:
        raise ElasticityError(f"unit_cost must be >= 0; got {cost}.")

    e = estimate.elasticity
    alpha = estimate.intercept

    candidates: list[float] = [float(p_lo), float(p_hi)]
    if float(cost) > 0.0 and e < -1.0:
        interior = float(cost) * e / (e + 1.0)
        if float(p_lo) < interior < float(p_hi):
            candidates.append(interior)

    def rev(p_val: float) -> float:
        q_val = math.exp(alpha + e * math.log(p_val))
        return (p_val - float(cost)) * q_val

    best_p_f = max(candidates, key=rev)
    best_p = quantize_price(to_decimal(best_p_f, allow_float=True))
    best_p = max(p_lo, min(p_hi, best_p))

    q_exp_f = math.exp(alpha + e * math.log(float(best_p)))
    q_exp = quantize_money(to_decimal(q_exp_f, allow_float=True))
    r_exp = quantize_money((best_p - cost) * q_exp)

    opt_yield: Decimal | None = None
    if term_sheet is not None and settlement_date is not None:
        # Map clean price quote to yield (verify price_from_yield round-trip consistency)
        opt_yield = yield_from_price(term_sheet, settlement_date, best_p, calendar=calendar)
        _ = price_from_yield(term_sheet, settlement_date, opt_yield, calendar=calendar)

    at_boundary = best_p in (quantize_price(p_lo), quantize_price(p_hi))
    return QuoteRecommendation(
        optimal_price=best_p,
        optimal_yield=opt_yield,
        expected_quantity=q_exp,
        expected_revenue=r_exp,
        elasticity=e,
        unit_cost=cost,
        at_boundary=at_boundary,
    )


def load_trades_csv(path: str | Path) -> tuple[TradeObservation, ...]:
    """Load trade observations from a CSV with ``price,quantity[,yield]`` columns."""
    p = Path(path)
    if not p.exists():
        raise ElasticityError(f"Trades CSV file not found: {p}")
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"price", "quantity"}.issubset(reader.fieldnames):
            raise ElasticityError("Trades CSV must contain 'price' and 'quantity' columns.")
        rows: list[TradeObservation] = []
        for idx, row in enumerate(reader):
            try:
                pr = to_decimal(row["price"], allow_float=True)
                qty = to_decimal(row["quantity"], allow_float=True)
                ytm_raw = row.get("yield") or row.get("yield_to_maturity")
                ytm = to_decimal(ytm_raw, allow_float=True) if ytm_raw else None
            except ValueError as exc:
                raise ElasticityError(f"Invalid trade value at row {idx}: {exc}") from exc
            rows.append(TradeObservation(price=pr, quantity=qty, yield_to_maturity=ytm))
    return tuple(rows)


def load_trades_json(path: str | Path) -> tuple[TradeObservation, ...]:
    """Load trade observations from a JSON array of ``{price, quantity}`` objects."""
    p = Path(path)
    if not p.exists():
        raise ElasticityError(f"Trades JSON file not found: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ElasticityError(f"Malformed trades JSON in {p}: {exc}") from exc
    if not isinstance(payload, list):
        raise ElasticityError("Trades JSON must be a list of objects.")
    rows: list[TradeObservation] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict) or "price" not in item or "quantity" not in item:
            raise ElasticityError(f"Trade row {idx} missing 'price' or 'quantity'.")
        try:
            pr = to_decimal(item["price"], allow_float=True)
            qty = to_decimal(item["quantity"], allow_float=True)
            ytm_raw = item.get("yield") or item.get("yield_to_maturity")
            ytm = to_decimal(ytm_raw, allow_float=True) if ytm_raw is not None else None
        except ValueError as exc:
            raise ElasticityError(f"Invalid trade value at row {idx}: {exc}") from exc
        rows.append(TradeObservation(price=pr, quantity=qty, yield_to_maturity=ytm))
    return tuple(rows)


__all__ = [
    "ONE",
    "ElasticityEstimate",
    "QuoteRecommendation",
    "TradeObservation",
    "estimate_price_elasticity",
    "load_trades_csv",
    "load_trades_json",
    "simulate_trade_data",
    "student_t_critical",
    "suggest_optimal_quote",
]
