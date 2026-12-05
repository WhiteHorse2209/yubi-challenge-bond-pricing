"""Immutable domain models for bond term sheets, schedules, and pricing results."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from models.enums import (
    AmortizationType,
    BondStructure,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)
from models.errors import ValidationError
from models.numerics import ONE, ZERO


@dataclass(frozen=True, slots=True)
class BondTermSheet:
    """Immutable specification of a fixed-income security.

    Frozen and hashable so cash-flow schedules can be safely cached without
    shared mutable state.
    """

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    frequency: Frequency
    issue_date: date
    maturity_date: date
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_id: str = "WEEKEND"
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    stub_type: StubType = StubType.NONE
    structure: BondStructure = BondStructure.FIXED
    amortization: AmortizationType = AmortizationType.BULLET
    custom_amortization: tuple[tuple[date, Decimal], ...] = ()
    reference_rate: Decimal = ZERO
    spread: Decimal = ZERO
    accrual_adjusted: bool = False

    def __post_init__(self) -> None:
        if not self.bond_id.strip():
            raise ValidationError("bond_id must be a non-empty string.")
        if not self.face_value.is_finite() or self.face_value <= ZERO:
            raise ValidationError("face_value must be finite and > 0.")
        if not self.coupon_rate.is_finite():
            raise ValidationError("coupon_rate must be finite.")
        if self.coupon_rate < Decimal("-1"):
            raise ValidationError("coupon_rate cannot be less than -100% (-1.0).")
        if not self.reference_rate.is_finite() or not self.spread.is_finite():
            raise ValidationError("reference_rate and spread must be finite.")
        if self.maturity_date <= self.issue_date:
            raise ValidationError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"issue_date ({self.issue_date})."
            )
        if self.frequency == Frequency.ZERO:
            if self.coupon_rate != ZERO:
                raise ValidationError("Zero-coupon bond must have coupon_rate == 0.")
            if self.structure == BondStructure.FLOATING:
                raise ValidationError("Zero-coupon bond cannot have FLOATING structure.")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValidationError("first_coupon_date must lie in (issue_date, maturity_date].")
        if self.penultimate_coupon_date is not None and not (
            self.issue_date <= self.penultimate_coupon_date < self.maturity_date
        ):
            raise ValidationError(
                "penultimate_coupon_date must lie in [issue_date, maturity_date)."
            )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValidationError("first_coupon_date cannot be after penultimate_coupon_date.")
        if self.amortization == AmortizationType.CUSTOM:
            if not self.custom_amortization:
                raise ValidationError("CUSTOM amortization requires custom_amortization steps.")
            total_principal = ZERO
            prev_dt: date | None = None
            for dt, amt in self.custom_amortization:
                if not amt.is_finite() or amt < ZERO:
                    raise ValidationError("Amortization principal amount must be finite and >= 0.")
                if dt <= self.issue_date or dt > self.maturity_date:
                    raise ValidationError(
                        f"Amortization date {dt} must lie in (issue_date, maturity_date]."
                    )
                if prev_dt is not None and dt <= prev_dt:
                    raise ValidationError("custom_amortization dates must be strictly increasing.")
                prev_dt = dt
                total_principal += amt
            if abs(total_principal - self.face_value) > Decimal("1e-9"):
                raise ValidationError(
                    f"custom_amortization principal ({total_principal}) must sum to "
                    f"face_value ({self.face_value})."
                )
        elif self.custom_amortization:
            raise ValidationError(
                "custom_amortization can only be provided when amortization is CUSTOM."
            )

    @property
    def effective_coupon_rate(self) -> Decimal:
        """Annualized coupon rate (fixed coupon or reference_rate + spread for FRN)."""
        if self.structure == BondStructure.FLOATING:
            return self.reference_rate + self.spread
        return self.coupon_rate

    @property
    def compounding_frequency(self) -> int:
        """Compounding periods per year (defaults to 2 semi-annual for ZERO coupon)."""
        return 2 if self.frequency == Frequency.ZERO else int(self.frequency)

    @property
    def is_par_coupon_periodic(self) -> bool:
        """Whether regular periods use exact 1/frequency coupon accrual."""
        return self.day_count in (
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
        )


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single cash-flow period in a bond schedule."""

    period_index: int
    accrual_start_unadjusted: date
    accrual_end_unadjusted: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: Decimal
    coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    remaining_principal: Decimal


@dataclass(frozen=True, slots=True)
class BondSchedule:
    """Deterministic ordered schedule of bond cash flows."""

    bond_id: str
    cash_flows: tuple[CashFlow, ...]


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Exact Decimal valuation metrics for a bond at a settlement date."""

    bond_id: str
    settlement_date: date
    yield_to_maturity: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_price_pct: Decimal
    dirty_price_pct: Decimal
    accrued_interest_pct: Decimal
    present_value_check: Decimal


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    """Analytical and finite-difference interest-rate risk metrics."""

    bond_id: str
    settlement_date: date
    yield_to_maturity: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    dv01_pct: Decimal


@dataclass(frozen=True, slots=True)
class SpreadMetrics:
    """Credit/benchmark spread measures relative to a yield curve."""

    bond_id: str
    settlement_date: date
    yield_to_maturity: Decimal
    benchmark_yield: Decimal
    g_spread: Decimal
    z_spread: Decimal


__all__ = [
    "ONE",
    "ZERO",
    "BondSchedule",
    "BondTermSheet",
    "CashFlow",
    "PricingResult",
    "RiskMetrics",
    "SpreadMetrics",
]
