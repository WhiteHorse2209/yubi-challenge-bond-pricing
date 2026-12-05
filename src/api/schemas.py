"""Pydantic request and response schemas for the bond pricing REST API."""

from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field

from models import (
    AmortizationType,
    BondStructure,
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
    StubType,
    to_decimal,
)


def _coerce_decimal(value: object) -> Decimal:
    if isinstance(value, (Decimal, int, str, float)):
        return to_decimal(value, allow_float=True)
    raise ValueError(f"Expected numeric or decimal string, got {type(value).__name__}")


DecField = Annotated[Decimal, BeforeValidator(_coerce_decimal)]


class AmortizationStepSchema(BaseModel):
    payment_date: date
    principal_amount: DecField


class BondTermSheetSchema(BaseModel):
    bond_id: str = "BOND_1"
    face_value: DecField = Decimal("100")
    coupon_rate: DecField = Decimal("0.05")
    frequency: Frequency = Frequency.SEMI_ANNUAL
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
    custom_amortization: list[AmortizationStepSchema] = Field(default_factory=list)
    reference_rate: DecField = Decimal("0")
    spread: DecField = Decimal("0")
    accrual_adjusted: bool = False

    def to_domain(self) -> BondTermSheet:
        custom = tuple((s.payment_date, s.principal_amount) for s in self.custom_amortization)
        return BondTermSheet(
            bond_id=self.bond_id,
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            frequency=self.frequency,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            day_count=self.day_count,
            business_day_convention=self.business_day_convention,
            calendar_id=self.calendar_id,
            first_coupon_date=self.first_coupon_date,
            penultimate_coupon_date=self.penultimate_coupon_date,
            stub_type=self.stub_type,
            structure=self.structure,
            amortization=self.amortization,
            custom_amortization=custom,
            reference_rate=self.reference_rate,
            spread=self.spread,
            accrual_adjusted=self.accrual_adjusted,
        )


class CurvePointSchema(BaseModel):
    tenor_years: DecField
    rate: DecField


class CurveInputSchema(BaseModel):
    curve_id: str = "CURVE"
    interpolation: InterpolationMethod = InterpolationMethod.CUBIC_SPLINE
    is_par_curve: bool = False
    par_frequency: int = 2
    points: list[CurvePointSchema]


class CashFlowSchema(BaseModel):
    period_index: int
    accrual_start_unadjusted: date
    accrual_end_unadjusted: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: str
    coupon_rate: str
    coupon_amount: str
    principal_amount: str
    total_amount: str
    remaining_principal: str


class CashFlowsResponse(BaseModel):
    bond_id: str
    count: int
    total_coupon: str
    total_principal: str
    cash_flows: list[CashFlowSchema]


class PriceRequest(BaseModel):
    term_sheet: BondTermSheetSchema
    settlement_date: date
    yield_to_maturity: DecField | None = None
    curve: CurveInputSchema | None = None
    z_spread: DecField = Decimal("0")


class PricingResponse(BaseModel):
    bond_id: str
    settlement_date: date
    yield_to_maturity: str
    clean_price: str
    dirty_price: str
    accrued_interest: str
    clean_price_pct: str
    dirty_price_pct: str
    accrued_interest_pct: str
    present_value_check: str


class YieldRequest(BaseModel):
    term_sheet: BondTermSheetSchema
    settlement_date: date
    price: DecField
    is_dirty: bool = False


class YieldResponse(BaseModel):
    bond_id: str
    settlement_date: date
    yield_to_maturity: str
    iterations: int
    method: str


class RiskRequest(BaseModel):
    term_sheet: BondTermSheetSchema
    settlement_date: date
    yield_to_maturity: DecField | None = None
    price: DecField | None = None
    curve: CurveInputSchema | None = None


class SpreadResponse(BaseModel):
    benchmark_yield: str
    g_spread: str
    z_spread: str


class RiskResponse(BaseModel):
    bond_id: str
    settlement_date: date
    yield_to_maturity: str
    macaulay_duration: str
    modified_duration: str
    convexity: str
    dv01: str
    dv01_pct: str
    spreads: SpreadResponse | None = None


class TradeObservationSchema(BaseModel):
    price: DecField
    quantity: DecField
    yield_to_maturity: DecField | None = None


class SimulationParamsSchema(BaseModel):
    n: int = Field(default=60, ge=3, le=5000)
    true_elasticity: float = -2.35
    base_scale: float = 1e8
    price_min: float = 94.0
    price_max: float = 106.0
    noise_std: float = 0.025
    seed: int = 42


class ElasticityRequest(BaseModel):
    observations: list[TradeObservationSchema] | None = None
    simulate: SimulationParamsSchema | None = None
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    min_price: DecField = Decimal("92")
    max_price: DecField = Decimal("108")
    unit_cost: DecField = Decimal("65")
    term_sheet: BondTermSheetSchema | None = None
    settlement_date: date | None = None


class ElasticityResponse(BaseModel):
    elasticity: float
    intercept: float
    standard_error: float
    t_statistic: float
    r_squared: float
    confidence_level: float
    ci_lower: float
    ci_upper: float
    n_observations: int
    optimal_price: str
    optimal_yield: str | None
    expected_quantity: str
    expected_revenue: str
    unit_cost: str
    at_boundary: bool
    observations: list[TradeObservationSchema]


class BatchBondInputSchema(BaseModel):
    term_sheet: BondTermSheetSchema
    settlement_date: date
    yield_to_maturity: DecField


class BatchPriceRequest(BaseModel):
    items: list[BatchBondInputSchema] | None = None
    synthetic_count: int | None = Field(default=None, ge=1, le=500000)
    seed: int = 42
    max_items_returned: int = Field(default=50, ge=1, le=1000)


class BatchBondResultSchema(BaseModel):
    bond_id: str
    clean_price: str
    dirty_price: str
    accrued_interest: str
    modified_duration: str
    convexity: str
    dv01: str


class BatchPriceResponse(BaseModel):
    total_count: int
    elapsed_ms: float
    throughput_bonds_per_sec: float
    mean_clean_price: str
    mean_modified_duration: str
    sample_results: list[BatchBondResultSchema]
