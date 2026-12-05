"""Public exports for bond pricing, YTM solver, risk metrics, and spreads."""

from pricing.batch import (
    BatchPricingItem,
    BatchPricingOutput,
    PreparedBatchArrays,
    build_synthetic_batch_arrays,
    prepare_batch_arrays,
    price_batch_vectorized,
    price_prepared_batch,
)
from pricing.engine import (
    SettlementContext,
    YieldSolveDetails,
    prepare_settlement,
    price_from_curve,
    price_from_yield,
    risk_metrics,
    solve_yield_with_details,
    spreads_from_price,
    yield_from_price,
)

__all__ = [
    "BatchPricingItem",
    "BatchPricingOutput",
    "PreparedBatchArrays",
    "SettlementContext",
    "YieldSolveDetails",
    "build_synthetic_batch_arrays",
    "prepare_batch_arrays",
    "prepare_settlement",
    "price_batch_vectorized",
    "price_from_curve",
    "price_from_yield",
    "price_prepared_batch",
    "risk_metrics",
    "solve_yield_with_details",
    "spreads_from_price",
    "yield_from_price",
]
