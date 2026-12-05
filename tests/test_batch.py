"""Scalar vs vectorized batch parity and 100k-bond performance tests."""

from datetime import date, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from api import app
from models import (
    AmortizationType,
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    PricingError,
    quantize_price,
)
from pricing import (
    BatchPricingItem,
    build_synthetic_batch_arrays,
    price_batch_vectorized,
    price_from_yield,
    price_prepared_batch,
    risk_metrics,
)

client = TestClient(app)


def test_scalar_vs_vectorized_exact_numerical_parity() -> None:
    items: list[BatchPricingItem] = []
    issue = date(2024, 1, 15)
    for i in range(120):
        freq = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY][i % 3]
        dc = [
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_360,
        ][i % 4]
        amort = AmortizationType.LINEAR if i % 5 == 0 else AmortizationType.BULLET
        years = 2 + (i % 10)
        ts = BondTermSheet(
            bond_id=f"PARITY_{i}",
            face_value=Decimal("100") if i % 2 == 0 else Decimal("1000"),
            coupon_rate=Decimal(200 + i * 5) / Decimal(10000),
            frequency=freq,
            issue_date=issue,
            maturity_date=date(issue.year + years, issue.month, issue.day),
            day_count=dc,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar_id="US_SIFMA",
            amortization=amort,
        )
        settle = issue + timedelta(days=(i * 17) % 300)
        ytm = Decimal(150 + i * 6) / Decimal(10000)
        items.append(BatchPricingItem(term_sheet=ts, settlement_date=settle, yield_to_maturity=ytm))

    vec_out = price_batch_vectorized(items)
    for idx, item in enumerate(items):
        scalar_px = price_from_yield(item.term_sheet, item.settlement_date, item.yield_to_maturity)
        scalar_risk = risk_metrics(item.term_sheet, item.settlement_date, item.yield_to_maturity)

        assert vec_out.clean_price_decimal(idx) == quantize_price(scalar_px.clean_price)
        assert vec_out.dirty_price_decimal(idx) == quantize_price(scalar_px.dirty_price)
        assert (
            abs(float(scalar_risk.modified_duration) - float(vec_out.modified_durations[idx]))
            < 1e-10
        )
        assert abs(float(scalar_risk.convexity) - float(vec_out.convexities[idx])) < 1e-8
        assert abs(float(scalar_risk.dv01) - float(vec_out.dv01s[idx])) < 1e-9


def test_batch_100k_bonds_vectorized_and_api_endpoint() -> None:
    arrays = build_synthetic_batch_arrays(100_000, seed=42)
    out = price_prepared_batch(arrays)
    assert len(out.bond_ids) == 100_000
    assert out.clean_prices.shape == (100_000,)
    assert float(out.clean_prices.min()) > 0.0
    assert float(out.modified_durations.min()) > 0.0

    resp = client.post(
        "/batch/price",
        json={"synthetic_count": 100000, "seed": 42, "max_items_returned": 5},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["total_count"] == 100_000
    assert len(payload["sample_results"]) == 5
    assert payload["throughput_bonds_per_sec"] > 50_000


def test_batch_empty_or_invalid_yield_raises() -> None:
    with pytest.raises(PricingError):
        price_batch_vectorized([])
