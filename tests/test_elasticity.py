"""Unit, edge-case, and synthetic recovery tests for price elasticity module."""

from datetime import date
from decimal import Decimal

import pytest

from elasticity import (
    TradeObservation,
    estimate_price_elasticity,
    simulate_trade_data,
    student_t_critical,
    suggest_optimal_quote,
)
from models import BondTermSheet, ElasticityError, Frequency


def test_student_t_critical_reference_values() -> None:
    assert abs(student_t_critical(1, 0.95) - 12.7062047) < 1e-5
    assert abs(student_t_critical(10, 0.95) - 2.2281389) < 1e-5
    assert abs(student_t_critical(30, 0.95) - 2.0422725) < 1e-5


def test_elasticity_recovers_synthetic_parameter_within_ci() -> None:
    true_e = -2.35
    trades = simulate_trade_data(
        n=120,
        true_elasticity=true_e,
        noise_std=0.025,
        seed=42,
    )
    est = estimate_price_elasticity(trades, confidence_level=0.95)
    assert est.n_observations == 120
    assert est.ci_lower <= true_e <= est.ci_upper
    assert est.r_squared > 0.90
    assert abs(est.elasticity - true_e) < 0.2


def test_degenerate_and_invalid_trade_data_raise_explicit_errors() -> None:
    # Constant price -> explicit ElasticityError
    constant_price = [
        TradeObservation(price=Decimal("100"), quantity=Decimal(q)) for q in (1000, 1200, 1100, 950)
    ]
    with pytest.raises(ElasticityError, match="constant"):
        estimate_price_elasticity(constant_price)

    # Too few observations
    with pytest.raises(ElasticityError):
        estimate_price_elasticity(
            [
                TradeObservation(Decimal("99"), Decimal("100")),
                TradeObservation(Decimal("101"), Decimal("80")),
            ]
        )

    # Non-positive price or quantity
    with pytest.raises(ElasticityError):
        estimate_price_elasticity(
            [
                TradeObservation(Decimal("0"), Decimal("100")),
                TradeObservation(Decimal("100"), Decimal("80")),
                TradeObservation(Decimal("102"), Decimal("70")),
            ]
        )


def test_optimal_quote_interior_and_boundary_with_yield_mapping() -> None:
    trades = simulate_trade_data(n=100, true_elasticity=-3.0, noise_std=0.01, seed=7)
    est = estimate_price_elasticity(trades)

    # With unit_cost=65 and E ~ -3.0, interior optimum is ~65 * (-3)/(-2) = 97.5
    bond = BondTermSheet(
        bond_id="ELAST_BOND",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
    )
    rec = suggest_optimal_quote(
        est,
        min_price=Decimal("90"),
        max_price=Decimal("110"),
        unit_cost=Decimal("65"),
        term_sheet=bond,
        settlement_date=date(2025, 4, 15),
    )
    assert Decimal("95") < rec.optimal_price < Decimal("101")
    assert not rec.at_boundary
    assert rec.optimal_yield is not None
    assert rec.expected_revenue > Decimal("0")

    # Gross revenue (unit_cost=0) with E < -1 maximizes at lower bound min_price
    rec_bound = suggest_optimal_quote(
        est,
        min_price=Decimal("92"),
        max_price=Decimal("108"),
        unit_cost=Decimal("0"),
    )
    assert rec_bound.optimal_price == Decimal("92")
    assert rec_bound.at_boundary
