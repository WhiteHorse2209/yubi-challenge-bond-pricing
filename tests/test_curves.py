"""Tests for yield-curve ingestion, interpolation, bootstrapping, and error handling."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from curves import CurvePoint, YieldCurve, bootstrap_par_curve
from models import (
    BondTermSheet,
    BusinessDayConvention,
    CurveError,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
)
from pricing import price_from_curve


def test_curve_interpolation_methods_and_boundaries() -> None:
    pts = [
        CurvePoint(Decimal("1"), Decimal("0.04")),
        CurvePoint(Decimal("3"), Decimal("0.05")),
        CurvePoint(Decimal("5"), Decimal("0.055")),
        CurvePoint(Decimal("10"), Decimal("0.06")),
    ]
    for method in InterpolationMethod:
        curve = YieldCurve(pts, interpolation=method)
        # Exact knot reproduction
        for p in pts:
            assert abs(curve.zero_rate(p.tenor_years) - p.rate) < Decimal("1e-18")
        # Flat extrapolation beyond ends
        assert curve.zero_rate(Decimal("0.25")) == Decimal("0.04")
        assert curve.zero_rate(Decimal("30")) == Decimal("0.06")
        assert Decimal("0.04") < curve.zero_rate(Decimal("2")) < Decimal("0.05")
        assert Decimal("0") < curve.discount_factor(Decimal("2")) < Decimal("1")


def test_par_curve_bootstrapping_reprices_par_bonds() -> None:
    par_points = [
        CurvePoint(Decimal("0.5"), Decimal("0.040")),
        CurvePoint(Decimal("1.0"), Decimal("0.045")),
        CurvePoint(Decimal("2.0"), Decimal("0.050")),
        CurvePoint(Decimal("5.0"), Decimal("0.055")),
    ]
    zero_curve = bootstrap_par_curve(par_points, frequency=2)

    issue = date(2025, 1, 15)
    for pt in par_points:
        months = int(pt.tenor_years * Decimal(12))
        mat = date(issue.year + months // 12, issue.month + months % 12, issue.day)
        bond = BondTermSheet(
            bond_id=f"PAR_{pt.tenor_years}",
            face_value=Decimal("100"),
            coupon_rate=pt.rate,
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=issue,
            maturity_date=mat,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        res = price_from_curve(bond, issue, zero_curve)
        assert abs(res.clean_price - Decimal("100")) < Decimal("1e-9")


def test_curve_csv_and_json_ingestion_and_malformed_errors(tmp_path: Path) -> None:
    csv_file = tmp_path / "curve.csv"
    csv_file.write_text("tenor_years,rate\n1,0.04\n2,0.045\n5,0.05\n", encoding="utf-8")
    c_csv = YieldCurve.from_csv(csv_file, interpolation=InterpolationMethod.CUBIC_SPLINE)
    assert len(c_csv.points) == 3

    json_file = tmp_path / "curve.json"
    json_file.write_text(
        '{"curve_id":"TEST_JSON","interpolation":"LOG_LINEAR_DF",'
        '"points":[{"tenor_years":1,"rate":0.04},{"tenor_years":2,"rate":0.046}]}',
        encoding="utf-8",
    )
    c_json = YieldCurve.from_json(json_file)
    assert c_json.curve_id == "TEST_JSON"
    assert c_json.interpolation == InterpolationMethod.LOG_LINEAR_DF

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("tenor,yield\n1,0.04\n", encoding="utf-8")
    with pytest.raises(CurveError):
        YieldCurve.from_csv(bad_csv)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CurveError):
        YieldCurve.from_json(bad_json)

    with pytest.raises(CurveError):
        YieldCurve(
            [CurvePoint(Decimal("2"), Decimal("0.04")), CurvePoint(Decimal("1"), Decimal("0.05"))]
        )

    with pytest.raises(CurveError):
        YieldCurve([CurvePoint(Decimal("1"), Decimal("-1.5"))])
