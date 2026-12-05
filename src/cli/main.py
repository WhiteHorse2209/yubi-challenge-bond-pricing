"""Command-line interface and end-to-end demo runner for Yubi Bond Pricing Engine."""

import json
import subprocess
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import typer
import uvicorn

from curves import YieldCurve
from elasticity import (
    estimate_price_elasticity,
    load_trades_csv,
    suggest_optimal_quote,
)
from models import (
    AmortizationType,
    BondStructure,
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
    StubType,
    quantize_money,
    to_decimal,
)
from pricing import (
    build_synthetic_batch_arrays,
    price_from_curve,
    price_from_yield,
    price_prepared_batch,
    risk_metrics,
    spreads_from_price,
    yield_from_price,
)
from schedule import generate_schedule

app = typer.Typer(
    name="yubi-bond",
    help="Deterministic High-Precision Bond Pricing, Risk & Elasticity CLI.",
)


def _term_sheet_from_dict(raw: dict[str, object]) -> BondTermSheet:
    return BondTermSheet(
        bond_id=str(raw["bond_id"]),
        face_value=to_decimal(str(raw["face_value"])),
        coupon_rate=to_decimal(str(raw["coupon_rate"])),
        frequency=Frequency(int(str(raw["frequency"]))),
        issue_date=date.fromisoformat(str(raw["issue_date"])),
        maturity_date=date.fromisoformat(str(raw["maturity_date"])),
        day_count=DayCountConvention(str(raw.get("day_count", "30/360_US"))),
        business_day_convention=BusinessDayConvention(
            str(raw.get("business_day_convention", "MODIFIED_FOLLOWING"))
        ),
        calendar_id=str(raw.get("calendar_id", "WEEKEND")),
        stub_type=StubType(str(raw.get("stub_type", "NONE"))),
        structure=BondStructure(str(raw.get("structure", "FIXED"))),
        amortization=AmortizationType(str(raw.get("amortization", "BULLET"))),
        reference_rate=to_decimal(str(raw.get("reference_rate", "0"))),
        spread=to_decimal(str(raw.get("spread", "0"))),
    )


@app.command()
def price(
    bond_id: str = typer.Option("CLI_BOND", help="Bond identifier"),
    face_value: str = typer.Option("100", help="Face value"),
    coupon_rate: str = typer.Option("0.055", help="Annual coupon rate"),
    frequency: int = typer.Option(2, help="Coupons per year (0,1,2,4,12)"),
    issue_date: str = typer.Option("2025-01-15", help="Issue date YYYY-MM-DD"),
    maturity_date: str = typer.Option("2030-01-15", help="Maturity date YYYY-MM-DD"),
    settlement_date: str = typer.Option("2025-04-15", help="Settlement date YYYY-MM-DD"),
    ytm: str = typer.Option("0.050", help="Yield to maturity"),
    day_count: DayCountConvention = typer.Option(DayCountConvention.THIRTY_360_US),
) -> None:
    """Price a single bond and display risk and round-trip verification."""
    ts = BondTermSheet(
        bond_id=bond_id,
        face_value=to_decimal(face_value),
        coupon_rate=to_decimal(coupon_rate),
        frequency=Frequency(frequency),
        issue_date=date.fromisoformat(issue_date),
        maturity_date=date.fromisoformat(maturity_date),
        day_count=day_count,
    )
    settle = date.fromisoformat(settlement_date)
    res = price_from_yield(ts, settle, to_decimal(ytm))
    risk = risk_metrics(ts, settle, to_decimal(ytm))
    y_rt = yield_from_price(ts, settle, res.clean_price)
    typer.echo(
        json.dumps(
            {
                "bond_id": res.bond_id,
                "clean_price": str(res.clean_price),
                "dirty_price": str(res.dirty_price),
                "accrued_interest": str(res.accrued_interest),
                "ytm_round_trip": str(y_rt),
                "macaulay_duration": str(risk.macaulay_duration),
                "modified_duration": str(risk.modified_duration),
                "convexity": str(risk.convexity),
                "dv01": str(risk.dv01),
            },
            indent=2,
        )
    )


@app.command()
def cashflows(
    portfolio: Path = typer.Option(Path("data/sample/portfolio.json"), help="Portfolio JSON"),
    bond_id: str = typer.Option("CORP_5Y_FIXED", help="Bond ID from portfolio"),
) -> None:
    """Print deterministic cash-flow schedule for a bond from portfolio JSON."""
    payload = json.loads(portfolio.read_text(encoding="utf-8"))
    match = next((b for b in payload["bonds"] if b["bond_id"] == bond_id), None)
    if match is None:
        typer.echo(f"Bond ID {bond_id!r} not found in {portfolio}", err=True)
        raise typer.Exit(code=1)
    ts = _term_sheet_from_dict(match)
    sched = generate_schedule(ts)
    for cf in sched.cash_flows:
        typer.echo(
            f"#{cf.period_index:02d} | {cf.accrual_start} -> {cf.accrual_end} | "
            f"pay={cf.payment_date} | alpha={cf.accrual_fraction:.6f} | "
            f"cpn={quantize_money(cf.coupon_amount)} | prin={quantize_money(cf.principal_amount)}"
        )


@app.command()
def elasticity(
    trades_csv: Path = typer.Option(Path("data/sample/trades.csv"), help="Trades CSV"),
    min_price: str = typer.Option("92", help="Lower quote bound"),
    max_price: str = typer.Option("108", help="Upper quote bound"),
    unit_cost: str = typer.Option("65", help="Unit cost"),
) -> None:
    """Estimate price elasticity of demand and suggest revenue-maximizing quote."""
    obs = load_trades_csv(trades_csv)
    est = estimate_price_elasticity(obs)
    quote = suggest_optimal_quote(
        est,
        min_price=to_decimal(min_price),
        max_price=to_decimal(max_price),
        unit_cost=to_decimal(unit_cost),
    )
    typer.echo(
        json.dumps(
            {
                "n_observations": est.n_observations,
                "elasticity": round(est.elasticity, 6),
                "ci_95": [round(est.ci_lower, 6), round(est.ci_upper, 6)],
                "r_squared": round(est.r_squared, 6),
                "optimal_price": str(quote.optimal_price),
                "expected_quantity": str(quote.expected_quantity),
                "expected_revenue": str(quote.expected_revenue),
            },
            indent=2,
        )
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI bond pricing service and single-page web UI."""
    uvicorn.run("api.app:app", host=host, port=port, reload=False)


@app.command()
def demo(
    data_dir: Path = typer.Option(Path("data/sample"), help="Sample data directory"),
    skip_tests: bool = typer.Option(False, help="Skip running pytest summary"),
) -> None:
    """End-to-end verification demo for `make run` and `docker run`."""
    t_start = time.perf_counter()

    typer.echo("=" * 72)
    typer.echo("YUBI HIGH-PRECISION BOND PRICING ENGINE — END-TO-END DEMO")
    typer.echo("=" * 72)

    par_curve = YieldCurve.from_csv(
        data_dir / "par_curve.csv",
        interpolation=InterpolationMethod.LOG_LINEAR_DF,
        is_par_curve=True,
        par_frequency=2,
    )
    zero_curve = YieldCurve.from_json(data_dir / "zero_curve.json")
    typer.echo(
        f"\n[1] Bootstrapped Par Curve ({len(par_curve.points)} tenors) | "
        f"5Y Zero Rate = {par_curve.zero_rate(Decimal('5')):.6f}"
    )

    portfolio = json.loads((data_dir / "portfolio.json").read_text(encoding="utf-8"))
    settle = date.fromisoformat(portfolio["settlement_date"])
    typer.echo(f"\n[2] Sample Portfolio Valuation (settlement={settle}):")
    max_rt_err = Decimal("0")

    first_bond: BondTermSheet | None = None
    for raw in portfolio["bonds"]:
        ts = _term_sheet_from_dict(raw)
        if first_bond is None:
            first_bond = ts
        mkt_y = to_decimal(str(raw["market_yield"]))
        priced = price_from_yield(ts, settle, mkt_y)
        y_solved = yield_from_price(ts, settle, priced.clean_price)
        p_rt = price_from_yield(ts, settle, y_solved)
        rt_err = abs(p_rt.clean_price - priced.clean_price)
        if rt_err > max_rt_err:
            max_rt_err = rt_err

        risk = risk_metrics(ts, settle, mkt_y)
        sp = spreads_from_price(ts, settle, priced.clean_price, zero_curve)
        curve_px = price_from_curve(ts, settle, par_curve)
        typer.echo(
            f"  - {ts.bond_id:18s} | Clean={quantize_money(priced.clean_price):>10} | "
            f"Dirty={quantize_money(priced.dirty_price):>10} | "
            f"ModDur={risk.modified_duration:>7.4f} | DV01={risk.dv01:>8.4f} | "
            f"Z={sp.z_spread * 10000:>6.2f}bp | "
            f"ParCurveClean={quantize_money(curve_px.clean_price)}"
        )

    typer.echo(f"\n[3] Yield Round-Trip Max |Price(Yield(P)) - P| = {max_rt_err:.2E}")

    if first_bond is not None:
        sched = generate_schedule(first_bond)
        typer.echo(f"\n[4] Cash-Flow Schedule Preview ({first_bond.bond_id}, first 4 periods):")
        for cf in sched.cash_flows[:4]:
            typer.echo(
                f"  Period {cf.period_index:02d}: {cf.accrual_start}->{cf.accrual_end} "
                f"(pay {cf.payment_date}) alpha={cf.accrual_fraction:.4f} "
                f"cpn={quantize_money(cf.coupon_amount)} prin={quantize_money(cf.principal_amount)}"
            )

    trades = load_trades_csv(data_dir / "trades.csv")
    est = estimate_price_elasticity(trades)
    quote = suggest_optimal_quote(
        est,
        min_price=Decimal("92"),
        max_price=Decimal("108"),
        unit_cost=Decimal("65"),
        term_sheet=first_bond,
        settlement_date=settle,
    )
    typer.echo("\n[5] Price Elasticity & Quote Optimization:")
    typer.echo(
        f"  Elasticity E = {est.elasticity:.4f} | "
        f"95% CI = [{est.ci_lower:.4f}, {est.ci_upper:.4f}] | "
        f"R^2 = {est.r_squared:.4f}"
    )
    typer.echo(
        f"  Optimal Quote Price = {quote.optimal_price:.4f} | "
        f"Expected Qty = {quote.expected_quantity} | Expected Revenue = {quote.expected_revenue}"
    )

    batch_arrays = build_synthetic_batch_arrays(100_000, seed=42)
    b0 = time.perf_counter()
    batch_out = price_prepared_batch(batch_arrays)
    b_elapsed = time.perf_counter() - b0
    typer.echo("\n[6] Vectorized 100k-Bond Batch Benchmark:")
    typer.echo(
        f"  100,000 bonds priced+risked in {b_elapsed * 1000:.2f}ms "
        f"({100_000 / max(b_elapsed, 1e-9):,.0f} bonds/sec, "
        f"mean clean={batch_out.clean_prices.mean():.4f})"
    )

    if not skip_tests:
        typer.echo("\n[7] Automated Test Suite Summary:")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            check=False,
        )
        if proc.returncode != 0:
            raise typer.Exit(code=proc.returncode)

    elapsed = time.perf_counter() - t_start
    typer.echo(f"\n[8] Total End-to-End Demo Runtime: {elapsed:.2f}s (limit: 180s)")


if __name__ == "__main__":
    app()
