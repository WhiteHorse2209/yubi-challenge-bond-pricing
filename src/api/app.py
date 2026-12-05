"""FastAPI service exposing bond cash flows, pricing, YTM, risk, and elasticity."""

import logging
import time
from decimal import Decimal
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from api.schemas import (
    BatchBondResultSchema,
    BatchPriceRequest,
    BatchPriceResponse,
    CashFlowSchema,
    CashFlowsResponse,
    CurveInputSchema,
    ElasticityRequest,
    ElasticityResponse,
    PriceRequest,
    PricingResponse,
    RiskRequest,
    RiskResponse,
    SpreadResponse,
    TradeObservationSchema,
    YieldRequest,
    YieldResponse,
)
from curves import CurvePoint, YieldCurve, bootstrap_par_curve
from elasticity import (
    TradeObservation,
    estimate_price_elasticity,
    simulate_trade_data,
    suggest_optimal_quote,
)
from models import BondEngineError, ValidationError, quantize_price
from pricing import (
    BatchPricingItem,
    build_synthetic_batch_arrays,
    price_batch_vectorized,
    price_from_curve,
    price_from_yield,
    price_prepared_batch,
    risk_metrics,
    solve_yield_with_details,
    spreads_from_price,
    yield_from_price,
)
from schedule import generate_schedule, schedule_cache_info

logger = logging.getLogger("yubi_bond.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter('{"ts":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}')
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

UI_HTML_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description="Deterministic Decimal bond pricer, curve bootstrapper, and elasticity optimizer.",
)


@app.exception_handler(BondEngineError)
async def domain_error_handler(_request: Request, exc: BondEngineError) -> JSONResponse:
    """Return structured 422 JSON errors for domain/validation failures."""
    logger.warning("domain_error=%s detail=%s", type(exc).__name__, str(exc))
    return JSONResponse(
        status_code=422,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


def _build_curve(curve_in: CurveInputSchema) -> YieldCurve:
    pts = [CurvePoint(tenor_years=p.tenor_years, rate=p.rate) for p in curve_in.points]
    if curve_in.is_par_curve:
        return bootstrap_par_curve(
            pts,
            frequency=curve_in.par_frequency,
            interpolation=curve_in.interpolation,
            curve_id=curve_in.curve_id,
        )
    return YieldCurve(pts, interpolation=curve_in.interpolation, curve_id=curve_in.curve_id)


@app.get("/health")
def health() -> dict[str, object]:
    """Service liveness and schedule cache status."""
    return {
        "status": "ok",
        "version": "1.0.0",
        "schedule_cache": schedule_cache_info(),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the single-page interactive bond pricing workbench UI."""
    if not UI_HTML_PATH.exists():
        return HTMLResponse("<h1>UI bundle not found</h1>", status_code=404)
    return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))


@app.post("/cashflows", response_model=CashFlowsResponse)
def post_cashflows(req: dict[str, object]) -> CashFlowsResponse:
    """Generate deterministic cash-flow schedule for a term sheet."""
    from api.schemas import BondTermSheetSchema

    ts = BondTermSheetSchema.model_validate(req).to_domain()
    sched = generate_schedule(ts)
    flows = [
        CashFlowSchema(
            period_index=cf.period_index,
            accrual_start_unadjusted=cf.accrual_start_unadjusted,
            accrual_end_unadjusted=cf.accrual_end_unadjusted,
            accrual_start=cf.accrual_start,
            accrual_end=cf.accrual_end,
            payment_date=cf.payment_date,
            accrual_fraction=str(cf.accrual_fraction),
            coupon_rate=str(cf.coupon_rate),
            coupon_amount=str(cf.coupon_amount),
            principal_amount=str(cf.principal_amount),
            total_amount=str(cf.total_amount),
            remaining_principal=str(cf.remaining_principal),
        )
        for cf in sched.cash_flows
    ]
    tot_cpn = sum((cf.coupon_amount for cf in sched.cash_flows), Decimal("0"))
    tot_prin = sum((cf.principal_amount for cf in sched.cash_flows), Decimal("0"))
    return CashFlowsResponse(
        bond_id=sched.bond_id,
        count=len(flows),
        total_coupon=str(tot_cpn),
        total_principal=str(tot_prin),
        cash_flows=flows,
    )


@app.post("/price", response_model=PricingResponse)
def post_price(req: PriceRequest) -> PricingResponse:
    """Price a bond from either yield-to-maturity or a zero/par yield curve."""
    ts = req.term_sheet.to_domain()
    if req.curve is not None:
        curve = _build_curve(req.curve)
        res = price_from_curve(ts, req.settlement_date, curve, z_spread=req.z_spread)
    elif req.yield_to_maturity is not None:
        res = price_from_yield(ts, req.settlement_date, req.yield_to_maturity)
    else:
        raise ValidationError("Provide either 'yield_to_maturity' or 'curve' in PriceRequest.")

    return PricingResponse(
        bond_id=res.bond_id,
        settlement_date=res.settlement_date,
        yield_to_maturity=str(res.yield_to_maturity),
        clean_price=str(res.clean_price),
        dirty_price=str(res.dirty_price),
        accrued_interest=str(res.accrued_interest),
        clean_price_pct=str(res.clean_price_pct),
        dirty_price_pct=str(res.dirty_price_pct),
        accrued_interest_pct=str(res.accrued_interest_pct),
        present_value_check=str(res.present_value_check),
    )


@app.post("/yield", response_model=YieldResponse)
def post_yield(req: YieldRequest) -> YieldResponse:
    """Solve yield-to-maturity from clean or dirty price."""
    ts = req.term_sheet.to_domain()
    details = solve_yield_with_details(
        ts,
        req.settlement_date,
        req.price,
        is_dirty=req.is_dirty,
    )
    return YieldResponse(
        bond_id=ts.bond_id,
        settlement_date=req.settlement_date,
        yield_to_maturity=str(details.yield_to_maturity),
        iterations=details.iterations,
        method=details.method,
    )


@app.post("/risk", response_model=RiskResponse)
def post_risk(req: RiskRequest) -> RiskResponse:
    """Compute Macaulay/Modified duration, convexity, DV01, and optional curve spreads."""
    ts = req.term_sheet.to_domain()
    if req.yield_to_maturity is not None:
        ytm = req.yield_to_maturity
    elif req.price is not None:
        ytm = yield_from_price(ts, req.settlement_date, req.price)
    else:
        raise ValidationError("Provide either 'yield_to_maturity' or 'price' in RiskRequest.")

    risk = risk_metrics(ts, req.settlement_date, ytm)
    spreads_out: SpreadResponse | None = None
    if req.curve is not None:
        curve = _build_curve(req.curve)
        priced = price_from_yield(ts, req.settlement_date, ytm)
        sp = spreads_from_price(ts, req.settlement_date, priced.clean_price, curve)
        spreads_out = SpreadResponse(
            benchmark_yield=str(sp.benchmark_yield),
            g_spread=str(sp.g_spread),
            z_spread=str(sp.z_spread),
        )

    return RiskResponse(
        bond_id=risk.bond_id,
        settlement_date=risk.settlement_date,
        yield_to_maturity=str(risk.yield_to_maturity),
        macaulay_duration=str(risk.macaulay_duration),
        modified_duration=str(risk.modified_duration),
        convexity=str(risk.convexity),
        dv01=str(risk.dv01),
        dv01_pct=str(risk.dv01_pct),
        spreads=spreads_out,
    )


@app.post("/elasticity", response_model=ElasticityResponse)
def post_elasticity(req: ElasticityRequest) -> ElasticityResponse:
    """Estimate price elasticity of demand and compute revenue-maximizing quote."""
    ts = req.term_sheet.to_domain() if req.term_sheet is not None else None
    if req.observations is not None:
        obs = tuple(
            TradeObservation(
                price=o.price,
                quantity=o.quantity,
                yield_to_maturity=o.yield_to_maturity,
            )
            for o in req.observations
        )
    else:
        sim = req.simulate
        if sim is None:
            obs = simulate_trade_data(term_sheet=ts, settlement_date=req.settlement_date)
        else:
            obs = simulate_trade_data(
                n=sim.n,
                true_elasticity=sim.true_elasticity,
                base_scale=sim.base_scale,
                price_min=sim.price_min,
                price_max=sim.price_max,
                noise_std=sim.noise_std,
                seed=sim.seed,
                term_sheet=ts,
                settlement_date=req.settlement_date,
            )

    est = estimate_price_elasticity(obs, confidence_level=req.confidence_level)
    quote = suggest_optimal_quote(
        est,
        min_price=req.min_price,
        max_price=req.max_price,
        unit_cost=req.unit_cost,
        term_sheet=ts,
        settlement_date=req.settlement_date,
    )

    return ElasticityResponse(
        elasticity=est.elasticity,
        intercept=est.intercept,
        standard_error=est.standard_error,
        t_statistic=est.t_statistic,
        r_squared=est.r_squared,
        confidence_level=est.confidence_level,
        ci_lower=est.ci_lower,
        ci_upper=est.ci_upper,
        n_observations=est.n_observations,
        optimal_price=str(quote.optimal_price),
        optimal_yield=str(quote.optimal_yield) if quote.optimal_yield is not None else None,
        expected_quantity=str(quote.expected_quantity),
        expected_revenue=str(quote.expected_revenue),
        unit_cost=str(quote.unit_cost),
        at_boundary=quote.at_boundary,
        observations=[
            TradeObservationSchema(
                price=o.price,
                quantity=o.quantity,
                yield_to_maturity=o.yield_to_maturity,
            )
            for o in obs
        ],
    )


@app.post("/batch/price", response_model=BatchPriceResponse)
def post_batch_price(req: BatchPriceRequest) -> BatchPriceResponse:
    """Vectorized NumPy batch valuation supporting 100k+ bonds."""
    if req.items is not None:
        batch_items = [
            BatchPricingItem(
                term_sheet=item.term_sheet.to_domain(),
                settlement_date=item.settlement_date,
                yield_to_maturity=item.yield_to_maturity,
            )
            for item in req.items
        ]
        t0 = time.perf_counter()
        out = price_batch_vectorized(batch_items)
        elapsed_s = time.perf_counter() - t0
    elif req.synthetic_count is not None:
        arrays = build_synthetic_batch_arrays(req.synthetic_count, seed=req.seed)
        t0 = time.perf_counter()
        out = price_prepared_batch(arrays)
        elapsed_s = time.perf_counter() - t0
    else:
        raise ValidationError("Provide either 'items' or 'synthetic_count' in BatchPriceRequest.")

    n = len(out.bond_ids)
    limit = min(n, req.max_items_returned)
    samples = [
        BatchBondResultSchema(
            bond_id=out.bond_ids[i],
            clean_price=str(out.clean_price_decimal(i)),
            dirty_price=str(out.dirty_price_decimal(i)),
            accrued_interest=str(quantize_price(Decimal(str(float(out.accrued_interests[i]))))),
            modified_duration=str(round(float(out.modified_durations[i]), 6)),
            convexity=str(round(float(out.convexities[i]), 6)),
            dv01=str(round(float(out.dv01s[i]), 6)),
        )
        for i in range(limit)
    ]
    throughput = n / max(elapsed_s, 1e-9)
    return BatchPriceResponse(
        total_count=n,
        elapsed_ms=round(elapsed_s * 1000.0, 3),
        throughput_bonds_per_sec=round(throughput, 1),
        mean_clean_price=str(round(float(out.clean_prices.mean()), 6)),
        mean_modified_duration=str(round(float(out.modified_durations.mean()), 6)),
        sample_results=samples,
    )
