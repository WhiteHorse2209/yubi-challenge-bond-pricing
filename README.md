# Yubi High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing, curve bootstrapping, and price-elasticity engine built for the Yubi Engineering Campus Challenge (Problem 1).

## One-Command Run

```bash
make run
```

Or run the reproducible pinned Docker image end-to-end:

```bash
docker build -t yubi-bond-pricing . && docker run --rm yubi-bond-pricing
```

Both commands execute the full pipeline on sample data (`data/sample/`): par-curve bootstrapping, portfolio pricing, cash-flow schedule generation, YTM round-trip verification, duration/convexity/DV01 and Z-spread risk analytics, log-log price elasticity estimation + optimal quote selection, a 100k-bond vectorized batch benchmark, and the `pytest` suite.

## Architecture Flow

```mermaid
flowchart LR
    TS["TermSheet (Frozen Decimal)"] --> CAL["HolidayCalendar + DayCount"]
    CAL --> SCH["Schedule Generator (LRU Cached)"]
    SCH --> PRC["Scalar Decimal Pricer / Newton+Brent YTM / Risk"]
    SCH --> VEC["NumPy Vectorized Batch Pricer (100k+ Bonds)"]
    MKT["CSV/JSON Market Curves"] --> CRV["YieldCurve (Linear / Log-DF / Cubic Spline / Par Bootstrap)"]
    CRV --> PRC
    TRD["Trade Data (CSV/JSON or Seeded Sim)"] --> EL["Log-Log OLS Elasticity + Bounded Quote Optimizer"]
    PRC --> EL
    PRC --> API["FastAPI + Single-Page UI + Typer CLI"]
    VEC --> API
    EL --> API
```

## Repository Layout

```text
yubi-challenge-bond-pricing/
├── README.md
├── SUBMISSION.md        # <= 800-word architecture & benchmark summary
├── DEFENSE.md           # 15 platform Q&As + 3 code extension guides
├── AI_AUDIT_NOTES.md    # Honest log of real bugs caught & fixed
├── Dockerfile           # Pinned Python 3.12.13 digest + uv 0.11.19
├── Makefile             # `make run`, `make test`, `make lint`, `make bench`
├── pyproject.toml       # Exact pinned versions
├── uv.lock              # Full locked dependency graph
├── src/
│   ├── models/          # Immutable term sheets, Decimal numerics, domain errors
│   ├── daycount/        # ACT/365F, ACT/360, ACT/ACT ISDA, 30/360 US, 30E/360
│   ├── schedule/        # Pluggable calendars, backward roll, stubs, amortizing/FRN
│   ├── curves/          # CSV/JSON ingestion, linear/log-DF/cubic spline, par bootstrap
│   ├── pricing/         # Scalar Decimal pricer, YTM solver, risk, spreads, NumPy batch
│   ├── elasticity/      # Log-log OLS + Student-t CI + bounded revenue optimizer
│   ├── api/             # FastAPI service (/health, /price, /cashflows, /yield, /risk, /elasticity, /batch/price)
│   ├── cli/             # Typer CLI & `demo` runner
│   └── ui/              # Offline single-page web workbench
├── tests/               # Unit, Hypothesis property-based, concurrency, parity tests
├── data/sample/         # Sample portfolio, par/zero curves, synthetic trades
└── bench/               # Benchmark harness + results.md / results.json
```

## Numerics & Rounding Policy

- All cash flows, accrual fractions, discount factors, and scalar valuations execute in `decimal.Decimal` (`prec=28`, `ROUND_HALF_EVEN`). Binary `float` is never used for cash amounts.
- Float arithmetic is permitted strictly inside root-finding solvers (`yield_from_price`, `z_spread`) and vectorized batch kernels (`price_prepared_batch`), with outputs quantized at the boundary (`RATE_QUANT = 1e-12`, `PRICE_QUANT = 1e-8`, `MONEY_QUANT = 0.01`).

## Interactive API & Web UI

```bash
uv run --frozen uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the interactive term-sheet, cash-flow, risk, and elasticity workbench, or `http://127.0.0.1:8000/docs` for OpenAPI docs.
