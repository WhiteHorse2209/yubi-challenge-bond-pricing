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

## Execution Proof & Screenshots

### 1. Single-Page Bond Pricing & Elasticity Workbench UI
Term-sheet inputs, real-time clean/dirty/accrued valuation, duration/convexity/DV01 risk cards, and full cash-flow schedule:

![Web UI Pricing and Cash-Flow Schedule](bench/screenshots/05-ui-pricing-and-schedule.png)

Interactive log-log price elasticity regression (`E = -2.3611`, 95% CI `[-2.507, -2.216]`) and bounded quote optimizer (`P* = 108.0000`, yield `3.4554%`):

![Web UI Price Elasticity and Optimal Quote Chart](bench/screenshots/06-ui-elasticity-chart.png)

### 2. End-to-End Demo & CLI Workflows
Full end-to-end demo (`cli.main demo`) demonstrating par-curve bootstrapping, sample portfolio pricing, `0.00E+2` YTM round-trip parity, elasticity optimization, 100k batch pricing, and test execution:

![End-to-End Demo Output](bench/screenshots/01-e2e-demo.png)

Focused CLI invocations for single-bond pricing/risk, quarterly amortizing cash flows (`ABS_AMORT_QTR`), and demand elasticity:

![CLI Pricing Cashflows and Elasticity](bench/screenshots/02-cli-pricing-cashflows-elasticity.png)

### 3. Live FastAPI Server & 100,000-Bond Vectorized Batch API
Uvicorn server serving `/health` and vectorized `POST /batch/price` (`100,000` bonds priced and risked in `423.54 ms`, `236,105.0 bonds/sec`):

![FastAPI Server Logs](bench/screenshots/07-api-server-logs.png)

![100k Bond Batch API Response](bench/screenshots/08-api-100k-batch-response.png)

### 4. Automated Test Suite, 91% Core Coverage & Static Checks
37 automated unit, edge-case, Hypothesis property-based, concurrency, and parity tests passing with 91% coverage across `daycount`, `pricing`, and `schedule`, plus clean `ruff` lint checks:

![Pytest and Coverage Report](bench/screenshots/03-pytest-coverage.png)

![Ruff Lint Check](bench/screenshots/04-ruff-lint.png)
