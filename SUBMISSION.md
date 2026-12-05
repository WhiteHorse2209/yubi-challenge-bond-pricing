# Problem 1 – High-Precision Bond Pricing Engine

- **Candidate Name**: `SHAIK JAHEER AHMED`
- **Institution & Roll**: `VIT Chennai | 23BAI1172`
- **GitHub Link**: `https://github.com/WhiteHorse2209/yubi-challenge-bond-pricing`
- **Target Commit Hash**: `b49cd7ece9fa6b2541be46cd7efbe293ffc46b14`

## 1 Problem Definition
Fixed-income desks require audit-grade deterministic bond pricing alongside high-throughput portfolio analytics and demand-aware quoting. Binary floats introduce rounding drift on large notionals, naive schedule rolls misalign month-ends and holiday clusters, and unguarded YTM solvers fail on negative yields or long maturities. This engine delivers a `Decimal` reference pricer, a vectorized NumPy batch path (100k+ bonds), yield-curve bootstrapping, and a log-log elasticity quote optimizer via FastAPI, CLI, and a single-page UI.

## 2 Solution Approach
From a user's perspective:
1. **Define Terms**: Submit a `BondTermSheet` (coupon, frequency, day-count, stub, business-day rule, calendar, bullet/amortizing/FRN) via UI, CLI, or JSON.
2. **Schedule & Curves**: Roll cash flows backward from maturity with pluggable calendars (`WEEKEND`, `US_SIFMA`, `TARGET`, static) and optionally bootstrap zero rates from par yields.
3. **Price & Risk**: Compute exact `Decimal` clean/dirty prices, accrued interest, YTM, G/Z-spreads, duration, convexity, and DV01—or price 100k+ bonds vectorized.
4. **Optimize Quote**: Fit log-log demand from trade data and solve for the revenue-maximizing quote within bounds.

**Trade-Off**: Separating the `Decimal` scalar path from the packed `float64` NumPy batch path preserves settlement exactness while delivering >100x batch speedups, quantized at boundaries.

## 3 User Interface Design
FastAPI serves an offline single-page workbench (`src/ui/index.html`) at `GET /` with: (1) a term-sheet form with 4 presets (5Y Corporate, Amortizing ABS, 10Y Zero-Coupon, FRN), (2) a Price & Risk panel (clean/dirty/accrued, round-trip YTM, duration, convexity, DV01), (3) a Cash-Flow Schedule table, and (4) an Elasticity panel with an inline SVG demand chart marking optimal quote $P^*$.

## 4 System Architecture & Technical Approach
**Formulation**:
- **PV**: $PV = \sum_{i=1}^{N} CF_i \cdot DF(\tau_i)$, with $DF(\tau_i) = (1 + y/f)^{-\tau_i}$ for YTM or $\exp(-(r(t_i)+z)t_i)$ on curves.
- **YTM Solver**: Solve $PV(y) - P_{\text{dirty}} = 0$ via hybrid Newton-Raphson with bracketed Brent fallback inside a maturity-safe domain, followed by 2 `Decimal` Newton polish steps quantized to $10^{-12}$.
- **Risk**: $D_{\text{mac}} = \frac{\sum t_i PV_i}{PV}$, $D_{\text{mod}} = \frac{D_{\text{mac}}}{1+y/f}$, $\text{Conv} = \frac{\sum \tau_i(\tau_i+1) PV_i}{PV \cdot f^2(1+y/f)^2}$, and central 1 bp DV01.
- **Elasticity**: OLS on $\ln Q = \alpha + E \ln P$ gives $E = \frac{d \ln Q}{d \ln P}$ with exact Student-$t$ CIs; $R(P) = (P-c)\exp(\hat{\alpha})P^E$ peaks at $P^* = \frac{E}{E+1}c$ ($E < -1, c > 0$) clamped to bounds.

**Data Structures**: `BondTermSheet`, `BondSchedule`, and `StaticHolidayCalendar` are frozen slotted dataclasses cached via `@lru_cache(4096)`. Cash amounts use `Decimal(prec=28, ROUND_HALF_EVEN)` (`MONEY_QUANT=0.01`, `PRICE_QUANT=1e-8`, `RATE_QUANT=1e-12`); batch pricing packs `(N, M)` `float64` NumPy arrays.

## 5 Invariants, Concurrency & Edge Conditions
Automated Hypothesis and unit tests verify: $|P(y(P))-P|<10^{-8}$; par bond $P_{\text{clean}}=100$ when $c=y$ on coupon dates; strict price-yield monotonicity; exact `Decimal` $\sum CF_i DF_i = P_{\text{dirty}}$; $0 \le \text{accrued} \le CF_{\text{coupon}}$; ISDA day-count vectors (Feb 28/29, leap years); scalar-vectorized parity; explicit errors for matured/invalid inputs and constant-price trade data; and 40 concurrent API requests across 8 threads with zero shared mutable state.

## 6 Empirical Benchmarks
Measured on Windows 11 AMD64, Intel 8 logical cores, 7.77 GB RAM, Python 3.12.13, NumPy 2.5.5, seed `42` (`bench/results.md`):
- **Single-Bond Warm Latency (N=1,000)**: `price_from_yield` p50 `671.6 us` (p99 `1077.83 us`); `yield_from_price` p50 `1340.05 us` (p99 `2402.45 us`); `risk_metrics` p50 `2091.9 us`; cold schedule p50 `165.6 us`.
- **Vectorized Batch**: `444,523.5` bonds/s (1k), `352,934.1` bonds/s (10k), `324,101.8` bonds/s (100k in `308.55 ms`; peak traced RAM `139.42 MB`).
- **Vectorized vs Scalar (N=5,000)**: `35,743.84 ms` scalar vs `331.25 ms` E2E (**107.9x**) and `36.23 ms` kernel (**986.6x**).
- **YTM Solver (N=1,000, -20%..+40%)**: p50 `7.0`, p95 `16.0`, p99 `22.0`, max `28` iterations (897 Newton, 103 Brent).

## 7 Trade-Off Analysis & Scalability Limits
At 10x scale (1M+ bonds, 60 periods), dense `(N, M)` temporaries exceed L3 cache (~1.5–2 GB RAM) and Python object packing dominates. Remediation: (1) stream 32k-bond slices into reusable buffers, (2) fuse calculations in a Numba/Rust-PyO3 SIMD kernel, (3) canonicalize schedule cache keys without `bond_id`/`face_value`, and (4) shard batches across async workers via Arrow IPC.

## 8 AI Assistance Audit Log
Built with Antigravity (Gemini), verified via `pytest`, `hypothesis`, `mypy --strict`, and `ruff`. Real defects caught and fixed (`AI_AUDIT_NOTES.md`):
1. **28-Digit Decimal ULP Mismatch**: Hypothesis exposed `clean + accrued != dirty` by `1e-26` on `ACT/365F`; fixed by quantizing `accrued_interest` to `1e-12` (`RATE_QUANT`).
2. **YTM Bracketing `OverflowError`**: Benchmarking 30Y bonds at `-20%` overflowed `(2.5e-8)**(-120)` at `grid_lo = -f + 1e-7`; fixed with maturity-aware `safe_lower_domain` and `math.log`/`math.exp` guards.
3. **Mypy `no-any-return`**: `sum()` in solver closures inferred `Any`; replaced with `math.fsum()`.
