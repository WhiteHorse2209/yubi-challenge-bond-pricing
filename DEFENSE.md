# Engineering Defense Notes

## Part A: 15 Platform Team Questions & Crisp Answers

1. **Why use `Decimal(prec=28, ROUND_HALF_EVEN)` for scalar pricing when `float64` is much faster?**
   Binary IEEE-754 floats cannot represent base-10 fractions like `0.0525` or `0.01` exactly, causing penny/basis-point rounding drift on billion-dollar notionals and failing exact cash-flow reconciliation (`sum(CF_i * DF_i) == dirty_price`). `Decimal` guarantees exact auditability for settlement while the NumPy path handles high-throughput portfolio analytics.

2. **How did you reconcile the 1-ULP difference between `clean_price + accrued_interest` and `dirty_price`?**
   Hypothesis caught a `1e-26` discrepancy on `ACT/365F` because `accrued_interest` carried 28 fractional digits while `dirty_price` (~100) only kept 26 fractional digits under `prec=28`. Quantizing `accrued_interest` to `RATE_QUANT` (`1e-12`) provides 16+ digits of headroom so `clean + accrued == dirty` holds with zero ULP error up to trillion-dollar notionals.

3. **Why allow `float` inside `yield_from_price` and `z_spread`, and how do you guarantee accuracy?**
   Transcendental root-finding converges in ~7 iterations in C-speed `float64`, whereas pure `Decimal` Brent iterations are ~30x slower. We quantize the `float64` root to `Decimal("1e-12")` at the boundary and run up to 2 `Decimal` Newton polish steps so `Price(Yield(P))` round-trips well within `1e-10` (far tighter than the `1e-8` SLA).

4. **Why did your YTM solver initially hit `OverflowError` on 30Y negative-yield bonds, and how is it fixed?**
   The fallback grid probed `-f_int + 1e-7`. On a 30Y quarterly bond (`tau = 120`), `(2.5e-8)^(-120)` is `~10^912`, overflowing `float64`. We now compute a maturity-aware `safe_lower_domain = -f_int * (1 - exp(-650 / max_tau))` and guard `exp(-tau * log(base))` so `OverflowError` is mathematically impossible.

5. **How do you guarantee the Par Bond invariant (`coupon == yield => clean_price == 100`)?**
   For `30/360_US` and `30E/360`, regular coupon periods have `accrual_fraction == 1 / frequency`, matching the periodic compounding discount factor `(1 + y / f)^(-k)`. By geometric series telescoping, `PV == face_value` identically on any coupon date, even for amortizing bonds.

6. **How does `30/360 (US)` handle Feb 28/29 and month-end dates?**
   Per SIA/NASD Bond Basis, if `start_date` is the last day of February (28 in non-leap, 29 in leap), `D1` becomes `30`, and if `end_date` is also the last day of February, `D2` becomes `30`. Standard 31st-day clamping (`D2=30` only if `D1 >= 30`) is then applied.

7. **How is schedule generation made both deterministic and fast across repeated valuations?**
   Schedules are rolled backward from `maturity_date` preserving month-end alignment, returning immutable frozen `BondSchedule` objects. Built-in and static calendars are frozen dataclasses, allowing thread-safe `functools.lru_cache(maxsize=4096)` memoization without shared mutable state.

8. **How do built-in calendars (`US_SIFMA`, `TARGET`) avoid hardcoded year limits for 100-year bonds?**
   Instead of finite lookup tables, `USSifmaCalendar` and `TargetCalendar` compute fixed observed holidays, Nth-weekday holidays, and Gregorian Easter computus (Good Friday / Easter Monday) algorithmically for any year `1..9999`.

9. **How does par-curve bootstrapping handle sparse tenors (e.g., 2Y, 5Y, 10Y)?**
   Par yields are first linearly interpolated onto the uniform `1 / frequency` coupon grid, then discount factors are extracted sequentially via `DF(t_m) = (1 - (c_m/f) * sum_{j<m} DF(t_j)) / (1 + c_m/f)`, guaranteeing exact par-bond repricing (`clean == 100`) at every input tenor.

10. **How do you prove exact parity between the scalar `Decimal` path and the vectorized NumPy path?**
    `tests/test_batch.py` prices 120 heterogeneous bonds (varied frequencies, day-counts, amortizations, and calendars) through both paths and asserts exact equality after `PRICE_QUANT` (`1e-8`) boundary quantization, plus `< 1e-10` duration and `< 1e-9` DV01 agreement.

11. **Why does the log-log elasticity optimizer require `unit_cost` for interior optima?**
    With gross revenue $R(P) = A P^{E+1}$, if $E < -1$ (elastic demand), $R'(P) < 0$ everywhere so the optimum always hits `min_price`. Including dealer/funding cost $c > 0$ makes $R(P) = (P - c) A P^E$ strictly unimodal with unique interior optimum $P^* = \frac{E}{E+1} c$, which we evaluate alongside `[min_price, max_price]` boundaries.

12. **How are `Student-t` confidence intervals computed without adding heavy `scipy` dependencies?**
    `src/elasticity/demand.py` evaluates the exact regularized incomplete beta function via Lentz continued fractions and inverts the two-tailed Student-t CDF via bisection (`student_t_critical`), matching textbook tables to `< 1e-10` with zero extra runtime wheel bloat.

13. **Is the FastAPI service thread-safe under concurrent load?**
    Yes. There is no mutable global state; `BondTermSheet`, `BondSchedule`, and `YieldCurve` are immutable after construction, and CPython's `lru_cache` is internally locked. `test_api_domain_errors_and_concurrent_thread_safety` verifies 40 concurrent requests across 8 threads return bit-identical outputs.

14. **Why is `Prepare` vs `Kernel` separated in the batch benchmarks?**
    In real portfolios, schedule packing (`prepare_batch_arrays`) happens once per day/book while pricing (`price_prepared_batch`) runs repeatedly across market scenarios (spot shocks, VaR, Monte Carlo). Separating them shows both cold E2E (`114.5x`) and scenario-reprice (`798.8x`) speedups.

15. **What prevents dependency drift or non-reproducible builds?**
    Every dependency in `pyproject.toml` is pinned with `==`, locked in `uv.lock`, built on `python:3.12.13-slim-bookworm` pinned by SHA256 digest in `Dockerfile`, and enforced in CI (`uv sync --frozen`).

---

## Part B: 3 Modified-Constraint Extension Guides

### Scenario 1: Add a New Day-Count Convention (`ACT/ACT (ICMA)`)
- **Where to change**:
  1. `src/models/enums.py`: Add `ACT_ACT_ICMA = "ACT/ACT_ICMA"` to `DayCountConvention`.
  2. `src/daycount/conventions.py`: Add an optional `ref_start: date | None = None, ref_end: date | None = None, frequency: int | None = None` signature to `year_fraction` (default `None` to remain backward-compatible) and implement `actual_days / (frequency * notional_period_days)`.
  3. `src/schedule/generator.py` & `src/pricing/engine.py`: Pass `(accrual_start_unadjusted, accrual_end_unadjusted, int(term_sheet.frequency))` into `year_fraction` when computing stub/elapsed fractions.
  4. `tests/test_daycount.py`: Add ICMA reference vectors (e.g., stub vs regular coupon periods).

### Scenario 2: Add Sinking-Fund Percentage Amortization or Semi-Annual Stub Alignment
- **Where to change**:
  1. `src/models/enums.py`: Add `SINKING_FUND = "SINKING_FUND"` to `AmortizationType` (or extend `StubType`).
  2. `src/models/bond.py`: Add optional `sinking_rate: Decimal = ZERO` field to `BondTermSheet` and validate `0 <= sinking_rate <= 1` in `__post_init__`.
  3. `src/schedule/generator.py`: Update `_compute_principal_schedule()` to amortize `face_value * sinking_rate` per period until maturity (absorbing remaining principal on the final payment date so `sum(principal) == face_value` remains exact).
  4. `src/api/schemas.py` & `tests/test_schedule.py`: Expose field in `BondTermSheetSchema` and verify principal conservation invariant.

### Scenario 3: Add Callable Bond Support (Yield-to-Worst & Option-Adjusted Pricing)
- **Where to change**:
  1. `src/models/bond.py`: Add `call_schedule: tuple[tuple[date, Decimal], ...] = ()` (`(call_date, call_price)`) to `BondTermSheet` with validation (`issue_date < call_date <= maturity_date`, `call_price > 0`).
  2. `src/pricing/engine.py`: Add `yield_to_call(term_sheet, settlement_date, clean_price, call_date, call_price)` by truncating `future_flows` at `call_date` and replacing remaining principal with `call_price`, then add `yield_to_worst()` returning `min(ytm, *ytcs)`. Update `risk_metrics()` to compute effective duration/convexity via finite-difference shocks over truncated call scenarios.
  3. `src/api/app.py` & `tests/test_pricing.py`: Add `call_schedule` to `RiskRequest` / `YieldResponse` and test negative-convexity behavior when `clean_price` approaches `call_price`.
