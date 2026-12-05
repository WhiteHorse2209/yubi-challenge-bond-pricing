# AI Assistance Audit Log

**Tools Used**: Antigravity AI coding assistant (Gemini), `uv`, `pytest`, `hypothesis`, `mypy --strict`, `ruff`.

Every core mathematical formula, edge case, and benchmark number was verified by automated execution. Below are the real defects encountered and resolved during development:

## Incident 1: 28-Digit Decimal ULP Mismatch Between `clean_price + accrued_interest` and `dirty_price`
- **Caught during**: Phase 3 Hypothesis property-based test (`test_pricing_invariants_property`).
- **Symptom**: `clean_price + accrued_interest == dirty_price` failed by `1e-26` (1 ULP at digit 28) on `ACT/365F` when `dirty_price = 97.5909...` (2 integer digits, 26 fractional digits) and `accrued_interest = 0.36493...` (0 integer digits, 28 fractional digits).
- **Root Cause**: Subtracting a 28-fractional-digit `accrued_interest` from a 26-fractional-digit `dirty_price` under 28-significant-digit `DECIMAL_CONTEXT` truncated the bottom 2 digits of `accrued_interest` in `clean_price`, breaking exact additive parity.
- **Fix**: Quantized `accrued_interest` to `RATE_QUANT` (`1e-12`) inside `prepare_settlement()` (`src/pricing/engine.py`), leaving 16+ digits of headroom in `DECIMAL_CONTEXT` (`prec=28`) so `clean_price + accrued_interest == dirty_price` holds with 0 ULP error up to trillion-dollar notionals.

## Incident 2: Mypy `no-any-return` in YTM Float Objective Closure
- **Caught during**: Phase 3 `mypy --strict` check.
- **Root Cause**: `sum(cf * (base ** (-tau)) ...)` inferred `Any` return type in strict mode.
- **Fix**: Replaced `sum(...)` with `math.fsum(...)`, improving both numerical summation accuracy inside the solver and strict static typing.

## Incident 3: `OverflowError` in YTM Bracketing Fallback on Deeply Negative Yields / Long Maturities
- **Caught during**: Phase 7 solver iteration distribution benchmark (`bench_solver_iterations`, N=1,000 bonds with yields down to `-20%` and maturities up to 30Y).
- **Symptom**: `OverflowError: (34, 'Result too large')` at `base ** (-tau)` inside `obj(y_val)`.
- **Root Cause**: In `_solve_scalar_root` (`src/pricing/engine.py`), the fallback bracketing grid used `grid_lo = lower_domain + 1e-7` (`-f_int + 1e-7`). On a 30Y quarterly bond (`tau = 120`), evaluating `(2.5e-8) ** (-120)` equals `~10^912`, exceeding IEEE-754 `float64` max (`~1.8e308`).
- **Fix**: Computed a maturity-aware `safe_lower_domain = -f_int * (1.0 - math.exp(-650.0 / max(1.0, max(taus_f))))` so discount factors remain finite (`<= exp(650)`), and guarded `obj`/`dobj` using `math.log`/`math.exp` overflow checks. Added an explicit regression test (`test_long_maturity_negative_yield_no_overflow`) in `tests/test_pricing.py`.

## Incident 4: Premature Maturity Rejection on Holiday-Adjusted Final Payment Date
- **Caught during**: Phase 6 edge-case testing (`test_holiday_adjusted_maturity_and_stub_pricing`).
- **Root Cause**: `prepare_settlement()` raised `PricingError` on `settlement_date >= term_sheet.maturity_date` before checking whether `BusinessDayConvention.FOLLOWING` pushed the final `payment_date` past `maturity_date`.
- **Fix**: Moved maturity validation to `if not future_flows:` after schedule generation so settlements between unadjusted `maturity_date` and adjusted `payment_date` value cleanly.
