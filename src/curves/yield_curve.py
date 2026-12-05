"""Yield-curve representation, interpolation, ingestion, and par bootstrapping."""

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from models.enums import InterpolationMethod
from models.errors import CurveError
from models.numerics import DECIMAL_CONTEXT, ONE, ZERO, d_exp, d_ln, to_decimal


@dataclass(frozen=True, slots=True)
class CurvePoint:
    """Single tenor-rate observation on a yield curve."""

    tenor_years: Decimal
    rate: Decimal


@dataclass(frozen=True, slots=True)
class _CubicSegment:
    a: Decimal
    b: Decimal
    c: Decimal
    d: Decimal


def _build_natural_cubic_spline(
    xs: list[Decimal],
    ys: list[Decimal],
) -> tuple[_CubicSegment, ...]:
    """Build natural cubic spline coefficients using exact Decimal arithmetic."""
    n = len(xs) - 1
    if n < 1:
        return ()
    if n == 1:
        slope = DECIMAL_CONTEXT.divide(ys[1] - ys[0], xs[1] - xs[0])
        return (_CubicSegment(a=ys[0], b=slope, c=ZERO, d=ZERO),)

    h = [xs[i + 1] - xs[i] for i in range(n)]
    alpha = [ZERO] * (n + 1)
    for i in range(1, n):
        term1 = DECIMAL_CONTEXT.divide(Decimal(3) * (ys[i + 1] - ys[i]), h[i])
        term2 = DECIMAL_CONTEXT.divide(Decimal(3) * (ys[i] - ys[i - 1]), h[i - 1])
        alpha[i] = term1 - term2

    l_vec = [ONE] * (n + 1)
    mu = [ZERO] * (n + 1)
    z = [ZERO] * (n + 1)

    for i in range(1, n):
        l_vec[i] = Decimal(2) * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1]
        if l_vec[i] == ZERO:
            raise CurveError("Singular tridiagonal system while building cubic spline.")
        mu[i] = DECIMAL_CONTEXT.divide(h[i], l_vec[i])
        z[i] = DECIMAL_CONTEXT.divide(alpha[i] - h[i - 1] * z[i - 1], l_vec[i])

    c = [ZERO] * (n + 1)
    b = [ZERO] * n
    d = [ZERO] * n
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = DECIMAL_CONTEXT.divide(ys[j + 1] - ys[j], h[j]) - DECIMAL_CONTEXT.divide(
            h[j] * (c[j + 1] + Decimal(2) * c[j]), Decimal(3)
        )
        d[j] = DECIMAL_CONTEXT.divide(c[j + 1] - c[j], Decimal(3) * h[j])

    return tuple(_CubicSegment(a=ys[i], b=b[i], c=c[i], d=d[i]) for i in range(n))


class YieldCurve:
    """Deterministic continuous-zero yield curve with pluggable interpolation."""

    def __init__(
        self,
        points: Sequence[CurvePoint],
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR,
        curve_id: str = "CURVE",
    ) -> None:
        if not points:
            raise CurveError("Yield curve must contain at least one point.")

        validated: list[CurvePoint] = []
        prev_t: Decimal | None = None
        for pt in points:
            if not pt.tenor_years.is_finite() or pt.tenor_years <= ZERO:
                raise CurveError(f"Curve tenor must be finite and > 0; got {pt.tenor_years}.")
            if not pt.rate.is_finite() or pt.rate <= Decimal("-1"):
                raise CurveError(f"Curve rate must be finite and > -1; got {pt.rate}.")
            if prev_t is not None and pt.tenor_years <= prev_t:
                raise CurveError("Curve tenors must be strictly increasing.")
            prev_t = pt.tenor_years
            validated.append(pt)

        self.curve_id = curve_id
        self.interpolation = interpolation
        self.points: tuple[CurvePoint, ...] = tuple(validated)
        self._tenors = [p.tenor_years for p in validated]
        self._rates = [p.rate for p in validated]
        self._spline: tuple[_CubicSegment, ...] = (
            _build_natural_cubic_spline(self._tenors, self._rates)
            if interpolation == InterpolationMethod.CUBIC_SPLINE
            else ()
        )

    def zero_rate(self, tenor_years: Decimal) -> Decimal:
        """Interpolate continuous zero rate at ``tenor_years`` (flat extrapolation)."""
        if not tenor_years.is_finite() or tenor_years < ZERO:
            raise CurveError(f"tenor_years must be finite and >= 0; got {tenor_years}.")
        if len(self._tenors) == 1 or tenor_years <= self._tenors[0]:
            return self._rates[0]
        if tenor_years >= self._tenors[-1]:
            return self._rates[-1]

        # Binary search for bracket [i, i+1]
        lo = 0
        hi = len(self._tenors) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._tenors[mid] <= tenor_years:
                lo = mid
            else:
                hi = mid

        t0, t1 = self._tenors[lo], self._tenors[hi]
        r0, r1 = self._rates[lo], self._rates[hi]

        if tenor_years == t0:
            return r0
        if tenor_years == t1:
            return r1

        w = DECIMAL_CONTEXT.divide(tenor_years - t0, t1 - t0)

        if self.interpolation == InterpolationMethod.LINEAR:
            return r0 + w * (r1 - r0)

        if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            # ln(DF(t)) = -r(t)*t interpolated linearly between -r0*t0 and -r1*t1
            neg_rt = (ONE - w) * (r0 * t0) + w * (r1 * t1)
            return DECIMAL_CONTEXT.divide(neg_rt, tenor_years)

        if self.interpolation == InterpolationMethod.CUBIC_SPLINE:
            seg = self._spline[lo]
            dx = tenor_years - t0
            return seg.a + dx * (seg.b + dx * (seg.c + dx * seg.d))

        raise CurveError(f"Unsupported interpolation method: {self.interpolation}")

    def discount_factor(self, tenor_years: Decimal) -> Decimal:
        """Compute continuous-compounding discount factor ``exp(-r(t) * t)``."""
        if tenor_years == ZERO:
            return ONE
        r = self.zero_rate(tenor_years)
        return d_exp(-DECIMAL_CONTEXT.multiply(r, tenor_years))

    @classmethod
    def from_records(
        cls,
        records: Sequence[dict[str, object]],
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR,
        curve_id: str = "CURVE",
        *,
        is_par_curve: bool = False,
        par_frequency: int = 2,
    ) -> "YieldCurve":
        """Construct a ``YieldCurve`` from parsed JSON/CSV dictionary records."""
        points: list[CurvePoint] = []
        for idx, row in enumerate(records):
            if "tenor_years" not in row or "rate" not in row:
                raise CurveError(f"Row {idx} missing required keys 'tenor_years' and 'rate'.")
            try:
                t = to_decimal(row["tenor_years"], allow_float=True)  # type: ignore[arg-type]
                r = to_decimal(row["rate"], allow_float=True)  # type: ignore[arg-type]
            except ValueError as exc:
                raise CurveError(f"Invalid numeric value in curve row {idx}: {exc}") from exc
            points.append(CurvePoint(tenor_years=t, rate=r))

        if is_par_curve:
            return bootstrap_par_curve(
                points,
                frequency=par_frequency,
                interpolation=interpolation,
                curve_id=curve_id,
            )
        return cls(points, interpolation=interpolation, curve_id=curve_id)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR,
        curve_id: str | None = None,
        *,
        is_par_curve: bool = False,
        par_frequency: int = 2,
    ) -> "YieldCurve":
        """Load a yield curve from a CSV file with ``tenor_years,rate`` header."""
        p = Path(path)
        if not p.exists():
            raise CurveError(f"Curve CSV file not found: {p}")
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or not {"tenor_years", "rate"}.issubset(reader.fieldnames):
                raise CurveError("CSV must contain 'tenor_years' and 'rate' columns.")
            rows: list[dict[str, object]] = [dict(r) for r in reader]
        return cls.from_records(
            rows,
            interpolation=interpolation,
            curve_id=curve_id or p.stem,
            is_par_curve=is_par_curve,
            par_frequency=par_frequency,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR,
        curve_id: str | None = None,
        *,
        is_par_curve: bool = False,
        par_frequency: int = 2,
    ) -> "YieldCurve":
        """Load a yield curve from a JSON file (list of points or ``{"points": [...]}``)."""
        p = Path(path)
        if not p.exists():
            raise CurveError(f"Curve JSON file not found: {p}")
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CurveError(f"Malformed curve JSON in {p}: {exc}") from exc
        if isinstance(payload, dict) and "points" in payload:
            records = payload["points"]
            cid = curve_id or str(payload.get("curve_id", p.stem))
            interp_raw = payload.get("interpolation")
            if interp_raw is not None:
                interpolation = InterpolationMethod(str(interp_raw))
        elif isinstance(payload, list):
            records = payload
            cid = curve_id or p.stem
        else:
            raise CurveError("Curve JSON must be a list of points or an object with 'points'.")
        if not isinstance(records, list):
            raise CurveError("Curve 'points' must be a JSON array.")
        return cls.from_records(
            records,
            interpolation=interpolation,
            curve_id=cid,
            is_par_curve=is_par_curve,
            par_frequency=par_frequency,
        )


def bootstrap_par_curve(
    par_points: Sequence[CurvePoint],
    *,
    frequency: int = 2,
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    curve_id: str = "BOOTSTRAPPED",
) -> YieldCurve:
    """Bootstrap continuous zero rates sequentially from par yield quotes.

    Intermediate missing coupon tenors on the ``1 / frequency`` grid are filled
    by linear interpolation of par yields prior to sequential discount-factor
    extraction:

        DF(t_m) = (1 - (c_m / f) * sum_{j=1}^{m-1} DF(t_j)) / (1 + c_m / f)
    """
    if frequency not in (1, 2, 4, 12):
        raise CurveError(f"Par bootstrapping requires frequency in (1,2,4,12); got {frequency}.")
    if not par_points:
        raise CurveError("Par curve requires at least one point.")

    # Validate strictly increasing positive tenors via temporary curve
    par_interp = YieldCurve(par_points, interpolation=InterpolationMethod.LINEAR, curve_id=curve_id)
    dt = DECIMAL_CONTEXT.divide(ONE, Decimal(frequency))
    max_t = par_interp._tenors[-1]
    n_steps = int((max_t * Decimal(frequency)).to_integral_value())
    if n_steps < 1 or Decimal(n_steps) * dt != max_t:
        raise CurveError(
            f"Maximum par tenor ({max_t}) must be a positive multiple of 1/{frequency}."
        )

    dfs: list[Decimal] = []
    sum_dfs = ZERO
    zero_points: list[CurvePoint] = []
    f_dec = Decimal(frequency)

    for m in range(1, n_steps + 1):
        t_m = Decimal(m) * dt
        c_m = par_interp.zero_rate(t_m)
        coupon_per_period = DECIMAL_CONTEXT.divide(c_m, f_dec)
        denom = ONE + coupon_per_period
        if denom <= ZERO:
            raise CurveError(f"Non-positive par denominator at tenor {t_m}.")
        df_m = DECIMAL_CONTEXT.divide(ONE - coupon_per_period * sum_dfs, denom)
        if df_m <= ZERO:
            raise CurveError(f"Negative/zero bootstrapped discount factor at tenor {t_m}.")
        dfs.append(df_m)
        sum_dfs += df_m
        r_m = -DECIMAL_CONTEXT.divide(d_ln(df_m), t_m)
        zero_points.append(CurvePoint(tenor_years=t_m, rate=r_m))

    return YieldCurve(zero_points, interpolation=interpolation, curve_id=curve_id)
