"""Vectorized NumPy batch pricing engine with exact scalar Decimal parity."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from models import (
    BondTermSheet,
    PricingError,
    quantize_price,
)
from pricing.engine import SettlementContext, prepare_settlement
from schedule import HolidayCalendar


@dataclass(frozen=True, slots=True)
class BatchPricingItem:
    """Single bond valuation input for batch pricing."""

    term_sheet: BondTermSheet
    settlement_date: date
    yield_to_maturity: Decimal


@dataclass(frozen=True, slots=True)
class BatchPricingOutput:
    """Vectorized batch output arrays (NumPy float64) with Decimal boundary helpers."""

    bond_ids: tuple[str, ...]
    clean_prices: NDArray[np.float64]
    dirty_prices: NDArray[np.float64]
    accrued_interests: NDArray[np.float64]
    macaulay_durations: NDArray[np.float64]
    modified_durations: NDArray[np.float64]
    convexities: NDArray[np.float64]
    dv01s: NDArray[np.float64]

    def clean_price_decimal(self, index: int) -> Decimal:
        """Return boundary-quantized Decimal clean price for bond at ``index``."""
        return quantize_price(Decimal(str(float(self.clean_prices[index]))))

    def dirty_price_decimal(self, index: int) -> Decimal:
        """Return boundary-quantized Decimal dirty price for bond at ``index``."""
        return quantize_price(Decimal(str(float(self.dirty_prices[index]))))


@dataclass(frozen=True, slots=True)
class PreparedBatchArrays:
    """Pre-packed contiguous NumPy arrays ready for high-throughput vectorized pricing."""

    bond_ids: tuple[str, ...]
    cf_matrix: NDArray[np.float64]
    tau_matrix: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]
    accrued: NDArray[np.float64]
    freqs: NDArray[np.float64]
    yields: NDArray[np.float64]


def prepare_batch_arrays(
    items: Sequence[BatchPricingItem],
    calendar: HolidayCalendar | None = None,
) -> PreparedBatchArrays:
    """Resolve and cache schedules/contexts once, then pack padded NumPy matrices."""
    if not items:
        raise PricingError("Batch pricing items cannot be empty.")

    ctx_cache: dict[tuple[BondTermSheet, date], SettlementContext] = {}
    contexts: list[SettlementContext] = []
    yields_list: list[float] = []

    max_len = 0
    for item in items:
        key = (item.term_sheet, item.settlement_date)
        ctx = ctx_cache.get(key)
        if ctx is None:
            ctx = prepare_settlement(item.term_sheet, item.settlement_date, calendar=calendar)
            ctx_cache[key] = ctx
        contexts.append(ctx)
        yields_list.append(float(item.yield_to_maturity))
        if len(ctx.future_flows) > max_len:
            max_len = len(ctx.future_flows)

    n = len(items)
    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    tau_mat = np.zeros((n, max_len), dtype=np.float64)
    mask_mat = np.zeros((n, max_len), dtype=np.bool_)
    accrued = np.zeros(n, dtype=np.float64)
    freqs = np.zeros(n, dtype=np.float64)

    for i, ctx in enumerate(contexts):
        m = len(ctx.future_flows)
        cf_mat[i, :m] = [float(cf.total_amount) for cf in ctx.future_flows]
        tau_mat[i, :m] = [float(t) for t in ctx.taus]
        mask_mat[i, :m] = True
        accrued[i] = float(ctx.accrued_interest)
        freqs[i] = float(ctx.compounding_freq)

    return PreparedBatchArrays(
        bond_ids=tuple(item.term_sheet.bond_id for item in items),
        cf_matrix=cf_mat,
        tau_matrix=tau_mat,
        valid_mask=mask_mat,
        accrued=accrued,
        freqs=freqs,
        yields=np.asarray(yields_list, dtype=np.float64),
    )


def price_prepared_batch(arrays: PreparedBatchArrays) -> BatchPricingOutput:
    """Run pure vectorized NumPy pricing and risk calculation on packed arrays."""
    base = 1.0 + arrays.yields / arrays.freqs
    if np.any(base <= 0.0):
        raise PricingError("Batch contains yield implying non-positive compounding factor.")

    bump = 1e-4
    base_dn = 1.0 + (arrays.yields - bump) / arrays.freqs
    base_up = 1.0 + (arrays.yields + bump) / arrays.freqs
    if np.any(base_dn <= 0.0):
        base_dn = np.maximum(base_dn, 1e-9)

    df = np.where(arrays.valid_mask, np.power(base[:, None], -arrays.tau_matrix), 0.0)
    pv = arrays.cf_matrix * df
    dirty = np.sum(pv, axis=1)
    clean = dirty - arrays.accrued

    years = arrays.tau_matrix / arrays.freqs[:, None]
    mac_dur = np.sum(pv * years, axis=1) / dirty
    mod_dur = mac_dur / base
    convexity = np.sum(pv * arrays.tau_matrix * (arrays.tau_matrix + 1.0), axis=1) / (
        dirty * (arrays.freqs**2) * (base**2)
    )

    df_dn = np.where(arrays.valid_mask, np.power(base_dn[:, None], -arrays.tau_matrix), 0.0)
    df_up = np.where(arrays.valid_mask, np.power(base_up[:, None], -arrays.tau_matrix), 0.0)
    dirty_dn = np.sum(arrays.cf_matrix * df_dn, axis=1)
    dirty_up = np.sum(arrays.cf_matrix * df_up, axis=1)
    dv01 = 0.5 * (dirty_dn - dirty_up)

    return BatchPricingOutput(
        bond_ids=arrays.bond_ids,
        clean_prices=clean,
        dirty_prices=dirty,
        accrued_interests=arrays.accrued,
        macaulay_durations=mac_dur,
        modified_durations=mod_dur,
        convexities=convexity,
        dv01s=dv01,
    )


def price_batch_vectorized(
    items: Sequence[BatchPricingItem],
    calendar: HolidayCalendar | None = None,
) -> BatchPricingOutput:
    """Price an arbitrary portfolio of bonds using vectorized NumPy arrays."""
    prepared = prepare_batch_arrays(items, calendar=calendar)
    return price_prepared_batch(prepared)


def build_synthetic_batch_arrays(
    n_bonds: int,
    *,
    seed: int = 42,
    max_periods: int = 20,
) -> PreparedBatchArrays:
    """Deterministically build ``n_bonds`` vectorized cash-flow arrays for large benchmarks.

    All cash flows are generated from exact integer-scaled coupons and face values
    (100 par, semi-annual/annual/quarterly) with seeded yields and fractional
    accrual timing, ensuring identical inputs can also be fed to the scalar engine.
    """
    if n_bonds < 1:
        raise PricingError("n_bonds must be >= 1.")

    rng = np.random.default_rng(seed)
    freq_choices = np.array([1, 2, 4], dtype=np.int64)
    freqs_int = rng.choice(freq_choices, size=n_bonds)
    freqs = freqs_int.astype(np.float64)

    # Coupon in basis points (integer-scaled exact money: 200..900 bps)
    cpn_bps = rng.integers(200, 901, size=n_bonds)
    ytm_bps = rng.integers(150, 951, size=n_bonds)
    n_periods = rng.integers(2, max_periods + 1, size=n_bonds)
    w_frac = rng.integers(1, 181, size=n_bonds) / 180.0

    # Exact cash flow per period = 100 * (cpn_bps / 10000) / freq
    face = 100.0
    cpn_amt = face * (cpn_bps / 10000.0) / freqs

    idx = np.arange(max_periods, dtype=np.float64)[None, :]
    valid_mask = idx < n_periods[:, None]
    tau_matrix = np.where(valid_mask, w_frac[:, None] + idx, 0.0)

    is_last = idx == (n_periods[:, None] - 1)
    cf_matrix = np.where(valid_mask, cpn_amt[:, None], 0.0) + np.where(is_last, face, 0.0)
    accrued = cpn_amt * (1.0 - w_frac)

    return PreparedBatchArrays(
        bond_ids=tuple(f"SIM_{i}" for i in range(n_bonds)),
        cf_matrix=cf_matrix,
        tau_matrix=tau_matrix,
        valid_mask=valid_mask,
        accrued=accrued,
        freqs=freqs,
        yields=ytm_bps / 10000.0,
    )
