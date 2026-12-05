"""Reproducible benchmark suite for single-bond latency, batch throughput, and solver stats."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)
from pricing import (
    BatchPricingItem,
    build_synthetic_batch_arrays,
    prepare_batch_arrays,
    price_from_yield,
    price_prepared_batch,
    risk_metrics,
    solve_yield_with_details,
)
from schedule import clear_schedule_cache, generate_schedule

SEED = 42


def _get_total_ram_gb() -> float | None:
    if sys.platform == "win32":

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullTotalPhys / (1024**3), 2)
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    return None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bench_single_bond_latency(n_iters: int = 1000) -> dict[str, dict[str, float]]:
    """Measure p50/p95/p99 latency in microseconds for warm/cold scalar operations."""
    bond = BondTermSheet(
        bond_id="BENCH_5Y",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.055"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar_id="US_SIFMA",
    )
    settle = date(2025, 4, 15)
    ytm = Decimal("0.0525")

    # Warm up cache
    priced = price_from_yield(bond, settle, ytm)

    def measure(fn: object) -> dict[str, float]:
        samples_us: list[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter_ns()
            fn()  # type: ignore[operator]
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            samples_us.append(dt_us)
        samples_us.sort()
        return {
            "p50_us": round(_percentile(samples_us, 50), 2),
            "p95_us": round(_percentile(samples_us, 95), 2),
            "p99_us": round(_percentile(samples_us, 99), 2),
            "mean_us": round(statistics.fmean(samples_us), 2),
        }

    warm_price = measure(lambda: price_from_yield(bond, settle, ytm))
    warm_yield = measure(lambda: solve_yield_with_details(bond, settle, priced.clean_price))
    warm_risk = measure(lambda: risk_metrics(bond, settle, ytm))

    cold_samples_us: list[float] = []
    for _ in range(200):
        clear_schedule_cache()
        t0 = time.perf_counter_ns()
        generate_schedule(bond)
        cold_samples_us.append((time.perf_counter_ns() - t0) / 1000.0)
    cold_samples_us.sort()
    cold_sched = {
        "p50_us": round(_percentile(cold_samples_us, 50), 2),
        "p95_us": round(_percentile(cold_samples_us, 95), 2),
        "p99_us": round(_percentile(cold_samples_us, 99), 2),
        "mean_us": round(statistics.fmean(cold_samples_us), 2),
    }
    return {
        "price_from_yield_warm": warm_price,
        "yield_from_price_warm": warm_yield,
        "risk_metrics_warm": warm_risk,
        "schedule_cold": cold_sched,
    }


def bench_batch_and_memory() -> dict[str, object]:
    """Measure vectorized batch throughput for 1k/10k/100k bonds and peak memory."""
    batch_stats: dict[str, dict[str, float]] = {}
    for n_bonds in (1_000, 10_000, 100_000):
        arrays = build_synthetic_batch_arrays(n_bonds, seed=SEED)
        # Warm-up once
        _ = price_prepared_batch(arrays)

        runs_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = price_prepared_batch(arrays)
            runs_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = statistics.median(runs_ms)
        batch_stats[str(n_bonds)] = {
            "median_ms": round(median_ms, 3),
            "throughput_bonds_per_sec": round(n_bonds / (median_ms / 1000.0), 1),
        }

    # Measure memory for 100k batch build + execution
    tracemalloc.start()
    arrays_100k = build_synthetic_batch_arrays(100_000, seed=SEED)
    out_100k = price_prepared_batch(arrays_100k)
    cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del arrays_100k, out_100k

    # Scalar vs Vectorized comparison on N=5,000 heterogeneous bonds (50 unique term sheets)
    n_cmp = 5_000
    issue = date(2024, 1, 15)
    templates = [
        BondTermSheet(
            bond_id=f"CMP_{k}",
            face_value=Decimal("100"),
            coupon_rate=Decimal(300 + k * 8) / Decimal(10000),
            frequency=Frequency.SEMI_ANNUAL if k % 2 == 0 else Frequency.QUARTERLY,
            issue_date=issue,
            maturity_date=date(issue.year + 2 + (k % 10), issue.month, issue.day),
            day_count=DayCountConvention.THIRTY_360_US,
        )
        for k in range(50)
    ]
    items = [
        BatchPricingItem(
            term_sheet=templates[i % 50],
            settlement_date=issue + timedelta(days=(i % 180)),
            yield_to_maturity=Decimal(250 + (i % 500)) / Decimal(10000),
        )
        for i in range(n_cmp)
    ]

    t_s0 = time.perf_counter()
    for it in items:
        _ = price_from_yield(it.term_sheet, it.settlement_date, it.yield_to_maturity)
        _ = risk_metrics(it.term_sheet, it.settlement_date, it.yield_to_maturity)
    scalar_s = time.perf_counter() - t_s0

    t_v_pack0 = time.perf_counter()
    packed = prepare_batch_arrays(items)
    t_v_kernel0 = time.perf_counter()
    _ = price_prepared_batch(packed)
    vec_kernel_s = time.perf_counter() - t_v_kernel0
    vec_e2e_s = time.perf_counter() - t_v_pack0

    return {
        "kernel_throughput": batch_stats,
        "memory_100k": {
            "current_mb": round(cur_bytes / (1024**2), 2),
            "peak_mb": round(peak_bytes / (1024**2), 2),
        },
        "scalar_vs_vectorized_5k": {
            "n_bonds": n_cmp,
            "scalar_ms": round(scalar_s * 1000.0, 2),
            "vectorized_e2e_ms": round(vec_e2e_s * 1000.0, 2),
            "vectorized_kernel_ms": round(vec_kernel_s * 1000.0, 2),
            "speedup_e2e": round(scalar_s / max(vec_e2e_s, 1e-9), 1),
            "speedup_kernel": round(scalar_s / max(vec_kernel_s, 1e-9), 1),
        },
    }


def bench_solver_iterations(n_bonds: int = 1000) -> dict[str, object]:
    """Measure YTM solver iteration counts and method distribution over diverse yields."""
    rng = np.random.default_rng(SEED)
    issue = date(2024, 1, 15)
    iters: list[int] = []
    methods: dict[str, int] = {"newton": 0, "brent": 0}

    for i in range(n_bonds):
        years = int(rng.integers(1, 31))
        freq = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY][i % 3]
        cpn = Decimal(int(rng.integers(0, 1200))) / Decimal(10000)
        ytm = Decimal(int(rng.integers(-2000, 4000))) / Decimal(10000)
        settle = issue + timedelta(days=int(rng.integers(0, 300)))
        bond = BondTermSheet(
            bond_id=f"SOLVE_{i}",
            face_value=Decimal("100"),
            coupon_rate=cpn,
            frequency=freq,
            issue_date=issue,
            maturity_date=date(issue.year + years, issue.month, issue.day),
            day_count=DayCountConvention.THIRTY_360_US,
        )
        px = price_from_yield(bond, settle, ytm)
        details = solve_yield_with_details(bond, settle, px.clean_price)
        iters.append(details.iterations)
        methods[details.method] = methods.get(details.method, 0) + 1

    iters_sorted = sorted(float(x) for x in iters)
    return {
        "n_bonds": n_bonds,
        "min": int(iters_sorted[0]),
        "p50": round(_percentile(iters_sorted, 50), 1),
        "p95": round(_percentile(iters_sorted, 95), 1),
        "p99": round(_percentile(iters_sorted, 99), 1),
        "max": int(iters_sorted[-1]),
        "mean": round(statistics.fmean(iters_sorted), 2),
        "methods": methods,
    }


def main() -> None:
    env = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": _get_total_ram_gb(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": SEED,
        "data_assumptions": (
            "100-par fixed-coupon bonds (1/2/4 freq, 2..20 periods, 200-900bps coupon, "
            "150-950bps yield, fractional period w in [1/180, 1]) for batch benchmarks; "
            "5Y semi-annual 30/360_US US_SIFMA bond for single-bond latency; "
            "1..30Y bonds with yields in [-20%, +40%] for YTM solver distribution."
        ),
    }

    single = bench_single_bond_latency()
    batch = bench_batch_and_memory()
    solver = bench_solver_iterations()

    results = {"environment": env, "single_bond": single, "batch": batch, "solver": solver}

    out_dir = Path("bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    kt = batch["kernel_throughput"]
    mem = batch["memory_100k"]
    cmp = batch["scalar_vs_vectorized_5k"]

    def _row(label: str, key: str) -> str:
        s = single[key]
        return f"| {label} | {s['p50_us']} | {s['p95_us']} | {s['p99_us']} | {s['mean_us']} |"

    lines = [
        "# Empirical Benchmark Results",
        "",
        "## Environment & Data Assumptions",
        f"- **OS / Arch**: `{env['os']}` (`{env['machine']}`)",
        f"- **CPU**: `{env['processor']}` ({env['cpu_logical_cores']} logical cores)",
        f"- **RAM**: {env['ram_gb']} GB",
        f"- **Python / NumPy**: Python `{env['python']}`, NumPy `{env['numpy']}`",
        f"- **Deterministic Seed**: `{SEED}`",
        f"- **Data Assumptions**: {env['data_assumptions']}",
        "",
        "## 1. Single-Bond Latency (microseconds, N=1,000 runs)",
        "| Operation | p50 (us) | p95 (us) | p99 (us) | Mean (us) |",
        "|---|---:|---:|---:|---:|",
        _row("`price_from_yield` (warm cache)", "price_from_yield_warm"),
        _row("`yield_from_price` (warm cache)", "yield_from_price_warm"),
        _row("`risk_metrics` (warm cache)", "risk_metrics_warm"),
        _row("`generate_schedule` (cold, N=200)", "schedule_cold"),
        "",
        "## 2. Vectorized Batch Throughput (price + duration + convexity + DV01)",
        "| Batch Size | Kernel Median Time (ms) | Kernel Throughput (bonds/sec) |",
        "|---:|---:|---:|",
        f"| 1,000 | {kt['1000']['median_ms']} | {kt['1000']['throughput_bonds_per_sec']:,.1f} |",
        (
            f"| 10,000 | {kt['10000']['median_ms']} | "
            f"{kt['10000']['throughput_bonds_per_sec']:,.1f} |"
        ),
        (
            f"| 100,000 | {kt['100000']['median_ms']} | "
            f"{kt['100000']['throughput_bonds_per_sec']:,.1f} |"
        ),
        "",
        (
            f"- **100k-Bond Traced Memory (`tracemalloc`)**: current "
            f"`{mem['current_mb']} MB`, peak `{mem['peak_mb']} MB`."
        ),
        "",
        f"## 3. Vectorized vs Scalar Speedup (N={cmp['n_bonds']:,} bonds, 50 cached schedules)",
        f"- **Scalar Decimal Reference (`price_from_yield` + `risk_metrics`)**: "
        f"`{cmp['scalar_ms']} ms`",
        (
            f"- **Vectorized End-to-End (`prepare_batch_arrays` + "
            f"`price_prepared_batch`)**: `{cmp['vectorized_e2e_ms']} ms` "
            f"(**{cmp['speedup_e2e']}x speedup**)"
        ),
        (
            f"- **Vectorized Kernel Only (`price_prepared_batch`)**: "
            f"`{cmp['vectorized_kernel_ms']} ms` (**{cmp['speedup_kernel']}x speedup**)"
        ),
        "",
        (
            f"## 4. YTM Solver Iterations Distribution "
            f"(N={solver['n_bonds']:,} bonds, yields -20% to +40%)"
        ),
        "| Metric | Value |",
        "|---|---:|",
        f"| Min iterations | {solver['min']} |",
        f"| p50 iterations | {solver['p50']} |",
        f"| p95 iterations | {solver['p95']} |",
        f"| p99 iterations | {solver['p99']} |",
        f"| Max iterations | {solver['max']} |",
        f"| Mean iterations | {solver['mean']} |",
        (
            f"| Solver methods | Newton: {solver['methods']['newton']}, "
            f"Brent fallback: {solver['methods']['brent']} |"
        ),
        "",
        "## 5. Bottlenecks at 10x Scale (1M+ Bonds) & Remediation Design",
        "1. **Primary Bottleneck — Dense `(N, max_M)` Allocation & Python Context Packing**:",
        (
            "   - At 1M bonds with `max_M = 60` (30Y semi-annual), dense `float64` matrices "
            "(`cf_matrix`, `tau_matrix`, `valid_mask`, `df`, `pv`, `df_dn`, `df_up`) exceed "
            "CPU L3 cache and consume ~1.5-2 GB transient RAM, shifting the kernel from "
            "compute-bound to DRAM-bandwidth-bound."
        ),
        (
            "   - For heterogeneous portfolios with uncached term sheets, Python object "
            "traversal in `prepare_batch_arrays` dominates kernel runtime."
        ),
        "2. **Remediation Architecture**:",
        (
            "   - **Chunked/Sharded Vectorization**: Partition `1M` bonds into cache-resident "
            "slices (e.g., `32,768` bonds per chunk) and stream into pre-allocated reusable "
            "buffers (`out=` ufuncs) to keep working sets inside L2/L3 cache (< 16 MB)."
        ),
        (
            "   - **Numba / Rust-PyO3 SIMD Kernel**: Replace temporary `(N, M)` NumPy "
            "intermediate arrays with a single fused loop (`prange` / Rayon) computing `pv`, "
            "`duration`, `convexity`, and `dv01` in registers without intermediate allocations."
        ),
        (
            "   - **Schedule Caching + Canonical Keying**: Normalize schedule keys on "
            "`(issue, maturity, freq, day_count, bdc, stub, calendar_id)` independent of "
            "`bond_id` and `face_value` (scaling cash flows by `face_value / 100`) to "
            "raise cache hit rates from per-CUSIP to structural equivalence classes."
        ),
        (
            "   - **Async Workers & Horizontal Sharding**: Run stateless FastAPI workers behind "
            "a load balancer, offloading `100k+` batches to bounded worker pools "
            "(`ProcessPoolExecutor` / Ray / Celery) using Apache Arrow / Parquet IPC."
        ),
    ]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved bench/results.json and bench/results.md")


if __name__ == "__main__":
    main()
