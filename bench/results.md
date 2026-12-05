# Empirical Benchmark Results

## Environment & Data Assumptions
- **OS / Arch**: `Windows-11-10.0.26300-SP0` (`AMD64`)
- **CPU**: `Intel64 Family 6 Model 126 Stepping 5, GenuineIntel` (8 logical cores)
- **RAM**: 7.77 GB
- **Python / NumPy**: Python `3.12.13`, NumPy `2.5.5`
- **Deterministic Seed**: `42`
- **Data Assumptions**: 100-par fixed-coupon bonds (1/2/4 freq, 2..20 periods, 200-900bps coupon, 150-950bps yield, fractional period w in [1/180, 1]) for batch benchmarks; 5Y semi-annual 30/360_US US_SIFMA bond for single-bond latency; 1..30Y bonds with yields in [-20%, +40%] for YTM solver distribution.

## 1. Single-Bond Latency (microseconds, N=1,000 runs)
| Operation | p50 (us) | p95 (us) | p99 (us) | Mean (us) |
|---|---:|---:|---:|---:|
| `price_from_yield` (warm cache) | 451.85 | 1232.1 | 1725.21 | 571.72 |
| `yield_from_price` (warm cache) | 758.05 | 2161.07 | 3077.6 | 1033.7 |
| `risk_metrics` (warm cache) | 1177.55 | 2637.15 | 3556.05 | 1404.65 |
| `generate_schedule` (cold, N=200) | 98.55 | 202.43 | 425.91 | 113.25 |

## 2. Vectorized Batch Throughput (price + duration + convexity + DV01)
| Batch Size | Kernel Median Time (ms) | Kernel Throughput (bonds/sec) |
|---:|---:|---:|
| 1,000 | 2.051 | 487,685.9 |
| 10,000 | 28.982 | 345,037.0 |
| 100,000 | 257.967 | 387,645.9 |

- **100k-Bond Traced Memory (`tracemalloc`)**: current `44.81 MB`, peak `139.42 MB`.

## 3. Vectorized vs Scalar Speedup (N=5,000 bonds, 50 cached schedules)
- **Scalar Decimal Reference (`price_from_yield` + `risk_metrics`)**: `34413.59 ms`
- **Vectorized End-to-End (`prepare_batch_arrays` + `price_prepared_batch`)**: `300.61 ms` (**114.5x speedup**)
- **Vectorized Kernel Only (`price_prepared_batch`)**: `43.08 ms` (**798.8x speedup**)

## 4. YTM Solver Iterations Distribution (N=1,000 bonds, yields -20% to +40%)
| Metric | Value |
|---|---:|
| Min iterations | 1 |
| p50 iterations | 7.0 |
| p95 iterations | 16.0 |
| p99 iterations | 22.0 |
| Max iterations | 28 |
| Mean iterations | 8.35 |
| Solver methods | Newton: 897, Brent fallback: 103 |

## 5. Bottlenecks at 10x Scale (1M+ Bonds) & Remediation Design
1. **Primary Bottleneck — Dense `(N, max_M)` Allocation & Python Context Packing**:
   - At 1M bonds with `max_M = 60` (30Y semi-annual), dense `float64` matrices (`cf_matrix`, `tau_matrix`, `valid_mask`, `df`, `pv`, `df_dn`, `df_up`) exceed CPU L3 cache and consume ~1.5-2 GB transient RAM, shifting the kernel from compute-bound to DRAM-bandwidth-bound.
   - For heterogeneous portfolios with uncached term sheets, Python object traversal in `prepare_batch_arrays` dominates kernel runtime.
2. **Remediation Architecture**:
   - **Chunked/Sharded Vectorization**: Partition `1M` bonds into cache-resident slices (e.g., `32,768` bonds per chunk) and stream into pre-allocated reusable buffers (`out=` ufuncs) to keep working sets inside L2/L3 cache (< 16 MB).
   - **Numba / Rust-PyO3 SIMD Kernel**: Replace temporary `(N, M)` NumPy intermediate arrays with a single fused loop (`prange` / Rayon) computing `pv`, `duration`, `convexity`, and `dv01` in registers without intermediate allocations.
   - **Schedule Caching + Canonical Keying**: Normalize schedule keys on `(issue, maturity, freq, day_count, bdc, stub, calendar_id)` independent of `bond_id` and `face_value` (scaling cash flows by `face_value / 100`) to raise cache hit rates from per-CUSIP to structural equivalence classes.
   - **Async Workers & Horizontal Sharding**: Run stateless FastAPI workers behind a load balancer, offloading `100k+` batches to bounded worker pools (`ProcessPoolExecutor` / Ray / Celery) using Apache Arrow / Parquet IPC.
