# Panel benchmarks

<a id="zh"></a>

[简体中文](benchmarks.zh-CN.md) · [Panel samples](benchmark_results.json) · [Local PIT](benchmark_pit_local.json) · [Portfolio profile](portfolio_profile.json)

**The ratios compare individual calls, not frameworks.** On these inputs, warm rolling OLS took 68.44 ms versus 1,436.31 ms for pandas. Aggregating preassigned labels took 512.97 ms versus 313.68 ms for a specialized NumPy implementation. Neither comparison measures an end-to-end strategy or Qlib.

## Synthetic panels

Ratio = median reference time / median warm Quanta time, computed before rounding. Above 1 means Quanta was faster; below 1 means the reference was faster. First call and JIT refer to Quanta only. Inputs are dates × securities unless noted.

| Case | Input | First ms | JIT ms | Warm ms | Reference ms | Ref / warm | RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Standardize | 3000 x 5500 | 397.58 | 0.00 | 428.36 | 415.50 | 0.97× | 799.6 |
| Deciles | 3000 x 5500 | 3017.90 | 2527.51 | 386.62 | 2092.59 | 5.41× | 754.2 |
| Group returns | 3000 x 5500 | 1709.40 | 1028.82 | 512.97 | 313.68 | 0.61× | 1053.5 |
| Neutralize | 1500 x 5500 x 10 | 11478.80 | 10925.44 | 250.24 | 1651.23 | 6.60× | 1162.4 |
| Rolling OLS | 3000 x 1000 / 60 | 3084.79 | 2830.21 | 68.44 | 1436.31 | 20.99× | 496.5 |
| Drawdown | 3000 x 5500 | 537.24 | 149.40 | 189.85 | 769.07 | 4.05× | 560.4 |
| PIT | 16500 filings / 5500 stocks | 5025.27 | 4784.01 | 4.81 | 3.21 | 0.67× | 364.0 |

## Environment and measurement

The [panel script](../tests/benchmark_panels.py) ran the source checkout (Quanta 0.9.0) on Windows 10 build 19045, Intel Core i5-13600KF, 20 logical CPUs, 63.8 GiB RAM, Python 3.13.9 and pandas 2.3.3. It requested one thread for BLAS and NumExpr via environment variables and verified four active Numba threads (TBB). This is not an equal-thread comparison.

**Version mismatch:** the recorded NumPy 2.3.5 and Numba 0.62.1 are below the [declared requirements](../pyproject.toml#L21-L26) (`numpy>=2.4.6,<2.6`, `numba>=0.68.1`). The JSON is a historical measurement, not a dependency lock or a result from a fresh package install. It records neither an exact commit nor the full environment. Compare new runs separately.

Each task runs in a fresh process with an empty JIT cache. First call excludes imports and input generation. JIT is time inside `numba:compile` events during that call, not an extra charge. Warm medians use five alternating pairs after correctness checks. RSS is the highest process resident size sampled every 2 ms in a separate warm quanta call before the reference runs. It includes inputs and runtime, can miss brief peaks, and is not incremental memory.

## What is compared

Seed 20261220, float64. The response has 5% random missing values except for rolling OLS and the separate PIT fixture. Labels, missing positions and values are checked (`atol=rtol=1e-9`); largest observed absolute difference: 1.11e-14.

- Standardization: pandas row mean and sample standard deviation, clipped to ±5 on both sides.
- Deciles: pandas first-rank divided by valid count, ten right-closed bins, continuous inputs.
- Group returns: NumPy `bincount` sums and counts for ten preassigned labels, no lag or weighting. Ranking is excluded.
- Neutralization: NumPy `lstsq` per date, ten complete factors plus intercept, no penalty. Compare coefficients and residuals.
- Rolling OLS: one complete predictor plus intercept, 60 rows, pandas covariance / variance. Both return coefficients only.
- Maximum drawdown: cumulative levels, pandas running peaks and first extrema. Compare both endpoints, levels and fractional loss.
- Synthetic PIT: Q1, H1 and one H1 revision per stock, 10% missing Q1. The specialized pandas pivot and forward fill assumes synchronized dates. quanta rebuilds the event plan and materializes `lag(0)` with four slots and strict differencing. The reference does not handle general disclosure calendars.

## What can be compared with Qlib?

**No Qlib code was timed.** In Qlib v0.9.7, `model_performance_graph` accepts a long `score`/`label` table indexed by instrument and datetime. Its internal `_group_return` sorts scores descending by default, excludes missing scores and averages labels in `N` slices of `floor(n/N)` per day. Leftover observations are outside those slices. It also computes spreads and plots. The deciles row above returns rank-based labels only; the group returns row starts with labels already assigned. Neither measures this report.

Compare workflow steps, or first match signal dates, forward returns, sort direction, ties, remainders and missing values. Time reshaping and plotting separately. For daily Pearson and Spearman IC, Qlib also exposes `calc_ic` on two indexed Series; this does not require a training pipeline. IC is not in this suite.

- [Qlib v0.9.7 · model_performance_graph](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/report/analysis_model/analysis_model_performance.py#L293-L320) · [_group_return](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/report/analysis_model/analysis_model_performance.py#L21-L55)
- [Qlib v0.9.7 · calc_ic](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/eva/alpha.py#L160-L183)

## Local PIT (separate measurement)

`income-net_profit`, 269,489 input rows, 2014-01-02 to 2026-12-21, 3,153 × 5,538 output. Five warm runs: median **63.03 ms**. Excludes SQL and field lookup; includes rebuilding the index plan, replay and `lag(0)`. The result was checked against the public accessor, not an independent reference. No comparison with older disclosure semantics.

## Where does portfolio time go?

This is a **separate experiment, not a released speedup**. [Script](../tests/profile_portfolio.py) · [Five warm samples per path](portfolio_profile.json). Same seed and 3,000 × 5,500 panel as above, with ten preassigned float64 labels, equal weights and no optional statistics. Each row compares paths in the same run; timings can vary across runs.

| Signal lag | Public API (ms) | Replayed path (ms) | Skip redundant alignment (ms) | Also encode deciles directly (ms) |
|---|---:|---:|---:|---:|
| 0 | 484.05 | 479.90 | 101.89 | 14.82 |
| 1 | 557.39 | 534.30 | 233.08 | 47.71 |

At zero lag, the replay spent 227.59 ms flattening and encoding labels, 181.73 ms sorting and aligning, 59.49 ms preparing contiguous returns, and only 12.40 ms aggregating. Stage medians are measured separately and need not sum to the end-to-end median.

The prototype skips alignment only for identical axes with unique labels and a sorted calendar. The specialized encoder accepts integral float64 labels 1–10 and NaN. Both variants matched the public output exactly on the measured panels and 26 boundary cases including missing labels, invalid codes, sparse dates and reordered columns. This does not cover weights, multiple factors, rolling returns or `return_stats=True`.

## Reproduce

Run from the checkout root in an environment with the project dependencies installed. The scripts use `src` directly. Use a disposable working copy or choose unused output names: the scripts overwrite their targets. The following commands leave the published JSON unchanged. The small run checks execution only, not performance. The synthetic scripts use temporary stores; optional market-table warnings can occur without market data.

```bash
python -m pip install psutil
python tests/benchmark_panels.py --small --repeat 1 --output smoke.json
python tests/benchmark_panels.py --threads 4 --repeat 5 --output panels.json
python tests/profile_portfolio.py --repeat 5 --output portfolio.json
```

Optional: run only with a configured, populated local database and trading calendar. The [local script](../tests/benchmark_pit_local.py) uses `quarter_adj=3`, `quarter_diff=1`, `periods=4`, `missing_policy="strict"` and four Numba threads. Results depend on the database snapshot; the published JSON contains no filings.

```bash
python tests/benchmark_pit_local.py --output pit-local.json
```

To check a run, take the median of each `samples_ms` array and compare with `median_ms`. For the panel suite divide the reference median by the Quanta median to recover `ratio`. Keep the seed, input sizes, thread limits, dependency versions and source revision with new results.
