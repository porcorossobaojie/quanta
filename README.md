# Quanta

[简体中文](README.zh-CN.md) · [User guide](docs/guide.md) · [API index](docs/api.md) · [Architecture](docs/architecture.md) · [Multi-factor case study](docs/case-study.md) · [Benchmarks](docs/benchmarks.md)

[![PyPI](https://img.shields.io/pypi/v/python-quanta?label=python-quanta)](https://pypi.org/project/python-quanta/) ![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue) ![License](https://img.shields.io/badge/license-MIT-green)

## 1. Why Quanta

**Quanta is a pandas-based framework for A-share factor research.** Construct factors across the full equity universe, test their predictive power and backtest grouped portfolios on date-by-stock DataFrames. Once the data source and field mappings are configured, researchers can request financial fields by name instead of writing SQL, joining tables or iterating over securities for each factor.

**Data maintenance is separate from factor research.** Once an update job is in place, researchers specify the universe, factor formula and evaluation window. Individual studies need no code to download and store data, map disclosures to trading sessions or manually align signals with returns at the chosen lag.

## 2. Core research applications

### 2.1 Data management, universe selection and point-in-time alignment

| Quantitative research task | Modules and interfaces | What Quanta handles |
| --- | --- | --- |
| Refresh market data daily and check for gaps | `data.daily()`, `data.check()`, `libs.db` | Sync JoinQuant data to a local store and flag eligible records with all data fields missing. |
| Dynamic universe selection and eligibility alignment | `.f.index_members()`, `.f.filtered()` | Align historical index membership to each factor panel by session and security. Apply listing-age, special-treatment and tradability screens to define a common universe across factors. |
| Financial statement cleaning and point-in-time reconstruction | `flow.astock.finance()` | Distinguish reporting periods, announcement dates and effective sessions. Derive quarterly flows from year-to-date totals and handle missing quarters, late filings and revisions without rewriting earlier observations. |

### 2.2 Factor construction, neutralization and risk exposures

| Quantitative research task | Modules and interfaces | What Quanta handles |
| --- | --- | --- |
| Universe-wide factor construction and preprocessing | `flow.astock()`, `.rollings()`, `.stats.standard()` | Construct momentum, volatility and earnings-quality signals from market and fundamental panels. Compute rolling features over time and standardize across stocks by date. |
| Industry and style neutralization | `.stats.neutral()` | Regress scores on industry indicators, log market capitalization and other controls each day. Use the residuals as scores adjusted for the specified linear exposures. |
| Barra style exposure analysis | `faclib.barra`, `.f.expose()` | Estimate daily cross-sectional loadings of a stock-selection signal on size, market beta, book-to-market and other styles. Compare exposures before and after neutralization. |

### 2.3 Factor evaluation and portfolio backtesting

| Quantitative research task | Modules and interfaces | What Quanta handles |
| --- | --- | --- |
| Test a factor against next-day returns | `.f.ic(shift=1)`, `.f.ir()` | Match signals to returns at the specified lag and measure daily cross-sectional correlation and its stability. |
| Compare equal- and cap-weighted decile portfolios | `.gen.group()`, `.gen.portfolio()`, `.analysis.maxdown()` | Reuse daily assignments, aggregate weighted returns, measure coverage and calculate maximum drawdown. |

## 3. Comparison with pandas and Qlib

### 3.1 Computational performance

Quanta uses specialized numerical kernels for repeated cross-sectional and rolling calculations. The benchmarks below compare warm runtimes on the same inputs with matching outputs.

| Task | Panel size | Reference implementation | Reference | Quanta | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| 60-day rolling OLS | 3,000 dates × 1,000 stocks | pandas rolling covariance and variance | 1,436.31 ms | 68.44 ms | **20.99×** |
| Ten-factor neutralization | 1,500 dates × 5,500 stocks | NumPy least squares by date | 1,651.23 ms | 250.24 ms | **6.60×** |
| Daily deciles | 3,000 dates × 5,500 stocks | pandas ranks + NumPy grouping | 2,092.59 ms | 386.62 ms | **5.41×** |

Historical Quanta 0.9.0 measurements: i5-13600KF, four Numba threads, median of five warm runs. These ratios apply only to the listed operations, not end-to-end backtests or Qlib. The NumPy reference was faster at aggregating returns for preassigned groups. [All seven benchmarks, compilation costs and reproduction steps](docs/benchmarks.md)

### 3.2 Quantitative research workflow

Starting with two wide DataFrames of scores and daily returns, the main differences are input conventions and the steps researchers implement themselves.

| Tool | From factor scores to group returns |
| --- | --- |
| pandas | Keep the wide panels and implement ranking, group boundaries, signal lags, weight normalization and missing-data rules. |
| [Qlib group report](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/report/analysis_model/analysis_model_performance.py#L293-L320) | Prepare `score` and forward `label` columns indexed by instrument and date for the model evaluation report. |
| **Quanta** | Call `score.gen.group_return(returns, rule=10, shift=1)` directly. To inspect constituents, retain the daily labels with `.gen.group()` and compute returns and coverage with `.gen.portfolio()`. |

Quanta exposes universe selection, signal lag, grouping and weights as research parameters. If you train models in Qlib, [reuse the predictions](docs/guide.md#en-scores) without changing the training pipeline. Align the return dates and [treatment of incomplete groups](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/report/analysis_model/analysis_model_performance.py#L21-L55) before comparing results.

## 4. Example: 20-day momentum and next-day returns

### 4.1 Environment and data requirements

Install with `python -m pip install python-quanta` and [configure local A-share prices and security status data](docs/guide.md#en-config). Without a local database, run `python examples/quickstart.py` from a checkout to verify grouping and return alignment on [synthetic data](examples/quickstart.py).

### 4.2 Factor construction and next-day return evaluation

```python
from quanta import flow

# Compute momentum across stocks, filter the universe and standardize by date.
close = flow.astock('close_adj').loc['2023':'2024']
momentum = close.pct_change(20, fill_method=None)
score = momentum.f.filtered().stats.standard(axis=1)

# Evaluate signals from t against returns realized on t+1.
ic = score.f.ic(shift=1).dropna()
deciles = score.f.port(rule=10, shift=1).reindex(ic.index)

print('Mean IC:', round(ic.mean(), 4))
print('Daily return by decile (bp):', (deciles.mean() * 10_000).round(2))
```

### 4.3 Results and interpretation

Over the [463 return dates in the guide](docs/guide.md#en-momentum), mean daily IC was **−0.0213**. The lowest and highest momentum deciles averaged **3.64** and **−13.23** basis points per day, respectively. Returns did not decline monotonically across intermediate deciles; the negative association was concentrated in the highest momentum group. These are equal-weighted gross returns without execution constraints.

[Continue with the case study: five factors to target weights](docs/case-study.md)
