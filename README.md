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

#### Optional: Configure accessor defaults

`qt` and `pd.f` share process-wide settings. This example saves the default group count, overrides it and restores the defaults.

```python
import quanta as qt

rule = qt.get_options('gen.rule', default=True)
qt.set_options({'gen.rule': 5})
qt.set_options({'returns.shift': 2})
assert qt.get_options('gen.rule') == 5
assert qt.get_options('gen.rule', default=True) == rule
qt.reset_options()
assert qt.get_options('gen.rule') == rule
```

| API | Behavior |
| --- | --- |
| `qt.get_options(key=None, *, default=False)` | Omit the key for a dictionary copy. `default=True` reads the last merged YAML defaults. Unknown keys raise `KeyError`. |
| `qt.set_options(values)` | Update only the supplied keys. An empty mapping does nothing. Invalid entries reject the entire update. |
| `qt.reset_options()` | Clear runtime overrides without reading files. |
| `qt.reload_options(path=None)` | Reread the template and project settings. A path replaces the project file for this load. Success clears overrides. Failure preserves the previous state. |

`pd.f.options` and `pd.f.default_options` are read-only snapshots of current values and defaults. `pd.f` also exposes `set_options()`, `reset_options()` and `reload_options()`. Explicit arguments (including `None`) take precedence over runtime overrides, project settings and package defaults, in that order.

- `gen.rule` sets the group count for `.gen.group()`, `.gen.group_return()` and `.f.port()`. Pass custom boundaries at the call site.
- `returns.shift` and `returns.fillna` affect IC, IR and group returns. `flow.test.shift` controls `.f.test()` separately. A positive `returns.weight_shift` requires weights.
- Only interfaces bound to these settings use them. Standalone numerical functions retain their defaults. See [options.yaml](src/quanta/config/options.yaml) for constraints.

Quanta reads `.env/options.yaml` on import. Include only the values you want to override. After editing the file, call `qt.reload_options()`:

```yaml
gen:
    rule: 5
returns:
    shift: 2
stats:
    neutral:
        l2: 0
flow:
    listing: {limit: 126}
    not_st: {value: 1}
    filtered: {tradestatus: true}
    tradestatus: {periods: 126, min_periods: null}
    ir: {periods: 126}
    test: {shift: 1, cost: 0.001}
    chain: {cash: 10000, trade_cost: true}
    cap: {trade_cost: 0.00075}
    finance:
        drop_zero: true
        missing_policy: strict
mins:
    window: 5
    table: eodprices
    calendar: trade_days
    n: 1
```

`flow.listing.limit` and `flow.not_st.value` apply to both low-level filters and `df.f`. The ST filter keeps values below the threshold (default 1). Use `None` (`null` in YAML), not `0`, to disable it. Pass `.f.filtered(drop_st=None)` to skip it once. Remove `flow.filtered.not_st`; migrate `false` to a null value for `flow.not_st.value`.

**Trading status**: By default, A-share `tradestatus()`, `filtered()`, IC, IR and `port()` without `ret` require trading eligibility today and on at least 64 of the last 126 trading days. Use `.f.filtered(periods=None)` for today only. `flow.ir.periods` controls IR separately. Providing `ret` to `port()` skips automatic filtering.

**Migration before import**:

- Replace `get_option(key)` with `get_options(key)` and `get_default_options(key)` with `get_options(key, default=True)`.
- Replace `set_options({})` with `reset_options()` to clear overrides. Replace `get_recommend_options()` and `pd.f.recommend_options` with `get_options(default=True)` and `pd.f.default_options`.
- In YAML, use nested keys, remove the `_pandas` wrapper, rename `_flow` and `_mins` to `flow` and `mins`, and move `_pandas.f` backtest settings under `flow`.
- In Python, prefix `test.*`, `chain.*` and `cap.*` with `flow.`. Replace `filter.listing_limit`, `filter.drop_st` and `filter.tradestatus` with `flow.listing.limit`, `flow.not_st.value` and `flow.filtered.tradestatus`, respectively.

`flow.cap.trade_cost` is the position fee rate, `flow.chain.trade_cost` enables fees and `flow.test.cost` sets the quick backtest rate. Existing Chain instances keep their settings. Move the six scalar settings under `cap.recommend_settings` in `flow.yaml` to `flow.cap` in `options.yaml`. Keep price mappings in `flow.yaml` under `cap.price_mapping`.

`flow.finance.drop_zero` and `flow.finance.missing_policy` apply when `.finance()` omits these arguments. `mins.window` and `mins.table` control minute reads. `.shift()` uses `mins.n`, `mins.calendar` and the last window. Pass `window=None` when specifying a date range.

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
