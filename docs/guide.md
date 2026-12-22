<a id="en"></a>

# quanta user guide

[English](guide.md) · [简体中文](guide.zh-CN.md) · [Home](../README.md) · [Architecture](architecture.md) · [Case study](case-study.md) · [API](api.md)

Start with **installation → configuration → maintenance → data access → DataFrame analysis**. Skip Section 3 for an existing store. For panel-only research, go from [2.1 Minimal configuration](#en-quick) directly to [5.1 Synthetic panels](#en-sample).

[1. Installation and verification](#en-install) · [2. Environment configuration](#en-config) · [3. Data maintenance and updates](#en-store) · [4. Data readers: EOD, PIT and Minute](#en-readers) · [5. DataFrame accessors for quantitative research](#en-features) · [6. Applications: factor evaluation and portfolio backtesting](#en-why) · [7. Strategy validation and rebalancing](#en-trade) · [8. API reference and reproducibility](#en-reference)

<a id="en-start"></a>

<a id="en-install"></a>

## 1. Installation and verification

Use Python 3.11+ in an isolated environment. Choose either installation route.

```bash
pip install python-quanta

# or work against the repository
git clone https://github.com/porcorossobaojie/quanta.git
cd quanta
pip install -e .
```

From the checkout run `python examples/quickstart.py`. The script uses a temporary DuckDB configuration and checks deciles, next-day alignment and rolling regression. Expect **231 return dates × 10 groups**. Before importing in a notebook, choose a configuration in Section 2.

<a id="en-config"></a>

## 2. Environment configuration

```text
project/
└── .env/
    ├── account.yaml    # JoinQuant credentials      (optional)
    ├── libs.yaml       # Database and engine        (required)
    └── trade.yaml      # Broker / strategy accounts (optional)
```

Choose either 2.1 for existing DataFrames or 2.2 for a local market store. The database engine is selected at import time. Restart the interpreter after changing the configuration.

<a id="en-quick"></a>

### 2.1 Panel-only research: minimal configuration

No market history or JoinQuant account is needed. The current release selects a database engine at import time. In an empty working directory, create `.env/libs.yaml` as shown below, then run Python from that directory. Skip this file if you already have a working configuration.

```yaml
# .env/libs.yaml
db:
  recommend_settings: DuckDB
  DuckDB:
    recommend_settings:
      path: "."
      database: Sandbox
      schema: jq_data
      parquet: minute_freq
```

> An empty DuckDB may trigger `optional imports partially failed` for missing market tables such as `aindexeodprices`. The pandas example above still works. Import may create a local DuckDB file and a minute-data directory.

From a checkout: `python examples/quickstart.py` ([script](../examples/quickstart.py)).

Continue directly to [5.1 Synthetic panels](#en-sample), skipping synchronization and market-data readers.

<a id="en-local"></a>

### 2.2 Local store and JoinQuant credentials

Create `.env/` in your project root — `.env/` is found by walking up from the
working directory, so notebooks, scripts and sub-packages share one configuration:

```yaml
# .env/account.yaml
joinquant:
    username: 'your_user_name'
    password: 'your_password'
```

```yaml
# .env/libs.yaml
db:
    recommend_settings: DuckDB            # recommend database type
    DuckDB:
        recommend_settings:
            path: 'E:/ProgramData/DuckDB' # path of database file
            database: Locals              # name of database file
            schema: jq_data               # schema name
            parquet: minute_freq          # sub-directory for minute-freq parquet
```

For the underlying database abstraction, see [Database Layer](../src/quanta/libs/db/README.md);
for every configuration field, see [Configuration Definitions](../src/quanta/config/README.md).

<a id="en-account"></a>

### 2.3 Optional strategy account and settlement directories

Configure these fields only for settlement or order files. Start with a separate test directory.

```yaml
# .env/trade.yaml
system:
    path: 'd:/strategys'                 # root path of strategy files
    order: order
    settle: settle
strategy_001:
    YOUR_ID:
        name: YOUR_ID
        pipeline: tonghua                # broker pipeline name
        broker: guotai                   # broker name (e.g., guotai, pingan)
        init_assets: 1_000_000
        strategy: strategy_001
        portfolio_count: 40
        portfolio_range: 250
        status: running
```

<a id="en-store"></a>

## 3. Data maintenance and updates

Run updates separately from research. Configure the data source, fields and refresh schedule once, then read the local store from individual studies. Check the latest available date and sample coverage on each run.

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `quanta.data` | `daily()` | Update daily prices, filings and reference data |
| `quanta.data` | `minute()` | Refresh minute partitions separately |
| `quanta.data` | `check(tables, start_date, limit)` | Find eligible rows with all data fields missing |

<a id="en-sync"></a>

### 3.1 Daily and minute updates

Use an existing store if available. Sync calls authenticate with JoinQuant, consume quota and write data. Run only the operations you need. Keep credentials out of version control. If an empty store prevents `quanta.data` from loading, import `quanta.data` explicitly and inspect the first missing prerequisite.

```python
import quanta.data

quanta.data.daily()
# quanta.data.minute()
```

Run `daily()` in a separate update job. Enable `minute()` only if minute partitions are needed. These functions are explicit calls, not a scheduler. Restart the research process after the initial load to refresh the trading calendar.

<a id="en-check"></a>

### 3.2 Completeness checks after an update

```python
import quanta.data

missing = quanta.data.check()
print(missing)
```

`minute()` updates minute partitions separately. `daily()` covers trading data (stock / index / ETF), financial
statements and fund shares, reference data (index weights, SW industry tree, concepts,
listing status), holders and corporate events (HK holdings, margin, pledges, unlocks).
`check()` scans eligible rows whose data columns are entirely null, and
`quanta.duckui.launch_ui()` opens the configured local DuckDB UI when `duckdb.exe` and the
database file are available.

<p align="center"><img src="images/data_inventory.png" alt="53 tables in one schema" width="100%"></p>

`check()` does not flag every partially missing field. Also verify the last session, security coverage and missing rates for key fields using the read-only checks below.

<a id="en-readers"></a>

## 4. Data readers: EOD, PIT and Minute

| Frequency | Entry point | Result and time convention |
| --- | --- | --- |
| [EOD](#en-eod) | `flow.astock()` | Session-by-security panel |
| [PIT](#en-pit) | `flow.astock.finance()` | Event window keyed by effective disclosure date |
| [Minute](#en-minutes) | `mins.astock()` | Minute observations for a session range |

<a id="en-eod"></a>

### 4.1 EOD: daily prices and cross-table queries

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `flow.astock` | `help(col)` | Search fields by keyword |
| `flow` | `astock(columns, end=...)` | Read one daily field or several fields across tables |

```python
from quanta import flow

print(flow.astock.help('close'))
prices_all = flow.astock('close_adj')
print(prices_all.index.max(), prices_all.count(axis=1).tail())
print(prices_all.isna().mean(axis=1).tail())
close = prices_all.loc['2023':'2024']
panel = flow.astock(['close_adj', 'roe'])
print(panel.columns.names)
```

The single field `close_adj` yields adjusted closes. Cross-table queries retain table, field and security levels. Inspect column labels before selecting a field. `.loc` slices after reading and does not constrain the underlying query.

<a id="en-pit"></a>

### 4.2 PIT: financial statements, visibility and quarterly flows

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `flow.astock` | `finance(column, quarter_adj, quarter_diff, periods, missing_policy)` | Replay filings by effective session |
| `events` | `lag(n=0) / diff(n=1) / pct_change(n=1)` | Read relative periods, differences or growth rates |
| `events` | `sum(count) / mean(count) / std(count)` | Reduce valid observations in the window |
| `events` | `to_frame()` | Expand to a date and relative-period index |

The reporting period identifies the accounting interval. The announcement date identifies publication. Quanta first uses a filing on the next trading session after publication. Revisions leave earlier snapshots unchanged.

Keep balance-sheet levels unchanged with `quarter_adj=False`. For year-to-date profit, `quarter_adj=3` treats March as the first quarter and differences subsequent totals against the preceding quarter of the same year. Set `drop_zero=False` if reported zeros are economically meaningful.

```python
from quanta import flow

profit = flow.astock.finance(
    'income-net_profit', quarter_adj=3, quarter_diff=1,
    periods=4, missing_policy='strict',
)
latest = profit.lag(0)
print(latest.loc['2024-08-20':'2024-08-26'].shape)
```

Missing quarters occupy slots in the four-quarter window. `lag(0)` can be missing and does not search backwards for a non-null value. `finance(shift=...)` changes the expiry boundary in quarters, not the effective session.

<a id="en-revisions"></a>

#### 4.2.1 Late filings, missing quarters and revisions

Standalone exercise: run `python examples/financial_pit.py` from the checkout. The [script](../examples/financial_pit.py) uses a temporary calendar and three filings. With a half-year total of 200, revising Q1 from 80 to 90 changes Q2 from 120 to 110 only when the revision takes effect. `to_frame()` indexes rows by date and relative quarter; `.unstack('period')` places quarters side by side. An optional import warning in this empty configuration does not affect the exercise.

Suppose Q1 profit was 100 and the company reported a first-half total of 230 on August 20. Q2 ended June 30, but its standalone profit of **130** first enters the signal on August 21. On Friday, August 23, the company revises the total to 250. Friday still shows **130**. The revised **150** first appears on Monday, August 26.

<p align="center"><img src="images/pit_timeline.png" alt="Q2 profit is unavailable on August 20, 130 on August 21–23 and 150 on August 26" width="100%"></p>

**Missing Q1 data.** On August 21, `strict` yields `NaN`. `cumulative` keeps 230, which is a half-year total, not Q2 profit. `legacy` counts disclosed rows and also returns 230 here because no earlier row exists. Replay can only reconstruct versions retained by the source. [Financial replay implementation](../src/quanta/libs/_flow/docs/tech.md)

<a id="en-minutes"></a>

### 4.3 Minute: window reads and session shifts

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `mins` | `astock(end, window, start, table)` | Read a trailing window or explicit date range |
| `mins.astock` | `shift(n, calendar, table)` | Move the window and read it again |

With populated minute partitions, choose either `window` or an explicit start (`window=None`). Call the reader before shifting its current window.

```python
from quanta import mins

bars = mins.astock(end="2024-08-23", window=1)
print(bars.shape)
```

```python
previous = mins.astock.shift(n=-1)
interval = mins.astock(start='2024-08-19', end='2024-08-23', window=None)
print(previous.shape, interval.shape)
```

`shift(-1)` reads a window ending one trading session earlier than the last one; it does not shift rows in memory. Pass `window=None` when setting `start`.

<a id="en-features"></a>

## 5. DataFrame accessors for quantitative research

The tables list common interfaces and selected parameters, not a list of required arguments. See the [API index](api.md#api-2) for full signatures and defaults. `df`, `s` and `pd` denote a DataFrame, a Series and pandas.

<a id="en-accessors"></a>

| Entry point | Purpose | Selected APIs |
| --- | --- | --- |
| [`.gen`](../src/quanta/libs/_pandas/gen/docs/api.md) | Group and select assets | `group`, `group_return`, `portfolio`, `cut`, `d_cut`, `peaks` |
| [`.stats`](../src/quanta/libs/_pandas/stats/docs/api.md) | Regression and neutralization | `standard`, `z`, `OLS`, `neutral`, `expose` |
| [`.rollings`](../src/quanta/libs/_pandas/rollings/docs/api.md) | Window statistics | `max`, `min`, `ts_rank` |
| [`.analysis`](../src/quanta/libs/_pandas/analysis/docs/api.md) | Performance metrics | `sharpe`, `maxdown`, `effective` |
| [`.tools`](../src/quanta/libs/_pandas/tools/docs/api.md) | Array transforms | `log`, `shift`, `fillna`, `array_roll` |
| [`.db`](../src/quanta/libs/db/docs/api.md) | Persist panels | `write`, `write_parquet` |
| [`.f`](../src/quanta/libs/_flow/docs/api.md) | Universe and factor studies | `filtered`, `ic`, `port`, `test`, `chain` |

[Full API index](api.md) · [Dependencies and extension guide](architecture.md)

Synthetic examples reuse Section 5.1. Local examples require the data in Section 4. `df` is an ordinary pandas DataFrame.

<a id="en-sample"></a>

### 5.1 Synthetic panels and input conventions

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.stats` | `standard(axis=1)` | Standardize across securities each day |
| `DataFrame.gen` | `group(rule, order)` | Convert scores to group labels |
| `DataFrame.gen` | `portfolio(returns, shift=1)` | Match labels to next-session returns |
| `DataFrame.analysis` | `sharpe(periods=252)` | Compute Sharpe ratios by group |

**Demo: momentum deciles from simulated prices**

```python
import numpy as np
import pandas as pd
import quanta

rng = np.random.default_rng(42)
prices = pd.DataFrame(
    rng.normal(0, 0.02, (252, 100)),
    index=pd.bdate_range("2025-01-01", periods=252),
).add(1).cumprod()

returns = prices.pct_change(fill_method=None)
momentum = prices.pct_change(20, fill_method=None)
factor = momentum.stats.standard(axis=1)
groups = factor.gen.group(rule=10)
portfolio = groups.gen.portfolio(returns, shift=1)
print(portfolio.shape)
print(portfolio.analysis.sharpe(periods=252).round(2))
```

Expect `(231, 10)` and one Sharpe ratio per group: 252 observations minus 20 for momentum and one for the signal lag. These are simulated returns, not a strategy benchmark.

<a id="en-panels"></a>

- Use sorted unique trading dates as rows and unique security IDs as columns. Match timestamps, time zones and code suffixes before aligning panels. A missing quote is not a zero return.
- Use consistent adjusted prices for returns, not execution prices. `pct_change(fill_method=None)` does not silently fill missing prices. `axis=1` standardizes across stocks on each date.
- Use realized daily returns, not forward labels. `shift=1` pairs yesterday’s signal with today’s return; this is a research convention, not a fill guarantee. Date the weights independently (`weight_shift`). `finance(shift=...)` instead adjusts the expiry boundary in quarters.
- `stats.neutral` defaults to float64 for cross sections but float32 for rolling fits. Set `dtype="float64"` for a precision check. The default `l2=1e-7` adds regularization; specify `l2=0` for unpenalized fits.

```python
assert prices.index.is_monotonic_increasing and prices.index.is_unique
assert prices.columns.is_unique
assert factor.index.equals(returns.index) and factor.columns.equals(returns.columns)
print(factor.count(axis=1).tail())
```

<a id="en-tools"></a>

### 5.2 `df.tools`: return transformations (synthetic)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.tools` | `log(bias_adj, abs_adj)` | Apply a shifted or signed log transform |
| `DataFrame.tools` | `shift(n)` | Shift only columns ending in NaN down by at most n rows, in place |
| `DataFrame.tools` | `fillna(fill_list)` | Align to the latest row at or before each target date, preserving NaNs within rows |
| `DataFrame.tools` | `array_roll(periods)` | Build a rolling array view |
| `Series.tools` | `log(bias_adj, abs_adj)` | Transform a single series |
| `pd.tools` | `array_roll(array_2D, periods)` | Create sliding windows along axis zero |
| `pd.tools` | `halflife(window, halflife)` | Generate decay weights from a half-life |

For log returns, disable the default signed transform. Simple returns must exceed −1.

**Demo: Log returns**

```python
log_ret = returns.where(returns > -1).tools.log(bias_adj=1, abs_adj=False)
np.testing.assert_allclose(log_ret, np.log1p(returns), atol=1e-12)
```

**Demo: align sparse observations to sessions.** January 3 inherits January 2’s value. January 4 has a source row with a missing value, which remains missing. For a uniform signal lag use pandas `df.shift(1)`, not the in-place `df.tools.shift(1)`.

```python
sessions = pd.bdate_range('2024-01-02', periods=3)
observed = pd.DataFrame({'A': [10.0, np.nan]}, index=sessions[[0, 2]])
aligned = observed.tools.fillna(sessions.tolist())
np.testing.assert_allclose(aligned['A'], [10.0, 10.0, np.nan], equal_nan=True)
```

<a id="en-rolling"></a>

### 5.3 `df.rollings`: rolling volatility and extremes (synthetic)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame` | `rollings(window, min_periods)` | Create a rolling window |
| `DataFrame.rollings(w)` | `max(count) / min(count)` | Select the largest or smallest observations in each window |
| `selected` | `mean() / std() / sum()` | Aggregate selected extremes |
| `selected` | `apply(function, **func_kwds)` | Apply a function to selected values |
| `selected` | `values / count` | Properties: selected values and selection size, without parentheses |
| `DataFrame.rollings(w)` | `ts_rank(pct=True)` | Rank each column’s latest value within its window |
| `Series.rollings(w)` | `ts_rank(pct=True)` | Rank the latest value of one series |

Use pandas `rolling(20)` for the standard deviation of all 20 returns. Quanta `rollings(21).max(3).mean()` averages only the three largest values within each 21-observation window.

**Demo: Window extremes and ranks**

```python
low_vol = -returns.rolling(20, min_periods=20).std()
vol_score = low_vol.stats.standard(axis=1)
one = prices.iloc[:, 0]
selected = one.to_frame().rollings(21).max(3)
hi3 = selected.mean()   # DataFrame accessor: top-3 mean
lo3  = one.to_frame().rollings(21).min(3).mean()   # bottom-3 mean
rank = one.rollings(21).ts_rank()                  # Series accessor: rank today
```

`DataFrame.rollings` supports `max` and `min`; `Series.rollings.max()` and `min()` currently
raise `AttributeError`, while `ts_rank()` works on a Series.

<p align="center"><img src="images/roll_family.png" alt="rollings: max / min / ts_rank" width="100%"></p>

<a id="en-regression"></a>

### 5.4 `df.stats`: cross-sectional and rolling regressions (synthetic)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.stats` | `standard(method, rank, axis)` | Standardize along the selected axis |
| `DataFrame.stats` | `z(periods, min_periods)` | Time-series z-scores. Omitting periods uses the full sample, unsuitable for historical signals |
| `DataFrame.stats` | `const(columns, prefix, sep)` | Encode categorical columns as indicators |
| `DataFrame.stats` | `OLS(const, roll, min_periods, dropna, keys, returns, weight)` | Fit ordinary or rolling regressions and return fitted models |
| `DataFrame.stats` | `neutral(const, neu_axis, periods, w, l2, resid, dtype, **key_factors)` | Fit cross-sectional or rolling regressions with weights and L2 penalties |
| `DataFrame.stats` | `expose(*xs, limit, max_iter)` | Adjust mean cross-sectional correlations toward targets |
| `Series.stats` | `standard(method, rank) / const(prefix, sep) / z(periods, min_periods)` | Standardize, encode or compute z-scores for a series |

Continue with the simulated returns. Compare the cross-sectional residuals with the parameters of a rolling time-series fit. Here the predictor is each stock’s previous return.

**Demo: Cross-sectional and rolling fits**

```python
lagged = returns.shift(1)
cross = returns.stats.neutral(lagged=lagged, resid=True)
rolling = returns.stats.neutral(neu_axis=0, periods=60, lagged=lagged, resid=False)
print(cross.resid.tail())
print(type(rolling.params))
```

`cross.resid` contains residuals across stocks by date. `rolling.params` contains coefficients by stock and window. Here the predictor is the stock’s own lagged return, not the market return, so the slope is not market beta.

**Example: remove low-volatility exposure from momentum.** Use the synthetic panels from 5.1 and 5.3. Fit a daily regression with an intercept, then check the cross-sectional correlation between residuals and low-volatility scores.

```python
fit = factor.stats.neutral(neu_axis=1, low_vol=vol_score, l2=0, resid=True)
valid = fit.resid.notna().sum(axis=1).ge(3)
rho = fit.resid.loc[valid].corrwith(vol_score.loc[valid], axis=1)
assert rho.notna().any() and rho.abs().max() < 1e-8
```

**Window convention.** In this version `stats.z(periods=w)` defaults to `w // 4` observations. Any explicit `min_periods` currently selects the full window `w` rather than the supplied value. For a different threshold compute the mean and standard deviation with pandas `rolling(w, min_periods=k)`.

<p align="center"><img src="images/stats_family.png" alt="stats: standard / z / neutral" width="100%"></p>

<a id="en-neutral"></a>

### 5.5 `df.stats.neutral`: industry and size controls (local)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.stats` | `neutral(neu_axis=1, w=None, resid=True, **key_factors)` | Regress the input panel on controls by date |
| `fit` | `params` | Property: intercept and loadings |
| `fit` | `resid` | Property: residual score panel |

This example requires local prices, market values and historical classifications. Regress 20-day momentum on log market capitalization and industry indicators. With an intercept, omit one reference industry and exclude stocks with missing classifications rather than assigning them to the reference group.

**Demo: Industry and size controls**

```python
import numpy as np
from quanta import flow

px = flow.astock('close_adj').loc['2023':'2024']
cap = flow.astock('val_mv').reindex_like(px)
industry = flow.astock('swl1_code').reindex_like(px)
y = px.pct_change(20, fill_method=None).f.filtered()
y = y.where(industry.notna() & cap.gt(0))
size = np.log(cap.where(cap.gt(0)))
levels = sorted(industry.stack().dropna().unique(), key=str)
controls = {f'ind_{i}': industry.eq(level).astype(float)
            for i, level in enumerate(levels[1:])}
fit = y.stats.neutral(neu_axis=1, size=size, resid=True, **controls)
neutral_score = fit.resid
print(neutral_score.count(axis=1).tail())
```

`.stats.neutral()` fits each date's cross-section with Numba-compiled kernels and returns
both the residuals and the coefficient panel; the reference figure shows the full-universe
run of 1,673 dates × 5,483 names × 9 regressors.

<p align="center"><img src="images/neutralise.png" alt="neutralisation: size and industry exposure removed" width="100%"></p>

The regression includes eight Shenwan level-1 industry indicators and size. The chart compares exposures before and after neutralization.

Full accessor reference: [Analytical Extensions](../src/quanta/libs/_pandas/README.md).

<a id="en-universe"></a>

### 5.6 `df.f`: dynamic eligibility masks (local)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.f` | `index_members(index_code, invert=False)` | Apply or invert historical index membership |
| `DataFrame.f` | `listing(limit) / not_st(value) / tradestatus()` | Screen for listing age, special treatment and trading status |
| `DataFrame.f` | `filtered(listing_limit, drop_st, tradestatus, periods, min_periods)` | Combine eligibility constraints |
| `DataFrame.f` | `label(code, label_df, portfolio_type)` | Expand and mask the panel by label |
| `Series.f` | `info(column) / day_shift(shift, copy)` | Look up security information or shift trading dates |

For the CSI 300, compute returns on the full price history before applying membership and status screens at the signal date. Filtering prices first can remove the lookback price of a newly admitted constituent.

**Demo: Dynamic CSI 300 universe**

```python
from quanta import flow

close = flow.astock('close_adj').loc['2023':'2024']
raw = close.pct_change(20, fill_method=None)
selected = raw.f.index_members('300').f.filtered()
print(selected.count(axis=1).tail())
```

For a custom daily boolean mask `allowed`, use `raw.where(allowed.reindex_like(raw).fillna(False))`. Unmatched observations are ineligible. Reuse the mask across factors and report missing values separately for each signal.

<p align="center"><img src="images/funnel.png" alt="universe funnel: listing / ST / tradable / filtered / index members" width="100%"></p>

The same chain over time: 5,224 price columns → 5,189 listed ≥ 126 days → 4,995 after ST →
4,994 tradable, with the CSI 300 slice available separately.

<a id="en-events"></a>

### 5.7 `df.f.event`: event windows (local)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.f` | `event(periods, mask=..., min_periods=...)` | Construct event windows independently by security |
| `events` | `lag(n) / count() / mean()` | Read past events, counts and means |

Use `close` from 4.1. Each stock has its own event clock. This window counts the last four returns exceeding 3% in absolute value, **not** four trading days. Between events it carries the result forward.

**Demo: Large-return events**

```python
ret = close.pct_change(fill_method=None)
events = ret.f.event(periods=4, mask=ret.abs().gt(0.03), min_periods=2)
print(events.lag(0).tail())
print(events.mean().tail())
```

<a id="en-barra"></a>

### 5.8 `df.f.expose`: Barra style exposures (local)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `barra.cn6` | `month_turnover() / size() / beta()` | Build turnover, size and market beta panels |
| `barra.us4` | `momentum() / liquidity() / growth()` | Compute momentum, liquidity and growth styles |
| `DataFrame.f` | `expose(standard=True, **kwargs)` | Estimate cross-sectional loadings via the result’s params |

The following optional examples require a working `quanta.faclib` and local factor inputs. If its initializer imports a missing `tech` module, skip the Barra blocks and use the panel-only regression above.

**Demo: Size exposure**

```python
from quanta.faclib import barra

turn = barra.cn6.month_turnover()
size = barra.cn6.size().reindex_like(turn)
fit = turn.stats.standard(axis=1).stats.neutral(size=size, resid=True)
residual = fit.resid
```

<p align="center"><img src="images/factor_zoo.png" alt="Barra CN6 factor IC-IR" width="100%"></p>

```python
before = turn.f.expose(size=size).params
after = residual.f.expose(size=size).params
print(before.tail(), after.tail())
```

Neutralization produces residual scores for further testing. Exposure analysis examines the fitted coefficients. This example measures size alone, not a complete Barra risk model. Compare coefficients on the same sample with consistent scaling and weights.

<a id="en-selection"></a>

### 5.9 `df.gen`: group returns, ranks and holding buffers (synthetic)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.gen` | `group(rule, order)` | Bin cross-sectional ranks using counts, breakpoints or dictionaries |
| `DataFrame.gen` | `portfolio(returns, weight, shift, roll, return_stats=...)` | Aggregate returns for existing labels with optional coverage |
| `DataFrame.gen` | `group_return(returns, rule, order, weight, shift, roll)` | Compute group returns directly from scores |
| `DataFrame.gen` | `weight(w_df, fillna, pct)` | Construct and optionally normalize weights |
| `DataFrame.gen` | `cut(right, rng_right, left, rng_left, pct, ascending)` | Select rank bands with optional holding buffers |
| `DataFrame.gen` | `d_cut(count, max_count, delay)` | Select dynamically with a position cap and holding period |
| `DataFrame.gen` | `roll_weight(weight_array, fillna)` | Compute a rolling weighted mean |
| `DataFrame.gen` | `peaks(periods, top, bottom, median)` | Label peaks, troughs and neutral regions retrospectively; uses later observations |
| `Series.gen` | `roll_weight(weight_array, fillna)` | Apply rolling weights to a single series |

Continue with `factor` and `prices` from the simulated example. Compare both selection rules on the same scores.

**Demo: Decile returns and selection buffers**

```python
groups = factor.gen.group(rule=10)
result = groups.gen.portfolio(returns, shift=1, return_stats=True)
print(result.returns.tail(), result.coverage.tail())

top40 = factor.gen.cut(right=40)
buffered = factor.gen.d_cut(40, 60, delay=5)
one = prices.iloc[:, 0]
smoothed = one.gen.roll_weight([0.2, 0.3, 0.5])
```

<p align="center"><img src="images/gen_family.png" alt="gen accessor: cut / d_cut / group / portfolio / roll_weight" width="100%"></p>

In the historical example above, `cut()` replaced 2.9 names per day on average versus 0.8 for `d_cut()` with a holding period and buffer. The simulated panel will give different numbers.

<a id="en-analysis"></a>

### 5.10 `df.analysis`: Sharpe ratios and maximum drawdown (synthetic)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.analysis` | `sharpe(iscumprod, periods)` | Compute Sharpe ratios by column |
| `DataFrame.analysis` | `maxdown(iscumprod=False)` | Compute drawdowns and their endpoints |
| `DataFrame.analysis` | `effective()` | Sum signed squared differences between adjacent groups ordered low to high |
| `Series.analysis` | `sharpe(iscumprod=False, periods=252) / maxdown(iscumprod=True)` | Single-series performance; note the different input defaults |

Use daily group returns from 5.1. For an already compounded wealth index set `iscumprod=True` to avoid compounding twice.

**Demo: Group performance**

```python
sharpe = portfolio.analysis.sharpe(periods=252)
drawdown = portfolio.analysis.maxdown()
print(sharpe.round(2), drawdown.head())
print(portfolio.analysis.effective().tail())
```

<a id="en-export"></a>

### 5.11 `df.db`: persist research results (optional)

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.db` | `write(table, if_exists, index)` | Write to the configured database with an existing-table policy |
| `DataFrame.db` | `write_parquet(path, file_name)` | Export results to Parquet |

Make dates explicit columns. Enable the write only after checking the target database and table. Use `if_exists="fail"` to avoid replacing an existing table.

**Demo: Prepare a table for export**

```python
report = portfolio.rename_axis('date').reset_index()
report.columns = ['date'] + [f'decile_{i}' for i in range(1, 11)]
# report.db.write(table='momentum_deciles', if_exists='fail', index=False)
```

<a id="en-why"></a>

## 6. Applications: factor evaluation and portfolio backtesting

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `DataFrame.f` | `ic(shift=1)` | Measure next-session cross-sectional correlation |
| `DataFrame.f` | `ir()` | Rolling IC mean divided by its standard deviation. See 6.1 for a parameter issue |
| `DataFrame.f` | `port(rule=..., weight=..., shift=..., weight_shift=...)` | Group stocks and set signal and weight lags independently |

<a id="en-momentum"></a>

### 6.1 20-day momentum: IC and decile monotonicity

The study measures the cross-sectional relationship between 20-day momentum and next-day returns. Rows represent trading dates and columns represent securities. The analysis filters the universe, standardizes momentum and compares equal-weight deciles.

This example requires a configured local A-share store with prices, returns, listing dates, ST flags and trading status.

```python
from quanta import flow

close = flow.astock("close_adj").loc["2023":"2024"]
momentum = close.pct_change(20, fill_method=None)
eligible = momentum.f.filtered()
score = eligible.stats.standard(axis=1)

ic = score.f.ic(shift=1).dropna()
deciles = score.f.port(rule=10, shift=1).reindex(ic.index)

mean_bp = deciles.mean() * 10_000
print(len(ic), round(ic.mean(), 4))
print(mean_bp.round(2))
```

Both outputs use the return date: the score from day *t* is evaluated on the next trading day.

`ic` measures the daily cross-sectional correlation between scores and next-day returns. `deciles` shows returns for ten groups sorted by score. Read them together to see whether returns change steadily across groups or the relationship is concentrated in the extremes.

To check coverage, inspect `eligible.count(axis=1)` for the number of stocks with a valid signal each day. To test reversal instead of momentum, negate `momentum` and rerun the remaining steps.

**Sample results.** Over 463 return dates (2023-02-08 to 2024-12-31), mean daily IC was **−0.0213**. The highest momentum group lagged, but returns did not fall steadily across all ten groups. The largest difference was at the high end.

| Momentum decile (low to high) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean daily return (bp) | 3.64 | 3.78 | 3.73 | 4.55 | 4.70 | 4.88 | 4.30 | 3.03 | 0.02 | −13.23 |

These are equal-weight group returns before costs, not a tradable long-short backtest. One basis point is 0.01%.

**Demo: compute rolling ICIR from next-session IC.** The current [`df.f.ir()`](../src/quanta/libs/_flow/_extra_pandas/main.py#L241-L249) passes `listing_limit` to `ic()` in the `shift` position, making 126 the default signal lag. Use `ic(shift=1)` explicitly and keep missing dates in the rolling input. This example uses 126 rows, at least 31 observations and no annualization.

```python
ic_daily = score.f.ic(shift=1)
window = ic_daily.rolling(126, min_periods=31)
icir = window.mean() / window.std().replace(0, float('nan'))
print(icir.tail())
```

<a id="en-weights"></a>

### 6.2 Weight timing and coverage

Use local market values and the `score` above. Fix assignments before comparing equal and capitalization weights. Lag both scores and capitalization by one session to avoid using end-of-day values to weight that day’s returns.

```python
ret = close.pct_change(fill_method=None)
labels = score.gen.group(rule=10)
cap = flow.astock('val_mv').reindex_like(score)
equal = labels.gen.portfolio(ret, shift=1, return_stats=True)
weighted = labels.gen.portfolio(ret, weight=cap.where(cap.gt(0)),
                                shift=1, weight_shift=1, return_stats=True)
print(equal.returns.mean(), weighted.returns.mean())
print(weighted.valid_count.tail(), weighted.coverage.tail())
```

Missing weights can change the effective universe. If coverage differs, repeat the comparison on common observations. The chart below uses monthly turnover as a separate illustration.

<p align="center"><img src="images/decile_spread.png" alt="month_turnover decile spread, 2020-2026" width="100%"></p>

By default `fac.f.port()` filters the universe and uses equal weights. Supplying a returns DataFrame skips automatic filtering. Use `start_date=None` to keep all dates. Inspect `result.returns`, `result.valid_count` and `result.coverage` alongside one another.

```python
from quanta.faclib import barra

fac = barra.cn6.month_turnover()
result = fac.f.port(rule=5, weight="val_mv", weight_shift=1, return_stats=True)
```

<a id="en-qlib"></a>

<a id="en-scores"></a>

### 6.3 Qlib predictions and return alignment

Choose the entry point by what you already have:

| Input | Call | What happens |
|---|---|---|
| Continuous scores and a return panel | `signal.gen.group_return(returns, rule=10)` | Rank scores on each date, then calculate returns by group. |
| Existing group labels and a return panel | `labels.gen.portfolio(returns)` | Keep the assignments. Useful for comparing weights without re-ranking. |
| An A-share factor and a populated local store | `factor.f.port(rule=10)` | Load returns and apply the default universe filters before grouping. |

The example uses the [quick start](#en-quick) configuration and four fictitious stocks. To use a Qlib prediction table indexed by `datetime` and `instrument`, replace the sample `scores` with `pred["score"]`. Use **unshifted daily returns** indexed by the date they were earned, not a forward target used for training. Match the timestamps and security identifiers in both inputs.

```python
import pandas as pd
import quanta

scores = pd.Series(
    [0.1, 0.2, 0.8, 0.9, 0.9, 0.8, 0.2, 0.1],
    index=pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03"]), list("ABCD")],
        names=["datetime", "instrument"],
    ),
    name="score",
)
returns = pd.DataFrame(
    [[None] * 4, [0.01, -0.01, 0.02, None], [0.03, 0.01, -0.02, 0.00]],
    index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    columns=list("ABCD"), dtype=float,
)

signal = scores.unstack("instrument")
result = signal.gen.group_return(
    returns, rule=2, shift=1, min_count=2, return_stats=True,
)
print(result.returns)
print(result.coverage)
```

`shift=1` uses the previous trading day's scores. Group 1 holds the lower scores and group 2 the higher scores. The table formats decimal returns as percentages.

| Return date | Low-score stocks | Low return | High-score stocks | High return | High coverage |
|---|---|---:|---|---:|---:|
| Jan 3 | A, B | 0% | C, D | `NaN` | 1/2 |
| Jan 4 | C, D | −1% | A, B | 2% | 2/2 |

On Jan 3, C earned 2% but D had no return. Both stocks were assigned, so `count` is 2 and `valid_count` is 1. `min_count=2` masks the group's return without erasing its membership. Setting it to 1 reports C's 2% alone. On Jan 4, both groups have full coverage and the high-minus-low spread is **3 percentage points** before costs.

<a id="en-trade"></a>

## 7. Strategy validation and rebalancing

| Access point | Method or property (selected parameters) | Research use |
| --- | --- | --- |
| `strategy` | `factor() / pool()` | Compute scores and select the universe |
| `strategy` | `rebalance() / signal()` | Compare actual and target holdings and derive share changes |
| `strategy` | `write()` | Export an order file through the account pipeline |
| `account` | `settle()` | Read settled holdings |

### 7.1 From group returns to trading constraints

Group returns measure ranking ability, not performance after turnover, fees and execution constraints. The historical figures use a separate low-turnover strategy, not the momentum signal from Section 6.

<p align="center"><img src="images/engines.png" alt="weight/share/assets ladder and Chain settlement" width="100%"></p>

Portfolio accounting: `weight → share → assets` keeps cash, integer shares and
trade prices consistent, and `pd.f.chain(...)` steps a target-weight frame through the calendar
one `Unit` at a time (58 steps from 1,000,000 to 1,191,641 in the example above).

<p align="center"><img src="images/backtest.png" alt="quick backtest: low-turnover long-only vs equal-weight universe" width="100%"></p>

The chart uses the 2020–November 2026 snapshot. At month-end, select the 40 lowest turnover ranks in the filtered universe, carry targets forward and lag them one trading day. `pos.f.test().summary()` accounts for price limits and charges `turnover × 0.00075`. The equal-weight benchmark averages filtered daily returns. Historical annualized return / Sharpe: **12.1% / 0.89** versus **8.9% / 0.48**.

### 7.2 Strategy instance, rebalance and order files

**Prerequisite:** The strategy base imports `faclib`. If the missing `tech` module prevents that import, the strategy cannot be instantiated in this checkout.

<p align="center"><img src="images/workflow.png" alt="research to order file" width="100%"></p>

Use the [trade configuration](#en-account) with a test account and populated store. Account creation makes directories. Uncomment `write()` only when ready to produce an order file.

```python
from quanta import account, config, flow
from quanta import strategies as StrategyBase

class MomentumStrategy(StrategyBase):
    @classmethod
    def factor(cls):
        return flow.astock("close_adj").pct_change(20, fill_method=None).f.filtered()

settings = config.settings("trade")["strategy_001"]["YOUR_ID"]
strategy = MomentumStrategy(account(**settings))
# strategy.write()
```

Inspect `strategy.rebalance()` before `strategy.signal()`. The latter returns changes in shares. An order file is not a broker fill; reconcile with settlement records.

**Next:** [multi-factor study](case-study.md) · [entry script](../examples/multi_factor/main.py)

<a id="en-reference"></a>

## 8. API reference and reproducibility

<a id="en-troubleshooting"></a>

### 8.1 Troubleshooting

**Missing `.gen` accessor.** Run `import quanta` in the same interpreter. If only `flow` or `mins` is missing, read the first import warning and check the working directory and trading calendar tables. Restart after changing engines.

**Empty portfolio returns.** Check identifiers, overlapping dates, signal lag and `min_count`, in that order. With `return_stats=True`, distinguish empty groups from missing returns and insufficient valid members.

**API version checks.** Follow the [API index](api.md) links to source. From the repository root, `python docs/generate_api.py --check` detects stale entries.

<a id="en-bench"></a>

[Benchmark methodology and timings](benchmarks.md)

<a id="en-modules"></a>

<a id="en-docs"></a>

### 8.2 Module manuals and source links

[Source-linked API signatures](api.md) · [Implementation map](architecture.md)

| Module | Overview | API | Internals | Examples |
| --- | --- | --- | --- | --- |
| `config` | [Overview](../src/quanta/config/docs/summary.md) | [API](../src/quanta/config/docs/api.md) | [Internals](../src/quanta/config/docs/tech.md) | [Examples](../src/quanta/config/docs/sample-demo.md) |
| `data` | [Overview](../src/quanta/data/docs/summary.md) | [API](../src/quanta/data/docs/api.md) | [Internals](../src/quanta/data/docs/tech.md) | [Examples](../src/quanta/data/docs/sample-demo.md) |
| `db` | [Overview](../src/quanta/libs/db/docs/summary.md) | [API](../src/quanta/libs/db/docs/api.md) | [Internals](../src/quanta/libs/db/docs/tech.md) | [Examples](../src/quanta/libs/db/docs/sample-demo.md) |
| `utils` | [Overview](../src/quanta/libs/utils/docs/summary.md) | [API](../src/quanta/libs/utils/docs/api.md) | [Internals](../src/quanta/libs/utils/docs/tech.md) | [Examples](../src/quanta/libs/utils/docs/sample-demo.md) |
| `flow` | [Overview](../src/quanta/libs/_flow/docs/summary.md) | [API](../src/quanta/libs/_flow/docs/api.md) | [Internals](../src/quanta/libs/_flow/docs/tech.md) | [Examples](../src/quanta/libs/_flow/docs/sample-demo.md) |
| `mins` | [Overview](../src/quanta/libs/_mins/docs/summary.md) | [API](../src/quanta/libs/_mins/docs/api.md) | [Internals](../src/quanta/libs/_mins/docs/tech.md) | [Examples](../src/quanta/libs/_mins/docs/sample-demo.md) |
| `gen` | [Overview](../src/quanta/libs/_pandas/gen/docs/summary.md) | [API](../src/quanta/libs/_pandas/gen/docs/api.md) | [Internals](../src/quanta/libs/_pandas/gen/docs/tech.md) | [Examples](../src/quanta/libs/_pandas/gen/docs/sample-demo.md) |
| `stats` | [Overview](../src/quanta/libs/_pandas/stats/docs/summary.md) | [API](../src/quanta/libs/_pandas/stats/docs/api.md) | [Internals](../src/quanta/libs/_pandas/stats/docs/tech.md) | [Examples](../src/quanta/libs/_pandas/stats/docs/sample-demo.md) |
| `analysis` | [Overview](../src/quanta/libs/_pandas/analysis/docs/summary.md) | [API](../src/quanta/libs/_pandas/analysis/docs/api.md) | [Internals](../src/quanta/libs/_pandas/analysis/docs/tech.md) | [Examples](../src/quanta/libs/_pandas/analysis/docs/sample-demo.md) |
| `rollings` | [Overview](../src/quanta/libs/_pandas/rollings/docs/summary.md) | [API](../src/quanta/libs/_pandas/rollings/docs/api.md) | [Internals](../src/quanta/libs/_pandas/rollings/docs/tech.md) | [Examples](../src/quanta/libs/_pandas/rollings/docs/sample-demo.md) |
| `tools` | [Overview](../src/quanta/libs/_pandas/tools/docs/summary.md) | [API](../src/quanta/libs/_pandas/tools/docs/api.md) | [Internals](../src/quanta/libs/_pandas/tools/docs/tech.md) | [Examples](../src/quanta/libs/_pandas/tools/docs/sample-demo.md) |
| `faclib` | [Overview](../src/quanta/faclib/docs/summary.md) | [API](../src/quanta/faclib/docs/api.md) | [Internals](../src/quanta/faclib/docs/tech.md) | [Examples](../src/quanta/faclib/docs/sample-demo.md) |
| `strategies` | [Overview](../src/quanta/strategies/docs/summary.md) | [API](../src/quanta/strategies/docs/api.md) | [Internals](../src/quanta/strategies/docs/tech.md) | [Examples](../src/quanta/strategies/docs/sample-demo.md) |
| `trade` | [Overview](../src/quanta/trade/docs/summary.md) | [API](../src/quanta/trade/docs/api.md) | [Internals](../src/quanta/trade/docs/tech.md) | [Examples](../src/quanta/trade/docs/sample-demo.md) |

<a id="en-figures"></a>

### 8.3 Reproducing figures and feedback

For feedback or sample data, contact [porcorossobaojie@gmail.com](mailto:porcorossobaojie@gmail.com).

Run from a source checkout with a configured store. The `--render` option requires an existing cache.

```bash
python docs/make_figures.py --diagrams # PIT timeline and module dependency diagrams only, no store or cache
python docs/make_figures.py            # compute + render (about 5 minutes)
python docs/make_figures.py --render   # re-render from cache
```
