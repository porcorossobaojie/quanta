<p align="center"><img src="docs/images/banner.png" alt="quanta — a local-first quantitative research framework" width="100%"></p>

<p align="center">
  <a href="https://pypi.org/project/python-quanta/"><img src="https://img.shields.io/pypi/v/python-quanta?color=0f9d8f" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.11-3776AB?logo=python&logoColor=white" alt="python">
  <img src="https://img.shields.io/badge/pandas-accessor-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Barra-CN6%20%2F%20US4-c94f7c" alt="barra">
  <img src="https://img.shields.io/badge/license-MIT-2f6fdb" alt="license">
</p>

<a id="en"></a>

# quanta

[English](#en) · [简体中文](#zh)

[Install](#en-install) · [Quick start](#en-quick) · [Why quanta](#en-why) · [Features](#en-features) · [Configuration](#en-config) · [Manuals](#en-docs)

Summary
-------
**quanta** is a pandas-native quantitative research and trading framework for China's A-share market. Maintain a local financial database, build factors and portfolios in pandas, and turn target holdings into broker order files.

> **Write quantitative research the way you write pandas.**

The reference DuckDB snapshot behind the charts contains **53 tables, ~424M rows, 5,486 A-share price series and 3,137 trading days (January 2014 to November 2026)**.

<p align="center"><img src="docs/images/architecture.png" alt="quanta architecture" width="100%"></p>

<a id="en-install"></a>

## Installation
```bash
pip install python-quanta

# or work against the repository
git clone https://github.com/porcorossobaojie/quanta.git
cd quanta && pip install -e .
```

<a id="en-quick"></a>

## Quick start

### Try it with simulated prices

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

> An empty DuckDB may trigger `optional imports partially failed` for missing market tables such as `aindexeodprices`. The pandas example above still works. Import may create a local DuckDB file and a minute-data directory.

### Use a populated A-share database

Point the [configuration](#en-config) at your populated store and restart Python. Continue with the [momentum study](#en-momentum) below.

<a id="en-why"></a>

Why python-quanta
-----------------

### 1. Start with a research question

Do stocks that gained the most over the past 20 trading days earn higher returns the next day? Start with a price table indexed by date, with one column per stock. Calculate momentum, inspect which stocks qualify, then compare the signal with subsequent returns. Each intermediate result is available for inspection in a notebook.

<a id="en-momentum"></a>

### 2. Test a factor in pandas

This example requires a configured local A-share store with prices, returns, listing dates, ST flags and trading status.

```python
from quanta import flow

close = flow.astock("close_adj").loc["2023":"2024"]
momentum = close.pct_change(20, fill_method=None)
eligible = momentum.f.filtered()
score = eligible.stats.standard(axis=1)

ic = score.f.ic(shift=1).dropna()
deciles = score.f.port(rule=10, shift=1).reindex(ic.index)
```

Both outputs use the return date: the score from day *t* is evaluated on the next trading day.

`ic` measures the daily cross-sectional correlation between scores and next-day returns. `deciles` shows returns for ten groups sorted by score. Read them together to see whether returns change steadily across groups or the relationship is concentrated in the extremes.

To check coverage, inspect `eligible.count(axis=1)` for the number of stocks with a valid signal each day. To test reversal instead of momentum, negate `momentum` and rerun the remaining steps.

### 3. How quanta is designed

- **Keep your pandas objects.** Apply [grouping](src/quanta/libs/_pandas/gen/README.md) and [rolling statistics](src/quanta/libs/_pandas/rollings/README.md) to your own DataFrame. Add the [research flow](src/quanta/libs/_flow/README.md) when you need A-share universe filters or market data.
- **Trace a value back to SQL.** The [data layer](src/quanta/data/README.md) syncs daily JoinQuant data to DuckDB or MySQL and partitions minute data in Parquet. Investigate an outlier in the source rows with SQL or use `quanta.data.check()` to find rows with entirely missing data fields.
- **Use information available at the time.** `flow.astock.finance()` makes disclosures effective on the first trading day after announcement, consolidates same-day revisions and preserves quarter gaps. Choose a `missing_policy` and examine style exposure with [Barra CN6 and US4](src/quanta/faclib/README.md).
- **Compile the numerical work.** For [neutralization](src/quanta/libs/_pandas/stats/docs/tech.md), pandas aligns dates and securities, Numba kernels operate on numerical arrays, and labeled residuals and coefficients let you inspect individual dates.
- **Choose how far to go.** Stop at `deciles` for a grouped-return study. For cash balances, whole shares and turnover, pass target weights to `Unit` and `Chain` for period-by-period accounting.
- **Connect orders and settlement.** [Strategies](src/quanta/strategies/README.md) generate rebalance targets. The [trading layer](src/quanta/trade/README.md) handles order and settlement files through the Tonghua pipeline. Creating an order file is distinct from receiving a broker fill.

### 4. Quanta and Qlib

Both projects cover data, factors, portfolios and backtesting. Both support Python APIs and point-in-time (PIT) data. A useful distinction is **what you change most often: a factor formula and its universe, or a model and its training configuration.**

| Research task | quanta | Microsoft Qlib |
|---|---|---|
| Organize research | Compose pandas operations in notebooks or scripts | Organize experiments with Python APIs or `qrun` configurations |
| Maintain data | JoinQuant sync, SQL queries, minute Parquet partitions | Collectors, Qlib binary format, expression and dataset caches |
| Replay disclosures | Effective trading dates and explicit policies for missing quarters | PIT database and point-in-time expressions |
| Build features | pandas accessors, 39 Barra CN6 factor methods and 10 US4 composites | Expression engine, Alpha158 and Alpha360 feature sets |
| Evaluate signals | Inspect IC, grouped returns and exposures before and after neutralization | Organize training, prediction and evaluation with Dataset, Model and Record |
| Backtest and execute | Target weights, cash and share accounting, Tonghua order and settlement files | Portfolio strategies, nested execution and multi-level backtesting |
| Typical question | How did a revised filing change A-share selection and rebalancing? | How do several models compare on the same prediction and backtest benchmark? |

Start with quanta to trace a signal from local A-share records to holdings. Start with Qlib to train and compare ML/RL models repeatedly on Chinese and US market benchmarks.

Official Qlib documentation: [framework](https://qlib.readthedocs.io/en/latest/introduction/introduction.html) · [data](https://qlib.readthedocs.io/en/latest/component/data.html) · [workflow](https://qlib.readthedocs.io/en/latest/component/workflow.html) · [PIT](https://qlib.readthedocs.io/en/latest/advanced/PIT.html).

<a id="en-features"></a>

## Six feature families and examples

<p align="center"><img src="docs/images/api_map.png" alt="Selected quanta APIs" width="100%"></p>

### I. Local database, built automatically

```python
import quanta
from quanta import duckui

quanta.data.daily()      # daily-frequency data: id_table (by security) + dt_table (by trade date)
quanta.data.minute()     # minute-frequency data -> parquet, outside the .duckdb file
quanta.data.check()      # scan eligible local rows whose data columns are all null
duckui.launch_ui()       # optional local DuckDB UI from the configured path
```

`minute()` updates minute partitions separately. `daily()` covers trading data (stock / index / ETF), financial
statements and fund shares, reference data (index weights, SW industry tree, concepts,
listing status), holders and corporate events (HK holdings, margin, pledges, unlocks).
`check()` scans eligible rows whose data columns are entirely null, and
`quanta.duckui.launch_ui()` opens the configured local DuckDB UI when `duckdb.exe` and the
database file are available.

<p align="center"><img src="docs/images/data_inventory.png" alt="53 tables in one schema" width="100%"></p>

| Entry point | Purpose | Selected APIs |
| --- | --- | --- |
| [`quanta.data`](src/quanta/data/docs/api.md) | Sync and check tables | `daily`, `minute`, `check` |
| [`quanta.mins`](src/quanta/libs/_mins/docs/api.md) | Read minute windows | `astock`, `afund`, `aindex`, `shift` |
| [`libs.db`](src/quanta/libs/db/docs/api.md) | Inspect and query storage | `engine_type`, `__read__`, `__schema_info__` |

### II. Analytical extensions on `pandas.DataFrame`

| Entry point | Purpose | Selected APIs |
| --- | --- | --- |
| [`.gen`](src/quanta/libs/_pandas/gen/docs/api.md) | Group and select assets | `group`, `group_return`, `portfolio`, `cut`, `d_cut`, `peaks` |
| [`.stats`](src/quanta/libs/_pandas/stats/docs/api.md) | Regression and neutralization | `standard`, `z`, `OLS`, `neutral`, `expose` |
| [`.rollings`](src/quanta/libs/_pandas/rollings/docs/api.md) | Window statistics | `max`, `min`, `ts_rank` |
| [`.analysis`](src/quanta/libs/_pandas/analysis/docs/api.md) | Performance metrics | `sharpe`, `maxdown`, `effective` |
| [`.tools`](src/quanta/libs/_pandas/tools/docs/api.md) | Array transforms | `log`, `shift`, `fillna`, `array_roll` |
| [`.db`](src/quanta/libs/db/docs/api.md) | Persist panels | `write`, `write_parquet` |
| [`.f`](src/quanta/libs/_flow/docs/api.md) | Universe and factor studies | `filtered`, `ic`, `port`, `test`, `chain` |

Continue with `factor` and `prices` from the simulated example. Compare both selection rules on the same scores.

```python
top40 = factor.gen.cut(right=40)
buffered = factor.gen.d_cut(40, 60, delay=5)
one = prices.iloc[:, 0]
smoothed = one.gen.roll_weight([0.2, 0.3, 0.5])
```

<p align="center"><img src="docs/images/gen_family.png" alt="gen accessor: cut / d_cut / group / portfolio / roll_weight" width="100%"></p>

In the historical example above, `cut()` replaced 2.9 names per day on average versus 0.8 for `d_cut()` with a holding period and buffer. The simulated panel will give different numbers.

```python
hi3  = one.to_frame().rollings(21).max(3).mean()   # DataFrame accessor: top-3 mean
lo3  = one.to_frame().rollings(21).min(3).mean()   # bottom-3 mean
rank = one.rollings(21).ts_rank()                  # Series accessor: rank today
```

`DataFrame.rollings` supports `max` and `min`; `Series.rollings.max()` and `min()` currently
raise `AttributeError`, while `ts_rank()` works on a Series.

<p align="center"><img src="docs/images/roll_family.png" alt="rollings: max / min / ts_rank" width="100%"></p>

<p align="center"><img src="docs/images/stats_family.png" alt="stats: standard / z / neutral" width="100%"></p>

`.stats.neutral()` fits each date's cross-section with Numba-compiled kernels and returns
both the residuals and the coefficient panel; the reference figure shows the full-universe
run of 1,673 dates × 5,483 names × 9 regressors.

<p align="center"><img src="docs/images/neutralise.png" alt="neutralisation: size and industry exposure removed" width="100%"></p>

With eight SW level-1 dummies plus size in the regressor set, both the size tilt and the industry
tilts disappear from the residuals — same one-line call, full-universe scale.

Full accessor reference: [Analytical Extensions](src/quanta/libs/_pandas/README.md).

### III. More powerful functions with the database

| Entry point | Purpose | Selected APIs |
| --- | --- | --- |
| [`flow.astock`](src/quanta/libs/_flow/docs/api.md) | Fields and filings | `help`, `finance`, `listing`, `not_st` |
| [`DataFrame.f`](src/quanta/libs/_flow/docs/api.md) | Universe filters | `filtered`, `index_members`, `label` |
| [`DataFrame.f`](src/quanta/libs/_flow/docs/api.md) | Signals and returns | `event`, `trend`, `ic`, `port`, `corr` |
| [`Series.f`](src/quanta/libs/_flow/docs/api.md) | Security metadata and dates | `info`, `day_shift` |

```python
from quanta import flow

px = flow.astock("close_adj")
eligible = px.f.filtered()
csi300 = px.f.index_members("300")
industry = px.f.label("swl1_code")
```

<p align="center"><img src="docs/images/funnel.png" alt="universe funnel: listing / ST / tradable / filtered / index members" width="100%"></p>

The same chain over time: 5,224 price columns → 5,189 listed ≥ 126 days → 4,995 after ST →
4,994 tradable, with the CSI 300 slice available separately.

<p align="center"><img src="docs/images/decile_spread.png" alt="month_turnover decile spread, 2020-2026" width="100%"></p>

By default `fac.f.port()` filters the universe and uses equal weights. Supplying a returns DataFrame skips automatic filtering. Use `start_date=None` to keep all dates. Inspect `result.returns`, `result.valid_count` and `result.coverage` alongside one another.

```python
from quanta.faclib import barra

fac = barra.cn6.month_turnover()
result = fac.f.port(rule=5, weight="val_mv", weight_shift=1, return_stats=True)
```

### IV. High-efficiency research workflow (`quanta.flow`)

```python
from quanta import flow

fields = flow.astock.help("oper")
panel = flow.astock(["close_adj", "roe"])
profit = flow.astock.finance("income-net_profit", quarter_adj=3, quarter_diff=1)
latest = profit.lag(0)
```

Only revisions retained by the source can be replayed. Cross-table pulls return `(table, value_key, code)` columns, and `finance()` turns cumulative
statements into single-quarter values. `finance()` returns an event window: use `.lag(0)` for
the latest visible snapshot or `.to_frame()` for the dense panel; `missing_policy` selects
strict, cumulative or legacy handling of missing quarters. Deep dive: [Research Flow Layer](src/quanta/libs/_flow/README.md) → `_main`.

### V. Standard factor library (`faclib`)

| Entry point | Purpose | Selected APIs |
| --- | --- | --- |
| [`barra.cn6`](src/quanta/faclib/docs/api.md) | 39 factor methods | `size`, `beta`, `month_turnover`, `neutral` |
| [`barra.us4`](src/quanta/faclib/docs/api.md) | 10 composite factors | `momentum`, `liquidity`, `growth` |
| [`tech`](src/quanta/faclib/docs/api.md) | Technical indicators | `rsi` |

```python
from quanta.faclib import barra

turn = barra.cn6.month_turnover()
size = barra.cn6.size().reindex_like(turn)
fit = turn.stats.standard(axis=1).stats.neutral(size=size, resid=True)
residual = fit.resid
```

<p align="center"><img src="docs/images/factor_zoo.png" alt="Barra CN6 factor IC-IR" width="100%"></p>

### VI. Strategy development and trading workflow

| Entry point | Purpose | Selected APIs |
| --- | --- | --- |
| [`strategies.meta`](src/quanta/strategies/docs/api.md) | Build rebalance targets | `factor`, `pool`, `ranker`, `rebalance`, `write` |
| [`account`](src/quanta/trade/docs/api.md) | Order and settlement files | `pipeline`, `settle` |
| [`pd.f`](src/quanta/libs/_flow/docs/api.md) | Track positions and cash | `unit`, `chain` |

<p align="center"><img src="docs/images/workflow.png" alt="research to order file" width="100%"></p>

Use the [trade configuration](#en-config) below with a test account and populated store. Account creation makes directories. Uncomment `write()` only when ready to produce an order file.

```python
from quanta import account, config, faclib
from quanta.strategies import meta as StrategyBase

class LowTurnover(StrategyBase):
    @classmethod
    def factor(cls):
        return faclib.barra.cn6.month_turnover()

settings = config.settings("trade")["strategy_001"]["YOUR_ID"]
strategy = LowTurnover(account(**settings))
# strategy.write()
```

<p align="center"><img src="docs/images/engines.png" alt="weight/share/assets ladder and Chain settlement" width="100%"></p>

Capital accounting is first-class: `weight → share → assets` keeps cash, integer shares and
trade prices consistent, and `pd.f.chain(...)` steps a target-weight frame through the calendar
one `Unit` at a time (58 steps from 1,000,000 to 1,191,641 in the example above).

<p align="center"><img src="docs/images/backtest.png" alt="quick backtest: low-turnover long-only vs equal-weight universe" width="100%"></p>

The chart uses the 2020–November 2026 snapshot. At month-end, select the 40 lowest turnover ranks in the filtered universe, carry targets forward and lag them one trading day. `pos.f.test().summary()` accounts for price limits and charges `turnover × 0.00075`. The equal-weight benchmark averages filtered daily returns. Historical annualized return / Sharpe: **12.1% / 0.89** versus **8.9% / 0.48**.

<a id="en-config"></a>

## Configuration

Create `.env/` in your project root — `.env/` is found by walking up from the
working directory, so notebooks, scripts and sub-packages share one configuration:

```
your project/
└── .env/
    ├── account.yaml     # JoinQuant credentials      (optional)
    ├── libs.yaml        # database and engine        (required)
    └── trade.yaml       # broker / strategy accounts (optional)
```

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

For the underlying database abstraction, see [Database Layer](src/quanta/libs/db/README.md);
for every configuration field, see [Configuration Definitions](src/quanta/config/README.md).

Keep credentials out of version control. Restart Python after switching databases.

<a id="en-docs"></a>

## Module manuals

| Module | Overview | API | Internals | Examples |
| --- | --- | --- | --- | --- |
| `config` | [Overview](src/quanta/config/docs/summary.md) | [API](src/quanta/config/docs/api.md) | [Internals](src/quanta/config/docs/tech.md) | [Examples](src/quanta/config/docs/sample-demo.md) |
| `data` | [Overview](src/quanta/data/docs/summary.md) | [API](src/quanta/data/docs/api.md) | [Internals](src/quanta/data/docs/tech.md) | [Examples](src/quanta/data/docs/sample-demo.md) |
| `db` | [Overview](src/quanta/libs/db/docs/summary.md) | [API](src/quanta/libs/db/docs/api.md) | [Internals](src/quanta/libs/db/docs/tech.md) | [Examples](src/quanta/libs/db/docs/sample-demo.md) |
| `utils` | [Overview](src/quanta/libs/utils/docs/summary.md) | [API](src/quanta/libs/utils/docs/api.md) | [Internals](src/quanta/libs/utils/docs/tech.md) | [Examples](src/quanta/libs/utils/docs/sample-demo.md) |
| `flow` | [Overview](src/quanta/libs/_flow/docs/summary.md) | [API](src/quanta/libs/_flow/docs/api.md) | [Internals](src/quanta/libs/_flow/docs/tech.md) | [Examples](src/quanta/libs/_flow/docs/sample-demo.md) |
| `mins` | [Overview](src/quanta/libs/_mins/docs/summary.md) | [API](src/quanta/libs/_mins/docs/api.md) | [Internals](src/quanta/libs/_mins/docs/tech.md) | [Examples](src/quanta/libs/_mins/docs/sample-demo.md) |
| `gen` | [Overview](src/quanta/libs/_pandas/gen/docs/summary.md) | [API](src/quanta/libs/_pandas/gen/docs/api.md) | [Internals](src/quanta/libs/_pandas/gen/docs/tech.md) | [Examples](src/quanta/libs/_pandas/gen/docs/sample-demo.md) |
| `stats` | [Overview](src/quanta/libs/_pandas/stats/docs/summary.md) | [API](src/quanta/libs/_pandas/stats/docs/api.md) | [Internals](src/quanta/libs/_pandas/stats/docs/tech.md) | [Examples](src/quanta/libs/_pandas/stats/docs/sample-demo.md) |
| `analysis` | [Overview](src/quanta/libs/_pandas/analysis/docs/summary.md) | [API](src/quanta/libs/_pandas/analysis/docs/api.md) | [Internals](src/quanta/libs/_pandas/analysis/docs/tech.md) | [Examples](src/quanta/libs/_pandas/analysis/docs/sample-demo.md) |
| `rollings` | [Overview](src/quanta/libs/_pandas/rollings/docs/summary.md) | [API](src/quanta/libs/_pandas/rollings/docs/api.md) | [Internals](src/quanta/libs/_pandas/rollings/docs/tech.md) | [Examples](src/quanta/libs/_pandas/rollings/docs/sample-demo.md) |
| `tools` | [Overview](src/quanta/libs/_pandas/tools/docs/summary.md) | [API](src/quanta/libs/_pandas/tools/docs/api.md) | [Internals](src/quanta/libs/_pandas/tools/docs/tech.md) | [Examples](src/quanta/libs/_pandas/tools/docs/sample-demo.md) |
| `faclib` | [Overview](src/quanta/faclib/docs/summary.md) | [API](src/quanta/faclib/docs/api.md) | [Internals](src/quanta/faclib/docs/tech.md) | [Examples](src/quanta/faclib/docs/sample-demo.md) |
| `strategies` | [Overview](src/quanta/strategies/docs/summary.md) | [API](src/quanta/strategies/docs/api.md) | [Internals](src/quanta/strategies/docs/tech.md) | [Examples](src/quanta/strategies/docs/sample-demo.md) |
| `trade` | [Overview](src/quanta/trade/docs/summary.md) | [API](src/quanta/trade/docs/api.md) | [Internals](src/quanta/trade/docs/tech.md) | [Examples](src/quanta/trade/docs/sample-demo.md) |

## Contact and figures

For feedback or sample data, contact [porcorossobaojie@gmail.com](mailto:porcorossobaojie@gmail.com).

Run from a source checkout with a configured store. Rendering alone requires an existing cache.

```bash
python docs/make_figures.py            # compute + render (about 5 minutes)
python docs/make_figures.py --render   # re-render from cache
```

---

<a id="zh"></a>

# quanta (中文版)

[English](#en) · [简体中文](#zh)

[安装](#zh-install) · [快速开始](#zh-quick) · [为什么选 quanta](#zh-why) · [功能示例](#zh-features) · [配置](#zh-config) · [模块手册](#zh-docs)

<p align="center"><img src="docs/images/banner.png" alt="quanta" width="100%"></p>

Summary
-------
**quanta** 是面向 A 股的量化研究与交易框架. 你可以在本地维护金融数据库, 用 pandas 构建因子和组合, 再把目标持仓转换成券商委托文件.

> **像使用 pandas 一样进行量化研究.**

本文图表使用的本地 DuckDB 样本库包含 **53 张表, 约 4.24 亿行, 5,486 个 A 股价格序列和 3,137 个交易日 (2014-01 至 2026-11)**.

<p align="center"><img src="docs/images/architecture.png" alt="quanta 架构" width="100%"></p>

<a id="zh-install"></a>

## 安装
```bash
pip install python-quanta

# 或者直接对着仓库开发
git clone https://github.com/porcorossobaojie/quanta.git
cd quanta && pip install -e .
```

<a id="zh-quick"></a>

## 快速开始

### 用模拟价格试跑

无需下载行情或注册聚宽账号. 当前版本在导入时选择数据库引擎. 在空工作目录中创建下方的 `.env/libs.yaml`, 再从该目录运行 Python. 已有可用配置时请跳过这一步.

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

输出为 `(231, 10)` 和每组的夏普比率. 252 行数据扣除 20 行动量窗口和 1 行信号滞后, 剩下 231 行. 模拟收益仅用于验证流程.

> 空库缺少 `aindexeodprices` 等行情表时, 可能出现 `optional imports partially failed` 提示. 上面的 pandas 示例仍可运行. 导入时可能在本地创建 DuckDB 文件和分钟数据目录.

### 使用已有 A 股数据库

按[配置说明](#zh-config)指向已同步的本地库, 重启 Python 后运行下面的[动量研究示例](#zh-momentum).

<a id="zh-why"></a>

Why python-quanta
-----------------

### 1. 从研究问题出发

过去 20 个交易日涨幅较高的股票, 下一交易日的收益也更高吗? 在 quanta 中, 你可以先用一张日期为行、股票为列的价格表计算涨幅, 再检查哪些股票进入样本, 最后看因子与收益的相关性和各组表现. 每一步的中间结果都可以在 notebook 中单独查看.

<a id="zh-momentum"></a>

### 2. 用 pandas 检验一个因子

以下示例需要已配置并同步的本地 A 股行情、上市信息、ST 和交易状态数据.

```python
from quanta import flow

close = flow.astock("close_adj").loc["2023":"2024"]
momentum = close.pct_change(20, fill_method=None)
eligible = momentum.f.filtered()
score = eligible.stats.standard(axis=1)

ic = score.f.ic(shift=1).dropna()
deciles = score.f.port(rule=10, shift=1).reindex(ic.index)
```

两个结果均以收益实现日为索引: *t* 日的得分在下一交易日评估.

`ic` 衡量每天的因子得分与下一交易日收益的截面相关性. `deciles` 展示按得分分成十组后的收益. 两者放在一起看, 可以区分收益是否随得分逐组变化, 还是主要集中在极端组.

想检查某天的样本? 用 `eligible.count(axis=1)` 查看每日有效股票数. 想检验反转而非动量? 把 `momentum` 取负后重跑后续步骤即可.

### 3. quanta 的设计取舍

- **沿用 pandas 数据结构.** 在自有 DataFrame 上直接使用 [分组](src/quanta/libs/_pandas/gen/README.md) 和 [滚动统计](src/quanta/libs/_pandas/rollings/README.md). 需要 A 股股票池或行情时, 再接入 [研究流](src/quanta/libs/_flow/README.md).
- **从 SQL 追溯到原始记录.** [数据模块](src/quanta/data/README.md) 将聚宽日频数据同步到 DuckDB 或 MySQL, 分钟数据写入 Parquet 分区. 因子出现异常时, 可以用 SQL 核对原始记录, 也可以用 `quanta.data.check()` 排查数据列全空的行.
- **按当时可见的信息研究基本面.** `flow.astock.finance()` 让公告在公告日后的首个交易日生效, 合并同日修订, 保留季度缺口. 用 `missing_policy` 选择缺失处理方式, 再结合 [Barra CN6 和 US4](src/quanta/faclib/README.md) 分析风格暴露.
- **把关键计算交给编译内核.** [中性化](src/quanta/libs/_pandas/stats/docs/tech.md) 等操作在 pandas 层对齐日期和证券, 将数值数组交给 Numba 内核计算, 再返回带标签的残差和系数, 便于逐日核查.
- **按需组合模块.** 如果只想比较分组收益, 研究到 `deciles` 就可以结束. 若要考虑现金、整数股和换手, 则把目标权重交给 `Unit` 和 `Chain` 逐期核算.
- **衔接委托与结算.** [策略模块](src/quanta/strategies/README.md) 生成调仓目标, [交易模块](src/quanta/trade/README.md) 通过同花顺文件流程处理委托与结算. 生成委托文件和券商实际成交是两个环节.

### 4. Quanta 与 Qlib

两者都覆盖数据、因子、组合和回测, 都支持 Python 调用和时点数据 (PIT). 选择时可以先问: **日常工作中, 你更常替换的是因子公式和股票池, 还是训练模型和实验配置?**

| 研究任务 | quanta | Microsoft Qlib |
|---|---|---|
| 组织研究 | 在 notebook 或脚本中组合 pandas 操作 | 通过 Python API 或 `qrun` 配置组织实验 |
| 维护数据 | 聚宽同步, SQL 查询, Parquet 分钟分区 | 数据采集器, Qlib 二进制格式, 表达式与数据集缓存 |
| 处理财报时点 | 按公告生效日回放, 显式选择缺季策略 | PIT 数据库与时点查询表达式 |
| 构建特征 | pandas 访问器, Barra CN6 的 39 个因子方法和 US4 的 10 个复合因子 | 表达式引擎, Alpha158 和 Alpha360 特征集 |
| 评估信号 | 检查 IC、分组收益和中性化前后的暴露 | 用 Dataset、Model 和 Record 组织训练、预测与评估 |
| 回测与执行 | 目标权重、现金与股数核算, 同花顺委托和结算文件 | 组合策略、嵌套执行与多层级回测 |
| 典型场景 | 追溯某次财报修订对 A 股选股和调仓的影响 | 在统一基准上比较多个模型的预测和回测结果 |

如果你每天从本地 A 股数据出发, 需要逐步核查信号如何变成持仓, 优先看 quanta. 如果你要在中美市场基准数据集上重复训练和比较 ML/RL 模型, 优先看 Qlib.

Qlib 官方文档: [框架](https://qlib.readthedocs.io/en/latest/introduction/introduction.html) · [数据层](https://qlib.readthedocs.io/en/latest/component/data.html) · [工作流](https://qlib.readthedocs.io/en/latest/component/workflow.html) · [PIT](https://qlib.readthedocs.io/en/latest/advanced/PIT.html).

<a id="zh-features"></a>

## 六类功能与示例

<p align="center"><img src="docs/images/api_map.png" alt="quanta 常用接口概览" width="100%"></p>

### I. 自动化本地数据库构建

```python
import quanta
from quanta import duckui

quanta.data.daily()      # 日频数据: id_table (按证券) + dt_table (按交易日)
quanta.data.minute()     # 分钟频数据 -> parquet, 不塞进 .duckdb 主文件
quanta.data.check()      # 检查满足条件但数据列全空的本地行
duckui.launch_ui()       # 可选: 从配置路径启动本地 DuckDB UI
```

`minute()` 单独更新分钟分区. `daily()` 同步日频数据: 交易数据 (股票 / 指数 / ETF), 财务报表与基金份额, 参考数据
(指数权重, 申万行业树, 概念, 上市状态), 股东与公司事件 (港股持仓, 融资融券, 质押, 解禁).
`check()` 检查满足条件但数据列全空的本地行; `quanta.duckui.launch_ui()` 在 `duckdb.exe`
与数据库文件存在时打开配置的本地 DuckDB UI.

<p align="center"><img src="docs/images/data_inventory.png" alt="53 张表, 一个 schema" width="100%"></p>

| 入口 | 用途 | 常用接口 |
| --- | --- | --- |
| [`quanta.data`](src/quanta/data/docs/api.md) | 数据同步与巡检 | `daily`, `minute`, `check` |
| [`quanta.mins`](src/quanta/libs/_mins/docs/api.md) | 读取分钟窗口 | `astock`, `afund`, `aindex`, `shift` |
| [`libs.db`](src/quanta/libs/db/docs/api.md) | 查询数据库与表结构 | `engine_type`, `__read__`, `__schema_info__` |

### II. 基于 `pandas.DataFrame` 的专业分析扩展

| 入口 | 用途 | 常用接口 |
| --- | --- | --- |
| [`.gen`](src/quanta/libs/_pandas/gen/docs/api.md) | 分组与选股 | `group`, `group_return`, `portfolio`, `cut`, `d_cut`, `peaks` |
| [`.stats`](src/quanta/libs/_pandas/stats/docs/api.md) | 回归与中性化 | `standard`, `z`, `OLS`, `neutral`, `expose` |
| [`.rollings`](src/quanta/libs/_pandas/rollings/docs/api.md) | 窗口统计 | `max`, `min`, `ts_rank` |
| [`.analysis`](src/quanta/libs/_pandas/analysis/docs/api.md) | 绩效指标 | `sharpe`, `maxdown`, `effective` |
| [`.tools`](src/quanta/libs/_pandas/tools/docs/api.md) | 数组变换 | `log`, `shift`, `fillna`, `array_roll` |
| [`.db`](src/quanta/libs/db/docs/api.md) | 面板写入 | `write`, `write_parquet` |
| [`.f`](src/quanta/libs/_flow/docs/api.md) | 股票池与因子研究 | `filtered`, `ic`, `port`, `test`, `chain` |

沿用模拟示例中的 `factor` 和 `prices`, 在同一组得分上分别应用两种选股规则.

```python
top40 = factor.gen.cut(right=40)
buffered = factor.gen.d_cut(40, 60, delay=5)
one = prices.iloc[:, 0]
smoothed = one.gen.roll_weight([0.2, 0.3, 0.5])
```

<p align="center"><img src="docs/images/gen_family.png" alt="gen: cut / d_cut / group / portfolio / roll_weight" width="100%"></p>

上图为历史样本: `cut()` 日均更换 2.9 只股票, 加入持有期与缓冲区的 `d_cut()` 日均更换 0.8 只. 模拟数据的结果会不同.

```python
hi3  = one.to_frame().rollings(21).max(3).mean()   # DataFrame 访问器: 前 3 大均值
lo3  = one.to_frame().rollings(21).min(3).mean()   # 后 3 小均值
rank = one.rollings(21).ts_rank()                  # Series 访问器: 当日分位
```

`DataFrame.rollings` 支持 `max` 和 `min`; `Series.rollings.max()` 与 `min()` 当前会抛
`AttributeError`, `ts_rank()` 可作用于 Series.

<p align="center"><img src="docs/images/roll_family.png" alt="rollings: max / min / ts_rank" width="100%"></p>

<p align="center"><img src="docs/images/stats_family.png" alt="stats: standard / z / neutral" width="100%"></p>

`.stats.neutral()` 用 Numba 编译的截面回归内核逐日拟合, 同时返回残差与系数面板;
参考图展示 1,673 个日期 × 5,483 只股票 × 9 个解释变量的全市场运行.

<p align="center"><img src="docs/images/neutralise.png" alt="中性化: 市值与行业暴露被剔除" width="100%"></p>

把 8 个申万一级哑变量与市值一起放进解释变量, 市值倾斜与行业倾斜会同时从残差里消失 ——
同一个一行式调用, 全市场量级.

可用访问器与指标的完整参考: [专业分析扩展详解](src/quanta/libs/_pandas/README.md).

### III. 数据库增强型高级功能

| 入口 | 用途 | 常用接口 |
| --- | --- | --- |
| [`flow.astock`](src/quanta/libs/_flow/docs/api.md) | 行情与财报 | `help`, `finance`, `listing`, `not_st` |
| [`DataFrame.f`](src/quanta/libs/_flow/docs/api.md) | 股票池过滤 | `filtered`, `index_members`, `label` |
| [`DataFrame.f`](src/quanta/libs/_flow/docs/api.md) | 信号与收益 | `event`, `trend`, `ic`, `port`, `corr` |
| [`Series.f`](src/quanta/libs/_flow/docs/api.md) | 证券信息与日期 | `info`, `day_shift` |

```python
from quanta import flow

px = flow.astock("close_adj")
eligible = px.f.filtered()
csi300 = px.f.index_members("300")
industry = px.f.label("swl1_code")
```

<p align="center"><img src="docs/images/funnel.png" alt="股票池漏斗: 上市 / ST / 可交易 / filtered / 指数成分" width="100%"></p>

同一条链随时间变化: 5,224 个价格序列 → 上市满 126 日 5,189 → 剔除 ST 4,995 → 可交易 4,994,
指数成分则单独取.

<p align="center"><img src="docs/images/decile_spread.png" alt="month_turnover 十分组 (2020-2026)" width="100%"></p>

`fac.f.port()` 默认过滤股票池并等权分组. 传入收益 DataFrame 会跳过自动过滤. `start_date=None` 保留全部日期. 可对照 `result.returns`, `result.valid_count` 和 `result.coverage` 检查收益与样本覆盖.

```python
from quanta.faclib import barra

fac = barra.cn6.month_turnover()
result = fac.f.port(rule=5, weight="val_mv", weight_shift=1, return_stats=True)
```

### IV. 高效研究流工具 (`quanta.flow`)

```python
from quanta import flow

fields = flow.astock.help("oper")
panel = flow.astock(["close_adj", "roe"])
profit = flow.astock.finance("income-net_profit", quarter_adj=3, quarter_diff=1)
latest = profit.lag(0)
```

仅能回放数据源保留的历史版本. 跨表取数返回 `(表, 字段, 代码)` 三层列索引; `finance()` 把累计报表转成单季值,
返回事件窗口: 用 `.lag(0)` 取最新可见快照, 用 `.to_frame()` 展开完整面板;
`missing_policy` 选择 strict, cumulative 或 legacy 缺失策略. 深入说明:
[研究流层详解](src/quanta/libs/_flow/README.md) → `_main`.

### V. 标准因子库 (`faclib`)

| 入口 | 用途 | 常用接口 |
| --- | --- | --- |
| [`barra.cn6`](src/quanta/faclib/docs/api.md) | 39 个因子方法 | `size`, `beta`, `month_turnover`, `neutral` |
| [`barra.us4`](src/quanta/faclib/docs/api.md) | 10 个复合因子 | `momentum`, `liquidity`, `growth` |
| [`tech`](src/quanta/faclib/docs/api.md) | 技术指标 | `rsi` |

```python
from quanta.faclib import barra

turn = barra.cn6.month_turnover()
size = barra.cn6.size().reindex_like(turn)
fit = turn.stats.standard(axis=1).stats.neutral(size=size, resid=True)
residual = fit.resid
```

<p align="center"><img src="docs/images/factor_zoo.png" alt="Barra CN6 因子的 IC-IR" width="100%"></p>

### VI. 策略研发与交易工作流

| 入口 | 用途 | 常用接口 |
| --- | --- | --- |
| [`strategies.meta`](src/quanta/strategies/docs/api.md) | 生成调仓目标 | `factor`, `pool`, `ranker`, `rebalance`, `write` |
| [`account`](src/quanta/trade/docs/api.md) | 委托与结算文件 | `pipeline`, `settle` |
| [`pd.f`](src/quanta/libs/_flow/docs/api.md) | 持仓与现金核算 | `unit`, `chain` |

<p align="center"><img src="docs/images/workflow.png" alt="从研究到委托单" width="100%"></p>

使用下方[交易配置](#zh-config)和已有行情库, 将账户指向测试目录. 实例化账户会创建目录. 确认需要生成委托文件后再解除 `write()` 的注释.

```python
from quanta import account, config, faclib
from quanta.strategies import meta as StrategyBase

class LowTurnover(StrategyBase):
    @classmethod
    def factor(cls):
        return faclib.barra.cn6.month_turnover()

settings = config.settings("trade")["strategy_001"]["YOUR_ID"]
strategy = LowTurnover(account(**settings))
# strategy.write()
```

<p align="center"><img src="docs/images/engines.png" alt="weight/share/assets 与 Chain 逐日结算" width="100%"></p>

资金核算是第一等能力: `weight → share → assets` 同时保证现金, 整数股与成交价一致;
`pd.f.chain(...)` 把目标权重表沿日历逐步推进, 每一步是一个 `Unit` (示例中 58 步,
1,000,000 → 1,191,641).

<p align="center"><img src="docs/images/backtest.png" alt="快速回测: 低换手多头 vs 等权基准" width="100%"></p>

图中样本为 2020 年至 2026 年 11 月. 月末选取过滤后股票池中换手率最低的 40 只, 向前填充目标仓位并滞后一个交易日执行. `pos.f.test().summary()` 考虑涨跌停限制, 成本按 `换手率 × 0.00075` 计算. 等权基准为过滤后股票池的每日平均收益. 历史年化收益率 / 夏普比率为 **12.1% / 0.89**, 基准为 **8.9% / 0.48**.

<a id="zh-config"></a>

## 配置

在项目根目录建 `.env/` —— `.env/` 会从当前目录逐级向上查找, 因此 notebook, 脚本与子包
共用同一份配置:

```
你的项目/
└── .env/
    ├── account.yaml     # 聚宽账户凭据      (可选)
    ├── libs.yaml        # 数据库与存储引擎  (必填)
    └── trade.yaml       # 券商 / 策略账户   (可选)
```

```yaml
# .env/account.yaml
joinquant:
    username: 'your_user_name'
    password: 'your_password'
```

```yaml
# .env/libs.yaml
db:
    recommend_settings: DuckDB            # 推荐使用的存储引擎
    DuckDB:
        recommend_settings:
            path: 'E:/ProgramData/DuckDB' # 本地数据库存放路径
            database: Locals              # 数据库文件名
            schema: jq_data               # Schema 名称
            parquet: minute_freq          # 分钟频 parquet 文件存放子目录
```

```yaml
# .env/trade.yaml
system:
    path: 'd:/strategys'                 # 策略文件根目录
    order: order
    settle: settle
strategy_001:
    YOUR_ID:
        name: YOUR_ID
        pipeline: tonghua                # 经纪商流水线名称
        broker: guotai                   # 经纪商名称 (如 guotai, pingan)
        init_assets: 1_000_000
        strategy: strategy_001
        portfolio_count: 40
        portfolio_range: 250
        status: running
```

底层数据库抽象详见 [数据库抽象层](src/quanta/libs/db/README.md); 所有配置字段详见
[配置定义详解](src/quanta/config/README.md).

请勿将账户凭据提交到版本库. 切换数据库后重启 Python.

<a id="zh-docs"></a>

## 模块手册

| 模块 | 概述 | 接口 | 实现 | 示例 |
| --- | --- | --- | --- | --- |
| `config` | [概述](src/quanta/config/docs/summary.md) | [接口](src/quanta/config/docs/api.md) | [实现](src/quanta/config/docs/tech.md) | [示例](src/quanta/config/docs/sample-demo.md) |
| `data` | [概述](src/quanta/data/docs/summary.md) | [接口](src/quanta/data/docs/api.md) | [实现](src/quanta/data/docs/tech.md) | [示例](src/quanta/data/docs/sample-demo.md) |
| `db` | [概述](src/quanta/libs/db/docs/summary.md) | [接口](src/quanta/libs/db/docs/api.md) | [实现](src/quanta/libs/db/docs/tech.md) | [示例](src/quanta/libs/db/docs/sample-demo.md) |
| `utils` | [概述](src/quanta/libs/utils/docs/summary.md) | [接口](src/quanta/libs/utils/docs/api.md) | [实现](src/quanta/libs/utils/docs/tech.md) | [示例](src/quanta/libs/utils/docs/sample-demo.md) |
| `flow` | [概述](src/quanta/libs/_flow/docs/summary.md) | [接口](src/quanta/libs/_flow/docs/api.md) | [实现](src/quanta/libs/_flow/docs/tech.md) | [示例](src/quanta/libs/_flow/docs/sample-demo.md) |
| `mins` | [概述](src/quanta/libs/_mins/docs/summary.md) | [接口](src/quanta/libs/_mins/docs/api.md) | [实现](src/quanta/libs/_mins/docs/tech.md) | [示例](src/quanta/libs/_mins/docs/sample-demo.md) |
| `gen` | [概述](src/quanta/libs/_pandas/gen/docs/summary.md) | [接口](src/quanta/libs/_pandas/gen/docs/api.md) | [实现](src/quanta/libs/_pandas/gen/docs/tech.md) | [示例](src/quanta/libs/_pandas/gen/docs/sample-demo.md) |
| `stats` | [概述](src/quanta/libs/_pandas/stats/docs/summary.md) | [接口](src/quanta/libs/_pandas/stats/docs/api.md) | [实现](src/quanta/libs/_pandas/stats/docs/tech.md) | [示例](src/quanta/libs/_pandas/stats/docs/sample-demo.md) |
| `analysis` | [概述](src/quanta/libs/_pandas/analysis/docs/summary.md) | [接口](src/quanta/libs/_pandas/analysis/docs/api.md) | [实现](src/quanta/libs/_pandas/analysis/docs/tech.md) | [示例](src/quanta/libs/_pandas/analysis/docs/sample-demo.md) |
| `rollings` | [概述](src/quanta/libs/_pandas/rollings/docs/summary.md) | [接口](src/quanta/libs/_pandas/rollings/docs/api.md) | [实现](src/quanta/libs/_pandas/rollings/docs/tech.md) | [示例](src/quanta/libs/_pandas/rollings/docs/sample-demo.md) |
| `tools` | [概述](src/quanta/libs/_pandas/tools/docs/summary.md) | [接口](src/quanta/libs/_pandas/tools/docs/api.md) | [实现](src/quanta/libs/_pandas/tools/docs/tech.md) | [示例](src/quanta/libs/_pandas/tools/docs/sample-demo.md) |
| `faclib` | [概述](src/quanta/faclib/docs/summary.md) | [接口](src/quanta/faclib/docs/api.md) | [实现](src/quanta/faclib/docs/tech.md) | [示例](src/quanta/faclib/docs/sample-demo.md) |
| `strategies` | [概述](src/quanta/strategies/docs/summary.md) | [接口](src/quanta/strategies/docs/api.md) | [实现](src/quanta/strategies/docs/tech.md) | [示例](src/quanta/strategies/docs/sample-demo.md) |
| `trade` | [概述](src/quanta/trade/docs/summary.md) | [接口](src/quanta/trade/docs/api.md) | [实现](src/quanta/trade/docs/tech.md) | [示例](src/quanta/trade/docs/sample-demo.md) |

## 联系与图表

反馈或申请测试数据请联系 [porcorossobaojie@gmail.com](mailto:porcorossobaojie@gmail.com).

在已配置本地库的源码仓库中运行. 仅渲染模式需要已有缓存.

```bash
python docs/make_figures.py            # 计算 + 渲染 (约 5 分钟)
python docs/make_figures.py --render   # 仅用缓存重新渲染
```
