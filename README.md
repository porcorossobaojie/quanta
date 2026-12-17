<p align="center"><img src="docs/images/banner.png" alt="quanta — a local-first quantitative research framework" width="100%"></p>

<p align="center">
  <a href="https://pypi.org/project/python-quanta/"><img src="https://img.shields.io/pypi/v/python-quanta?color=0f9d8f" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.11-3776AB?logo=python&logoColor=white" alt="python">
  <img src="https://img.shields.io/badge/pandas-accessor-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Barra-CN6%20%2F%20US4-c94f7c" alt="barra">
  <img src="https://img.shields.io/badge/license-MIT-2f6fdb" alt="license">
</p>

# quanta

Summary
-------
**quanta** is a local-first quantitative research framework. It gives you:

- specialized financial analysis modules and pandas accessors (`gen`, `rollings`, `stats`, `analysis`, `tools`, `db`, `f`),
- a database abstraction that hides DuckDB / MySQL behind one facade,
- deep JoinQuant (JQData) integration for data, metadata and calendars,
- industry-standard factor models (Barra CN6 39 methods / US4 10 factors).

Everything below runs against a real local store: **53 tables, ~424M rows, 5,486 A-share
price columns, 3,137 trading days (2014-01 → 2026-11)** in a single DuckDB file.

<p align="center"><img src="docs/images/architecture.png" alt="quanta architecture" width="100%"></p>

How Install
-----------
```bash
pip install python-quanta

# or work against the repository
git clone https://github.com/porcorossobaojie/quanta.git
cd quanta && pip install -e .
```

How Initial Local Settings
--------------------------
Create the config folder next to your project — `.env/` is found by walking up from the
working directory, so notebooks, scripts and sub-packages share one configuration:

```text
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
        pipeline: tonghua                # broker pipeline name
        broker: guotai                   # broker name (e.g., guotai, pingan)
        id: 'your_account_id'
        password: 'your_account_password'
        init_assets: 1_000_000
        strategy: strategy_001
        portfolio_count: 40
        portfolio_range: 250
        status: running
```

For the underlying database abstraction, see [Database Layer](src/quanta/libs/db/README.md);
for every configuration field, see [Configuration Definitions](src/quanta/config/README.md).

Why python-quanta
-----------------

Here is the whole surface in one picture — six families, each callable on its own:

<p align="center"><img src="docs/images/api_map.png" alt="quanta: the full function surface" width="100%"></p>

### I. Local database, built automatically

```python
import quanta

quanta.data.daily()      # daily-frequency data: id_table (by security) + dt_table (by trade date)
quanta.data.minute()     # minute-frequency data -> parquet, outside the .duckdb file
```

That single call keeps the store in sync: trading data (stock / index / ETF), financial
statements and fund shares, reference data (index weights, SW industry tree, concepts,
listing status), holders and corporate events (HK holdings, margin, pledges, unlocks).

<p align="center"><img src="docs/images/data_inventory.png" alt="53 tables in one schema" width="100%"></p>

```text
quanta.data            daily() · minute()
quanta.data.joinquant  dt_table/ (trade-date tables) · id_table/ (security-id tables)
                       meta/ (shared hooks) · mt_table/ (minute tables)
quanta.mins            astock(end, window, start, table) · afund · aindex
                       .shift(n, calendar, table) · .window · trade_days · calendar_days
```

Data provider integration and table logic: [Data Management](src/quanta/data/README.md).

### II. Analytical extensions on `pandas.DataFrame`

```text
DataFrame.gen            group(rule, order)                     cross-sectional binning (percentile rules,
                         portfolio(ret, weight, shift, roll)     single or multi-key, numba parallel)
                         weight(w_df, fillna, pct)               group returns
                         cut(right, rng_right, left, rng_left,    normalise weights on a frame
                             pct, ascending)                     hold-band selection
                         d_cut(count, max_count, delay)           dynamic top-N with holding period
                         roll_weight(weight_array, fillna)        rolling weighted mean
Series.gen               roll_weight(...)

DataFrame.rollings(w)    .max(n) / .min(n) -> .mean() .std() .sum() .apply(f) .values .count()
                         .ts_rank(pct=True)                       rank of today inside its window

DataFrame.stats          standard(method, rank, axis)            cross-sectional standardisation
                         z(periods, min_periods)                  time-series z-score
                         const(columns, prefix, sep)              dummy variables
                         OLS(const, roll, min_periods, dropna,    rolling / panel regression
                             keys, returns, weight)
                         neutral(**factors, resid, w, l2, periods) OLS / WLS neutralisation
                         expose(*xs, limit, max_iter)             exposure to risk factors
Series.stats             standard · const · z

DataFrame.analysis       sharpe(periods) · maxdown(iscumprod) · effective()
Series.analysis          sharpe · maxdown

DataFrame.tools          log(bias_adj, abs_adj) · shift(n) · fillna(fill_list) · array_roll(w)
Series.tools             log(...)          pd.tools: array_roll(values, w) · halflife(window, half)
DataFrame.db             write(table, if_exists, index) · write_parquet(path, file_name)
```

```python
ret  = flow.astock("ret")
port = df.gen.group().gen.portfolio(ret)                                # 10 portfolios
res  = df.stats.standard(axis=1).stats.neutral(size=size, resid=True)   # residuals
hold = df.gen.cut(right=40).gen.d_cut(40, 60, delay=5)                   # two selection styles
sm   = one.gen.roll_weight([0.2, 0.3, 0.5])                             # tilted smoother
```

<p align="center"><img src="docs/images/gen_family.png" alt="gen accessor: cut / d_cut / group / portfolio / roll_weight" width="100%"></p>

`cut()` re-picks the top 40 every day (2.9 names swapped per day), `d_cut()` adds a minimum
holding period and a buffer (0.8 per day) — same 40 names, a fifth of the churn. `roll_weight()`
tilts the rolling window toward the latest observation instead of averaging it away.

```python
hi3  = one.rollings(21).max(3).mean()   # mean of the 3 highest closes in 21 days
lo3  = one.rollings(21).min(3).mean()   # and the 3 lowest
rank = one.rollings(21).ts_rank()       # where today sits inside its own window
```

<p align="center"><img src="docs/images/roll_family.png" alt="rollings: max / min / ts_rank" width="100%"></p>

<p align="center"><img src="docs/images/stats_family.png" alt="stats: standard / z / neutral" width="100%"></p>

`.stats.neutral()` regresses every date at once (`einsum` + numba) and returns both the
residuals and the coefficient panel: **1,673 dates × 5,483 names × 9 regressors in 1.4 s**.

<p align="center"><img src="docs/images/neutralise.png" alt="neutralisation: size and industry exposure removed" width="100%"></p>

With eight SW level-1 dummies plus size in the regressor set, both the size tilt and the industry
tilts disappear from the residuals — same one-line call, full-universe scale.

Full accessor reference: [Analytical Extensions](src/quanta/libs/_pandas/README.md).

### III. More powerful functions with the database

```text
flow.astock / afund / aindex
    __call__(columns, end, quarter_adj, quarter_diff, shift)   one column or many, across tables
    finance(column, quarter_adj, quarter_diff, shift,           financial statements: YTD -> single
            periods, min_periods, drop_zero)                    quarter, rolling periods
    help(col) · _help                                          metadata search (tables, columns, comments)
    multilize(column, value_column)                            long -> wide label / concept panel
    listing(limit) · not_st(value)                             boolean universe panels
    code_standard(codes) · traced_index(column)                code normalisation / index label
    <table>                                                    every table is an attribute,
                                                               e.g. astockeodprices, astockincome

DataFrame.f  (universe)
    listing(limit) · not_st(value) · tradestatus(periods, min_periods)
    filtered(listing_limit, drop_st, tradestatus, periods, min_periods)
    index_members(index_code, invert) · label(code, label_df) · expand(portfolio_type)
    info(column) · at(start, end, head)

DataFrame.f  (signal)
    ic(shift) · ir() · trend(periods) · corr(others)
    port(ret) · test(shift) · chain(cash, trade_cost)
    expose(standard, **factors) · concept(label, how, expand, w)

Series.f     info(column) · day_shift(n) · ic_predict(windows, diff, periods)
```

```python
px.f.filtered()                    # listing >= 126d, no ST, tradable
px.f.index_members("300")          # CSI 300 constituents, expanded onto the panel
px.f.label("swl1_code")            # keep names carrying a SW level-1 label
one.f.info("close_adj")            # meta-info for a single-date Series
```

<p align="center"><img src="docs/images/funnel.png" alt="universe funnel: listing / ST / tradable / filtered / index members" width="100%"></p>

The same chain over time: 5,224 price columns → 5,189 listed ≥ 126 days → 4,995 after ST →
4,994 tradable, with the CSI 300 slice available separately.

<p align="center"><img src="docs/images/decile_spread.png" alt="month_turnover decile spread, 2020-2026" width="100%"></p>

`fac.f.port()` filters the universe and calls `gen.group_return()` with equal weights (`weight=None`). Pass `ret` to skip automatic filtering, or `start_date=None` for all dates.
Deep dive: [Research Flow Layer](src/quanta/libs/_flow/README.md) → `_extra_pandas`.

### IV. High-efficiency research workflow (`quanta.flow`)

```text
quanta.flow.astock("key")            # unified interface for price and financial data
quanta.flow.astock._help             # metadata: tables, columns, comments
quanta.flow.astock.help("keyword")   # fuzzy search, e.g. "oper"
quanta.flow.trade_days               # trading calendar (Series)
quanta.flow.calendar_days            # natural calendar
quanta.flow.trade_keys               # standard keys: close_adj, ret, high_limit, ...
quanta.flow.finance_keys             # financial statement key mapping
```

```python
>>> px = flow.astock("close_adj")
>>> px.shape
(3137, 5486)
>>> flow.astock.help("oper").shape
(28, 5)
>>> flow.astock.help("oper")[["table_name", "column_name"]].head(3).to_string(index=False)
        table_name                   column_name
astockbalancesheet           investment_property
    astockcashflow  subtotal_operate_cash_inflow
    astockcashflow subtotal_operate_cash_outflow
>>> flow.astock(["close_adj", "roe"]).shape          # cross-table, aligned automatically
(3137, 10969)
>>> flow.astock.finance("total_operating_revenue", quarter_adj=3, quarter_diff=1).shape
(2800, 5497)
```

Cross-table pulls return `(table, value_key, code)` columns, and `finance()` turns cumulative
statements into single-quarter values. Deep dive: [Research Flow Layer](src/quanta/libs/_flow/README.md) → `_main`.

### V. Standard factor library (`faclib`)

```text
barra.cn6   39 factor methods + summary() · merge(key) · neutral(df, factors_name) · bench(code, weight)
            size · non_size · bm · beta · hsigma · dastd · cmra
            month/quarter/annual/annual_weight_turnover · short_term_reversal · seasonal
            industry_momentum · relative_strength · historical_alpha
            market/book_leverage · debt_to_asset_ratio
            variation_in_sales/earnings/cashflow · accr_balancesheet/cashflow
            asset_turnover · gross_profit · gross_profit_margin · roa
            asset_growth · invest_growth · ep · cp · ex_ep · enterprise
            long_relative_strength · long_historical_alpha · ep_growth · op_growth · dp
barra.us4   10 composite factors: size · non_size · bm · beta · momentum
            resid_volatility · liquidity · earnings · growth · leverage
barra._base shared engine (rolling beta via einsum, financial chains, benchmark alignment)
tech.rsi    rsi(ret, periods)
```

```python
from quanta.faclib import barra

turn = barra.cn6.month_turnover()   # 3,137 × 5,483, straight from the local store
barra.cn6.summary()                 # the whole model as a nested structure
barra.cn6.merge('volatility.beta')  # pull any branch as a frame
barra.cn6.neutral(alpha, ['size', 'non_size', 'beta', 'bm'])   # alpha vs risk factors
```

<p align="center"><img src="docs/images/factor_zoo.png" alt="Barra CN6 factor IC-IR" width="100%"></p>

### VI. Strategy development and trading workflow

```text
quanta.strategies.meta.main      factor() · pool() · ranker() · ensell() · hold() · enbuy()
                                 rebalance() · signal() · write()
quanta.account                   settle(file_name_by_date) · pipeline · portfolio_type
                                 order / settlement paths, broker pipelines (tonghua)

pd.f.Series(values, state, unit, cash, is_adj, name)   weight · share · assets
pd.f.DataFrame(...) · pd.f.unit(...) · pd.f.chain(df, cash, trade_cost)
pd.f.merge(*dfs) · pd.f.industry(code)

cap Series                       weight() · assets(cash) · share(cash)
                                 signal() · order() · trade() · settle() · to(unit_or_state)
                                 enadj() · unadj() · entrade() · untrade()
                                 enbuy() · unbuy() · ensell() · unsell()
                                 trade_cost(pct) · total_assets() · current()
cap Unit                         signal · order · trade · entrade · settle · roll
                                 target / set_target · turnover · returns · different
cap Chain                        __call__() · settle · returns · turnover

libs.db                          __read__ · __write__ · __command__ · __table_exist__
                                 __create_table__ · __drop_table__ · __schema_info__ · __find__
```

<p align="center"><img src="docs/images/workflow.png" alt="research to order file" width="100%"></p>

```python
from quanta.strategies.meta import main as StrategyBase
from quanta import faclib, account

class LowTurnover(StrategyBase):
    @classmethod
    def factor(cls):
        return faclib.barra.cn6.month_turnover()      # any panel works

strategy = LowTurnover(account(**_your_account_settings))
strategy.write()          # -> d:/strategys/strategy_001/order/2026-11-28.csv
```

<p align="center"><img src="docs/images/engines.png" alt="weight/share/assets ladder and Chain settlement" width="100%"></p>

Capital accounting is first-class: `weight → share → assets` keeps cash, integer shares and
trade prices consistent, and `pd.f.chain(...)` steps a target-weight frame through the calendar
one `Unit` at a time (58 steps from 1,000,000 to 1,191,641 in the example above).

<p align="center"><img src="docs/images/backtest.png" alt="quick backtest: low-turnover long-only vs equal-weight universe" width="100%"></p>

Before trading it, validate it: `pos.f.test().summary()` returns limit-aware, cost-aware returns,
turnover and the orders that limits blocked. The low-turnover example gives **ann 12.1 % /
Sharpe 0.89**, against **8.9 % / 0.48** for the equal-weight filtered universe.

Notices
-------
Welcome for advise! ^_^ If you want data for testing python-quanta, please mail:
**porcorossobaojie@gmail.com**

Every figure in this file is computed from the local store, not drawn by hand:

```bash
python docs/make_figures.py            # compute + render (about 5 minutes)
python docs/make_figures.py --render   # re-render from cache
```

---
---

# quanta (中文版)

<p align="center"><img src="docs/images/banner.png" alt="quanta" width="100%"></p>

Summary
-------
**quanta** 是一个本地优先的量化研究框架, 它为研究员提供:

- 金融场景优化的分析模块与 pandas 访问器 (`gen` `rollings` `stats` `analysis` `tools` `db` `f`);
- 把 DuckDB / MySQL 收进一个外观层的数据库抽象;
- 深度集成聚宽 (JQData) 的数据, 元数据与交易日历;
- 行业标准因子模型 (Barra CN6 39 个因子方法 / US4 10 个复合因子).

下面所有内容都跑在真实本地库上: **53 张表, 约 4.24 亿行, 5,486 个 A 股价格序列,
3,137 个交易日 (2014-01 → 2026-11)**, 全部由一个 DuckDB 文件提供.

<p align="center"><img src="docs/images/architecture.png" alt="quanta 架构" width="100%"></p>

How Install
-----------
```bash
pip install python-quanta

# 或者直接对着仓库开发
git clone https://github.com/porcorossobaojie/quanta.git
cd quanta && pip install -e .
```

How Initial Local Settings
--------------------------
在项目旁建配置目录 —— `.env/` 会从当前目录逐级向上查找, 因此 notebook, 脚本与子包
共用同一份配置:

```text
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
        pipeline: tonghua                # 经纪商流水线名称
        broker: guotai                   # 经纪商名称 (如 guotai, pingan)
        id: 'your_account_id'
        password: 'your_account_password'
        init_assets: 1_000_000
        strategy: strategy_001
        portfolio_count: 40
        portfolio_range: 250
        status: running
```

底层数据库抽象详见 [数据库抽象层](src/quanta/libs/db/README.md); 所有配置字段详见
[配置定义详解](src/quanta/config/README.md).

Why python-quanta
-----------------

先看一张全景图 —— 六族接口, 每一块都能单独调用:

<p align="center"><img src="docs/images/api_map.png" alt="quanta 的全部函数面" width="100%"></p>

### I. 自动化本地数据库构建

```python
import quanta

quanta.data.daily()      # 日频数据: id_table (按证券) + dt_table (按交易日)
quanta.data.minute()     # 分钟频数据 -> parquet, 不塞进 .duckdb 主文件
```

一次调用即完成整库同步: 交易数据 (股票 / 指数 / ETF), 财务报表与基金份额, 参考数据
(指数权重, 申万行业树, 概念, 上市状态), 股东与公司事件 (港股持仓, 融资融券, 质押, 解禁).

<p align="center"><img src="docs/images/data_inventory.png" alt="53 张表, 一个 schema" width="100%"></p>

```text
quanta.data            daily() · minute()
quanta.data.joinquant  dt_table/ (按交易日的表) · id_table/ (按证券代码的表)
                       meta/ (共享钩子) · mt_table/ (分钟表)
quanta.mins            astock(end, window, start, table) · afund · aindex
                       .shift(n, calendar, table) · .window · trade_days · calendar_days
```

数据供应商集成与表逻辑详见 [数据管理详解](src/quanta/data/README.md).

### II. 基于 `pandas.DataFrame` 的专业分析扩展

```text
DataFrame.gen            group(rule, order)                     截面分箱 (百分位规则, 单键/多键,
                         portfolio(ret, weight, shift, roll)      numba 并行)
                         weight(w_df, fillna, pct)                分组收益
                         cut(right, rng_right, left, rng_left,    在表上归一化权重
                             pct, ascending)                      保留带选择
                         d_cut(count, max_count, delay)           带持有期的动态 Top-N
                         roll_weight(weight_array, fillna)        滚动加权均值
Series.gen               roll_weight(...)

DataFrame.rollings(w)    .max(n) / .min(n) -> .mean() .std() .sum() .apply(f) .values .count()
                         .ts_rank(pct=True)                       当日在窗口内的分位

DataFrame.stats          standard(method, rank, axis)            截面标准化
                         z(periods, min_periods)                  时序 z 分数
                         const(columns, prefix, sep)              哑变量
                         OLS(const, roll, min_periods, dropna,    滚动 / 面板回归
                             keys, returns, weight)
                         neutral(**factors, resid, w, l2, periods) OLS / WLS 中性化
                         expose(*xs, limit, max_iter)             对风险因子的暴露
Series.stats             standard · const · z

DataFrame.analysis       sharpe(periods) · maxdown(iscumprod) · effective()
Series.analysis          sharpe · maxdown

DataFrame.tools          log(bias_adj, abs_adj) · shift(n) · fillna(fill_list) · array_roll(w)
Series.tools             log(...)          pd.tools: array_roll(values, w) · halflife(window, half)
DataFrame.db             write(table, if_exists, index) · write_parquet(path, file_name)
```

```python
ret  = flow.astock("ret")
port = df.gen.group().gen.portfolio(ret)                                # 十等分组合
res  = df.stats.standard(axis=1).stats.neutral(size=size, resid=True)   # 残差
hold = df.gen.cut(right=40).gen.d_cut(40, 60, delay=5)                   # 两种选股口径
sm   = one.gen.roll_weight([0.2, 0.3, 0.5])                             # 倾斜平滑
```

<p align="center"><img src="docs/images/gen_family.png" alt="gen: cut / d_cut / group / portfolio / roll_weight" width="100%"></p>

`cut()` 每天重挑前 40 只 (日均换 2.9 只); `d_cut()` 加了最小持有期与缓冲区, 同样 40 只,
日均只换 0.8 只. `roll_weight()` 让窗口向最新一期倾斜, 而不是把最新价平均掉.

```python
hi3  = one.rollings(21).max(3).mean()   # 21 日内前 3 大收盘价的均值
lo3  = one.rollings(21).min(3).mean()   # 后 3 小
rank = one.rollings(21).ts_rank()       # 当日在其窗口中的位置
```

<p align="center"><img src="docs/images/roll_family.png" alt="rollings: max / min / ts_rank" width="100%"></p>

<p align="center"><img src="docs/images/stats_family.png" alt="stats: standard / z / neutral" width="100%"></p>

`.stats.neutral()` 一次性对所有日期做截面回归 (`einsum` + numba), 同时返回残差与系数面板:
**1,673 个日期 × 5,483 只股票 × 9 个解释变量仅 1.4 秒**.

<p align="center"><img src="docs/images/neutralise.png" alt="中性化: 市值与行业暴露被剔除" width="100%"></p>

把 8 个申万一级哑变量与市值一起放进解释变量, 市值倾斜与行业倾斜会同时从残差里消失 ——
同一个一行式调用, 全市场量级.

可用访问器与指标的完整参考: [专业分析扩展详解](src/quanta/libs/_pandas/README.md).

### III. 数据库增强型高级功能

```text
flow.astock / afund / aindex
    __call__(columns, end, quarter_adj, quarter_diff, shift)   单列或多列, 跨表取数
    finance(column, quarter_adj, quarter_diff, shift,          财务报表: 累计转单季, 可取多期
            periods, min_periods, drop_zero)
    help(col) · _help                                          元数据检索 (表 / 字段 / 注释)
    multilize(column, value_column)                            长表 -> 宽表 (标签 / 概念面板)
    listing(limit) · not_st(value)                             布尔股票池面板
    code_standard(codes) · traced_index(column)                代码标准化 / 指数标签
    <table>                                                    每张表都是一个属性,
                                                               如 astockeodprices, astockincome

DataFrame.f  (股票池)
    listing(limit) · not_st(value) · tradestatus(periods, min_periods)
    filtered(listing_limit, drop_st, tradestatus, periods, min_periods)
    index_members(index_code, invert) · label(code, label_df) · expand(portfolio_type)
    info(column) · at(start, end, head)

DataFrame.f  (信号)
    ic(shift) · ir() · trend(periods) · corr(others)
    port(ret) · test(shift) · chain(cash, trade_cost)
    expose(standard, **factors) · concept(label, how, expand, w)

Series.f     info(column) · day_shift(n) · ic_predict(windows, diff, periods)
```

```python
px.f.filtered()                    # 上市满 126 日, 剔除 ST, 可交易
px.f.index_members("300")          # 沪深 300 成分, 展开到面板
px.f.label("swl1_code")            # 保留带申万一级标签的股票
one.f.info("close_adj")            # 单期 Series 的元信息
```

<p align="center"><img src="docs/images/funnel.png" alt="股票池漏斗: 上市 / ST / 可交易 / filtered / 指数成分" width="100%"></p>

同一条链随时间变化: 5,224 个价格序列 → 上市满 126 日 5,189 → 剔除 ST 4,995 → 可交易 4,994,
指数成分则单独取.

<p align="center"><img src="docs/images/decile_spread.png" alt="month_turnover 十分组 (2020-2026)" width="100%"></p>

`fac.f.port()` 默认过滤股票池后调用 `gen.group_return()`，`weight=None` 为等权。传入 `ret` 跳过自动过滤，`start_date=None` 保留全部日期。

```python
result = fac.f.port(rule=5, weight='val_mv', weight_shift=1, return_stats=True)
# result.returns, result.count, result.valid_count, result.coverage, result.weight_sum
```

深入说明: [研究流层详解](src/quanta/libs/_flow/README.md) → `_extra_pandas`.

### IV. 高效研究流工具 (`quanta.flow`)

```text
quanta.flow.astock("key")            # 价格与财务数据的统一接口
quanta.flow.astock._help             # 元数据: 表 / 字段 / 注释
quanta.flow.astock.help("keyword")   # 模糊搜索, 如 "oper"
quanta.flow.trade_days               # 交易日历 (Series)
quanta.flow.calendar_days            # 自然日历
quanta.flow.trade_keys               # 标准键: close_adj, ret, high_limit, ...
quanta.flow.finance_keys             # 财务字段映射
```

```python
>>> px = flow.astock("close_adj")
>>> px.shape
(3137, 5486)
>>> flow.astock.help("oper").shape
(28, 5)
>>> flow.astock.help("oper")[["table_name", "column_name"]].head(3).to_string(index=False)
        table_name                   column_name
astockbalancesheet           investment_property
    astockcashflow  subtotal_operate_cash_inflow
    astockcashflow subtotal_operate_cash_outflow
>>> flow.astock(["close_adj", "roe"]).shape          # 跨表取数, 自动对齐
(3137, 10969)
>>> flow.astock.finance("total_operating_revenue", quarter_adj=3, quarter_diff=1).shape
(2800, 5497)
```

跨表取数返回 `(表, 字段, 代码)` 三层列索引; `finance()` 把累计报表转成单季值.
深入说明: [研究流层详解](src/quanta/libs/_flow/README.md) → `_main`.

### V. 标准因子库 (`faclib`)

```text
barra.cn6   39 个因子方法 + summary() · merge(key) · neutral(df, factors_name) · bench(code, weight)
            size · non_size · bm · beta · hsigma · dastd · cmra
            month/quarter/annual/annual_weight_turnover · short_term_reversal · seasonal
            industry_momentum · relative_strength · historical_alpha
            market/book_leverage · debt_to_asset_ratio
            variation_in_sales/earnings/cashflow · accr_balancesheet/cashflow
            asset_turnover · gross_profit · gross_profit_margin · roa
            asset_growth · invest_growth · ep · cp · ex_ep · enterprise
            long_relative_strength · long_historical_alpha · ep_growth · op_growth · dp
barra.us4   10 个复合因子: size · non_size · bm · beta · momentum
            resid_volatility · liquidity · earnings · growth · leverage
barra._base 共享引擎 (einsum 滚动 beta, 财务链, 基准对齐)
tech.rsi    rsi(ret, periods)
```

```python
from quanta.faclib import barra

turn = barra.cn6.month_turnover()   # 3,137 × 5,483, 直接来自本地库
barra.cn6.summary()                 # 整个模型作为嵌套结构
barra.cn6.merge('volatility.beta')  # 取出任意分支成表
barra.cn6.neutral(alpha, ['size', 'non_size', 'beta', 'bm'])   # alpha 对风险因子中性化
```

<p align="center"><img src="docs/images/factor_zoo.png" alt="Barra CN6 因子的 IC-IR" width="100%"></p>

### VI. 策略研发与交易工作流

```text
quanta.strategies.meta.main      factor() · pool() · ranker() · ensell() · hold() · enbuy()
                                 rebalance() · signal() · write()
quanta.account                   settle(file_name_by_date) · pipeline · portfolio_type
                                 委托 / 结算路径, 券商流水线 (tonghua)

pd.f.Series(values, state, unit, cash, is_adj, name)   weight · share · assets
pd.f.DataFrame(...) · pd.f.unit(...) · pd.f.chain(df, cash, trade_cost)
pd.f.merge(*dfs) · pd.f.industry(code)

cap Series                       weight() · assets(cash) · share(cash)
                                 signal() · order() · trade() · settle() · to(unit_or_state)
                                 enadj() · unadj() · entrade() · untrade()
                                 enbuy() · unbuy() · ensell() · unsell()
                                 trade_cost(pct) · total_assets() · current()
cap Unit                         signal · order · trade · entrade · settle · roll
                                 target / set_target · turnover · returns · different
cap Chain                        __call__() · settle · returns · turnover

libs.db                          __read__ · __write__ · __command__ · __table_exist__
                                 __create_table__ · __drop_table__ · __schema_info__ · __find__
```

<p align="center"><img src="docs/images/workflow.png" alt="从研究到委托单" width="100%"></p>

```python
from quanta.strategies.meta import main as StrategyBase
from quanta import faclib, account

class LowTurnover(StrategyBase):
    @classmethod
    def factor(cls):
        return faclib.barra.cn6.month_turnover()      # 任意面板都可以

strategy = LowTurnover(account(**_your_account_settings))
strategy.write()          # -> d:/strategys/strategy_001/order/2026-11-28.csv
```

<p align="center"><img src="docs/images/engines.png" alt="weight/share/assets 与 Chain 逐日结算" width="100%"></p>

资金核算是第一等能力: `weight → share → assets` 同时保证现金, 整数股与成交价一致;
`pd.f.chain(...)` 把目标权重表沿日历逐步推进, 每一步是一个 `Unit` (示例中 58 步,
1,000,000 → 1,191,641).

<p align="center"><img src="docs/images/backtest.png" alt="快速回测: 低换手多头 vs 等权基准" width="100%"></p>

下单前先验证: `pos.f.test().summary()` 返回含涨跌停约束与成本的收益, 换手, 以及被涨跌停
挡住的单. 上面这个低换手例子: **年化 12.1 % / Sharpe 0.89**, 等权可交易全集是
**8.9 % / 0.48**.

Notices
-------
欢迎任何建议与反馈! ^_^ 如需测试数据或技术咨询, 请联系: **porcorossobaojie@gmail.com**

本文所有图片均由本地库实算生成, 不是手绘:

```bash
python docs/make_figures.py            # 计算 + 渲染 (约 5 分钟)
python docs/make_figures.py --render   # 仅用缓存重新渲染
```
