# Tech: Research Flow Layer (flow)

## Architecture

`flow` combines data access, pandas extensions, point-in-time financial replay
and position accounting:

```
_flow/
├── __init__.py                 # exports flow, aliases config to trade_keys
├── _main/
│   ├── __init__.py             # asset readers, calendars and field mappings
│   ├── _base.py                # cross-table access and asset-reader hooks
│   ├── _connect.py             # single-table DB reads
│   └── _finance.py             # Numba financial replay kernels
├── _extra_pandas/
│   ├── main.py                 # registers pd.f / DataFrame.f / Series.f
│   ├── core.py                 # filters, factors, IC/IR, portfolio, backtests
│   └── _trend.py               # Numba trend-slope fitting
└── _cap/
    ├── base.py                 # metadata-carrying Series/DataFrame, conversions
    └── core.py                 # Unit and Chain backtest state machines
```

The module contains Numba kernels in `_main/_finance.py` and
`_extra_pandas/_trend.py`. Most other work is pandas/NumPy orchestration over the
database facade and `gen` accessors.

The main call routes are:

```
flow.astock(...)
  -> _main._base.main.__call__
  -> __columns_to_tables__
  -> table reader __call__
  -> _connect.__read_from_internal__
  -> DB facade __read__ / cached data

flow.astock.finance(...)
  -> _finance.finance
  -> _plan_events + _prepare_events
  -> Numba _build_report_state
  -> event_window.from_source

df.f.filtered / ic / port / test
  -> _extra_pandas.core functions
  -> flow readers + gen portfolio/event + _cap

pd.f.Series / unit / chain
  -> _cap.Series / Unit / Chain
```

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Package export | `_flow/__init__.py` | Load pandas extensions and data readers | `flow` namespace |
| Reader assembly | `_main/__init__.py` | Create readers for configured asset types and export calendars/maps | Module namespace |
| Asset reader | `_main/_base.py` | Resolve fields to tables and coordinate finance/filters | DataFrame or event window |
| Table reader | `_main/_connect.py` | Read one DB table, cache it and reshape by date/report | DataFrame or Series |
| Financial replay | `_main/_finance.py` | Replay disclosures by effective date and build event snapshots | `event_window` |
| Pandas extensions | `_extra_pandas/main.py` | Register `pd.f`, `DataFrame.f`, `Series.f` | Accessor entry points |
| Analysis functions | `_extra_pandas/core.py` | Filters, factor composites, IC/IR, portfolios, backtests | DataFrame or Series |
| Trend kernel | `_extra_pandas/_trend.py` | Fit slopes by column with parallel Numba | slope DataFrame |
| Position objects | `_cap/base.py` | Preserve metadata and convert weight/assets/share and states | Custom Series |
| Backtest state | `_cap/core.py` | Advance `Unit` states and iterate `Chain` targets | Unit dictionary / equity |

## Reader assembly and data access

`_main/__init__.py` reads the configured portfolio types and creates one asset
reader per type:

```python
_portfolio_types = _settings('data').public_keys.recommend_settings.portfolio_types
_meta = _base.main
_calendar = _connect.main
calendar_days = _calendar.calendar.calendar_days
trade_days = _calendar.calendar.trade_days
trade_keys = _settings('flow').trade_keys
finance_keys = _settings('factors').finance_keys

__instance__ = {}
for _i in _portfolio_types:
    __instance__[_i] = _meta(_i)
    globals()[_i] = __instance__[_i]
```

`_base.py` discovers database tables from table metadata and groups readers:

```python
TABLE_DIC = {i: {} for i in table_info.portfolio_types}
TABLES = meta_table.table_info()['table_name'].unique()

for table in TABLES:
    x = meta_table(table=table)
    if x.portfolio_type in TABLE_DIC.keys():
        TABLE_DIC[x.portfolio_type].update({table: x})
```

The configured database schema must therefore be available at import. Each asset
reader attaches the table-reader objects for its portfolio type.

`__columns_to_tables__` maps requested field names to source tables using metadata
queries; `__call__` invokes each mapped reader and concatenates multi-table
results. A single table uses its Series/DataFrame directly. Table readers used by
the asset reader are shared objects.

The asset reader's `finance` method routes a field through the table reader into
`_finance.finance`:

```python
mapping = self.__columns_to_tables__(column)
table, fields = next(iter(mapping.items()))
return _finance.finance(
    getattr(self, table), fields[0], quarter_adj, quarter_diff,
    shift, periods, min_periods, drop_zero, missing_policy,
)
```

Filtering helpers (`listing`, `not_st`, `code_standard`, `traced_index`) are
implemented on the asset reader or its table metadata and are cached in some
paths with `functools.lru_cache`.

## Table reader: loading and date/report handling

`_main/_connect.py` combines the database facade and configured public-key
attributes:

```python
class main(db, type('public_keys', (), config.recommend_settings.key)):
    time_bias = pd.Timedelta(config.recommend_settings.time_bias)
    start_date = pd.to_datetime(settings('flow').start_date) + time_bias
    calendar = cal(...)
```

`__read_from_db__` reads a table once and caches `_internal_data`. For trade-date
tables it un-stacks the code dimension into a dict of per-field frames; for report
tables it retains the indexed report layout. `__read_from_internal__` validates
requested columns, converts them to the current layout and returns one field or
multiple fields.

`__call__` applies the end bound and report-date handling:

```python
df = self.__read_from_internal__(columns, **kwargs)
if end is not None and len(set([self.trade_dt, self.ann_dt]) & set(self.columns)):
    df = df[df.index.get_level_values(self.filter_key) <= end]

if self.ann_dt in df.index.names:
    df.index = df.index.droplevel(self.ann_dt)
    try:
        df = df.unstack()
        filter_end = pd.Timestamp.today() if end is None else end
        df = df.reindex(pd.date_range(df.index.min(), filter_end,
                                     freq='QE', name=df.index.name))
        if quarter_adj:
            df = self.__finance_quarter_adjust__(df, quarter_adj, quarter_diff)
        if shift:
            df = self.__finance_shift__(df, shift)
    except Exception:
        pass
elif self.trade_dt in df.index.names:
    df = df.loc[self.start_date:]
return df
```

The report-date branch drops announcement dates, un-stacks to report-period rows,
reindexes quarterly snapshots, optionally differences and applies a last-row-NaN
shift. The trade-date branch slices from the configured start date.

## Point-in-time financial replay

`finance` builds a disclosure event plan before evaluating values:

```python
rows = np.flatnonzero(stocks.notna() & (a >= 0) & (r >= 0))
effective = days.normalize().searchsorted(announced.normalize(), side='right')
valid = effective[ai] < len(days)
valid &= reports.normalize()[ri] <= announced.normalize()[ai]
...
order = np.lexsort((announced.asi8[a[rows]], ids))
starts = effective[a[rows]]
quarters = reports.to_period('Q').asi8[r[rows]]
boundaries = (ids[1:] != ids[:-1]) | (starts[1:] != starts[:-1])
```

Announcements are sorted by stock and effective day. A disclosure is effective on
the first trading day strictly after the announcement date. All rows with the
same stock and effective day form one batch; their snapshot is taken after all
same-day updates. Report periods later than the announcement date are rejected.
Gaps in calendar quarters are retained as positions.

`_prepare_events` orders field values into the plan. Under legacy mode it can
mask/drop zero rows; otherwise zeros can be masked on a copy while keeping the
event slots. It caches the index plan on the table object keyed by index identity,
field/index metadata, quarter frequency and trading days.

The three Numba kernels are:

```python
@njit(cache=True)
def _legacy_value(state, seen, pos, quarter, diff):
    current = state[pos]
    for distance in range(1, min(pos, quarter - 1) + 1):
        if seen[pos - distance]:
            diff -= 1
            if diff == 0:
                prior = state[pos - distance]
                return current if np.isnan(prior) else current - prior
    return current
```

`_legacy_value` counts disclosed rows within the year, including missing values in
the position count, and returns the current cumulative value when the selected
base is unavailable.

```python
@njit(cache=True)
def _period_value(state, pos, base, first_quarter, diff, cumulative):
    quarter = (base + pos) % 4 + 1
    current = state[pos]
    if quarter == first_quarter:
        return current
    if pos >= diff and quarter > diff and not np.isnan(state[pos - diff]):
        return current - state[pos - diff]
    return current if cumulative else np.nan
```

`_period_value` keeps the first period of a year as a cumulative value and
subtracts the same-year base for later periods. Missing bases follow the strict
or cumulative policy.

```python
@njit(cache=True)
def _build_report_state(stocks, quarters, values, ends, width,
                        first_quarter, diff, policy):
    snapshots = np.full((len(ends), width), np.nan)
    latest = np.empty(len(ends), dtype=np.int64)
    ...
    for batch, end in enumerate(ends):
        if begin == 0 or stocks[begin] != stocks[begin - 1]:
            state[:] = np.nan
            ...
        for event in range(begin, end):
            pos = quarters[event] - base
            state[pos] = values[event]
            newest = max(newest, pos)
        latest[batch] = newest + base
        ...
        snapshots[batch, lag] = adjusted[newest - lag]
```

It resets the quarterly state per stock, applies every disclosure in a same-day
batch before differencing, and stores a newest-first snapshot of width `periods`.
Late reports can fill older positions without moving the current window; in legacy
mode the window is recomputed. The source object stores snapshots only; its
`reduce` and `expand` methods call `stats.write_snapshots` to materialize a daily
result or the full window on demand. `event_window.from_source` exposes `.lag`,
`.mean`, `.to_frame` and the other event query methods.

The Numba kernels use `cache=True` and are not parallel in `_finance`; the
snapshot reduction kernels in `gen.event` likewise compute from the stored
effective intervals.

## Pandas extensions

`_extra_pandas/main.py` registers static `pd.f` functions and accessors:

```python
class class_obj:
    merge = staticmethod(merge)
    Series = staticmethod(Series)
    DataFrame = staticmethod(DataFrame)
    unit = staticmethod(Unit)
    chain = staticmethod(Chain)
    industry = staticmethod(industry)

setattr(pd, config.extra_pandas_attrname, class_obj)

@pd.api.extensions.register_dataframe_accessor(config.extra_pandas_attrname)
class flow_extra:
    ...
```

`flow.listing.limit` and `flow.not_st.value` supply the underlying thresholds.
`flow.tradestatus.periods` defaults to 126 trading days for all automatic
filters. Set it to None to check only the current day.
`DataFrame.f.filtered` masks excluded cells;
`DataFrame.f.port` loads returns/universe when needed and calls the `gen.portfolio`
pipeline:

```python
if ret is None:
    ret = source(config.trade_keys.returns)
    universe = filtered(listing_limit, drop_st, tradestatus, portfolio_type)
    assets = df_obj.columns.get_level_values(-1)
    mask = universe.reindex(index=df_obj.index, columns=assets)
    df_obj = df_obj.where(mask.to_numpy(dtype=bool, na_value=False))

result = df_obj.gen.group_return(
    ret, rule=rule, order=order, weight=weight, shift=shift, roll=roll,
    fillna=fillna, weight_shift=weight_shift, min_count=min_count,
    return_stats=return_stats,
)
```

`port` raises on unsupported weight types, resolves portfolio type from the last
column-name level when needed, and slices the final result at `start_date`.

`ic` applies the flow filter, loads returns and computes:

```python
ret = __instance__[portfolio_type](config.trade_keys.returns)
x = df_obj.shift(shift).corrwith(ret, axis=1)
return x
```

`ir` either receives an IC Series or calls `ic` on a factor panel, then computes a
rolling mean divided by rolling sample std. `merge` neutralizes returns on each
lagged factor, transforms the coefficients, smooths over five rows and combines
the scaled factors; `detail=True` returns the coefficients. `test` handles
weight-based backtests with high/low price limit logic and transaction costs.

The `_trend` implementation dispatches correlation work or fits slopes. Its Numba
kernel is parallel across columns:

```python
@njit(cache=True, parallel=True)
def _slopes(data, out, periods, step, minimum, options):
    for col in prange(data.shape[1]):
        for row in range(out.shape[1]):
            start = row * step
            out[col, row] = fit_slope(
                data[start:start + periods, col], 0, minimum, options
            )
```

`slope` validates report-window indexes, preserves missing rows in the window and
returns the fitted slopes with the appropriate first-window padding.

## Position accounting

`_cap.base.Series` subclasses pandas Series and records metadata fields from
`flow.cap` and the static price mapping as `_metadata`. It provides unit conversions by
dispatching to methods named by the current and target units:

```python
def weight(self):
    x = getattr(self, f"__{self.unit}_to_weight__")(copy=True)
    x._unit = 'weight'
    return x

def assets(self, cash=None):
    x = getattr(self, f"__{self.unit}_to_assets__")(cash=cash, copy=True)
    x._unit = 'assets'
    return x

def share(self, cash=None):
    x = getattr(self, f"__{self.unit}_to_share__")(cash=cash, copy=True)
    x._unit = 'share'
    return x
```

State transitions (`signal`, `order`, `trade`, `settle`) set `_state`, and
adjustment toggles (`enadj`, `unadj`) update `_is_adj`. Prices come from the shared
flow reader and are reindexed/validated against the positions. `entrade`,
`untrade`, `enbuy`, `unbuy`, `ensell` and `unsell` apply trading-status and price
limit masks. Cash and total assets depend on the current unit and state.

`_cap/core.Unit` advances one date from the current settlement and signal:

```python
class Unit:
    signal, order, trade, entrade, settle, trade_cost
```

Its `roll` combines the current settled position with executable trades, applies
transaction cost and returns the next settlement. `__call__` rolls, sets the new
target and creates the next Unit. `Chain` holds target weights over dates, calls
`Unit` iteratively, and exposes aligned settlement equity, returns and turnover.

## Invariants

- `flow` table discovery uses configured table metadata; the configured database
  must be available at import.
- Asset readers are created per configured portfolio type and share table readers.
  Data reads map fields to tables and cache loaded table frames.
- Financial disclosures become visible on the first trading day after their
  announcement date. Same-day updates are merged before snapshot; same-year
  quarter gaps remain. `finance` returns a lazy event window.
- Financial replay kernels use Numba (`cache=True`) and are not parallel in
  `_finance`; `_trend._slopes` is parallel across columns. Numba caching stores
  compiled code, not results.
- `pd.f` functions and DataFrame/Series accessors are registered under the
  configured extension name. `port` delegates to `gen.portfolio`; `ic` uses
  shifted factor-return correlations; `test` handles price limit constraints.
- Position Series preserve metadata across operations. Unit/state conversion
  uses dynamic method dispatch; `Unit` and `Chain` are stateful backtest objects.
- Two current accessor caveats: `DataFrame.f.ir` calls `self.ic` with positional
  arguments in a shifted order relative to `ic`'s `shift` parameter; and the
  multi-level column cleanup loop in `_main._base.main.__call__` uses a negative
  step from zero and currently does not execute.

## Source map

| Component | Source |
|---|---|
| Package exports | [__init__.py](../__init__.py#L1-L11) |
| Reader assembly | [_main/__init__.py](../_main/__init__.py#L1-L19) |
| Asset reader | [_main/_base.py](../_main/_base.py#L17-L677) |
| Table reader | [_main/_connect.py](../_main/_connect.py#L21-L491) |
| Financial replay and Numba kernels | [_main/_finance.py](../_main/_finance.py#L30-L424) |
| Pandas accessor registration | [_extra_pandas/main.py](../_extra_pandas/main.py#L21-L333) |
| Filters, factor and backtest functions | [_extra_pandas/core.py](../_extra_pandas/core.py#L23-L1529) |
| Numba trend slopes | [_extra_pandas/_trend.py](../_extra_pandas/_trend.py#L9-L104) |
| Position Series/DataFrame | [_cap/base.py](../_cap/base.py#L18-L839) |
| Unit and Chain | [_cap/core.py](../_cap/core.py#L16-L553) |
| Data/flow mappings | [config/data.yaml](../../../config/data.yaml), [config/flow.yaml](../../../config/flow.yaml), [config/factors.yaml](../../../config/factors.yaml) |

---

# 技术说明: 研究流层 (flow)

## 架构

`flow` 组合数据访问, pandas 扩展, 按公告时点回放财报和持仓核算:

```
_flow/
├── __init__.py                 # 导出 flow, 将 config 指向 trade_keys
├── _main/
│   ├── __init__.py             # 资产读取器, 日历和字段映射
│   ├── _base.py                # 跨表取数与资产读取钩子
│   ├── _connect.py             # 单表数据库读取
│   └── _finance.py             # Numba 财报回放内核
├── _extra_pandas/
│   ├── main.py                 # 注册 pd.f / DataFrame.f / Series.f
│   ├── core.py                 # 过滤, 因子, IC/IR, 组合和回测
│   └── _trend.py               # Numba 趋势斜率拟合
└── _cap/
    ├── base.py                 # 带元数据的 Series/DataFrame, 单位转换
    └── core.py                 # Unit 与 Chain 回测状态机
```

模块在 `_main/_finance.py` 和 `_extra_pandas/_trend.py` 包含 Numba 内核. 其余
部分主要是基于数据库门面和 `gen` 访问器的 pandas/NumPy 编排.

主要调用路径:

```
flow.astock(...)
  -> _main._base.main.__call__
  -> __columns_to_tables__
  -> 表读取器 __call__
  -> _connect.__read_from_internal__
  -> 数据库门面 __read__ / 缓存数据

flow.astock.finance(...)
  -> _finance.finance
  -> _plan_events + _prepare_events
  -> Numba _build_report_state
  -> event_window.from_source

df.f.filtered / ic / port / test
  -> _extra_pandas.core 函数
  -> flow 读取器 + gen 组合/事件 + _cap

pd.f.Series / unit / chain
  -> _cap.Series / Unit / Chain
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 包导出 | `_flow/__init__.py` | 加载 pandas 扩展和数据读取器 | `flow` 命名空间 |
| 读取器组装 | `_main/__init__.py` | 按配置类型创建读取器并导出日历/映射 | 模块命名空间 |
| 资产读取器 | `_main/_base.py` | 将字段映射到表, 协调财报和过滤 | DataFrame 或事件窗口 |
| 表读取器 | `_main/_connect.py` | 读取单表, 缓存并按日期/报告期重排 | DataFrame 或 Series |
| 财报回放 | `_main/_finance.py` | 按生效日回放公告并生成事件快照 | `event_window` |
| pandas 扩展 | `_extra_pandas/main.py` | 注册 `pd.f`, `DataFrame.f`, `Series.f` | 访问器入口 |
| 分析函数 | `_extra_pandas/core.py` | 过滤, 因子合成, IC/IR, 组合和回测 | DataFrame 或 Series |
| 趋势内核 | `_extra_pandas/_trend.py` | 用并行 Numba 按列拟合斜率 | 斜率 DataFrame |
| 持仓对象 | `_cap/base.py` | 保留元数据并转换权重/市值/股数和状态 | 自定义 Series |
| 回测状态 | `_cap/core.py` | 推进 Unit 状态并迭代 Chain 目标 | Unit 字典 / 权益 |

## 读取器组装与数据访问

`_main/__init__.py` 读取配置的资产类型并为每个类型创建一个读取器:

```python
_portfolio_types = _settings('data').public_keys.recommend_settings.portfolio_types
_meta = _base.main
_calendar = _connect.main
calendar_days = _calendar.calendar.calendar_days
trade_days = _calendar.calendar.trade_days
trade_keys = _settings('flow').trade_keys
finance_keys = _settings('factors').finance_keys

__instance__ = {}
for _i in _portfolio_types:
    __instance__[_i] = _meta(_i)
    globals()[_i] = __instance__[_i]
```

`_base.py` 从表元数据发现表并按资产类型分组:

```python
TABLE_DIC = {i: {} for i in table_info.portfolio_types}
TABLES = meta_table.table_info()['table_name'].unique()

for table in TABLES:
    x = meta_table(table=table)
    if x.portfolio_type in TABLE_DIC.keys():
        TABLE_DIC[x.portfolio_type].update({table: x})
```

导入时需要配置数据库中的表元数据可用. 每个资产读取器挂接对应类型的表读取器.

`__columns_to_tables__` 利用元数据查询把请求字段映射到来源表; `__call__` 调用每个
映射的读取器并拼接多表结果. 单表结果直接返回 Series/DataFrame. 资产读取器共享
这些表读取器对象.

资产读取器的 `finance` 将字段经表读取器送到 `_finance.finance`:

```python
mapping = self.__columns_to_tables__(column)
table, fields = next(iter(mapping.items()))
return _finance.finance(
    getattr(self, table), fields[0], quarter_adj, quarter_diff,
    shift, periods, min_periods, drop_zero, missing_policy,
)
```

过滤辅助方法 (`listing`, `not_st`, `code_standard`, `traced_index`) 在资产读取器
或表元数据上实现, 部分路径使用 `functools.lru_cache`.

## 表读取器: 加载与日期/报告期处理

`_main/_connect.py` 组合数据库门面与配置的公共键属性:

```python
class main(db, type('public_keys', (), config.recommend_settings.key)):
    time_bias = pd.Timedelta(config.recommend_settings.time_bias)
    start_date = pd.to_datetime(settings('flow').start_date) + time_bias
    calendar = cal(...)
```

`__read_from_db__` 读取一次表并缓存 `_internal_data`. 对交易日表把代码维度
unstack 成按字段的字典; 对报告期表保留索引后的报告布局. `__read_from_internal__`
校验请求列, 按当前布局取出并返回单字段或多字段.

`__call__` 应用 end 边界和报告期处理:

```python
df = self.__read_from_internal__(columns, **kwargs)
if end is not None and len(set([self.trade_dt, self.ann_dt]) & set(self.columns)):
    df = df[df.index.get_level_values(self.filter_key) <= end]

if self.ann_dt in df.index.names:
    df.index = df.index.droplevel(self.ann_dt)
    try:
        df = df.unstack()
        filter_end = pd.Timestamp.today() if end is None else end
        df = df.reindex(pd.date_range(df.index.min(), filter_end,
                                     freq='QE', name=df.index.name))
        if quarter_adj:
            df = self.__finance_quarter_adjust__(df, quarter_adj, quarter_diff)
        if shift:
            df = self.__finance_shift__(df, shift)
    except Exception:
        pass
elif self.trade_dt in df.index.names:
    df = df.loc[self.start_date:]
return df
```

报告期分支移除公告日, unstack 为报告期行, 重索引为季度快照, 可选差分并在末行
为 NaN 时逐期移动; 交易日分支从配置起始日切片.

## 按公告时点回放财报

`finance` 先构建公告事件计划:

```python
rows = np.flatnonzero(stocks.notna() & (a >= 0) & (r >= 0))
effective = days.normalize().searchsorted(announced.normalize(), side='right')
valid = effective[ai] < len(days)
valid &= reports.normalize()[ri] <= announced.normalize()[ai]
...
order = np.lexsort((announced.asi8[a[rows]], ids))
starts = effective[a[rows]]
quarters = reports.to_period('Q').asi8[r[rows]]
boundaries = (ids[1:] != ids[:-1]) | (starts[1:] != starts[:-1])
```

公告按股票和生效日排序. 每条公告在公告日之后第一个交易日生效. 同股同日生效的
公告形成一个批次, 批次内全部更新后再取快照. 报告期晚于公告日的记录被丢弃.
自然季度缺位保留.

`_prepare_events` 按计划排序字段值; legacy 模式可 masking/删除零行, 其他模式在
副本上把原始零值置 NaN 但保留事件位置. 它在表对象上缓存索引计划, 缓存键包含
索引身份, 字段/索引元数据, 季度频率和交易日.

三个 Numba 内核:

```python
@njit(cache=True)
def _legacy_value(state, seen, pos, quarter, diff):
    current = state[pos]
    for distance in range(1, min(pos, quarter - 1) + 1):
        if seen[pos - distance]:
            diff -= 1
            if diff == 0:
                prior = state[pos - distance]
                return current if np.isnan(prior) else current - prior
    return current
```

`_legacy_value` 按年内已披露行数倒数, 包含缺失值占位; 基期不可用时返回当前累计值.

```python
@njit(cache=True)
def _period_value(state, pos, base, first_quarter, diff, cumulative):
    quarter = (base + pos) % 4 + 1
    current = state[pos]
    if quarter == first_quarter:
        return current
    if pos >= diff and quarter > diff and not np.isnan(state[pos - diff]):
        return current - state[pos - diff]
    return current if cumulative else np.nan
```

`_period_value` 年内首期取累计值, 后续期间减去同年基期; 缺基期时按 strict 或
cumulative 策略处理.

```python
@njit(cache=True)
def _build_report_state(stocks, quarters, values, ends, width,
                        first_quarter, diff, policy):
    snapshots = np.full((len(ends), width), np.nan)
    latest = np.empty(len(ends), dtype=np.int64)
    ...
    for batch, end in enumerate(ends):
        if begin == 0 or stocks[begin] != stocks[begin - 1]:
            state[:] = np.nan
            ...
        for event in range(begin, end):
            pos = quarters[event] - base
            state[pos] = values[event]
            newest = max(newest, pos)
        latest[batch] = newest + base
        ...
        snapshots[batch, lag] = adjusted[newest - lag]
```

它按股票重置季度状态, 批次内全部公告入账后再差分, 保存宽度为 `periods` 的新旧
季度快照. 迟报可以填入旧位置而不回退当前窗口; legacy 模式重算整个窗口.
`_finance_source` 只保存快照; `reduce` 与 `expand` 调用 `stats.write_snapshots`
按需物化日频结果或完整窗口. `event_window.from_source` 暴露 `.lag`, `.mean`,
`.to_frame` 等事件查询方法.

`_finance` 中的 Numba 内核使用 `cache=True`, 没有并行; `gen.event` 的归约内核对
存储的生效区间计算.

## pandas 扩展

`_extra_pandas/main.py` 注册静态 `pd.f` 函数和访问器:

```python
class class_obj:
    merge = staticmethod(merge)
    Series = staticmethod(Series)
    DataFrame = staticmethod(DataFrame)
    unit = staticmethod(Unit)
    chain = staticmethod(Chain)
    industry = staticmethod(industry)

setattr(pd, config.extra_pandas_attrname, class_obj)

@pd.api.extensions.register_dataframe_accessor(config.extra_pandas_attrname)
class flow_extra:
    ...
```

`flow.listing.limit` 和 `flow.not_st.value` 由底层筛选函数提供。
`flow.tradestatus.periods` 默认 126 个交易日，设为 None 则只检查当日。
`DataFrame.f.filtered` 将未通过筛选的单元格置空; `DataFrame.f.port` 在需要时读取
收益/过滤掩码, 并调用 `gen.portfolio`:

```python
if ret is None:
    ret = source(config.trade_keys.returns)
    universe = filtered(listing_limit, drop_st, tradestatus, portfolio_type)
    assets = df_obj.columns.get_level_values(-1)
    mask = universe.reindex(index=df_obj.index, columns=assets)
    df_obj = df_obj.where(mask.to_numpy(dtype=bool, na_value=False))

result = df_obj.gen.group_return(
    ret, rule=rule, order=order, weight=weight, shift=shift, roll=roll,
    fillna=fillna, weight_shift=weight_shift, min_count=min_count,
    return_stats=return_stats,
)
```

`port` 对不支持的 weight 类型抛错, 必要时从最后一级列名解析资产类型, 并按
`start_date` 截取最终结果.

`ic` 应用 flow 过滤, 读取收益并计算:

```python
ret = __instance__[portfolio_type](config.trade_keys.returns)
x = df_obj.shift(shift).corrwith(ret, axis=1)
return x
```

`ir` 接收 IC Series 或因子面板; 若是面板则先调用 `ic`, 再计算滚动均值除以滚动
样本标准差. `merge` 对收益逐因子滞后回归, 变换系数, 五期平滑后按系数缩放因子并
取平均; `detail=True` 返回系数. `test` 处理带涨跌停约束和交易成本的权重回测.

`_trend` 分发时间相关或斜率拟合; Numba 内核按列并行:

```python
@njit(cache=True, parallel=True)
def _slopes(data, out, periods, step, minimum, options):
    for col in prange(data.shape[1]):
        for row in range(out.shape[1]):
            start = row * step
            out[col, row] = fit_slope(
                data[start:start + periods, col], 0, minimum, options
            )
```

`slope` 校验报告期窗口索引, 保留缺失位置, 返回带首个完整窗口填充的斜率.

## 持仓核算

`_cap.base.Series` 继承 pandas Series, 把 `flow.cap` 参数和静态价格映射记为
`_metadata`. 它按当前和目标单位名称动态分发单位转换:

```python
def weight(self):
    x = getattr(self, f"__{self.unit}_to_weight__")(copy=True)
    x._unit = 'weight'
    return x

def assets(self, cash=None):
    x = getattr(self, f"__{self.unit}_to_assets__")(cash=cash, copy=True)
    x._unit = 'assets'
    return x

def share(self, cash=None):
    x = getattr(self, f"__{self.unit}_to_share__")(cash=cash, copy=True)
    x._unit = 'share'
    return x
```

状态转换 (`signal`, `order`, `trade`, `settle`) 设置 `_state`, 复权切换
(`enadj`, `unadj`) 更新 `_is_adj`. 价格来自共享 flow 读取器, 并对持仓代码
reindex 和校验. `entrade`, `untrade`, `enbuy`, `unbuy`, `ensell`, `unsell`
应用交易状态和价格限制掩码. 现金和总资产依赖当前单位和状态.

`_cap/core.Unit` 从当前结算和信号推进一个日期:

```python
class Unit:
    signal, order, trade, entrade, settle, trade_cost
```

它的 `roll` 合并当前结算与可执行交易, 应用交易成本并返回下一期结算; `__call__`
先 roll, 再设置新目标并创建下一 Unit. `Chain` 保存随时间变化的目标权重, 迭代
调用 Unit, 并暴露对齐后的结算权益, 收益和换手序列.

## 不变量

- `flow` 表发现依赖配置的数据库表元数据; 导入时数据库必须可用.
- 按资产类型创建读取器并共享表读取器. 取数通过字段到表的映射并缓存数据表.
- 财报公告在公告日之后第一个交易日生效; 同一天更新合并后再取快照; 同年季度缺位
  保留. `finance` 返回延迟事件窗口.
- `_finance` 的 Numba 内核使用 `cache=True` 且不并行; `_trend._slopes` 按列并行.
  Numba 缓存编译产物, 不缓存结果.
- `pd.f` 函数和 DataFrame/Series 访问器按配置扩展名注册. `port` 委托
  `gen.portfolio`; `ic` 使用平移因子与收益的截面相关; `test` 处理涨跌停约束.
- 持仓 Series 在操作中保留元数据. 单位/状态转换使用动态方法分发; `Unit` 和
  `Chain` 是有状态的回测对象.
- 当前访问器注意点: `DataFrame.f.ir` 以相对 `ic` 的 `shift` 参数发生错位的
  位置顺序调用 `self.ic`; `_main._base.main.__call__` 中的多级列清理循环从零
  以负步长遍历, 当前不会执行.

## 源码地图

| 组件 | 源码 |
|---|---|
| 包导出 | [__init__.py](../__init__.py#L1-L11) |
| 读取器组装 | [_main/__init__.py](../_main/__init__.py#L1-L19) |
| 资产读取器 | [_main/_base.py](../_main/_base.py#L17-L677) |
| 表读取器 | [_main/_connect.py](../_main/_connect.py#L21-L491) |
| 财报回放与 Numba 内核 | [_main/_finance.py](../_main/_finance.py#L30-L424) |
| pandas 访问器注册 | [_extra_pandas/main.py](../_extra_pandas/main.py#L21-L333) |
| 过滤, 因子与回测函数 | [_extra_pandas/core.py](../_extra_pandas/core.py#L23-L1529) |
| Numba 趋势斜率 | [_extra_pandas/_trend.py](../_extra_pandas/_trend.py#L9-L104) |
| 持仓 Series/DataFrame | [_cap/base.py](../_cap/base.py#L18-L839) |
| Unit 与 Chain | [_cap/core.py](../_cap/core.py#L16-L553) |
| 数据/flow 映射 | [config/data.yaml](../../../config/data.yaml), [config/flow.yaml](../../../config/flow.yaml), [config/factors.yaml](../../../config/factors.yaml) |
