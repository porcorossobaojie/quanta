# API: Research Flow Layer (flow)

## Flow entry points

| Owner | Signature or property | Description |
|---|---|---|
| flow | config | Alias of the flow trade-key mapping |
|  | astock, afund, aindex | Overview of reader objects created for configured portfolio types |
|  | calendar_days | Shared daily calendar Series |
|  | trade_days | Shared trade-day Series |
|  | trade_keys | Flow trade-field mapping |
|  | finance_keys | Financial-field mapping |

## Asset readers

| Owner | Signature or property | Description |
|---|---|---|
| flow.astock | __call__(columns, end, quarter_adj, quarter_diff, shift, **kwargs) | Read one field or fields from mapped tables |
|  | help(col) | Search table and column metadata |
|  | finance(column, quarter_adj, quarter_diff, shift, periods, min_periods, drop_zero, missing_policy) | Build a point-in-time event window |
|  | multilize(column, value_column) | Pivot long category data into wide masks/values |
|  | listing(limit) | Listing-age boolean mask |
|  | code_standard(list_obj, source) | Standardize security codes |
|  | not_st(value) | Non-ST mask |
|  | traced_index(column) | Map funds to traced indexes |

## Table readers

| Owner | Signature or property | Description |
|---|---|---|
| table reader | table_info() | Cached database table metadata |
|  | columns | Column names of the current table |
|  | portfolio_type | Asset type inferred from the table name |
|  | code | Security-code field |
|  | index_keys | Primary index fields |
|  | filter_key | Primary date filter field |
|  | __call__(columns, end, quarter_adj, quarter_diff, shift, **kwargs) | Read one table and apply date/quarter handling |

## Pandas extension registrations

| Owner | Signature or property | Description |
|---|---|---|
| pd.f | industry(code) | Industry membership masks |
|  | merge(*factors, standard, zero_adj, portfolio_type, detail, **kwargs) | Scale and combine factor panels |
|  | Series(data, index, dtype, name, copy, fastpath, **kwargs) | Create a metadata-carrying position Series |
|  | DataFrame(data, index, columns, dtype, copy) | Create a position DataFrame |
|  | unit(signal, settle, target, cash, trade_cost) | Create one `Unit` |
|  | chain(dataframe, cash, trade_cost) | Create a `Chain` backtest |

## DataFrame.f accessor

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.f | listing(limit, portfolio_type) | Apply listing-age mask |
|  | not_st(value, portfolio_type) | Apply non-ST mask |
|  | tradestatus(periods, min_periods, portfolio_type) | Apply tradable-status mask |
|  | filtered(listing_limit, drop_st, tradestatus, portfolio_type, periods, min_periods) | Apply combined eligibility filters |
|  | event(periods, *, mask, threshold, min_periods) | Construct an event window |
|  | trend(periods, *, method, normalize, min_periods, l2, dtype) | Time correlation or fitted slope |
|  | index_members(index_code, invert) | Keep index members or complement |
|  | label(code, label_df, portfolio_type) | Attach classification labels to columns |
|  | expand(portfolio_type) | Map industry labels to stocks (astock only) |
|  | info(column, portfolio_type) | Align a field to the current panel |
|  | ic(shift, listing_limit, drop_st, tradestatus, portfolio_type, *, fillna=True) | Cross-sectional return correlation |
|  | ir(listing_limit, drop_st, tradestatus, portfolio_type) | Rolling IC mean/deviation |
|  | port(ret, listing_limit, drop_st, tradestatus, portfolio_type, *, rule, order, weight, shift, roll, fillna, weight_shift, min_count, return_stats, start_date) | Grouped returns with optional statistics |
|  | corr(others) | Describe cross-sectional correlations |
|  | chain(cash, trade_cost) | Create a `Chain` from target weights |
|  | test(shift) | Create a weight backtest with price limits |
|  | concept(label, label_df, expand, how, w, portfolio_type) | Aggregate by concept |
|  | expose(standard, **kwargs) | Estimate exposures by neutralized regression |
|  | at(start, end, head) | Slice rows within each day or session |

## Series.f accessor

| Owner | Signature or property | Description |
|---|---|---|
| Series.f | info(column, portfolio_type, **kwargs) | Read fields for the Series codes |
|  | day_shift(shift, copy) | Move the date in `name`, not the values |
|  | ic_predict(windows, diff, periods) | Predict IC from rolling regressions |

## Core pandas support

| Owner | Signature or property | Description |
|---|---|---|
| _extra_pandas.core | listing(...) | Listing mask |
|  | not_st(...) | ST mask |
|  | enstatus(...) | Trading-status mask |
|  | filtered(...) | Combined eligibility mask |
|  | index_members(...) | Index-membership mask |
|  | label(...) | Classification labels |
|  | expand(...) | Expand labels to target assets |
|  | info(...), series_info(...) | Align or read security fields |
|  | day_shift(...) | Shift a Series date name |
|  | parameter_standard(...) | Transform regression coefficients |
|  | merge(...) | Factor composite |
|  | port(...) | Grouped return calculation |
|  | trend(...) | Correlation/slope dispatch |
|  | ic(...), ir(...), ic_predict(...) | IC/IR analytics |
|  | corr(...) | Correlation summary |
|  | concept(...) | Concept aggregation |
|  | expose(...) | Exposure regression |
|  | at(...) | Session row slicing |

## Backtest and position objects

| Owner | Signature or property | Description |
|---|---|---|
| test | low_limit, high_limit | Price-limit masks |
|  | entrade | Actual executable weights after limits |
|  | trade_difference | Target minus actual weight |
|  | unbuy, unsell | Positive/negative blocked weight gaps |
|  | action_returns(df), real_returns(df) | Return decompositions |
|  | summary(rebalance) | Return, turnover and order comparison |

| Owner | Signature or property | Description |
|---|---|---|
| pd.f | set_options, reset_options, reload_options | Update or reset `flow.cap.*` defaults or reload YAML for new positions |
|  | portfolio_type, name, cash, is_adj, state, unit | Position metadata |
|  | current(reindex) | Current prices with optional code/price validation |
|  | weight, assets, share | Unit conversion methods |
|  | signal, order, trade, settle | State conversion methods |
|  | to(unit_or_state, **kwargs) | Generic unit/state dispatch |
|  | enadj, unadj | Enable/disable adjusted prices |
|  | entrade, untrade | Tradable/nontradable slices |
|  | enbuy, unbuy, ensell, unsell | Buy/sell executable and blocked slices |
|  | trade_cost(pct) | Trading cost |
|  | total_assets() | Market value plus cash |
| _cap Unit | signal, order, trade, entrade, settle, trade_cost | Position state series |
|  | roll(), target, set_target(v), __call__(new_target) | Roll or compare next target |
|  | turnover, returns, different | Compare actual/theory/order metrics |
| _cap Chain | __call__() | Map settlement dates to `Unit` objects |
|  | settle, returns, turnover | Equity, return and turnover series |

## Behavior

- `flow.astock`, `flow.afund` and `flow.aindex` are created from configured
  portfolio types. `flow.config` is the same mapping as `flow.trade_keys`.
- `flow.call`-style reads map field names to tables through table metadata; one
  field may come from several tables. Table readers cache loaded data and handle
  trade-date or report-date indexes. `finance()` is the disclosure-replay path:
  an announcement takes effect on the first trading day strictly after its
  announcement date. `missing_policy` selects strict, cumulative or legacy
  behavior. `periods` is measured in calendar quarters; gaps remain.
- `finance()` returns an event window. `lag(0)` selects the latest visible
  snapshot; `to_frame()` materializes the dense financial panel. Disclosure
  revisions and same-day updates are merged before the snapshot.
- The default pandas accessor name comes from configuration (`f`). Filtering
  accessors return only rows selected by the mask; the underlying masks and
  helpers are cached with standard `functools.lru_cache`.
- `DataFrame.f.port()` loads returns/filters when `ret` is supplied as a field
  name or missing; when a DataFrame is supplied it skips automatic filtering. It
  delegates grouping to `DataFrame.gen.group_return` and applies `start_date`
  after aggregation.
- Position Series carry `portfolio_type`, date `name`, `cash`, `is_adj`, `state`
  and `unit` metadata. Unit conversion and state transition methods create new
  Series values; `Unit` chains trades through signal, order, trade, executable
  trade and settlement states, and `Chain` iterates target weights into Units.
- The Numba kernels are in point-in-time financial replay and trend slopes. The
  remaining accessors and accounting methods are pandas/NumPy code.
- Current accessor caveat: `DataFrame.f.ir` currently calls `self.ic` with the
  positional order `listing_limit, drop_st, tradestatus, portfolio_type`, while
  `ic` expects `shift` first. The standalone core `ir(IC Series)` path is
  unaffected by that accessor call order.

---

# API: 研究流层 (flow)

## Flow 入口

| Owner | Signature or property | Description |
|---|---|---|
| flow | config | trade_keys 字段映射的别名 |
|  | astock, afund, aindex | 按配置资产类型创建的读取对象 |
|  | calendar_days | 共享自然日日历 Series |
|  | trade_days | 共享交易日 Series |
|  | trade_keys | 交易字段映射 |
|  | finance_keys | 财务字段映射 |

## 资产读取器

| Owner | Signature or property | Description |
|---|---|---|
| flow.astock | __call__(columns, end, quarter_adj, quarter_diff, shift, **kwargs) | 从映射表读取单字段或多字段 |
|  | help(col) | 搜索表和列元数据 |
|  | finance(column, quarter_adj, quarter_diff, shift, periods, min_periods, drop_zero, missing_policy) | 构建按公告时点回放的事件窗口 |
|  | multilize(column, value_column) | 将类别长表转成宽表掩码/值 |
|  | listing(limit) | 上市时长布尔掩码 |
|  | code_standard(list_obj, source) | 标准化证券代码 |
|  | not_st(value) | 非 ST 掩码 |
|  | traced_index(column) | 基金跟踪指数映射 |

## 表读取器

| Owner | Signature or property | Description |
|---|---|---|
| table reader | table_info() | 缓存的数据库表元数据 |
|  | columns | 当前表字段 |
|  | portfolio_type | 从表名推断的资产类型 |
|  | code | 证券代码字段 |
|  | index_keys | 主索引字段 |
|  | filter_key | 主日期过滤字段 |
|  | __call__(columns, end, quarter_adj, quarter_diff, shift, **kwargs) | 读取单表并处理日期/季度 |

## Pandas 扩展注册

| Owner | Signature or property | Description |
|---|---|---|
| pd.f | industry(code) | 行业成份掩码 |
|  | merge(*factors, standard, zero_adj, portfolio_type, detail, **kwargs) | 缩放并合成因子面板 |
|  | Series(data, index, dtype, name, copy, fastpath, **kwargs) | 创建携带元数据的持仓 Series |
|  | DataFrame(data, index, columns, dtype, copy) | 创建持仓 DataFrame |
|  | unit(signal, settle, target, cash, trade_cost) | 创建一个 `Unit` |
|  | chain(dataframe, cash, trade_cost) | 创建一个 `Chain` 回测 |

## DataFrame.f 访问器

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.f | listing(limit, portfolio_type) | 应用上市时长掩码 |
|  | not_st(value, portfolio_type) | 应用非 ST 掩码 |
|  | tradestatus(periods, min_periods, portfolio_type) | 应用交易状态掩码 |
|  | filtered(listing_limit, drop_st, tradestatus, portfolio_type, periods, min_periods) | 应用组合过滤 |
|  | event(periods, *, mask, threshold, min_periods) | 构建事件窗口 |
|  | trend(periods, *, method, normalize, min_periods, l2, dtype) | 时间相关或拟合斜率 |
|  | index_members(index_code, invert) | 指数成员或其补集 |
|  | label(code, label_df, portfolio_type) | 为列添加分类标签 |
|  | expand(portfolio_type) | 将行业标签展开到股票; 仅支持 astock |
|  | info(column, portfolio_type) | 按当前表对齐字段 |
|  | ic(shift, listing_limit, drop_st, tradestatus, portfolio_type, *, fillna=True) | 因子与未来收益的截面相关 |
|  | ir(listing_limit, drop_st, tradestatus, portfolio_type) | 滚动 IC 均值/标准差 |
|  | port(ret, listing_limit, drop_st, tradestatus, portfolio_type, *, rule, order, weight, shift, roll, fillna, weight_shift, min_count, return_stats, start_date) | 分组收益及可选统计 |
|  | corr(others) | 汇总截面相关 |
|  | chain(cash, trade_cost) | 由目标权重创建 `Chain` |
|  | test(shift) | 带涨跌停限制的权重回测 |
|  | concept(label, label_df, expand, how, w, portfolio_type) | 按概念汇总 |
|  | expose(standard, **kwargs) | 中性化回归估计暴露 |
|  | at(start, end, head) | 按日或时段切片 |

## Series.f 访问器

| Owner | Signature or property | Description |
|---|---|---|
| Series.f | info(column, portfolio_type, **kwargs) | 按代码读取字段 |
|  | day_shift(shift, copy) | 移动名称中的日期, 不移动数值 |
|  | ic_predict(windows, diff, periods) | 滚动回归预测 IC |

## 核心 pandas 支撑

| Owner | Signature or property | Description |
|---|---|---|
| _extra_pandas.core | listing(...) | 上市掩码 |
|  | not_st(...) | ST 掩码 |
|  | enstatus(...) | 交易状态掩码 |
|  | filtered(...) | 组合过滤掩码 |
|  | index_members(...) | 指数成员掩码 |
|  | label(...) | 分类标签 |
|  | expand(...) | 向目标资产展开标签 |
|  | info(...), series_info(...) | 对齐或读取证券字段 |
|  | day_shift(...) | 移动 Series 日期名称 |
|  | parameter_standard(...) | 转换回归系数 |
|  | merge(...) | 因子合成 |
|  | port(...) | 分组收益计算 |
|  | trend(...) | 相关/斜率分发 |
|  | ic(...), ir(...), ic_predict(...) | IC/IR 分析 |
|  | corr(...) | 相关汇总 |
|  | concept(...) | 概念聚合 |
|  | expose(...) | 暴露回归 |
|  | at(...) | 时段切片 |

## 回测与持仓对象

| Owner | Signature or property | Description |
|---|---|---|
| test | low_limit, high_limit | 涨跌停掩码 |
|  | entrade | 约束后的实际可交易权重 |
|  | trade_difference | 目标减实际权重 |
|  | unbuy, unsell | 正/负买入卖出缺口 |
|  | action_returns(df), real_returns(df) | 收益分解 |
|  | summary(rebalance) | 收益, 换手和订单对比 |

| Owner | Signature or property | Description |
|---|---|---|
| pd.f | set_options, reset_options, reload_options | 设置或重置 `flow.cap.*` 默认值或为新建持仓重载 YAML |
|  | portfolio_type, name, cash, is_adj, state, unit | 持仓元数据 |
|  | current(reindex) | 当前价格, 可校验代码/价格 |
|  | weight, assets, share | 单位转换 |
|  | signal, order, trade, settle | 状态转换 |
|  | to(unit_or_state, **kwargs) | 通用单位/状态分发 |
|  | enadj, unadj | 启用/取消复权 |
|  | entrade, untrade | 可交易/不可交易切片 |
|  | enbuy, unbuy, ensell, unsell | 可买/受限买/可卖/受限卖切片 |
|  | trade_cost(pct) | 交易成本 |
|  | total_assets() | 持仓市值加现金 |
| _cap Unit | signal, order, trade, entrade, settle, trade_cost | 持仓状态 Series |
|  | roll(), target, set_target(v), __call__(new_target) | 滚动或设置下期目标 |
|  | turnover, returns, different | 实际/理论/订单指标对比 |
| _cap Chain | __call__() | 返回结算日期到 Unit 的映射 |
|  | settle, returns, turnover | 权益, 收益与换手序列 |

## 行为说明

- `flow.astock`, `flow.afund`, `flow.aindex` 按配置的资产类型创建.
  `flow.config` 与 `flow.trade_keys` 是同一映射.
- 读取调用通过表元数据把字段映射到表; 单字段可能跨表. 表读取器缓存已加载
  数据并处理交易日或报告期索引. `finance()` 是公告回放路径: 公告在公告日之后
  第一个交易日生效. `missing_policy` 选择 strict, cumulative 或 legacy 行为.
  `periods` 以自然季度计, 缺季保留位置.
- `finance()` 返回事件窗口. `lag(0)` 取最新可见快照; `to_frame()` 展开完整
  财报面板. 同一天的多次更新合并后再取快照, 修订在生效日更新.
- 默认 pandas 访问器名称来自配置 (`f`). 过滤访问器返回掩码选中的行; 底层掩码
  和辅助函数使用标准 `functools.lru_cache`.
- `DataFrame.f.port()` 在 `ret` 缺失或为字段名时加载收益/过滤; 传入 DataFrame
  时跳过自动过滤. 它委托 `DataFrame.gen.group_return`, 并在聚合后应用
  `start_date`.
- 持仓 Series 携带 `portfolio_type`, 日期 `name`, `cash`, `is_adj`, `state`,
  `unit` 元数据. 单位转换与状态转换生成新 Series 值; `Unit` 通过 signal,
  order, trade, entrade 和 settle 状态传递交易; `Chain` 把目标权重迭代为 Unit.
- Numba 内核位于按公告回放财报和趋势斜率; 其余访问器与核算方法是 pandas/NumPy
  代码.
- 当前访问器注意点: `DataFrame.f.ir` 以
  `listing_limit, drop_st, tradestatus, portfolio_type` 的位置顺序调用
  `self.ic`, 而 `ic` 的第一个参数是 `shift`. 独立的 core `ir(IC Series)` 路径
  不受该访问器调用顺序影响.
