# Research Flow Layer

Summary
-------
    `from quanta import flow` exposes the astock, afund and aindex readers.
    They share the query interface shown below for astock. Use finance()
    for data known on each trading day. Disclosures take effect on the
    first trading day after announcement. The default Pandas accessor is f.

Module Structure
----------------

```text
_flow/
├── __init__.py             # Expose flow and alias config to trade_keys
├── _main/                  # Data access
│   ├── __init__.py         # Asset readers, calendars and field mappings
│   ├── _base.py            # Field lookup and cross-table queries
│   ├── _connect.py         # Single-table reads by trading or report date
│   ├── _finance.py         # Replay disclosures and revisions by effective date
│   └── _finance.md         # Financial window guide
├── _extra_pandas/          # Pandas accessors
│   ├── __init__.py         # Load accessors
│   ├── main.py             # Register pd.f, DataFrame.f and Series.f
│   ├── core.py             # Filters, factor analysis and weight backtests
│   └── _trend.py           # Fit time slopes by column
└── _cap/                   # Position accounting
    ├── __init__.py         # Package marker
    ├── base.py             # Weights, market values and share counts
    └── core.py             # Single-period and chained backtests
```

Public API
----------

```text
# __init__.py
flow             config                                         Alias of trade_keys

# _main/__init__.py
flow             astock                                         A-share reader
                 afund                                          Fund reader
                 aindex                                         Index reader
                 calendar_days                                  Calendar dates
                 trade_days                                     Trading dates
                 trade_keys                                     Trading field names
                 finance_keys                                   Financial field names

# _main/_base.py
flow             astock(columns, end, quarter_adj,              Read a field or list of fields across tables
                     quarter_diff, shift, **kwargs)
flow.astock      help(col)                                      Search field names
                 finance(column, quarter_adj, quarter_diff,     Point-in-time event window, including gaps
                     shift, periods, min_periods, drop_zero,
                     missing_policy)
                 multilize(column, value_column)                Build category and asset columns
                 listing(limit)                                 Listing eligibility mask
                 code_standard(list_obj, source)                Convert security identifiers
                 not_st(value)                                  Mask values below the ST threshold
                 traced_index(column)                           Look up the tracked index

# _main/_connect.py
table            table_info()                                   Database table metadata
                 columns                                        Table fields
                 portfolio_type                                 Asset type
                 code                                           Security code field
                 index_keys                                     Index fields
                 filter_key                                     Date filter field
                 __call__(columns, end, quarter_adj,            Read one table, not a disclosure replay
                     quarter_diff, shift, **kwargs)

# _main/_finance.py
_finance         finance(table, column, quarter_adj,            Build event_window from one table field
                     quarter_diff, shift, periods,
                     min_periods, drop_zero, missing_policy)

# _extra_pandas/main.py
pd.f             industry(code)                                 Membership masks by industry
                 merge(*factors, standard, zero_adj,            Scale factors by smoothed coefficients
                     portfolio_type, detail, **kwargs)
                 Series(data, index, dtype, name, copy,         Create a position vector
                     fastpath, **kwargs)
                 DataFrame(data, index, columns, dtype, copy)   Create a panel of positions
                 unit(signal, settle, target, cash,             Create one trading unit
                     trade_cost)
                 chain(dataframe, cash, trade_cost)             Create a backtest from targets

DataFrame.f      listing(limit, portfolio_type)                 Mask by listing age
                 not_st(value, portfolio_type)                  Apply the ST threshold
                 tradestatus(periods, min_periods,              Filter current and optional rolling status
                     portfolio_type)
                 filtered(listing_limit, drop_st,               Combine masks, ST and status for stocks only
                     tradestatus, portfolio_type, periods,
                     min_periods)
                 event(periods, *, mask, threshold,             Construct an event window
                     min_periods)
                 trend(periods, *, method, normalize,           Time correlation or fitted time slope
                     min_periods, l2, dtype)
                 index_members(index_code, invert)              Keep index members or their complement
                 label(code, label_df, portfolio_type)          Add classification labels to columns
                 expand(portfolio_type)                         Map industry values to stocks
                 info(column, portfolio_type)                   Align a field to the current panel
                 ic(shift, listing_limit, drop_st,              Cross-sectional return correlation
                     tradestatus, portfolio_type)
                 ir(listing_limit, drop_st, tradestatus,        Rolling IC mean divided by its deviation
                     portfolio_type)
                 port(ret, listing_limit, drop_st,              Group returns with optional counts and weights
                     tradestatus, portfolio_type, *, rule,
                     order, weight, shift, roll, fillna,
                     weight_shift, min_count, return_stats,
                     start_date)
                 corr(others)                                   Describe cross-sectional correlations
                 chain(cash, trade_cost)                        Create a Chain from target weights
                 test(shift)                                    Create a weight backtest with price limits
                 concept(label, label_df, expand, how, w,       Aggregate by concept and optionally expand
                     portfolio_type)
                 expose(standard, **kwargs)                     Fit factor exposures
                 at(start, end, head)                           Slice each day or AM and PM separately

Series.f         info(column, portfolio_type, **kwargs)         Read fields for the series codes
                 day_shift(shift, copy)                         Move the date in Series.name, not the values
                 ic_predict(windows, diff, periods)             Predicted and observed IC

# _extra_pandas/core.py
test             low_limit                                      Lower limit mask
                 high_limit                                     Upper limit mask
                 entrade                                        Actual weights after trading restrictions
                 trade_difference                               Target minus actual weights
                 unbuy                                          Positive weight gaps
                 unsell                                         Negative weight gaps
                 action_returns(df)                             Entry and exit returns
                 real_returns(df)                               Returns by holding and action
                 summary(rebalance)                             Compare returns, turnover and orders

# _cap/base.py
pd.f.Series      set_option(dict_obj)                           Set position options
                 init_option()                                  Initialize options
                 portfolio_type                                 Asset type
                 name                                           Trading date
                 cash                                           Cash balance
                 is_adj                                         Adjusted price flag
                 state                                          Position state
                 unit                                           Position unit
                 current(reindex)                               Read prices and optionally validate codes
                 weight()                                       Convert to weights
                 assets(cash)                                   Convert to market value
                 share(cash)                                    Convert to shares
                 signal(signal_adj)                             Move to signal state
                 order(signal_adj)                              Move to order state
                 trade(signal_adj)                              Move to trade state
                 settle(signal_adj)                             Move to settlement state
                 to(unit_or_state, **kwargs)                    Dispatch a unit or state conversion
                 enadj()                                        Enable adjusted prices
                 unadj()                                        Disable adjustment
                 entrade()                                      Tradable holdings
                 untrade()                                      Nontradable holdings
                 enbuy()                                        Executable buys
                 unbuy()                                        Blocked buys
                 ensell()                                       Executable sales
                 unsell()                                       Blocked sales
                 trade_cost(pct)                                Calculate trading costs
                 total_assets()                                 Market value plus cash

# _cap/core.py
Unit             signal                                         Trading signal
                 order                                          Orders from the signal
                 trade                                          Trades before restrictions
                 entrade                                        Executable trades
                 settle                                         Settled positions
                 trade_cost                                     Cost of executed trades
                 roll()                                         Roll positions to the next settlement
                 target                                         Target position
                 set_target(v)                                  Set target weights
                 __call__(new_target)                           Create the next unit
                 turnover(actual, theory, order)                Compare turnover
                 returns(actual, theory, order)                 Compare returns
                 different(actual, theory, order)               Combine turnover and return comparisons

Chain            __call__()                                     Map each settlement date to a Unit
                 settle                                         Next settlement equity aligned to current row
                 returns                                        Equity percentage change
                 turnover                                       Trading turnover series
```

Core Functions
--------------

```text
# _extra_pandas/core.py
core             listing(listing_limit, portfolio_type)         Listing mask
                 not_st(value, portfolio_type)                  ST mask
                 enstatus(portfolio_type, periods,              Trading status mask
                     min_periods)
                 filtered(listing_limit, drop_st,               Combined eligibility mask
                     tradestatus, portfolio_type, periods,
                     min_periods)
                 index_members(index_code)                      Index membership mask
                 label(code, df, portfolio_type)                Classification mask
                 expand(df, target_df, level)                   Expand to target columns
                 info(df_obj, column, portfolio_type)           Align a field to a panel
                 series_info(series_obj, column,                Read a security slice
                     portfolio_type, **kwargs)
                 day_shift(series_obj, n, copy)                 Move the series date
                 parameter_standard(parameters, sub,            Transform regression coefficients
                     **kwargs)
                 port(df_obj, ret, listing_limit, drop_st,      Calculate group returns
                     tradestatus, portfolio_type, *, rule,
                     order, weight, shift, roll, fillna,
                     weight_shift, min_count, return_stats,
                     start_date)
                 trend(df_obj, periods, *, method, normalize,   Fit or correlate against time
                     min_periods, l2, dtype)
                 ic(df_obj, shift, listing_limit, drop_st,      Calculate IC
                     tradestatus, portfolio_type)
                 ic_predict(Series, windows, diff, periods)     Forecast IC
                 ir(df_obj, periods, listing_limit, drop_st,    Calculate rolling IR from factors or IC
                     tradestatus, portfolio_type)
                 corr(df_obj, other_obj)                        Describe correlations
                 concept(df_obj, label, label_df, expand,       Aggregate concept exposures
                     how, w, portfolio_type)
                 expose(df_obj, standard, **kwargs)             Run an exposure regression
                 at(df_obj, start, end, head)                   Slice rows within sessions

# _extra_pandas/_trend.py
_trend           slope(frame, periods, normalize,               Fit rolling or per-date financial slopes
                     min_periods, l2, dtype)
```

---

# 研究流层 (flow)

概要
----
    通过 `from quanta import flow` 访问 astock, afund 和 aindex. 三者共用
    下方以 astock 为例的取数接口. 逐日还原可见财报时使用 finance(),
    公告从公告日之后的首个交易日起生效. Pandas 扩展名默认为 f.

模块结构
--------

```text
_flow/
├── __init__.py             # 导出 flow 接口, config 是 trade_keys 的别名
├── _main/                  # 数据读取
│   ├── __init__.py         # 资产读取对象, 日历及字段映射
│   ├── _base.py            # 字段检索与跨表取数
│   ├── _connect.py         # 按交易日或报告期读取单表
│   ├── _finance.py         # 按生效日期回放财报及修订
│   └── _finance.md         # 财报窗口说明
├── _extra_pandas/          # Pandas 扩展
│   ├── __init__.py         # 加载扩展
│   ├── main.py             # 注册 pd.f, DataFrame.f 和 Series.f
│   ├── core.py             # 过滤, 因子分析与权重回测
│   └── _trend.py           # 按列拟合时间趋势斜率
└── _cap/                   # 持仓核算
    ├── __init__.py         # 包初始化文件
    ├── base.py             # 权重, 市值和股数转换
    └── core.py             # 单期与连续回测
```

公开接口
--------

```text
# __init__.py
flow             config                                         与 trade_keys 共用字段映射

# _main/__init__.py
flow             astock                                         A 股数据入口
                 afund                                          基金数据入口
                 aindex                                         指数数据入口
                 calendar_days                                  自然日序列
                 trade_days                                     交易日序列
                 trade_keys                                     交易字段映射
                 finance_keys                                   财务字段映射

# _main/_base.py
flow             astock(columns, end, quarter_adj,              单字段或跨表字段列表取数
                     quarter_diff, shift, **kwargs)
flow.astock      help(col)                                      模糊搜索字段
                 finance(column, quarter_adj, quarter_diff,     逐日可见的财报窗口, 缺季保留位置
                     shift, periods, min_periods, drop_zero,
                     missing_policy)
                 multilize(column, value_column)                按类别和资产展开多层列
                 listing(limit)                                 上市时长掩码
                 code_standard(list_obj, source)                转换证券代码格式
                 not_st(value)                                  筛选低于 ST 阈值的标的
                 traced_index(column)                           查询跟踪指数

# _main/_connect.py
table            table_info()                                   数据库表信息
                 columns                                        数据表字段
                 portfolio_type                                 资产类型
                 code                                           证券代码字段
                 index_keys                                     索引字段
                 filter_key                                     日期过滤字段
                 __call__(columns, end, quarter_adj,            按单表取数, 不回放公告历史
                     quarter_diff, shift, **kwargs)

# _main/_finance.py
_finance         finance(table, column, quarter_adj,            按单表字段构建 event_window
                     quarter_diff, shift, periods,
                     min_periods, drop_zero, missing_policy)

# _extra_pandas/main.py
pd.f             industry(code)                                 各行业成份掩码
                 merge(*factors, standard, zero_adj,            按平滑系数合成因子或返回系数
                     portfolio_type, detail, **kwargs)
                 Series(data, index, dtype, name, copy,         创建单期持仓序列
                     fastpath, **kwargs)
                 DataFrame(data, index, columns, dtype, copy)   创建多期持仓表
                 unit(signal, settle, target, cash,             创建单期交易单元
                     trade_cost)
                 chain(dataframe, cash, trade_cost)             按目标权重创建连续回测

DataFrame.f      listing(limit, portfolio_type)                 按上市时长过滤
                 not_st(value, portfolio_type)                  按 ST 阈值过滤
                 tradestatus(periods, min_periods,              检查当日状态, 可指定滚动窗口
                     portfolio_type)
                 filtered(listing_limit, drop_st,               综合过滤, 仅股票附加 ST 和交易状态条件
                     tradestatus, portfolio_type, periods,
                     min_periods)
                 event(periods, *, mask, threshold,             构建事件窗口
                     min_periods)
                 trend(periods, *, method, normalize,           时间相关系数或趋势斜率
                     min_periods, l2, dtype)
                 index_members(index_code, invert)              保留指数成份或其补集
                 label(code, label_df, portfolio_type)          为列添加分类标签
                 expand(portfolio_type)                         将行业数据展开到股票
                 info(column, portfolio_type)                   按当前表的行列对齐指定字段
                 ic(shift, listing_limit, drop_st,              因子与收益的截面相关系数
                     tradestatus, portfolio_type)
                 ir(listing_limit, drop_st, tradestatus,        滚动 IC 均值除以标准差
                     portfolio_type)
                 port(ret, listing_limit, drop_st,              分组收益, 可附样本数和权重统计
                     tradestatus, portfolio_type, *, rule,
                     order, weight, shift, roll, fillna,
                     weight_shift, min_count, return_stats,
                     start_date)
                 corr(others)                                   汇总截面相关系数的分布
                 chain(cash, trade_cost)                        用目标权重创建 Chain 对象
                 test(shift)                                    创建考虑涨跌停的权重回测
                 concept(label, label_df, expand, how, w,       按概念汇总, 可展开到证券
                     portfolio_type)
                 expose(standard, **kwargs)                     回归估计因子暴露
                 at(start, end, head)                           按日或分上午和下午截取行

Series.f         info(column, portfolio_type, **kwargs)         按序列代码提取字段
                 day_shift(shift, copy)                         移动序列名称中的交易日, 不移动数值
                 ic_predict(windows, diff, periods)             预测 IC 与实际 IC

# _extra_pandas/core.py
test             low_limit                                      跌停限制掩码
                 high_limit                                     涨停限制掩码
                 entrade                                        涨跌停约束下的实际权重
                 trade_difference                               目标权重减实际权重
                 unbuy                                          买入缺口
                 unsell                                         卖出缺口
                 action_returns(df)                             建仓和清仓收益
                 real_returns(df)                               按持仓和买卖状态计算个股收益
                 summary(rebalance)                             对比理论与实际收益, 换手和订单

# _cap/base.py
pd.f.Series      set_option(dict_obj)                           设置持仓参数
                 init_option()                                  初始化持仓参数
                 portfolio_type                                 资产类型
                 name                                           交易日
                 cash                                           现金余额
                 is_adj                                         是否使用复权价格
                 state                                          持仓状态
                 unit                                           持仓单位
                 current(reindex)                               获取当前价格, 可对齐并校验代码
                 weight()                                       转为权重
                 assets(cash)                                   转为持仓市值
                 share(cash)                                    转为持股数量
                 signal(signal_adj)                             转为信号状态
                 order(signal_adj)                              转为下单状态
                 trade(signal_adj)                              转为交易状态
                 settle(signal_adj)                             转为结算状态
                 to(unit_or_state, **kwargs)                    按名称转换单位或状态
                 enadj()                                        启用复权价格
                 unadj()                                        取消复权
                 entrade()                                      可交易持仓
                 untrade()                                      不可交易持仓
                 enbuy()                                        可买入部分
                 unbuy()                                        受限买入部分
                 ensell()                                       可卖出部分
                 unsell()                                       受限卖出部分
                 trade_cost(pct)                                计算交易成本
                 total_assets()                                 持仓市值与现金合计

# _cap/core.py
Unit             signal                                         交易信号
                 order                                          信号对应的订单
                 trade                                          约束前的交易
                 entrade                                        可执行交易
                 settle                                         结算持仓
                 trade_cost                                     成交成本
                 roll()                                         持仓滚动至下一期结算
                 target                                         目标持仓
                 set_target(v)                                  设置目标权重
                 __call__(new_target)                           创建下一期交易单元
                 turnover(actual, theory, order)                对比各口径换手率
                 returns(actual, theory, order)                 对比各口径收益率
                 different(actual, theory, order)               汇总换手率与收益率差异

Chain            __call__()                                     返回结算日期到 Unit 的映射
                 settle                                         下一期结算权益对齐至当前行
                 returns                                        权益曲线的涨跌幅
                 turnover                                       换手率序列
```

底层函数
--------

```text
# _extra_pandas/core.py
core             listing(listing_limit, portfolio_type)         上市时长掩码
                 not_st(value, portfolio_type)                  ST 状态掩码
                 enstatus(portfolio_type, periods,              交易状态掩码
                     min_periods)
                 filtered(listing_limit, drop_st,               综合过滤掩码
                     tradestatus, portfolio_type, periods,
                     min_periods)
                 index_members(index_code)                      指数成份掩码
                 label(code, df, portfolio_type)                分类标签掩码
                 expand(df, target_df, level)                   按目标列展开
                 info(df_obj, column, portfolio_type)           按表对齐字段
                 series_info(series_obj, column,                按证券提取数据
                     portfolio_type, **kwargs)
                 day_shift(series_obj, n, copy)                 移动序列日期
                 parameter_standard(parameters, sub,            变换回归系数
                     **kwargs)
                 port(df_obj, ret, listing_limit, drop_st,      计算分组收益
                     tradestatus, portfolio_type, *, rule,
                     order, weight, shift, roll, fillna,
                     weight_shift, min_count, return_stats,
                     start_date)
                 trend(df_obj, periods, *, method, normalize,   拟合时间斜率或计算时间相关系数
                     min_periods, l2, dtype)
                 ic(df_obj, shift, listing_limit, drop_st,      计算 IC
                     tradestatus, portfolio_type)
                 ic_predict(Series, windows, diff, periods)     预测 IC
                 ir(df_obj, periods, listing_limit, drop_st,    按因子表或 IC 序列计算滚动 IR
                     tradestatus, portfolio_type)
                 corr(df_obj, other_obj)                        汇总相关系数
                 concept(df_obj, label, label_df, expand,       按概念聚合
                     how, w, portfolio_type)
                 expose(df_obj, standard, **kwargs)             暴露回归
                 at(df_obj, start, end, head)                   按时段截取行

# _extra_pandas/_trend.py
_trend           slope(frame, periods, normalize,               逐行滚动或按财报日期拟合斜率
                     min_periods, l2, dtype)
```
