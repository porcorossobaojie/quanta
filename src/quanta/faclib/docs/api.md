# API: Factor Library (faclib)

## Shared base

| Owner | Signature or property | Description |
|---|---|---|
| faclib._base.main | bench(code, weight) | Resolve an index, stock or custom benchmark; return periodic returns |

## CN6 factors

| Owner | Signature or property | Description |
|---|---|---|
| barra.cn6 | bench(code, weight) | Benchmark returns delegated to the shared base |
|  | size() | Log market capitalization |
|  | non_size() | Standardized log residual of size cubed |
|  | bm() | Size-neutral inverse PB |
|  | beta(periods, halflife, bench, portfolio_type) | Rolling market beta |
|  | hsigma(periods, halflife, bench, portfolio_type) | Size/beta-neutral residual RMS |
|  | dastd(periods, halflife, portfolio_type) | Weighted squared return deviations; no square root |
|  | cmra(periods, portfolio_type) | Cumulative return range sampled every 21 trading days |
|  | month_turnover(periods, portfolio_type) | Monthly turnover factor |
|  | quarter_turnover(periods, portfolio_type) | Quarterly turnover on a monthly basis |
|  | annual_turnover(periods, portfolio_type) | Annual turnover on a monthly basis |
|  | annual_weight_turnover(periods, portfolio_type) | Exponentially weighted annual turnover |
|  | short_term_reversal(periods, portfolio_type) | Weighted short-term log returns |
|  | seasonal(periods, window, future, portfolio_type) | Mean historical seasonal-window returns |
|  | industry_momentum(periods, industry_code, mv_rebalance) | Industry momentum excluding own contribution |
|  | relative_strength(periods, shift) | Smoothed and lagged weighted returns |
|  | historical_alpha(periods, halflife, bench, portfolio_type) | Rolling market regression intercept |
|  | market_leverage() | Market cap plus noncurrent debt over noncurrent debt |
|  | book_leverage() | Inverse market value plus debt over scaled market cap |
|  | debt_to_asset_ratio() | Total liabilities over total assets |
|  | variation_in_sales(periods) | Sales variability |
|  | variation_in_earnings(periods) | Net profit variability |
|  | variation_in_cashflow(periods) | Net cash flow variability |
|  | accr_balancesheet() | Balance-sheet accruals over assets |
|  | accr_cashflow() | Cash-flow accruals over assets |
|  | asset_turnover() | Trailing revenue over total assets |
|  | gross_profit() | Trailing revenue less operating cost over assets |
|  | gross_profit_margin() | Gross margin |
|  | roa() | Return on assets |
|  | asset_growth(periods) | Normalized total-asset slope |
|  | invest_growth(periods) | Normalized investment-outflow slope |
|  | ep() | Inverse trailing PE |
|  | cp() | Operating cash-flow yield |
|  | ex_ep() | Expected profit over market cap |
|  | enterprise() | EBIT over enterprise value |
|  | long_relative_strength(periods, shift) | Long-term relative strength |
|  | long_historical_alpha(periods, shift) | Smoothed and lagged long-term historical alpha |
|  | ep_growth(periods) | Trend in market-cap-scaled profit growth |
|  | op_growth(periods) | Trend in market-cap-scaled revenue growth |
|  | dp() | Trailing dividend yield |
|  | summary() | Nested metadata catalog of factor methods, not computed values |
|  | neutral(df, factors_name) | Cross-sectional residuals after neutralizing selected exposures |
|  | merge(key) | Merge subgroup descriptors through `pd.f.merge` |

## US4 factors

| Owner | Signature or property | Description |
|---|---|---|
| barra.us4 | bench(code, weight) | Benchmark returns |
|  | size() | Log market capitalization |
|  | non_size() | Standardized log residual of size cubed |
|  | bm() | Size-neutral inverse PB |
|  | beta(periods, halflife, bench, portfolio_type) | Rolling market beta |
|  | momentum(long_periods, short_periods, halflife, bench, portfolio_type) | Lagged excess weighted log-return momentum |
|  | resid_volatility(periods, portfolio_type, **kwargs) | Weighted DASTD, CMRA and HSIGMA |
|  | liquidity() | Mean monthly, quarterly and annual turnover factors |
|  | earnings() | Weighted CP, EP and expected EP |
|  | growth(periods) | Profit and revenue trend composite |
|  | leverage() | Weighted market, debt/asset and book leverage |
|  | neutral(df, factors_name) | Cross-sectional residuals after neutralizing selected exposures |

## Technical indicators

| Owner | Signature or property | Description |
|---|---|---|
| tech | rsi(ret, periods) | RSI with signed losses and trading-status filtering |

## Behavior

- Factor methods are classmethods returning date-by-asset DataFrames unless
  otherwise stated. They read data through `quanta.flow`, configuration mappings
  through `settings('flow')` and `settings('factors')`, and pandas accessors
  `stats`, `gen`, `tools` and `f`. Many methods use `functools.lru_cache`; cached
  keys include the class and call arguments.
- `bench()` resolves `index_mapping` aliases, supports one-part index codes,
  two-part stock-group specifications and three-part `source-group-index`
  specifications. With weights it returns
  `sum(return * sqrt(weight)) / sum(weight)`; without weights it returns the
  row-wise mean. `weight` may be a configured field name or a DataFrame.
- CN6 factor defaults are period-based: beta/hsigma/dastd/historical_alpha use
  252, turnover factors use 21/63/252, seasonal uses 5/252/21, relative strength
  uses 252/11, and long variants use 1008. `neutral()` defaults to `size`,
  `non_size`, `beta` and `bm` and calls `df.stats.neutral(..., l2=1e-7)`.
- `summary()` returns nested generated objects whose fields are factor methods.
  `merge(key)` resolves a category/subgroup, skips `_group`, calls the remaining
  descriptors and passes them to `pd.f.merge`. The current `_group` helper builds
  a weighted table but has no return statement; summary aggregate entries that
  call it return None.
- US4 composite weights are fixed in the implementation: residual volatility
  0.74/0.16/0.10, earnings 0.21/0.11/0.68, growth 0.24/0.47 and leverage
  0.38/0.35/0.27. US4 `neutral()` defaults to `size`, `non_size`, `beta`, `bm`,
  `earnings` and `momentum`.
- `rsi()` expects a return DataFrame with `.f.tradestatus()`. It sums positive
  and non-positive returns separately, replaces a zero loss sum with NaN, fills
  missing ratios with zero before the RSI transform and applies the
  trading-status filter.
- The module contains no Numba kernels.

---

# API: 因子库 (faclib)

## 公共基类

| Owner | Signature or property | Description |
|---|---|---|
| faclib._base.main | bench(code, weight) | 解析指数, 股票组合或自定义基准并返回周期收益 |

## CN6 因子

| Owner | Signature or property | Description |
|---|---|---|
| barra.cn6 | bench(code, weight) | 调用共享基类获取基准收益 |
|  | size() | 对数市值 |
|  | non_size() | 市值三次方中性化后取对数并标准化 |
|  | bm() | 剔除市值影响的市净率倒数 |
|  | beta(periods, halflife, bench, portfolio_type) | 滚动市场回归斜率 |
|  | hsigma(periods, halflife, bench, portfolio_type) | 剔除市值和 Beta 暴露的残差均方根 |
|  | dastd(periods, halflife, portfolio_type) | 日收益偏差平方的加权均值, 未开方 |
|  | cmra(periods, portfolio_type) | 每隔 21 个交易日采样的累计收益极差 |
|  | month_turnover(periods, portfolio_type) | 月度换手因子 |
|  | quarter_turnover(periods, portfolio_type) | 季度换手因子, 折算至月度 |
|  | annual_turnover(periods, portfolio_type) | 年度换手因子, 折算至月度 |
|  | annual_weight_turnover(periods, portfolio_type) | 年度指数加权换手率 |
|  | short_term_reversal(periods, portfolio_type) | 加权短期对数收益 |
|  | seasonal(periods, window, future, portfolio_type) | 历史同期窗口平均收益 |
|  | industry_momentum(periods, industry_code, mv_rebalance) | 扣除个股自身贡献的行业动量 |
|  | relative_strength(periods, shift) | 平滑并滞后的加权收益 |
|  | historical_alpha(periods, halflife, bench, portfolio_type) | 滚动市场回归截距 |
|  | market_leverage() | (总市值 + 非流动负债) / 非流动负债 |
|  | book_leverage() | 市值倒数加上非流动负债相对缩放市值的比率 |
|  | debt_to_asset_ratio() | 资产负债率 |
|  | variation_in_sales(periods) | 营业收入变异 |
|  | variation_in_earnings(periods) | 净利润变异 |
|  | variation_in_cashflow(periods) | 净现金流变异 |
|  | accr_balancesheet() | 资产负债表应计项 / 总资产 |
|  | accr_cashflow() | 现金流量表应计项 / 总资产 |
|  | asset_turnover() | 近四季营业收入 / 总资产 |
|  | gross_profit() | 近四季营业收入减营业总成本后除以总资产 |
|  | gross_profit_margin() | 销售毛利率 |
|  | roa() | 总资产收益率 |
|  | asset_growth(periods) | 总资产归一化趋势斜率 |
|  | invest_growth(periods) | 投资现金流出归一化趋势斜率 |
|  | ep() | 滚动市盈率倒数 |
|  | cp() | 经营现金流收益率 |
|  | ex_ep() | 预期利润 / 总市值 |
|  | enterprise() | 息税前利润 / 企业价值 |
|  | long_relative_strength(periods, shift) | 长期相对强度 |
|  | long_historical_alpha(periods, shift) | 平滑并滞后的长期历史 Alpha |
|  | ep_growth(periods) | 市值调整后的净利润增长趋势 |
|  | op_growth(periods) | 市值调整后的营业收入增长趋势 |
|  | dp() | 近十二个月股息率 |
|  | summary() | 因子方法的嵌套目录, 不是计算结果 |
|  | neutral(df, factors_name) | 对指定风险暴露做截面回归后的残差 |
|  | merge(key) | 通过 `pd.f.merge` 合并子组因子 |

## US4 因子

| Owner | Signature or property | Description |
|---|---|---|
| barra.us4 | bench(code, weight) | 基准收益 |
|  | size() | 对数市值 |
|  | non_size() | 市值三次方中性化后取对数并标准化 |
|  | bm() | 剔除市值影响的市净率倒数 |
|  | beta(periods, halflife, bench, portfolio_type) | 滚动市场回归斜率 |
|  | momentum(long_periods, short_periods, halflife, bench, portfolio_type) | 滞后的超额加权对数收益动量 |
|  | resid_volatility(periods, portfolio_type, **kwargs) | 加权合成 DASTD, CMRA 和 HSIGMA |
|  | liquidity() | 月度, 季度和年度换手因子均值 |
|  | earnings() | 加权合成 CP, EP 和预期 EP |
|  | growth(periods) | 净利润与营业收入趋势合成 |
|  | leverage() | 加权合成市场, 资产负债和账面杠杆 |
|  | neutral(df, factors_name) | 对指定风险暴露做截面回归后的残差 |

## 技术指标

| Owner | Signature or property | Description |
|---|---|---|
| tech | rsi(ret, periods) | 保留亏损负号并按交易状态过滤的 RSI |

## 行为说明

- 因子方法为类方法, 除特别说明外返回日期 × 证券的 DataFrame. 它们通过
  `quanta.flow` 读取数据, 通过 `settings('flow')` 和 `settings('factors')` 读取
  映射, 并使用 pandas 的 `stats`, `gen`, `tools`, `f` 访问器. 很多方法使用
  `functools.lru_cache`, 缓存键包含类与调用参数.
- `bench()` 解析 `index_mapping` 别名, 支持单段指数代码, 两段股票组合规格和
  三段 `source-group-index` 规格. 有权重时返回
  `sum(return * sqrt(weight)) / sum(weight)`; 无权时返回按行均值. `weight`
  可以是配置字段名或 DataFrame.
- CN6 的因子默认值以周期为主: beta/hsigma/dastd/historical_alpha 使用 252,
  换手因子使用 21/63/252, seasonal 使用 5/252/21, relative_strength 使用
  252/11, 长期版本使用 1008. `neutral()` 默认使用 `size`, `non_size`, `beta`,
  `bm`, 并调用 `df.stats.neutral(..., l2=1e-7)`.
- `summary()` 返回生成的嵌套对象, 字段是因子方法. `merge(key)` 解析类别/子组,
  跳过 `_group`, 调用剩余因子并传给 `pd.f.merge`. 当前 `_group` 会构造加权表但
  没有 return 语句, 因此调用它的 summary 聚合入口返回 None.
- US4 复合权重固定在实现中: 残差波动率 0.74/0.16/0.10, 盈利
  0.21/0.11/0.68, 成长 0.24/0.47, 杠杆 0.38/0.35/0.27. US4 `neutral()` 默认
  使用 `size`, `non_size`, `beta`, `bm`, `earnings`, `momentum`.
- `rsi()` 需要带 `.f.tradestatus()` 的收益表. 它分别汇总正收益和非正收益,
  将零亏损和置为 NaN, 计算 RSI 前把缺失比值填零, 再应用交易状态过滤.
- 模块不包含 Numba 内核.
