# Factor Library (faclib)

Summary
-------
    `faclib` provides Barra CN6 and US4 style factors and technical
    indicators. Both models share benchmark returns and base descriptors.

Module Structure
----------------

```text
faclib/
├── __init__.py            # Export barra and tech
├── _base/                 # Shared utilities
│   ├── __init__.py        # Export main
│   └── main.py            # Benchmark returns and field mappings
├── barra/                 # Barra style factors
│   ├── __init__.py        # Export cn6 and us4
│   ├── _base.py           # Shared descriptor calculations
│   ├── cn6.py             # CN6 descriptors and factor groups
│   ├── us4.py             # US4 composite factors
│   ├── guide_base.md      # Descriptor guide
│   └── guide_us4.md       # US4 guide
└── tech/                  # Technical indicators
    ├── __init__.py        # Export rsi
    └── main.py            # Relative strength index
```

Public API
----------

```text
# quanta.faclib

# _base/main.py
_base.main      bench(code, weight)                            Index or portfolio returns

# barra/cn6.py
barra.cn6       bench(code, weight)                            Index or portfolio returns

# barra/_base.py -> barra/cn6.py
barra.cn6       size()                                         Log market capitalization
                non_size()                                     Standardized log residual of size cubed
                bm()                                           Size-neutral inverse PB
                beta(periods, halflife, bench,                 Rolling market regression slope
                    portfolio_type)
                hsigma(periods, halflife, bench,               Size- and beta-neutral residual RMS
                    portfolio_type)
                dastd(periods, halflife, portfolio_type)       Weighted squared deviations, no square root
                cmra(periods, portfolio_type)                  Range sampled every 21 trading days
                month_turnover(periods, portfolio_type)        Monthly turnover
                quarter_turnover(periods, portfolio_type)      Quarterly turnover on a monthly basis
                annual_turnover(periods, portfolio_type)       Annual turnover on a monthly basis
                annual_weight_turnover(periods,                Exponentially weighted turnover
                    portfolio_type)
                short_term_reversal(periods, portfolio_type)   Weighted short-term log returns
                seasonal(periods, window, future,              Mean returns for past seasonal windows
                    portfolio_type)
                industry_momentum(periods, industry_code,      Industry momentum excluding own contribution
                    mv_rebalance)
                relative_strength(periods, shift)              Smoothed and lagged weighted returns
                historical_alpha(periods, halflife, bench,     Rolling market regression intercept
                    portfolio_type)
                market_leverage()                              Market cap plus noncurrent debt, divided by debt
                book_leverage()                                Inverse val_mv plus debt over scaled market cap
                debt_to_asset_ratio()                          Total liabilities over total assets
                variation_in_sales(periods)                    Sales variability
                variation_in_earnings(periods)                 Net profit variability
                variation_in_cashflow(periods)                 Net cash flow variability
                accr_balancesheet()                            Balance sheet accruals over assets
                accr_cashflow()                                Cash flow accruals over assets
                asset_turnover()                               Trailing revenue over total assets
                gross_profit()                                 Revenue less total operating cost over assets
                gross_profit_margin()                          Gross margin
                roa()                                          Return on assets
                asset_growth(periods)                          Normalized total asset slope
                invest_growth(periods)                         Normalized investment outflow slope
                ep()                                           Inverse trailing PE
                cp()                                           Operating cash flow yield
                ex_ep()                                        Expected profit over market cap
                enterprise()                                   EBIT over enterprise value
                long_relative_strength(periods, shift)         Long-term relative strength
                long_historical_alpha(periods, shift)          Smoothed and lagged historical alpha
                ep_growth(periods)                             Trend in market-cap-scaled profit growth
                op_growth(periods)                             Trend in market-cap-scaled revenue growth
                dp()                                           Trailing dividend yield

# barra/cn6.py
barra.cn6       summary()                                      Factor methods by category and subgroup
                neutral(df, factors_name)                      Cross-sectional regression residuals
                merge(key)                                     Merge a subgroup, e.g. volatility.beta

# barra/us4.py
barra.us4       bench(code, weight)                            Index or portfolio returns
                size()                                         Log market capitalization
                non_size()                                     Standardized log residual of size cubed
                bm()                                           Size-neutral inverse PB
                beta(periods, halflife, bench,                 Rolling market regression slope
                    portfolio_type)
                momentum(long_periods, short_periods,          Lagged excess log return momentum
                    halflife, bench, portfolio_type)
                resid_volatility(periods, portfolio_type,      Weighted DASTD, CMRA and HSIGMA
                    **kwargs)
                liquidity()                                    Mean of three turnover factors
                earnings()                                     Weighted CP, EP and expected EP
                growth(periods)                                Profit and revenue trends
                leverage()                                     Weighted combination of three leverage ratios
                neutral(df, factors_name)                      Cross-sectional regression residuals

# tech/main.py
tech            rsi(ret, periods)                              RSI with signed losses and trading filters
```

---

# 因子库 (faclib)

概要
----
    `faclib` 提供 Barra CN6 和 US4 风格因子以及技术指标. 两个模型共用
    基准收益与基础因子计算方法.

模块结构
--------

```text
faclib/
├── __init__.py            # 导出 barra 和 tech
├── _base/                 # 通用工具
│   ├── __init__.py        # 导出 main
│   └── main.py            # 基准收益与字段映射
├── barra/                 # Barra 风格因子
│   ├── __init__.py        # 导出 cn6 和 us4
│   ├── _base.py           # 基础因子计算
│   ├── cn6.py             # CN6 单项因子与分组
│   ├── us4.py             # US4 复合因子
│   ├── guide_base.md      # 基础因子说明
│   └── guide_us4.md       # US4 因子说明
└── tech/                  # 技术指标
    ├── __init__.py        # 导出 rsi
    └── main.py            # 相对强弱指标
```

公开接口
--------

```text
# quanta.faclib

# _base/main.py
_base.main      bench(code, weight)                            指数或组合基准收益率

# barra/cn6.py
barra.cn6       bench(code, weight)                            指数或组合基准收益率

# barra/_base.py -> barra/cn6.py
barra.cn6       size()                                         对数总市值
                non_size()                                     市值三次方中性化后取对数并标准化
                bm()                                           剔除市值影响的市净率倒数
                beta(periods, halflife, bench,                 滚动市场回归斜率
                    portfolio_type)
                hsigma(periods, halflife, bench,               剔除市值和 Beta 暴露的残差均方根
                    portfolio_type)
                dastd(periods, halflife, portfolio_type)       日收益偏差平方的加权均值, 未开方
                cmra(periods, portfolio_type)                  每隔 21 个交易日采样的累计收益极差
                month_turnover(periods, portfolio_type)        月度换手因子
                quarter_turnover(periods, portfolio_type)      季度换手因子, 折算至月度
                annual_turnover(periods, portfolio_type)       年度换手因子, 折算至月度
                annual_weight_turnover(periods,                年度指数加权换手率
                    portfolio_type)
                short_term_reversal(periods, portfolio_type)   短期反转, 加权对数收益
                seasonal(periods, window, future,              历史同期窗口平均收益
                    portfolio_type)
                industry_momentum(periods, industry_code,      扣除个股自身贡献的行业动量
                    mv_rebalance)
                relative_strength(periods, shift)              平滑并滞后的加权收益
                historical_alpha(periods, halflife, bench,     滚动市场回归截距
                    portfolio_type)
                market_leverage()                              (总市值 + 非流动负债) / 非流动负债
                book_leverage()                                1 / val_mv + 非流动负债 / (val_mv * 1e8)
                debt_to_asset_ratio()                          资产负债率
                variation_in_sales(periods)                    营业收入变异程度
                variation_in_earnings(periods)                 净利润变异程度
                variation_in_cashflow(periods)                 净现金流变异程度
                accr_balancesheet()                            资产负债表应计项 / 总资产
                accr_cashflow()                                现金流量表应计项 / 总资产
                asset_turnover()                               近四季营业收入 / 总资产
                gross_profit()                                 (近四季营业收入 - 营业总成本) / 总资产
                gross_profit_margin()                          销售毛利率
                roa()                                          总资产收益率
                asset_growth(periods)                          总资产归一化趋势斜率
                invest_growth(periods)                         投资现金流出归一化趋势斜率
                ep()                                           滚动市盈率倒数
                cp()                                           经营现金流收益率
                ex_ep()                                        预期利润 / 总市值
                enterprise()                                   息税前利润 / 企业价值
                long_relative_strength(periods, shift)         长期相对强度
                long_historical_alpha(periods, shift)          平滑并滞后的长期历史 Alpha
                ep_growth(periods)                             市值调整后的净利润增长趋势
                op_growth(periods)                             市值调整后的营业收入增长趋势
                dp()                                           近十二个月股息率

# barra/cn6.py
barra.cn6       summary()                                      按大类和子组组织的因子方法
                neutral(df, factors_name)                      剔除指定风险暴露后的截面残差
                merge(key)                                     按两级键合成子组, 如 volatility.beta

# barra/us4.py
barra.us4       bench(code, weight)                            指数或组合基准收益率
                size()                                         对数总市值
                non_size()                                     市值三次方中性化后取对数并标准化
                bm()                                           剔除市值影响的市净率倒数
                beta(periods, halflife, bench,                 滚动市场回归斜率
                    portfolio_type)
                momentum(long_periods, short_periods,          滞后的超额对数收益动量
                    halflife, bench, portfolio_type)
                resid_volatility(periods, portfolio_type,      加权合成 DASTD, CMRA 和 HSIGMA
                    **kwargs)
                liquidity()                                    月度, 季度和年度换手因子均值
                earnings()                                     加权合成 CP, EP 和预期 EP
                growth(periods)                                单季净利润与营业收入趋势
                leverage()                                     加权合成三项杠杆指标
                neutral(df, factors_name)                      剔除指定风险暴露后的截面残差

# tech/main.py
tech            rsi(ret, periods)                              保留亏损负号并过滤交易状态的 RSI
```
