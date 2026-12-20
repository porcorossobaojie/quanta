# Sample/Demo: Factor Library (faclib)

Factor calculations require the configured local data accessors. The summary
catalog can be inspected without evaluating a factor; the operational examples
below require the project data environment.

## 1. Navigate the CN6 factor catalog

```python
from quanta import faclib

summary = faclib.barra.cn6.summary()
assert callable(summary.size.size.size)
assert callable(summary.volatility.beta.beta)
assert callable(summary.liquidity.liquidity.month_turnover)
assert callable(summary.volatility.residual_volatility._group)
```

`summary()` returns a nested catalog of methods, not calculated factor values.
Calling a method such as `summary.volatility.beta.beta()` evaluates it.

## 2. Compute CN6 descriptors

```python
cn6 = faclib.barra.cn6

market = cn6.bench("full")
size = cn6.size()
beta = cn6.beta(periods=252, halflife=63, bench="full")
volatility = cn6.hsigma(periods=252, bench="full")
momentum = cn6.relative_strength(periods=252, shift=11)
```

These calls read data through `quanta.flow` and return date-by-asset DataFrames,
except `bench()` which returns a benchmark return Series.

## 3. Neutralize and merge CN6 factors

```python
factor = cn6.size()
adjusted = cn6.neutral(
    factor,
    factors_name=["size", "non_size", "beta", "bm"],
)
residual_score = cn6.merge("volatility.residual_volatility")
```

`neutral()` calls `df.stats.neutral(..., l2=1e-7)` over the requested factor
panels. `merge()` uses the summary subgroup and combines the descriptor panels
through `pd.f.merge`; the `_group` entry is excluded.

## 4. US4 composites

```python
us4 = faclib.barra.us4

vol = us4.resid_volatility(periods=252)
earn = us4.earnings()
growth = us4.growth(periods=20)
lev = us4.leverage()
```

The composites apply fixed weights to base descriptors: residual volatility
0.74/0.16/0.10, earnings 0.21/0.11/0.68, growth 0.24/0.47 and leverage
0.38/0.35/0.27.

## 5. Technical RSI

```python
from quanta import flow

returns = flow.astock(flow.config.returns)
rsi = faclib.tech.rsi(returns, periods=14)
```

`rsi()` requires a return frame supporting `.f.tradestatus()`. It sums positive
and non-positive returns separately, fills missing ratios with zero and applies
the trading-status filter.

---

# 示例: 因子库 (faclib)

因子计算依赖已配置的本地数据访问器. 摘要目录可以在不计算因子的情况下检查;
下面的运行示例需要项目数据环境.

## 1. 浏览 CN6 因子目录

```python
from quanta import faclib

summary = faclib.barra.cn6.summary()
assert callable(summary.size.size.size)
assert callable(summary.volatility.beta.beta)
assert callable(summary.liquidity.liquidity.month_turnover)
assert callable(summary.volatility.residual_volatility._group)
```

`summary()` 返回嵌套的方法目录, 不是因子计算结果. 调用
`summary.volatility.beta.beta()` 才会计算 Beta.

## 2. 计算 CN6 描述因子

```python
cn6 = faclib.barra.cn6

market = cn6.bench("full")
size = cn6.size()
beta = cn6.beta(periods=252, halflife=63, bench="full")
volatility = cn6.hsigma(periods=252, bench="full")
momentum = cn6.relative_strength(periods=252, shift=11)
```

这些调用通过 `quanta.flow` 读取数据, 返回日期 × 证券 DataFrame; `bench()`
返回基准收益 Series.

## 3. CN6 中性化与合并

```python
factor = cn6.size()
adjusted = cn6.neutral(
    factor,
    factors_name=["size", "non_size", "beta", "bm"],
)
residual_score = cn6.merge("volatility.residual_volatility")
```

`neutral()` 对指定因子面板调用 `df.stats.neutral(..., l2=1e-7)`. `merge()`
使用 summary 子组并通过 `pd.f.merge` 合并因子面板, 排除 `_group` 入口.

## 4. US4 复合因子

```python
us4 = faclib.barra.us4

vol = us4.resid_volatility(periods=252)
earn = us4.earnings()
growth = us4.growth(periods=20)
lev = us4.leverage()
```

复合因子使用固定权重: 残差波动率 0.74/0.16/0.10, 盈利
0.21/0.11/0.68, 成长 0.24/0.47, 杠杆 0.38/0.35/0.27.

## 5. 技术指标 RSI

```python
from quanta import flow

returns = flow.astock(flow.config.returns)
rsi = faclib.tech.rsi(returns, periods=14)
```

`rsi()` 需要支持 `.f.tradestatus()` 的收益表. 它分别汇总正收益和非正收益,
把缺失比值填零, 再应用交易状态过滤.
