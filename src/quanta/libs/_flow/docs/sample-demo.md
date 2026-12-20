# Sample/Demo: Research Flow Layer (flow)

These examples require the project's configured local data and database. They
show the shape of the reader, factor, financial and backtest workflows.

## 1. Read market data and filter the universe

```python
from quanta import flow

close = flow.astock("close", end="2024-01-05")
returns = flow.astock("ret", end="2024-01-05")
filtered_close = close.f.filtered(listing_limit=126)
```

`flow.astock` maps the field to its source table(s). DataFrame.f.filtered applies
the listing-age mask and, for A-shares, the default ST and trading-status checks.

## 2. Replay point-in-time financial disclosures

```python
profit = flow.astock.finance(
    "income-net_profit",
    quarter_adj=3,
    quarter_diff=1,
    periods=4,
)
latest = profit.lag(0)
panel = profit.to_frame()
```

Each disclosure becomes visible on the first trading day after its announcement
date. `periods` counts calendar quarters and retains missing quarters.

## 3. Factor analysis and grouped returns

```python
ic = close.f.ic(shift=1)
ir = close.f.ir()
portfolio_returns = close.f.port(ret=returns, rule=10)
correlation = close.f.corr()
```

`ic()` computes cross-sectional factor-return correlation; `port()` delegates
group return calculation to the `gen.portfolio` pipeline after applying flow
filters. The `start_date` argument defaults to `'2017'` in the accessor.

## 4. Backtests and position objects

```python
import pandas as pd

bt = close.f.test(shift=1)
chain = close.f.chain(cash=10000, trade_cost=True)
equity = chain.settle
```

`test()` applies high/low limit constraints to target weights. `Chain` turns a
target-weight panel into a sequence of `Unit` objects with settlement equity,
returns and turnover.

```python
unit = pd.f.unit(target=target_weights, cash=10000)
next_unit = unit(new_target)
```

`pd.f.Series`, `pd.f.DataFrame`, `pd.f.unit` and `pd.f.chain` are the static
entry points for the position-accounting layer.

---

# 示例: 研究流层 (flow)

这些示例需要项目配置的本地数据和数据库. 它们展示读取器, 因子, 财报和回测流程的
结构.

## 1. 读取行情并过滤股票池

```python
from quanta import flow

close = flow.astock("close", end="2024-01-05")
returns = flow.astock("ret", end="2024-01-05")
filtered_close = close.f.filtered(listing_limit=126)
```

`flow.astock` 把字段映射到来源表. DataFrame.f.filtered 应用上市时长掩码; 对
A 股还默认应用 ST 和交易状态检查.

## 2. 按公告时点回放财报

```python
profit = flow.astock.finance(
    "income-net_profit",
    quarter_adj=3,
    quarter_diff=1,
    periods=4,
)
latest = profit.lag(0)
panel = profit.to_frame()
```

每条公告在公告日之后的第一个交易日生效. `periods` 按自然季度计数, 缺失季度保留
位置.

## 3. 因子分析与分组收益

```python
ic = close.f.ic(shift=1)
ir = close.f.ir()
portfolio_returns = close.f.port(ret=returns, rule=10)
correlation = close.f.corr()
```

`ic()` 计算截面因子与收益相关性; `port()` 在应用 flow 过滤后委托
`gen.portfolio` 计算分组收益. 访问器的 `start_date` 默认为 `'2017'`.

## 4. 回测与持仓对象

```python
import pandas as pd

bt = close.f.test(shift=1)
chain = close.f.chain(cash=10000, trade_cost=True)
equity = chain.settle
```

`test()` 对目标权重应用涨跌停约束. `Chain` 把目标权重面板转换为 `Unit` 序列,
提供结算权益, 收益和换手率.

```python
unit = pd.f.unit(target=target_weights, cash=10000)
next_unit = unit(new_target)
```

`pd.f.Series`, `pd.f.DataFrame`, `pd.f.unit` 和 `pd.f.chain` 是持仓核算层的静态
入口.
