# Sample/Demo: Strategies (strategies)

These examples show the strategy workflow structure. Factor and account data
come from the project's configured `flow` and trade services, so the operational
calls are marked with their prerequisites.

## 1. Import the base class

```python
from quanta.strategies import meta as StrategyBase
```

`quanta.strategies.meta` is the base class alias. Importing `main` from
`quanta.strategies.meta` selects the submodule, not the class.

## 2. Override the factor hook

```python
import pandas as pd
from quanta.strategies import meta as StrategyBase

class MyStrategy(StrategyBase):
    @classmethod
    def factor(cls) -> pd.DataFrame:
        # Return a date-by-code factor panel from the project data source.
        return factor_panel
```

The default `factor()` calls `faclib.barra.us4.bm()`. A subclass normally
overrides this method while inheriting the workflow hooks.

## 3. Run the trading workflow

```python
strategy = MyStrategy(account_obj)

pool = strategy.pool()
ranks = strategy.ranker()
sells = strategy.ensell(high_limit=True)
holds = strategy.hold()
buys = strategy.enbuy(high_limit=True, low_limit=True)
orders = strategy.rebalance(min_change=0.5, extra_cash=0.0)
signal = strategy.signal()
strategy.write()
```

`account_obj` must provide `settle()`, `pipeline.write`, `__order_path__`,
`_portfolio_count` and `_portfolio_range`. `rebalance()` defaults to `hold()` and
`enbuy()`; the `ensell` argument is accepted but unused.

## 4. Rebalance output and cache

```python
columns = ["settle", "hope", "signal", "filter", "ranker"]
assert list(orders.columns) == columns
```

`rebalance()` and `pool()` use the FIFO utility cache. Their arguments must be
hashable; do not pass a pandas Series as `hold`, `ensell`, `enbuy` or `weight`.
Cache entries are not invalidated by account or factor state changes.

---

# 示例: 策略 (strategies)

这些示例展示策略工作流结构. 因子和账户数据来自项目配置的 `flow` 与交易服务,
因此运行调用标明了前提条件.

## 1. 导入基础类

```python
from quanta.strategies import meta as StrategyBase
```

`quanta.strategies.meta` 是基础类别名. 从 `quanta.strategies.meta` 导入
`main` 得到的是子模块, 不是类.

## 2. 覆写因子钩子

```python
import pandas as pd
from quanta.strategies import meta as StrategyBase

class MyStrategy(StrategyBase):
    @classmethod
    def factor(cls) -> pd.DataFrame:
        # 返回项目数据源的日期 × 代码因子面板.
        return factor_panel
```

默认 `factor()` 调用 `faclib.barra.us4.bm()`. 子类通常覆写该方法, 其余流程钩子
继承基类.

## 3. 运行交易流程

```python
strategy = MyStrategy(account_obj)

pool = strategy.pool()
ranks = strategy.ranker()
sells = strategy.ensell(high_limit=True)
holds = strategy.hold()
buys = strategy.enbuy(high_limit=True, low_limit=True)
orders = strategy.rebalance(min_change=0.5, extra_cash=0.0)
signal = strategy.signal()
strategy.write()
```

`account_obj` 必须提供 `settle()`, `pipeline.write`, `__order_path__`,
`_portfolio_count`, `_portfolio_range`. `rebalance()` 默认使用 `hold()` 和
`enbuy()`; `ensell` 参数仅为接口兼容保留.

## 4. 再平衡输出与缓存

```python
columns = ["settle", "hope", "signal", "filter", "ranker"]
assert list(orders.columns) == columns
```

`rebalance()` 与 `pool()` 使用 FIFO 工具缓存. 参数必须可哈希; 不要把 pandas
Series 作为 hold, ensell, enbuy 或 weight 传入. 账户或因子状态变化不会使缓存
失效.
