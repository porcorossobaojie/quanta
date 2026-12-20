# Summary: Strategies (strategies)

`strategies` provides the base strategy class `main`, exported as
`quanta.strategies.meta`. A strategy turns a factor panel into a tradable pool,
ranks it, combines it with account holdings, computes target shares, filters a
trade signal and writes orders.

Workflow stages:
- `factor()`: default `faclib.barra.us4.bm()`; subclasses normally override it.
- `pool()` and `ranker()`: filter the last factor row and rank the pool.
- `settle()`, `ensell()`, `hold()`, `enbuy()`: combine ranked pool and account.
- `rebalance()`: compute target shares, signal, filter and ranker columns.
- `signal()` and `write()`: wrap the filter and write orders.

Design points:
- The base class is intended to be extended by overriding `factor()`; the other
  methods are workflow hooks.
- `pool()` and `rebalance()` use `quanta.libs.utils.lru_cache(maxsize=4)`, which
  is FIFO and does not invalidate on account or factor changes.
- `rebalance()` hashes its arguments; passing pandas Series for hold, ensell,
  enbuy or weight raises TypeError.
- The module uses flow, faclib and account accessors; it contains no Numba
  kernels.

---

# 概要: 策略 (strategies)

`strategies` 提供基础策略类 `main`, 以 `quanta.strategies.meta` 导出. 策略把
因子面板转换为可交易池, 排名, 与账户持仓合并, 计算目标股数, 过滤交易信号并写入
订单.

流程阶段:
- `factor()`: 默认 `faclib.barra.us4.bm()`; 子类通常覆写它.
- `pool()` 与 `ranker()`: 过滤因子最后一行并对池排名.
- `settle()`, `ensell()`, `hold()`, `enbuy()`: 组合排名池与账户持仓.
- `rebalance()`: 计算目标股数, signal, filter 和 ranker 列.
- `signal()` 与 `write()`: 包装过滤结果并写入订单.

设计要点:
- 基类通过覆写 `factor()` 扩展; 其他方法是流程钩子.
- `pool()` 与 `rebalance()` 使用 `quanta.libs.utils.lru_cache(maxsize=4)`;
  该缓存是 FIFO, 账户或因子状态变化不会使其失效.
- `rebalance()` 参数必须可哈希; 为 hold, ensell, enbuy 或 weight 传入 pandas
  Series 会抛出 TypeError.
- 模块使用 flow, faclib 和 account 访问器, 不包含 Numba 内核.
