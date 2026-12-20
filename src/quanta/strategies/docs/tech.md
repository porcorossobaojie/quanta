# Tech: Strategies (strategies)

## Architecture

`strategies` contains one base strategy class and one package alias:

```
strategies/
├── __init__.py       # exports meta (the base class)
└── meta/
    ├── __init__.py   # package marker
    └── main.py       # factor, pool, ranking, account decisions and orders
```

`strategies/__init__.py` is:

```python
from .meta.main import main as meta
```

Therefore `from quanta.strategies import meta as StrategyBase` yields the class,
while `from quanta.strategies.meta import main` resolves the main submodule.
The class is designed for subclassing; the default factor source is
`faclib.barra.us4.bm()`.

The workflow call graph is:

```
MyStrategy.factor()          # classmethod hook, usually overridden
  -> factor().f.filtered()
  -> pool(index_members)     # last row, dropna, sort_index
  -> ranker(lst, index_members)

account.settle() -> settle() -> ensell() / hold()
ranker() -> ensell() / enbuy()

rebalance(hold, ensell, enbuy, min_change, extra_cash, weight)
  -> portfolio.share(settle.total_assets() + extra_cash).unadj().round(-2)
  -> settle / hope / signal / filter / ranker columns

signal() -> write() -> account.pipeline.write(df=..., path=...)
```

The implementation uses flow/factor/account accessors and has no Numba kernels.

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Factor hook | `factor` | Return the date-by-code factor source | DataFrame |
| Pool | `pool` | Take the filtered last factor row, restrict and sort | Series |
| Ranking | `ranker` | Rank pool descending; optionally restrict to names | Series |
| Account settlement | `settle` | Keep strictly positive account holdings | Series |
| Sale selection | `ensell` | Select pool holdings ranked beyond tolerance | Series |
| Holding | `hold` | Remove sale-selected names from settlement | Series |
| Buy selection | `enbuy` | Rank non-held names and cap at available slots | Series |
| Rebalance | `rebalance` | Compute target shares, signals and filters | DataFrame |
| Signal | `signal` | Add settlement-date and share metadata | Series |
| Write | `write` | Send order frame to account pipeline | None |
| Cache | utility `lru_cache` | Cache `pool` and `rebalance` calls | FIFO cache entries |

## Pool and ranking

`factor()` is a classmethod. The default delegates to the US4 Barra base:

```python
@classmethod
def factor(cls) -> pd.DataFrame:
    return faclib.barra.us4.bm()
```

`pool` uses `self.factor().f.filtered()`, optionally applies an index accessor,
then takes the last row:

```python
x = self.factor().f.filtered()
if index_members is not None:
    x = x.f.index_members(index_members)
x = x.iloc[-1].dropna().sort_index()
x = pd.f.Series(x)
return x
```

The result is a code-indexed Series of factor values. `ranker` ranks the pool in
descending value order so that the highest value receives rank 1:

```python
x = self.pool(index_members).rank(ascending=False)
if lst is not None:
    lst = [i for i in lst if i in x.index]
    x = x.loc[lst]
return x
```

`lst` restricts output and ordering; names absent from the pool are dropped.

## Account, sales and holdings

`settle()` converts account positions to positive shares:

```python
x = self.account.settle()
x = x[x > 0]
return x
```

`ensell` considers only positive holdings present in the full ranked pool:

```python
x = self.settle()
lst = x[x.index.isin(self.ranker().index)]
sells = lst[
    self.ranker(lst=lst.index)
    > (self.account._portfolio_count + self.account._portfolio_range)
]
```

The rank threshold is strictly greater than count plus range. With
`high_limit=True`, the sale set also requires falsy trading status and a close
below the high limit:

```python
sells = sells[
    ~sells.f.info(flow.config.tradestatus).astype('bool')
    & (sells.f.info(flow.config.close) < sells.f.info(flow.config.high_limit))
]
```

Assets outside the pool are never returned. `hold` subtracts the sale set from
settlement:

```python
x = self.settle()
x = x[x.index.difference(self.ensell().index)]
return x
```

## Buy candidates

`enbuy` ranks the pool best-first, applies optional limit filters, removes held
names and takes at most the remaining portfolio slots:

```python
rank = self.ranker().sort_values()
if high_limit:
    rank = rank[
        ~rank.f.info(flow.config.tradestatus).astype('bool')
        & (rank.f.info(flow.config.close) < rank.f.info(flow.config.high_limit))
    ]
if low_limit:
    rank = rank[
        ~rank.f.info(flow.config.tradestatus).astype('bool')
        & (rank.f.info(flow.config.close) > rank.f.info(flow.config.low_limit))
    ]
rank = rank[rank.index.difference(self.hold().index)].nsmallest(
    self.account._portfolio_count - self.hold().shape[0]
)
return rank
```

`index_member` is accepted for interface compatibility but is not used to filter
the current implementation.

## Rebalance and target shares

`rebalance` fills omitted hold/buy inputs from the corresponding hooks:

```python
hold = self.hold() if hold is None else hold
enbuy = self.enbuy() if enbuy is None else enbuy
portfolio_index = hold.index.union(enbuy.index)
```

The `ensell` argument is accepted but is not used. Equal membership weights are
created when `weight` is absent:

```python
if weight is None:
    portfolio = pd.f.Series(
        1.0, pd.CategoricalIndex(portfolio_index),
        name=hold.name, state='settle',
    )
else:
    weight = weight.reindex(portfolio_index)
    if weight.isna().any():
        raise ValueError(...)
    portfolio = pd.f.Series(weight, state='settle')
```

Target weights are converted to shares using settlement assets plus extra cash
and rounded to the nearest 100:

```python
portfolio = portfolio.share(
    self.settle().total_assets() + extra_cash
).unadj().round(-2)
```

The rebalance frame concatenates settlement and target holdings, computes the
share difference and filters by relative change:

```python
df = pd.concat({'settle': self.settle(), 'hope': portfolio}, axis=1)
df['signal'] = df['hope'].fillna(0) - df['settle'].fillna(0)
df['filter'] = df['signal'][
    (df['signal'] / df['settle'].fillna(1)).abs() > min_change
]
df['ranker'] = self.ranker(df.index)
return df
```

`filter` is NaN below `min_change`; the new-buy denominator is 1 share.
`ranker` is full-pool ranking restricted to the result index, with NaN outside
the pool.

## Signal and order writing

`signal` extracts the filter and attaches metadata:

```python
x = self.rebalance()['filter']
x = pd.f.Series(
    x, name=self.settle().name, unit='share', is_adj=False
)
return x
```

`write` strips a suffix after the first dot from each code and sends a reset frame
to the account pipeline:

```python
df = self.signal()
df.index = [i.split('.')[0] for i in df.index]
self.account.pipeline.write(
    df=df.to_frame().reset_index(),
    path=str(self.account.__order_path__ / str(df.name.date())),
)
```

No rows are dropped from `filter`; NaN filter rows remain in the written frame.

## Caching

`pool` and `rebalance` use `quanta.libs.utils.lru_cache(maxsize=4)`, a FIFO cache
from the utility layer, not `functools.lru_cache`. The key includes `self`,
positional arguments and sorted keyword items, and hits do not refresh entry
order.

Consequences:

- Account or factor state changes do not invalidate cached results.
- Passing a pandas Series for `hold`, `ensell`, `enbuy` or `weight` raises
  TypeError because the arguments must be hashable.
- Different calls with the same hashable arguments can return the earlier result.

## Invariants

- The workflow reads factor data through `factor().f.filtered()` and account
  data through the required account object.
- `pool` starts from the last filtered factor row, drops NaN and sorts by code.
  `ranker` uses descending factor rank with highest value as rank 1.
- Sales require a positive holding present in the pool and rank strictly above
  count plus range. Optional limit filters also require falsy trading status.
- `enbuy` returns non-held pool names capped by available portfolio slots;
  `index_member` is unused.
- `rebalance` defaults to hold/enbuy, converts equal or supplied weights to
  shares rounded to 100, and emits settle/hope/signal/filter/ranker columns. The
  ensell argument is unused.
- `signal` adds settlement date and share metadata; `write` strips suffixes and
  preserves NaN filter rows. `pool` and `rebalance` FIFO cache state is not
  invalidated automatically.
- No Numba kernels exist in this module.

## Source map

| Component | Source |
|---|---|
| Package alias | [__init__.py](../__init__.py#L1) |
| Base class | [meta/main.py](../meta/main.py#L17-L307) |
| Factor, pool and ranker | [meta/main.py](../meta/main.py#L29-L68) |
| Account, sales and holdings | [meta/main.py](../meta/main.py#L70-L127) |
| Buy selection | [meta/main.py](../meta/main.py#L129-L193) |
| Rebalance | [meta/main.py](../meta/main.py#L195-L292) |
| Signal and write | [meta/main.py](../meta/main.py#L294-L307) |

---

# 技术说明: 策略 (strategies)

## 架构

`strategies` 包含一个基础策略类和一个包级别名:

```
strategies/
├── __init__.py       # 导出 meta (基础类)
└── meta/
    ├── __init__.py   # 包初始化文件
    └── main.py       # 因子, 股票池, 排名, 账户决策与订单
```

`strategies/__init__.py` 为:

```python
from .meta.main import main as meta
```

因此 `from quanta.strategies import meta as StrategyBase` 得到类, 而
`from quanta.strategies.meta import main` 解析到 main 子模块. 该类供子类继承,
默认因子源为 `faclib.barra.us4.bm()`.

工作流调用图:

```
MyStrategy.factor()          # 类方法钩子, 通常被覆写
  -> factor().f.filtered()
  -> pool(index_members)     # 最后一行, dropna, sort_index
  -> ranker(lst, index_members)

account.settle() -> settle() -> ensell() / hold()
ranker() -> ensell() / enbuy()

rebalance(hold, ensell, enbuy, min_change, extra_cash, weight)
  -> portfolio.share(settle.total_assets() + extra_cash).unadj().round(-2)
  -> settle / hope / signal / filter / ranker 列

signal() -> write() -> account.pipeline.write(df=..., path=...)
```

实现使用 flow/factor/account 访问器, 不包含 Numba 内核.

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 因子钩子 | `factor` | 返回日期 × 代码因子源 | DataFrame |
| 股票池 | `pool` | 取过滤后的因子最后一行, 限制并排序 | Series |
| 排名 | `ranker` | 对池降序排名, 可限制名称 | Series |
| 账户结算 | `settle` | 保留严格正持仓 | Series |
| 卖出选择 | `ensell` | 选择排名超过容差的池内持仓 | Series |
| 持有 | `hold` | 从结算中移除卖出名称 | Series |
| 买入选择 | `enbuy` | 排名未持有名称并限制数量 | Series |
| 再平衡 | `rebalance` | 计算目标股数, 信号和过滤 | DataFrame |
| 信号 | `signal` | 添加结算日期和股数元数据 | Series |
| 写入 | `write` | 把订单框架发送到账户管道 | None |
| 缓存 | 工具层 `lru_cache` | 缓存 `pool` 与 `rebalance` 调用 | FIFO 缓存项 |

## 股票池与排名

`factor()` 是类方法, 默认委托 US4 Barra 基础:

```python
@classmethod
def factor(cls) -> pd.DataFrame:
    return faclib.barra.us4.bm()
```

`pool` 使用 `self.factor().f.filtered()`, 可选应用指数访问器, 再取最后一行:

```python
x = self.factor().f.filtered()
if index_members is not None:
    x = x.f.index_members(index_members)
x = x.iloc[-1].dropna().sort_index()
x = pd.f.Series(x)
return x
```

结果是按代码索引的因子值 Series. `ranker` 按因子值降序排名, 最大值排名 1:

```python
x = self.pool(index_members).rank(ascending=False)
if lst is not None:
    lst = [i for i in lst if i in x.index]
    x = x.loc[lst]
return x
```

`lst` 限制输出和顺序; 不在池中的名称被丢弃.

## 账户, 卖出与持有

`settle()` 将账户持仓转成正股数:

```python
x = self.account.settle()
x = x[x > 0]
return x
```

`ensell` 只考虑排名池中的正持仓:

```python
x = self.settle()
lst = x[x.index.isin(self.ranker().index)]
sells = lst[
    self.ranker(lst=lst.index)
    > (self.account._portfolio_count + self.account._portfolio_range)
]
```

排名阈值要求严格大于 count 加 range. `high_limit=True` 时还要求交易状态为假且
收盘价低于涨停价:

```python
sells = sells[
    ~sells.f.info(flow.config.tradestatus).astype('bool')
    & (sells.f.info(flow.config.close) < sells.f.info(flow.config.high_limit))
]
```

池外资产不会被返回. `hold` 从结算中减去卖出集合:

```python
x = self.settle()
x = x[x.index.difference(self.ensell().index)]
return x
```

## 买入候选

`enbuy` 将排名池按最优到最差排序, 应用可选价格限制, 移除持有名称并取剩余份额:

```python
rank = self.ranker().sort_values()
if high_limit:
    rank = rank[
        ~rank.f.info(flow.config.tradestatus).astype('bool')
        & (rank.f.info(flow.config.close) < rank.f.info(flow.config.high_limit))
    ]
if low_limit:
    rank = rank[
        ~rank.f.info(flow.config.tradestatus).astype('bool')
        & (rank.f.info(flow.config.close) > rank.f.info(flow.config.low_limit))
    ]
rank = rank[rank.index.difference(self.hold().index)].nsmallest(
    self.account._portfolio_count - self.hold().shape[0]
)
return rank
```

`index_member` 仅为接口兼容保留, 当前实现不使用它过滤.

## 再平衡与目标股数

`rebalance` 在缺省时从对应钩子填充 hold/buy:

```python
hold = self.hold() if hold is None else hold
enbuy = self.enbuy() if enbuy is None else enbuy
portfolio_index = hold.index.union(enbuy.index)
```

`ensell` 参数接受但不使用. 没有 `weight` 时构造等权成员:

```python
if weight is None:
    portfolio = pd.f.Series(
        1.0, pd.CategoricalIndex(portfolio_index),
        name=hold.name, state='settle',
    )
else:
    weight = weight.reindex(portfolio_index)
    if weight.isna().any():
        raise ValueError(...)
    portfolio = pd.f.Series(weight, state='settle')
```

目标权重用结算资产加额外现金转换为股数, 并四舍五入到最近的 100:

```python
portfolio = portfolio.share(
    self.settle().total_assets() + extra_cash
).unadj().round(-2)
```

再平衡框架拼接结算和目标持仓, 计算股数差并按相对变化过滤:

```python
df = pd.concat({'settle': self.settle(), 'hope': portfolio}, axis=1)
df['signal'] = df['hope'].fillna(0) - df['settle'].fillna(0)
df['filter'] = df['signal'][
    (df['signal'] / df['settle'].fillna(1)).abs() > min_change
]
df['ranker'] = self.ranker(df.index)
return df
```

`filter` 在低于 `min_change` 时为 NaN; 新买入的分母为 1 股. `ranker` 是限制到
结果索引后的全池排名, 池外为 NaN.

## 信号与订单写入

`signal` 提取 filter 并附加元数据:

```python
x = self.rebalance()['filter']
x = pd.f.Series(
    x, name=self.settle().name, unit='share', is_adj=False
)
return x
```

`write` 去除每个代码第一个点之后的后缀, 并把重置索引的框架发给账户管道:

```python
df = self.signal()
df.index = [i.split('.')[0] for i in df.index]
self.account.pipeline.write(
    df=df.to_frame().reset_index(),
    path=str(self.account.__order_path__ / str(df.name.date())),
)
```

不会删除 filter 中的 NaN 行.

## 缓存

`pool` 与 `rebalance` 使用 `quanta.libs.utils.lru_cache(maxsize=4)`, 这是工具层的
FIFO 缓存, 不是 `functools.lru_cache`. 缓存键包含 `self`, 位置参数及排序后的
关键字项; 命中不刷新条目顺序.

后果:

- 账户或因子状态变化不会使缓存失效.
- 为 `hold`, `ensell`, `enbuy` 或 `weight` 传入 pandas Series 会因参数不可哈希
  抛出 TypeError.
- 相同可哈希参数的不同调用可能返回先前结果.

## 不变量

- 工作流通过 `factor().f.filtered()` 读取因子, 通过账户对象读取账户数据.
- `pool` 从因子最后一行开始, 删除 NaN 并按代码排序. `ranker` 使用降序因子排名,
  最大值排名 1.
- 卖出要求正持仓在池中且排名严格大于 count 加 range. 可选价格过滤还要求交易
  状态为假.
- `enbuy` 返回未持有名称, 数量受剩余组合份额限制; `index_member` 不使用.
- `rebalance` 默认使用 hold/enbuy, 把等权或传入权重转为股数并四舍五入到 100,
  输出 settle/hope/signal/filter/ranker 列. ensell 参数不使用.
- `signal` 添加结算日期和股数元数据; `write` 去除后缀并保留 filter 的 NaN 行.
  `pool` 与 `rebalance` 的 FIFO 缓存不会自动失效.
- 本模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 包别名 | [__init__.py](../__init__.py#L1) |
| 基础类 | [meta/main.py](../meta/main.py#L17-L307) |
| 因子, 股票池与排名 | [meta/main.py](../meta/main.py#L29-L68) |
| 账户, 卖出与持有 | [meta/main.py](../meta/main.py#L70-L127) |
| 买入选择 | [meta/main.py](../meta/main.py#L129-L193) |
| 再平衡 | [meta/main.py](../meta/main.py#L195-L292) |
| 信号与写入 | [meta/main.py](../meta/main.py#L294-L307) |
