# API: Strategies (strategies)

## Base class

| Owner | Signature or property | Description |
|---|---|---|
| strategies.meta | __init__(account_obj) | Store the trade account used by the workflow |
|  | factor() | Classmethod factor source; defaults to `faclib.barra.us4.bm()` |
|  | _internal_data() | Placeholder classmethod hook |
|  | pool(index_members) | Last filtered factor row; optional index restriction; sorted |
|  | ranker(lst, index_members) | Descending pool rank; optional list restriction |
|  | settle() | Positive account positions |
|  | ensell(high_limit) | Pool holdings ranked beyond count + range |
|  | hold() | Positive positions not selected for sale |
|  | enbuy(high_limit, low_limit, index_member) | Best non-held names up to count minus held |
|  | rebalance(hold, ensell, enbuy, min_change, extra_cash, weight) | Target shares, signal, filter and ranker |
|  | signal() | Filter Series named by settlement date with share metadata |
|  | write() | Write orders through the account pipeline |

## Account contract

`account_obj` must provide:

- `settle()`: return positive share holdings; the Series must have a date name and
  support `total_assets()` after the strategy's positive-share filter.
- `pipeline.write(df=..., path=...)`: receive the order frame and destination.
- `__order_path__`: base order directory.
- `_portfolio_count`: target number of portfolio members.
- `_portfolio_range`: extra rank tolerance for selling.

## Behavior

- `pool()` calls `factor().f.filtered()`, optionally restricts it with
  `x.f.index_members(index_members)`, takes the last row, drops NaN and sorts by
  code. It is cached by `quanta.libs.utils.lru_cache(maxsize=4)`; cache entries do
  not invalidate when account or factor state changes.
- `ranker()` ranks the pool with descending factor values (highest value gets rank
  1). If `lst` is given, only names present in the pool are kept and ordered by
  `lst`.
- `settle()` filters `account.settle()` to strictly positive shares.
- `ensell()` considers positive holdings that are present in the pool and selects
  those whose full-pool rank is strictly greater than
  `_portfolio_count + _portfolio_range`. With `high_limit=True`, a holding also
  needs falsy `tradestatus` and `close < high_limit`. Assets outside the pool are
  not returned.
- `hold()` is `settle()` minus the names returned by `ensell()`.
- `enbuy()` sorts the ranked pool best-first, applies high- and/or low-limit
  filters when enabled (falsy `tradestatus` and price below high limit or above low
  limit), removes held names and returns at most
  `max(0, _portfolio_count - held_count)` names. `index_member` is accepted but
  unused.
- `rebalance()` defaults to `hold()` and `enbuy()`. Its `ensell` argument is
  accepted for interface compatibility but is not used. With `weight=None`, it
  creates equal membership weights; supplied weights are reindexed to
  `hold.index.union(enbuy.index)`, missing weights raise ValueError and extra
  weights are ignored. Weights are converted by
  `portfolio.share(settle().total_assets() + extra_cash).unadj().round(-2)`.
- The rebalance frame contains columns `settle`, `hope`, `signal`, `filter` and
  `ranker`. `signal = hope.fillna(0) - settle.fillna(0)`. `filter` keeps rows
  where `abs(signal / settle.fillna(1)) > min_change`; below the threshold rows
  are NaN, and `ranker` is NaN outside the pool.
- `signal()` extracts `filter`, names it with the settlement date and attaches
  share metadata (`unit='share'`, `is_adj=False`). `write()` removes any suffix
  after the first dot from codes, writes to
  `account.__order_path__/str(signal.name.date())`, and does not drop NaN filter
  rows.
- `rebalance()` is also cached by the FIFO `lru_cache(maxsize=4)`. Its arguments
  must be hashable; passing a pandas Series for hold, ensell, enbuy or weight
  raises TypeError.

---

# API: 策略 (strategies)

## 基础类

| Owner | Signature or property | Description |
|---|---|---|
| strategies.meta | __init__(account_obj) | 保存工作流使用的交易账户 |
|  | factor() | 类方法因子源; 默认 `faclib.barra.us4.bm()` |
|  | _internal_data() | 占位类方法钩子 |
|  | pool(index_members) | 因子最后一行过滤结果; 可选指数限制; 排序 |
|  | ranker(lst, index_members) | 池的降序排名; 可选列表限制 |
|  | settle() | 账户正持仓 |
|  | ensell(high_limit) | 排名超过 count + range 的池内持仓 |
|  | hold() | 未选入卖出集合的正持仓 |
|  | enbuy(high_limit, low_limit, index_member) | 最多补足到 count 的未持有标的 |
|  | rebalance(hold, ensell, enbuy, min_change, extra_cash, weight) | 目标股数, signal, filter 和 ranker |
|  | signal() | 带结算日期名称和股数元数据的 filter Series |
|  | write() | 通过账户管道写入订单 |

## 账户约定

`account_obj` 必须提供:

- `settle()`: 返回正持仓; Series 需要日期名称, 并在策略过滤正持仓后支持
  `total_assets()`.
- `pipeline.write(df=..., path=...)`: 接收订单框架和目标路径.
- `__order_path__`: 订单基础目录.
- `_portfolio_count`: 目标持仓数量.
- `_portfolio_range`: 卖出排名容差.

## 行为说明

- `pool()` 调用 `factor().f.filtered()`, 可选地用
  `x.f.index_members(index_members)` 限制指数, 再取最后一行, 删除 NaN 并按代码
  排序. 结果由 `quanta.libs.utils.lru_cache(maxsize=4)` 缓存; 账户或因子状态
  变化不会使缓存失效.
- `ranker()` 按因子值降序排名 (最大值排名 1). 指定 `lst` 时只保留池中存在的名称
  并按 `lst` 顺序排列.
- `settle()` 将 `account.settle()` 过滤为严格正持仓.
- `ensell()` 只考虑池中的正持仓, 选择全池排名严格大于
  `_portfolio_count + _portfolio_range` 的持仓. `high_limit=True` 时还要求
  `tradestatus` 为假且 `close < high_limit`. 池外资产不会返回.
- `hold()` 为 `settle()` 减去 `ensell()` 返回的名称.
- `enbuy()` 将排名池按最优到最差排序, 启用时应用高/低价格过滤 (交易状态为假
  且价格低于涨停或高于跌停), 删除已持有名称, 最多返回
  `max(0, _portfolio_count - 已持有数)` 个名称. `index_member` 接受但不使用.
- `rebalance()` 默认使用 `hold()` 和 `enbuy()`. `ensell` 参数仅为接口兼容保留.
  `weight=None` 时构造等权成员; 传入权重会重索引到
  `hold.index.union(enbuy.index)`, 权重缺失抛出 ValueError, 多余权重忽略. 权重
  经 `portfolio.share(settle().total_assets() + extra_cash).unadj().round(-2)`
  转换为目标股数.
- 再平衡结果包含 `settle`, `hope`, `signal`, `filter`, `ranker` 列.
  `signal = hope.fillna(0) - settle.fillna(0)`. `filter` 保留
  `abs(signal / settle.fillna(1)) > min_change` 的行; 低于阈值的 filter 为 NaN,
  池外的 ranker 为 NaN.
- `signal()` 提取 `filter`, 以结算日期命名并附加股数元数据 (`unit='share'`,
  `is_adj=False`). `write()` 删除代码第一个点之后的后缀, 写入
  `account.__order_path__/str(signal.name.date())`, 且不会删除 filter 中的 NaN
  行.
- `rebalance()` 也使用 FIFO `lru_cache(maxsize=4)`. 参数必须可哈希; 为 hold,
  ensell, enbuy 或 weight 传入 pandas Series 会抛出 TypeError.
