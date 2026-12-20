# Strategies (strategies)

Summary
-------
    `strategies` defines the base strategy class `main` and exports it as
    quanta.strategies.meta. The base workflow turns a factor into a tradable pool,
    ranks it, chooses sells and buys against the account, computes target shares,
    emits a filtered signal and writes orders. Subclasses usually override factor();
    the other methods are workflow hooks.

Module Structure
----------------

```text
strategies/
├── __init__.py          # Export the base class main as meta
└── meta/
    ├── __init__.py      # Package marker
    └── main.py          # Base strategy class and workflow hooks
```

Public API
----------

    Import the class as `from quanta.strategies import meta as StrategyBase` or
    `from quanta.strategies.meta.main import main as StrategyBase`.
    `from quanta.strategies.meta import main` yields the main submodule, not the
    class.

    account_obj must provide settle(), pipeline, __order_path__, _portfolio_count
    and _portfolio_range. settle() must return holdings with a date name and support
    total_assets() after the strategy's positive-share filter. pipeline.write is
    called with df= and path= keywords.

    ensell() only considers positive holdings present in the ranked pool and sells
    names whose full-pool rank is strictly above _portfolio_count +
    _portfolio_range. With high_limit=True it also requires falsy tradestatus and
    close < high_limit. Assets outside the pool are never returned by ensell().
    enbuy() ranks non-held names, applies the high/low limit filters when enabled,
    and returns at most max(0, count - held) names. Its index_member argument is
    accepted but unused.

    rebalance() defaults to hold() and enbuy(); ensell is accepted for interface
    compatibility but is unused. Target weights default to equal membership weights
    and are converted to shares using settle().total_assets() + extra_cash, then
    rounded to the nearest 100 shares. Supplied weights are reindexed to
    hold.index.union(enbuy.index); missing weights raise ValueError and extra
    weights are ignored.

    signal = hope.fillna(0) - settle.fillna(0). The filter keeps rows where
    abs(signal / settle.fillna(1)) > min_change; this is a share-change threshold,
    and new buys use the denominator 1 share. Rows below the threshold are NaN in
    filter. ranker is the full-pool rank restricted to the result index and is NaN
    outside the pool. signal() wraps filter with the settlement date and share
    metadata. write() removes any suffix after the first dot from codes, writes to
    order_path/str(date), and does not drop NaN filter rows.

    pool() and rebalance() use quanta.libs.utils.lru_cache(maxsize=4). The cache
    keys on self, positional and keyword arguments; hits do not refresh order and
    the oldest inserted entry is evicted. Account or factor state changes do not
    invalidate cached results. rebalance arguments must be hashable: passing a
    Series for hold, ensell, enbuy or weight raises TypeError.

```text
# meta/main.py
meta.main       __init__(account_obj)                             Store the trade account
                factor()                                          Classmethod; defaults to faclib.barra.us4.bm()
                pool(index_members)                               Last filtered factor row; optional index filter; sorted
                ranker(lst, index_members)                        Descending pool rank (highest value = 1); optional lst
                settle()                                          Positive positions from account.settle()
                ensell(high_limit)                                Pool holdings ranked beyond count+range; optional limit filter
                hold()                                            Positive positions not selected by ensell()
                enbuy(high_limit, low_limit, index_member)        Best non-held names up to count-held; index_member unused
                rebalance(hold, ensell, enbuy, min_change,        Target shares, signal, filter and ranker; ensell unused
                    extra_cash, weight)
                signal()                                          Filter Series named by settlement date with share metadata
                write()                                           Write orders to pipeline at order_path/date
```

---

# 策略 (strategies)

概要
----
    `strategies` 定义基础策略类 `main`, 并以 quanta.strategies.meta 导出.
    基础流程将因子转换为可交易池, 排名, 结合账户决定卖出和买入, 计算目标股数,
    输出过滤后的信号并写入订单. 子类通常覆写 factor(); 其他方法是流程钩子.

模块结构
--------

```text
strategies/
├── __init__.py          # 将基础类 main 导出为 meta
└── meta/
    ├── __init__.py      # 包初始化文件
    └── main.py          # 基础策略类与流程钩子
```

公开接口
--------

    类别名导入方式为 `from quanta.strategies import meta as StrategyBase` 或
    `from quanta.strategies.meta.main import main as StrategyBase`.
    `from quanta.strategies.meta import main` 得到的是 main 子模块, 不是类.

    account_obj 需提供 settle(), pipeline, __order_path__, _portfolio_count 和
    _portfolio_range. settle() 返回的持仓需带日期名称, 并在策略过滤正持仓后支持
    total_assets(). pipeline.write 以 df= 和 path= 关键字调用.

    ensell() 只考虑在排名池中的正持仓, 当其全池排名严格大于
    _portfolio_count + _portfolio_range 时卖出. high_limit=True 时还要求
    tradestatus 为假且 close < high_limit. 不在池中的资产不会被 ensell() 返回.
    enbuy() 对未持有标的排名, 启用时应用涨停/跌停过滤, 最多返回
    max(0, count - 当前持有数) 个标的. 其 index_member 参数保留但未使用.

    rebalance() 默认使用 hold() 和 enbuy(); ensell 仅为接口兼容保留, 实际未使用.
    目标权重默认为等权, 通过 settle().total_assets() + extra_cash 转换为股数,
    再四舍五入到最近的 100 股. 传入权重会重索引到 hold.index.union(enbuy.index);
    权重缺失抛出 ValueError, 多余权重被忽略.

    signal = hope.fillna(0) - settle.fillna(0). filter 保留满足
    abs(signal / settle.fillna(1)) > min_change 的行; 这是股数变化阈值,
    新买入的分母为 1 股. 低于阈值的行在 filter 中为 NaN. ranker 是限制到结果
    索引后的全池排名, 池外为 NaN. signal() 为 filter 添加结算日期名称与股数元数据.
    write() 去除代码第一个点之后的 后缀, 写入 order_path/str(date),
    且不会删除 filter 中的 NaN 行.

    pool() 和 rebalance() 使用 quanta.libs.utils.lru_cache(maxsize=4). 缓存键
    包含 self, 位置参数及关键字参数; 命中不刷新条目顺序, 满时淘汰最早插入项.
    账户或因子状态变化不会使缓存失效. rebalance 的参数必须可哈希:
    为 hold, ensell, enbuy 或 weight 传入 Series 会抛出 TypeError.

```text
# meta/main.py
meta.main       __init__(account_obj)                             保存交易账户
                factor()                                          类方法; 默认 faclib.barra.us4.bm()
                pool(index_members)                               过滤因子最后一行; 可选指数过滤; 按代码排序
                ranker(lst, index_members)                        池降序排名(最大值=1); 可选 lst 限制
                settle()                                          账户结算中的正持仓
                ensell(high_limit)                                池内排名超过 count+range 的持仓; 可选涨跌停过滤
                hold()                                            ensell() 未选中的正持仓
                enbuy(high_limit, low_limit, index_member)        最多补足到 count 的未持有标的; index_member 未使用
                rebalance(hold, ensell, enbuy, min_change,        目标股数, 信号, 过滤与排名; ensell 未使用
                    extra_cash, weight)
                signal()                                          带结算日期与股数元数据的过滤 Series
                write()                                           将订单写入 pipeline 的 order_path/日期
```
