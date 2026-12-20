# Analytical Extensions (Pandas)

Summary
-------
    `_pandas` is the computational core of the `quanta` framework. It extends
    pandas.DataFrame and pandas.Series with accessors for generation and grouping,
    rolling windows, statistics and regression, performance analysis, persistence
    and array helpers. Importing quanta or this package scans subpackage
    directories and imports each <name>.main; accessors and pd.db / pd.tools
    bindings are registered as a side effect. A failed subpackage import is
    printed and does not stop the remaining imports.

Module Structure
----------------

```text
_pandas/
├── __init__.py              # Discover subpackages and import their main modules
├── analysis/
│   ├── main.py              # Register Series.analysis and DataFrame.analysis
│   └── README.md            # Performance analysis reference
├── db/
│   ├── main.py              # Register pd.db and DataFrame.db
│   └── README.md            # Persistence reference
├── gen/
│   ├── main.py              # Register DataFrame.gen and Series.gen
│   └── README.md            # Generation and grouping reference
├── rollings/
│   ├── main.py              # Register Series.rollings and DataFrame.rollings
│   └── README.md            # Rolling window reference
├── stats/
│   ├── main.py              # Register DataFrame.stats and Series.stats
│   └── README.md            # Statistics and regression reference
└── tools/
    ├── main.py              # Register DataFrame.tools, Series.tools and pd.tools
    └── README.md            # Alignment, shift, log and array helpers
```

    Full file trees, signatures and API indexes:
    [analysis](analysis/README.md), [db](db/README.md), [gen](gen/README.md),
    [rollings](rollings/README.md), [stats](stats/README.md), [tools](tools/README.md).

Public API
----------

    Accessors are registered when the package is imported. This table lists entry
    points; method signatures, defaults and API indexes are in the linked subpackage
    READMEs. Full file trees and per-file APIs live there as well.

```text
DataFrame.gen       group, weight, portfolio, group_return, cut, d_cut,        Generation, grouping and portfolio returns
                        roll_weight, peaks
Series.gen          roll_weight(weight_array, fillna)                          Rolling weighted mean
DataFrame.stats     standard, const, OLS, neutral, expose, z                   Standardization, regression and neutralization
Series.stats        standard, const, z                                         Series standardization, constants and z-scores
DataFrame.rollings  rollings(window, min_periods).max(count)/min(count);       Rolling window reductions and rank
                        chained mean/std/sum/apply/values; ts_rank(pct)
Series.rollings     rollings(window, min_periods).ts_rank(pct)                 Series rolling operations; max/min currently raise AttributeError
DataFrame.analysis  maxdown(iscumprod), sharpe(iscumprod, periods),            Drawdown, Sharpe and linearity
                        effective()
Series.analysis     maxdown(iscumprod), sharpe(iscumprod, periods)             Series drawdown and Sharpe
DataFrame.db        write(table, if_exists, index, log), write_parquet(path,   Database and Parquet persistence
                        file_name, log)
pd.db               configured facade                                          Database facade from quanta.libs.db
DataFrame.tools     fillna(fill_list), shift(n), log(bias_adj, abs_adj),       Alignment, shift, log and array helpers
                        array_roll(periods)
Series.tools        log(bias_adj, abs_adj)                                     Sign-preserved log
pd.tools            halflife, array_roll                                       Static helper functions
DataFrame.f         event(periods, *, mask, threshold, min_periods)            Event windows from gen/event
```

---

# 专业分析扩展 (Pandas)

概要
----
    `_pandas` 是 `quanta` 框架的计算核心. 它通过访问器扩展
    pandas.DataFrame 和 pandas.Series, 提供生成与分组, 滚动窗口, 统计与回归,
    绩效分析, 持久化及数组辅助功能. 导入 quanta 或本包时, 会扫描子包目录并
    逐个导入 <name>.main; 访问器及 pd.db / pd.tools 绑定随之注册. 单个子包
    导入失败会打印错误, 不影响其余子包.

模块结构
--------

```text
_pandas/
├── __init__.py              # 发现子包并导入各自的 main 模块
├── analysis/
│   ├── main.py              # 注册 Series.analysis 和 DataFrame.analysis
│   └── README.md            # 绩效分析说明
├── db/
│   ├── main.py              # 注册 pd.db 和 DataFrame.db
│   └── README.md            # 持久化说明
├── gen/
│   ├── main.py              # 注册 DataFrame.gen 和 Series.gen
│   └── README.md            # 生成与分组说明
├── rollings/
│   ├── main.py              # 注册 Series.rollings 和 DataFrame.rollings
│   └── README.md            # 滚动窗口说明
├── stats/
│   ├── main.py              # 注册 DataFrame.stats 和 Series.stats
│   └── README.md            # 统计与回归说明
└── tools/
    ├── main.py              # 注册 DataFrame.tools, Series.tools 和 pd.tools
    └── README.md            # 对齐, 位移, 对数及数组辅助说明
```

    完整文件树, 签名和接口索引见:
    [analysis](analysis/README.md), [db](db/README.md), [gen](gen/README.md),
    [rollings](rollings/README.md), [stats](stats/README.md), [tools](tools/README.md).

公开接口
--------

    访问器在导入本包时注册. 下表只列出入口; 方法签名, 默认值和接口索引见链接的
    子包 README. 完整文件树和逐文件接口也在各子包 README 中.

```text
DataFrame.gen       group, weight, portfolio, group_return, cut, d_cut,        生成, 分组与组合收益
                        roll_weight, peaks
Series.gen          roll_weight(weight_array, fillna)                          滚动加权均值
DataFrame.stats     standard, const, OLS, neutral, expose, z                   标准化, 回归与中性化
Series.stats        standard, const, z                                         Series 标准化, 常数因子与 z 分数
DataFrame.rollings  rollings(window, min_periods).max(count)/min(count);       滚动窗口聚合与排名
                        chained mean/std/sum/apply/values; ts_rank(pct)
Series.rollings     rollings(window, min_periods).ts_rank(pct)                 Series 滚动操作; 当前 max/min 会抛 AttributeError
DataFrame.analysis  maxdown(iscumprod), sharpe(iscumprod, periods),            回撤, 夏普与线性得分
                        effective()
Series.analysis     maxdown(iscumprod), sharpe(iscumprod, periods)             Series 回撤与夏普
DataFrame.db        write(table, if_exists, index, log), write_parquet(path,   数据库与 Parquet 持久化
                        file_name, log)
pd.db               configured facade                                          quanta.libs.db 的数据库门面
DataFrame.tools     fillna(fill_list), shift(n), log(bias_adj, abs_adj),       对齐, 位移, 对数与数组辅助
                        array_roll(periods)
Series.tools        log(bias_adj, abs_adj)                                     符号保留对数
pd.tools            halflife, array_roll                                       静态辅助函数
DataFrame.f         event(periods, *, mask, threshold, min_periods)            gen/event 的事件窗口
```
