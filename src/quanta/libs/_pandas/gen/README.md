# Generation & Grouping (gen)

Summary
-------
    `gen` provides factor grouping, weighted selection, rolling weighted averages,
    peak marking and portfolio return aggregation. DataFrame.gen exposes group,
    weight, portfolio, group_return, cut, d_cut, roll_weight and peaks; Series.gen
    exposes roll_weight. The event subpackage provides DataFrame.f.event event
    windows.

    Detailed grouping and portfolio rules are in [group/README.md](group/README.md)
    and [portfolio/README.md](portfolio/README.md). Event windows are documented in
    [event/README.md](event/README.md) and [event/event.md](event/event.md).

Module Structure
----------------

```text
gen/
├── __init__.py         # Package marker
├── core.py             # Weighting, selection, rolling weights and peaks
├── main.py             # Register DataFrame.gen and Series.gen accessors
├── dev.py              # Development prototypes, not public API
├── group/
│   ├── __init__.py     # GroupResult and grouping functions
│   ├── _rank.py        # Cross-sectional ranking kernels
│   └── README.md       # Grouping reference
├── portfolio/
│   ├── __init__.py     # PortfolioResult, portfolio and group_return
│   ├── _aggregate.py   # Parallel weighted group reduction
│   └── README.md       # Portfolio reference
└── event/
    ├── __init__.py     # Export event_window
    ├── _event.py       # Event detection and event_window API
    ├── _event_stats.py # Compiled reduction and expansion kernels
    ├── _window_fit.py  # Shared mean and slope fitting kernels
    ├── event.md        # Detailed event guide
    └── README.md       # Event API reference
```

Public API
----------

    DataFrame.gen.group defaults to ten bins and order=False; standalone group()
    defaults to order=True. DataFrame.gen.portfolio defaults fillna=True; standalone
    portfolio() defaults fillna=False. group_return() defaults rule=10, order=False
    and fillna=True. See the grouping and portfolio READMEs for missing-value rules,
    weight timing and PortfolioResult fields.

    DataFrame.gen.cut(right, rng_right, left, rng_left, pct=False, ascending=False)
    reorders the core cut(df_obj, left, right, rng_left, rng_right, pct=True,
    ascending=False) arguments and defaults. DataFrame.gen.d_cut defaults delay=1;
    core d_cut requires delay. DataFrame.gen.peaks defaults periods=15, top=0.5,
    bottom=0.5, median=0.3, standard=True and smooth=True; core peaks requires
    periods and disables top/bottom/median with None.

    weight() with w_df=None uses equal weights: pct=True divides by the non-null
    count and pct=False returns df unchanged. With w_df, NaN df cells are masked
    and pct=True normalizes valid weights by their row sum. roll_weight uses
    weights ordered oldest to newest; fillna=0 fills the numerator only, while the
    denominator sums weights only on originally non-null cells. fillna=None leaves
    NaN numerators for windows containing missing values.

    cut() starts with ranks in [left, right], keeps previous picks within
    [left-rng_left, right+rng_right] and adjusts toward the target count. d_cut()
    keeps previous picks within count+max_count and forces a previously selected
    asset that appears in some but fewer than delay recent result rows; count is a
    target, not a hard cap. Selected assets receive full current-row ranks; others
    get 0. peaks() standardizes along axis 0 by default and
    smooths with Savitzky-Golay polyorder 3 when smooth=True, so periods must be
    odd and greater than 3; labels are 1 peak, -1 trough, 0 neutral, NaN otherwise.

```text
# main.py
DataFrame.gen   group(rule, order)                             Ten bins and order=False by default
                weight(w_df, fillna, pct)                      Weight rows; optional weight table and normalization
                portfolio(returns, weight, shift, roll,        Aggregate existing labels; accessor fillna=True
                    fillna, return_stats, weight_shift,
                    min_count)
                group_return(returns, rule, order, weight,     Group factors then aggregate; rule=10, order=False
                    shift, roll, fillna, return_stats,
                    weight_shift, min_count)
                cut(right, rng_right, left, rng_left, pct,     Rank selection with hysteresis; accessor pct=False
                    ascending)
                d_cut(count, max_count, delay)                 Top-N selection with buffer and holding; delay=1
                roll_weight(weight_array, fillna)              Rolling weighted mean; fillna=0 default
                peaks(periods, top, bottom, median, standard,  Peak, trough and neutral labels
                    smooth)
Series.gen      roll_weight(weight_array, fillna)              Returns a Series

# core.py
gen.core        weight(df, w_df, fillna, pct)                  Equal weights when w_df=None; row-normalizes if pct=True
                cut(df_obj, left, right, rng_left, rng_right,  Core order; pct=True by default
                    pct, ascending)
                d_cut(df_obj, count, max_count, delay)         Target count plus retention buffer and forced hold
                roll_weight(df_obj, weight_array, fillna)      Weights oldest to newest; first window-1 rows NaN
                peaks(df_obj, periods, top, bottom, median,    Core requires periods; None disables detection
                    standard, smooth)
                group, portfolio, group_return                 Re-exports from subpackages

# related event accessor
DataFrame.f     event(periods, *, mask, threshold,             Event windows in the event subpackage
                    min_periods)
```

---

# 生成与分组 (gen)

概要
----
    `gen` 提供因子分组, 加权筛选, 滚动加权均值, 峰值标记和组合收益聚合.
    DataFrame.gen 提供 group, weight, portfolio, group_return, cut, d_cut,
    roll_weight 和 peaks; Series.gen 提供 roll_weight. event 子包提供
    DataFrame.f.event 事件窗口.

    分组和组合规则见 [group/README.md](group/README.md) 与
    [portfolio/README.md](portfolio/README.md). 事件窗口见
    [event/README.md](event/README.md) 和 [event/event.md](event/event.md).

模块结构
--------

```text
gen/
├── __init__.py         # 包初始化文件
├── core.py             # 加权, 筛选, 滚动权重及峰值
├── main.py             # 注册 DataFrame.gen 和 Series.gen 访问器
├── dev.py              # 开发原型, 非公开接口
├── group/
│   ├── __init__.py     # GroupResult 与分组函数
│   ├── _rank.py        # 截面排名内核
│   └── README.md       # 分组说明
├── portfolio/
│   ├── __init__.py     # PortfolioResult, portfolio 和 group_return
│   ├── _aggregate.py   # 并行加权分组聚合
│   └── README.md       # 组合说明
└── event/
    ├── __init__.py     # 导出 event_window
    ├── _event.py       # 事件识别与 event_window 接口
    ├── _event_stats.py # 编译归约与展开内核
    ├── _window_fit.py  # 共享均值与斜率拟合内核
    ├── event.md        # 事件窗口详细说明
    └── README.md       # 事件接口说明
```

公开接口
--------

    DataFrame.gen.group 默认十等分且 order=False; 独立函数 group() 默认
    order=True. DataFrame.gen.portfolio 默认 fillna=True; 独立函数 portfolio()
    默认 fillna=False. group_return() 默认 rule=10, order=False, fillna=True.
    缺失值规则, 权重时点及 PortfolioResult 字段见分组和组合说明.

    DataFrame.gen.cut(right, rng_right, left, rng_left, pct=False, ascending=False)
    与核心函数 cut(df_obj, left, right, rng_left, rng_right, pct=True, ascending=False)
    的参数顺序和默认值不同. DataFrame.gen.d_cut 默认 delay=1; 核心 d_cut 要求
    显式传入 delay. DataFrame.gen.peaks 默认 periods=15, top=0.5, bottom=0.5,
    median=0.3, standard=True, smooth=True; 核心 peaks 要求 periods, 且
    top/bottom/median 为 None 时关闭对应检测.

    weight() 在 w_df=None 时使用等权: pct=True 时除以非空个数, pct=False 时
    原样返回 df. 提供 w_df 时 NaN df 单元格被遮蔽, pct=True 按有效权重行和
    归一化. roll_weight 使用从旧到新的权重; fillna=0 只填充分子, 分母只对原始
    非空单元格累加权重. fillna=None 时含缺失值的窗口分子为 NaN.

    cut() 首行选择 [left, right] 内的排名, 后续行在
    [left-rng_left, right+rng_right] 内保留已选资产, 并调整到目标数量. d_cut()
    在 count+max_count 内保留已选资产, 并对前 delay 个结果行中出现至少一次但
    少于 delay 次的已选资产强制持有; count 是目标数量而不是硬上限.
    选中资产返回当前完整排名, 其余为 0. peaks() 默认沿轴 0 标准化,
    smooth=True 时使用 polyorder=3 的 Savitzky-Golay,
    因此 periods 必须为大于 3 的奇数; 标签为 1 峰值, -1 谷值, 0 中性, 其余 NaN.

```text
# main.py
DataFrame.gen   group(rule, order)                             默认十等分且 order=False
                weight(w_df, fillna, pct)                      按行加权; 可选权重表与归一化
                portfolio(returns, weight, shift, roll,        聚合现有标签; 访问器 fillna=True
                    fillna, return_stats, weight_shift,
                    min_count)
                group_return(returns, rule, order, weight,     先分组再聚合; rule=10, order=False
                    shift, roll, fillna, return_stats,
                    weight_shift, min_count)
                cut(right, rng_right, left, rng_left, pct,     带迟滞的排名筛选; 访问器 pct=False
                    ascending)
                d_cut(count, max_count, delay)                 带缓冲与持有的 Top-N 筛选; delay=1
                roll_weight(weight_array, fillna)              滚动加权均值; 默认 fillna=0
                peaks(periods, top, bottom, median, standard,  峰值, 谷值和中性标签
                    smooth)
Series.gen      roll_weight(weight_array, fillna)              返回 Series

# core.py
gen.core        weight(df, w_df, fillna, pct)                  w_df=None 时等权; pct=True 时按行归一化
                cut(df_obj, left, right, rng_left, rng_right,  核心参数顺序; pct 默认 True
                    pct, ascending)
                d_cut(df_obj, count, max_count, delay)         目标数量, 保留缓冲与强制持有
                roll_weight(df_obj, weight_array, fillna)      权重从旧到新; 前 window-1 行为 NaN
                peaks(df_obj, periods, top, bottom, median,    核心要求 periods; None 关闭检测
                    standard, smooth)
                group, portfolio, group_return                 从子包重新导出

# related event accessor
DataFrame.f     event(periods, *, mask, threshold,             event 子包的事件窗口
                    min_periods)
```
