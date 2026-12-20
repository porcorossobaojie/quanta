# Event Windows (event)

Summary
-------
    `event` builds per-column event-time windows from daily DataFrames.
    DataFrame.f.event(periods, mask=None, threshold=0.0, min_periods=1) returns an
    event_window. Statistics use event positions rather than rows and carry each
    result until the next event in the same column. Financial data sources share
    the same event_window class.

Module Structure
----------------

```text
event/
├── __init__.py     # Export event_window
├── _event.py       # Event detection, source and event_window API
├── _event_stats.py # Compiled reductions, expansion and snapshot writers
├── _window_fit.py  # Shared mean and slope fitting kernels
└── event.md        # Examples and detailed behavior guide
```

    See [event.md](event.md) for examples and detailed event-window semantics.

Public API
----------

    Without mask, events are rows where abs(diff) > threshold, comparing adjacent
    input rows. The first row or a row after a missing value uses
    abs(value) > threshold. Only finite values can be events. With a mask,
    threshold must be 0; flags align by date and column, missing flags are False,
    and each True on a finite value is an event. Consecutive True values and
    repeated values are allowed. Change detection compares adjacent input rows and
    does not accumulate small differences over several rows.

    Events are tracked independently per column. Position 0 is the latest event.
    lag(n) uses position n and ignores min_periods; diff(n) is lag(0) - lag(n);
    pct_change(n) is lag(0) / lag(n) - 1, with a zero base giving NaN. Statistics
    use [offset, offset + count); count omitted equals periods, so a positive offset
    requires an explicit smaller count. offset + count must not exceed periods.
    min_periods defaults to 1; count ignores it and returns 0 before the first
    event. std uses ddof=1 by default and returns NaN when n <= ddof. variation
    scales by the window mean, requires min_periods valid values for that scale
    and at least two valid values for the standard deviation.

    trend uses event order from oldest to newest, not elapsed calendar days, and
    needs at least max(2, min_periods) valid events. Correlation is NaN for a
    constant series; slope is 0. slope keeps empty positions, supports normalize
    None/mean/abs_mean, applies l2 to intercept and slope, and supports float32 or
    float64.

    Daily methods return a DataFrame with the input index and columns and carry
    each result until the next event. values materializes shape
    (dates, columns, periods) with oldest first and newest last; to_frame places
    positions 1-periods through 0 under each date. Ordinary change sources default
    dropna=True; point-in-time sources may retain the full calendar. values and
    to_frame materialize on every access and do not cache.

    event_window requires a unique, strictly increasing, non-MultiIndex time index
    and unique columns. periods must be positive and min_periods must be between 1
    and periods. The DataFrame.f.event accessor uses constructor defaults.
    Financial event windows bind a prevalidated source through
    event_window.from_source.

```text
# flow accessor
DataFrame.f    event(periods, *, mask, threshold,              Independent per-column event windows
                   min_periods)

# __init__.py -> _event.py
event_window   event_window(frame, periods, *, mask,           Build a change-event window
                   threshold, min_periods)
               from_source(source, periods, min_periods)       Bind a prevalidated source
               lag(n)                                          Value at event position n; ignores min_periods
               diff(n)                                         lag(0) - lag(n)
               pct_change(n)                                   lag(0) / lag(n) - 1; zero base gives NaN
               count(count, *, offset)                         Available slots; zero before first event
               mean(count, *, offset)                          Equal-weight mean of selected events
               sum(count, *, offset)                           Sum of selected events
               std(count, *, offset, ddof)                     Sample std; default ddof=1
               min(count, *, offset)                           Minimum selected event
               max(count, *, offset)                           Maximum selected event
               variation(count, *, offset)                     Sample std after scaling by window mean
               slope(count, *, offset, normalize,              OLS slope over event positions
                   min_periods, l2, dtype)
               trend(count, *, offset, method, periods)        Pearson correlation or slope over event order
               values                                          On-demand (dates, columns, periods) history array
               to_frame(*, dropna)                             Date-by-position frame; default dropna from source
```

---

# 事件窗口 (event)

概要
----
    `event` 从日频 DataFrame 按列构建事件时间窗口.
    DataFrame.f.event(periods, mask=None, threshold=0.0, min_periods=1) 返回
    event_window. 统计使用事件位置而非行位置, 每个结果沿用至同列下一次事件.
    财务数据源复用同一个 event_window 类.

模块结构
--------

```text
event/
├── __init__.py     # 导出 event_window
├── _event.py       # 事件识别, 事件源及 event_window 接口
├── _event_stats.py # 编译归约, 展开及快照写入
├── _window_fit.py  # 共享均值与斜率拟合内核
└── event.md        # 示例与详细行为说明
```

    示例和详细事件窗口说明见 [event.md](event.md).

公开接口
--------

    未提供 mask 时, 事件为 abs(diff) > threshold 的行, 比较相邻输入行.
    首行或前一值缺失的行使用 abs(value) > threshold. 仅有限值可作为事件.
    指定 mask 时 threshold 必须为 0; 标记按日期和列对齐, 缺失标记为 False,
    有限值上的每个 True 都是事件. 允许多个连续 True 和重复数值. 变化检测比较
    相邻输入行, 不会把多行的小变化累计为一次事件.

    每列独立记录事件历史. 位置 0 是最新事件. lag(n) 使用位置 n, 忽略 min_periods;
    diff(n) 为 lag(0) - lag(n); pct_change(n) 为 lag(0) / lag(n) - 1, 零基数为
    NaN. 统计窗口为 [offset, offset + count); count 省略时等于 periods, 因此正偏移
    必须显式缩短 count. offset + count 不得超过 periods. min_periods 默认 1;
    count 忽略该限制, 首个事件前返回 0. std 默认 ddof=1, n <= ddof 时为 NaN.
    variation 先按窗口均值缩放, 均值尺度需要 min_periods 个有效值, 标准差至少需要
    两个有效值.

    trend 使用从旧到新的事件顺序, 不使用自然日间隔, 至少需要
    max(2, min_periods) 个有效事件. 常数序列的相关系数为 NaN, 斜率为 0.
    slope 保留空位, 支持 normalize None/mean/abs_mean, 对截距和斜率施加 l2,
    并支持 float32 或 float64.

    日频方法返回与输入同索引和列名的 DataFrame, 每个事件结果沿用至下一事件.
    values 生成形状 (日期, 列, 事件数) 的数组, 最旧在首部, 最新在末位;
    to_frame 在每个日期下排列位置 1-periods 至 0. 普通变化事件默认 dropna=True;
    时点数据源可保留完整日历. values 和 to_frame 每次访问都会重新展开, 不缓存.

    event_window 要求索引唯一, 严格递增且非 MultiIndex, 列名唯一. periods 必须
    为正整数, min_periods 必须介于 1 和 periods 之间. DataFrame.f.event 访问器
    使用构造函数默认值. 财务事件窗口通过 event_window.from_source 绑定已校验
    的事件源.

```text
# flow accessor
DataFrame.f    event(periods, *, mask, threshold,              按列独立构建事件窗口
                   min_periods)

# __init__.py -> _event.py
event_window   event_window(frame, periods, *, mask,           构建变化事件窗口
                   threshold, min_periods)
               from_source(source, periods, min_periods)       绑定已校验的事件源
               lag(n)                                          第 n 个事件值; 忽略 min_periods
               diff(n)                                         lag(0) - lag(n)
               pct_change(n)                                   lag(0) / lag(n) - 1; 零基数为 NaN
               count(count, *, offset)                         可用位置数; 首个事件前为 0
               mean(count, *, offset)                          所选事件的等权均值
               sum(count, *, offset)                           所选事件之和
               std(count, *, offset, ddof)                     样本标准差; 默认 ddof=1
               min(count, *, offset)                           所选事件最小值
               max(count, *, offset)                           所选事件最大值
               variation(count, *, offset)                     按窗口均值缩放后的样本标准差
               slope(count, *, offset, normalize,              按事件位置拟合 OLS 斜率
                   min_periods, l2, dtype)
               trend(count, *, offset, method, periods)        按事件顺序计算相关或斜率
               values                                          按需生成 (日期, 列, 事件数) 历史数组
               to_frame(*, dropna)                             日期乘位置表; dropna 默认取事件源
```

