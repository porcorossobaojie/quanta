# Rolling Window Operations (rollings)

Summary
-------
    `rollings` provides ordered window statistics and time-series ranking.
    Call `.rollings(window, min_periods)` on a DataFrame or Series to obtain a
    `_rolls` container. `max(count)` and `min(count)` return operation objects;
    `ts_rank()` returns ranks directly.

Module Structure
----------------

```text
rollings/
├── __init__.py             # Package marker
├── base.py                 # Time-series rank, sort and argsort helpers
├── core.py                 # _rolls container and max/min/rank operations
├── main.py                 # Register Series.rollings and DataFrame.rollings
└── dev.py                  # Development placeholder
```

Public API
----------

    Defaults: min_periods=None and count=None use window. Aggregated results
    and ts_rank keep the input index with NaN where the non-null count is
    below min_periods. values starts at the first full window and does not
    apply min_periods.

    max(count) selects the largest values and min(count) the smallest; selected
    values are sorted ascending. values uses an (input index, RANGE) MultiIndex when a
    window yields multiple rows. apply() calls function(values, axis=0,
    **func_kwds) with masked selected values; the function must reduce each
    column to one value.

    ts_rank() counts values <= the current value, including ties and the current
    value. A NaN current value yields 0 when valid values exist; an all-NaN
    window yields NaN. For Series input, ts_rank() returns a Series; max() and
    min() currently call iloc on the _max/_min operation object and raise
    AttributeError.

```text
# main.py
DataFrame.rollings  rollings(window, min_periods)                        Return a _rolls container
Series.rollings     rollings(window, min_periods)                        Return _rolls; see Series limitation

# core.py
_rolls              max(count)                                           Largest count values; default window
                    min(count)                                           Smallest count values; default window
                    ts_rank(pct)                                         Rank each column's last value; Series in, Series out
_max/_min           __call__(count)                                      Set selection count and return self
                    count                                                Current selection count, default window
                    mean()                                               Mean of selected values
                    std()                                                Population std (ddof=0) of selected values
                    sum()                                                Sum of selected values
                    apply(function, **func_kwds)                         Call function(values, axis=0); reduce each column
                    values                                               Raw selected values; MultiIndex for multiple rows

# base.py
ts_rank_unit        ts_rank_unit(array_obj, cut, pct, func, **kwargs)    Rank last row by count(values <= current)
ts_sort_unit        ts_sort_unit(array_obj, cut, pct, func, **kwargs)    Positive cut: smallest values; negative cut: largest
ts_argsort_unit     ts_argsort_unit(array_obj, cut, pct, func, **kwargs) Argsort indices with the same cut rule
```

---

# 滚动窗口操作 (rollings)

概要
----
    `rollings` 提供有序窗口统计和时间序列排名.
    在 DataFrame 或 Series 上调用 `.rollings(window, min_periods)` 获取 `_rolls` 容器.
    max(count) 和 min(count) 返回操作对象; ts_rank() 直接返回排名.

模块结构
--------

```text
rollings/
├── __init__.py             # 包初始化文件
├── base.py                 # 时序排名, 排序及索引排序辅助函数
├── core.py                 # _rolls 容器及最大/最小/排名操作
├── main.py                 # 注册 Series.rollings 和 DataFrame.rollings
└── dev.py                  # 开发占位文件
```

公开接口
--------

    默认值: min_periods=None 和 count=None 时使用 window. 聚合结果和 ts_rank
    保持输入索引, 非空计数低于 min_periods 的位置为 NaN. values 从第一个完整窗口
    开始, 不应用 min_periods.

    max(count) 选择最大值, min(count) 选择最小值; 所选值在每个窗口内按升序排列.
    每窗返回多行时, values 使用 (输入索引, RANGE) 多重索引. apply() 调用
    function(values, axis=0, **func_kwds), 传入带掩码的所选值;
    函数须将每列归约成一个值.

    ts_rank() 统计小于或等于当前值的个数, 并列值和当前值均计入. 当前值为 NaN 且
    存在有效值时为 0, 全 NaN 窗口返回 NaN. 对 Series 输入, ts_rank() 返回 Series;
    max() 和 min() 当前会对 _max/_min 操作对象调用 iloc 并抛出 AttributeError.

```text
# main.py
DataFrame.rollings  rollings(window, min_periods)                        返回 _rolls 容器
Series.rollings     rollings(window, min_periods)                        返回 _rolls; Series 限制见说明

# core.py
_rolls              max(count)                                           最大的 count 个值; 默认 window
                    min(count)                                           最小的 count 个值; 默认 window
                    ts_rank(pct)                                         计算每列末值排名; Series 输入返回 Series
_max/_min           __call__(count)                                      设置选择数量并返回自身
                    count                                                当前选择数量, 默认 window
                    mean()                                               所选值的均值
                    std()                                                所选值的总体标准差 (ddof=0)
                    sum()                                                所选值之和
                    apply(function, **func_kwds)                         调用 function(values, axis=0); 每列须归约
                    values                                               原始所选值; 多行时使用多重索引

# base.py
ts_rank_unit        ts_rank_unit(array_obj, cut, pct, func, **kwargs)    统计 <= 当前值的个数以计算末行排名
ts_sort_unit        ts_sort_unit(array_obj, cut, pct, func, **kwargs)    正 cut 取最小值; 负 cut 取最大值
ts_argsort_unit     ts_argsort_unit(array_obj, cut, pct, func, **kwargs) 按相同 cut 规则返回 argsort 索引
```
