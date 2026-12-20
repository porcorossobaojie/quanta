# Summary: Rolling Window Operations (rollings)

`rollings` provides ordered rolling-window statistics and time-series ranks.
Calling `.rollings(window, min_periods)` on a Series or DataFrame returns a
`_rolls` container. Its `max(count)` and `min(count)` methods return operation
objects; `ts_rank()` returns ranks directly.

The module covers:
- Selecting the largest or smallest `count` values from each full window.
- Mean, population standard deviation, sum and custom reductions over selected
  values.
- Raw selected values, sorted ascending within each window.
- Time-series percentile or count ranks of the current row within a window.

Design points:
- The first output row corresponds to the first full window. Leading rows are
  NaN; `min_periods` filters complete windows but does not create partial-window
  results.
- `values` ignores `min_periods` and starts at the first full window. When a
  window returns multiple rows, the index is an `(input index, RANGE)` MultiIndex.
- Series `ts_rank()` works; Series `max()`/`min()` currently raise
  AttributeError because the operation object has no `iloc`.
- The implementation uses NumPy masked arrays and Python window loops; it does
  not use Numba.

---

# 概要: 滚动窗口操作 (rollings)

`rollings` 提供有序窗口统计和时间序列排名. 在 Series 或 DataFrame 上调用
`.rollings(window, min_periods)` 获取 `_rolls` 容器; `max(count)` 和
`min(count)` 返回操作对象, `ts_rank()` 直接返回排名.

模块覆盖:
- 每个完整窗口中选择最大或最小的 `count` 个值;
- 对所选值计算均值, 总体标准差, 和自定义归约;
- 返回窗口内按升序排列的原始所选值;
- 计算当前行在窗口内的时间序列计数或百分比排名.

设计要点:
- 第一行结果对应第一个完整窗口, 之前位置为 NaN; `min_periods` 过滤完整窗口,
  不生成部分窗口结果.
- `values` 忽略 `min_periods`, 从第一个完整窗口开始. 每窗多行时索引为
  `(input index, RANGE)` 多级索引.
- Series 的 `ts_rank()` 可用; Series 的 `max()`/`min()` 当前会因为操作对象没有
  `iloc` 而抛出 AttributeError.
- 实现使用 NumPy 掩码数组和 Python 窗口循环, 不使用 Numba.
