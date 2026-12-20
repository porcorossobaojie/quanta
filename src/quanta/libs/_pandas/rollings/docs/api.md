# API: Rolling Window Operations (rollings)

## Accessors

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.rollings | rollings(window, min_periods) | Return a `_rolls` container; min_periods=None uses window |
| Series.rollings | rollings(window, min_periods) | Return `_rolls` for a one-column Series; see Series limitation |

## Container and operations

| Owner | Signature or property | Description |
|---|---|---|
| _rolls | max(count) | Return the largest-count operation; count=None uses window |
|  | min(count) | Return the smallest-count operation; count=None uses window |
|  | ts_rank(pct) | Rank the current value in each window; pct defaults to True |
| _max, _min | __call__(count) | Set selection count and return the operation object |
|  | count | Effective selection count, defaulting to window |
|  | mean() | Mean of selected values per window |
|  | std() | Population standard deviation (ddof=0) of selected values |
|  | sum() | Sum of selected values |
|  | apply(function, **func_kwds) | Call function(values, axis=0, **func_kwds) on selected values |
|  | values | Raw selected values sorted ascending within each window |

## Support functions

| Owner | Signature or property | Description |
|---|---|---|
| rollings.base | ts_rank_unit(array_obj, cut, pct, func, **kwargs) | Rank the last row by the count of values less than or equal to it |
|  | ts_sort_unit(array_obj, cut, pct, func, **kwargs) | Sort and slice each column; positive cut keeps smallest values |
|  | ts_argsort_unit(array_obj, cut, pct, func, **kwargs) | Argsort indices with the same positive/negative cut rule |

## Behavior

- `min_periods=None` and `count=None` use `window`. All aggregations and
  `ts_rank` return the input index and leave NaN where the full-window non-null
  count is below `min_periods`. Leading rows before the first full window are
  NaN even when `min_periods` is smaller than `window`.
- `values` starts at the first full window and does not apply `min_periods`. It
  returns an `(input index, RANGE)` MultiIndex when a window contributes multiple
  rows; a single value per window uses the window-end index label.
- `max(count)` selects the largest values and `min(count)` the smallest. Selected
  values are sorted ascending inside each window. The positive/negative cut rule
  can include masked entries when `count` exceeds the available valid values.
- `mean()`, `std()` and `sum()` call NumPy masked/NaN-aware reductions over the
  selected values. `std()` uses ddof=0. `apply()` calls
  `function(values, axis=0, **func_kwds)` with masked selected values and expects
  one value per column.
- `ts_rank()` counts values less than or equal to the current (last) value,
  including ties and the current value. A NaN current value gives 0 when valid
  values exist; an all-NaN window gives NaN. With `pct=True`, the count is divided
  by the number of non-NaN values.
- For Series input, `ts_rank()` returns a Series. `max()` and `min()` currently
  raise AttributeError because the operation object has no `iloc`; only the
  DataFrame path is complete.

---

# API: 滚动窗口操作 (rollings)

## 访问器

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.rollings | rollings(window, min_periods) | 返回 `_rolls` 容器; min_periods=None 时使用 window |
| Series.rollings | rollings(window, min_periods) | 为单列 Series 返回 `_rolls`; 系列限制见说明 |

## 容器与操作

| Owner | Signature or property | Description |
|---|---|---|
| _rolls | max(count) | 返回取最大 count 个值的操作; count=None 时使用 window |
|  | min(count) | 返回取最小 count 个值的操作; count=None 时使用 window |
|  | ts_rank(pct) | 对每个窗口的当前值排名; pct 默认 True |
| _max, _min | __call__(count) | 设置选择数量并返回操作对象 |
|  | count | 当前有效选择数量, 默认 window |
|  | mean() | 每个窗口所选值的均值 |
|  | std() | 所选值的总体标准差 (ddof=0) |
|  | sum() | 所选值之和 |
|  | apply(function, **func_kwds) | 以 function(values, axis=0, **func_kwds) 调用所选值 |
|  | values | 每个窗口内按升序排列的原始所选值 |

## 支撑函数

| Owner | Signature or property | Description |
|---|---|---|
| rollings.base | ts_rank_unit(array_obj, cut, pct, func, **kwargs) | 按小于等于最后值的个数计算末行排名 |
|  | ts_sort_unit(array_obj, cut, pct, func, **kwargs) | 对每列排序并切片; 正 cut 取最小值 |
|  | ts_argsort_unit(array_obj, cut, pct, func, **kwargs) | 按相同正负 cut 规则返回 argsort 索引 |

## 行为说明

- `min_periods=None` 和 `count=None` 使用 `window`. 所有聚合与 `ts_rank` 保持
  输入索引, 完整窗口非空计数低于 `min_periods` 的位置为 NaN. 即使 `min_periods`
  小于 `window`, 首个完整窗口之前仍为 NaN.
- `values` 从第一个完整窗口开始, 不应用 `min_periods`. 每窗返回多行时使用
  `(input index, RANGE)` 多级索引; 每窗单行时使用窗口结束索引标签.
- `max(count)` 选择最大值, `min(count)` 选择最小值. 所选值在每个窗口内按升序
  排列. 当 `count` 超过有效值个数时, 正负 cut 规则可能包含掩码项.
- `mean()`, `std()` 和 `sum()` 对所选值调用 NumPy 掩码/NaN 感知归约.
  `std()` 使用 ddof=0. `apply()` 以
  `function(values, axis=0, **func_kwds)` 调用函数, 传入掩码后的所选值, 期望每列
  返回一个值.
- `ts_rank()` 统计小于等于当前值 (最后一行值) 的元素个数, 并列值和当前值均计入.
  当前值为 NaN 且存在有效值时排名为 0; 全 NaN 窗口为 NaN. `pct=True` 时计数
  除以非 NaN 值个数.
- Series 输入的 `ts_rank()` 返回 Series. `max()` 与 `min()` 当前会因为操作对象
  没有 `iloc` 而抛出 AttributeError; 只有 DataFrame 路径完整.
