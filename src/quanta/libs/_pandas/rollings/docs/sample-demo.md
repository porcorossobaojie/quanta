# Sample/Demo: Rolling Window Operations (rollings)

These examples use only in-memory DataFrames. Run them in an environment where
`import quanta` works; they do not read or write a database or network service.

## 1. Largest and smallest values

```python
import numpy as np
import pandas as pd
import quanta

data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
rolled = data.rollings(3, min_periods=3)

max_mean = rolled.max(2).mean()
assert max_mean["A"].iloc[:2].isna().all()
assert np.allclose(max_mean["A"].iloc[2:], [2.5, 3.5, 4.5])

min_sum = rolled.min(2).sum()
assert np.allclose(min_sum["A"].iloc[2:], [3.0, 5.0, 7.0])
```

The first two output positions are NaN because a three-row window has not yet
formed. `max(2)` selects the two largest values from each window; `min(2)`
selects the two smallest.

## 2. Raw selected values

```python
values = rolled.max(2).values
assert np.allclose(values["A"].to_numpy(), [2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
assert values.index.get_level_values("RANGE").tolist() == [0, 1, 0, 1, 0, 1]
```

`values` starts at the first full window and does not apply `min_periods`.
Multiple values per window use an `(input index, RANGE)` MultiIndex and are
sorted ascending inside the window.

## 3. Time-series rank

```python
rank_data = pd.DataFrame({"A": [3.0, 1.0, 2.0, 2.0]})
rank = rank_data.rollings(3).ts_rank()
assert np.isclose(rank["A"].iloc[2], 2.0 / 3.0)
assert np.isclose(rank["A"].iloc[3], 1.0)

with_nan = pd.DataFrame({"A": [1.0, 2.0, np.nan, 3.0, 4.0]})
nan_rank = with_nan.rollings(3, min_periods=1).ts_rank()
assert nan_rank["A"].iloc[2] == 0.0
assert np.isclose(nan_rank["A"].iloc[3], 1.0)
```

`ts_rank()` counts values less than or equal to the current row value, including
ties. A NaN current value gives 0 when the window has valid values.

## 4. Custom reduction and min_periods

```python
spread = rolled.max(2).apply(
    lambda x, axis: np.nanmax(x, axis=axis) - np.nanmin(x, axis=axis)
)
assert np.allclose(spread["A"].iloc[2:], [1.0, 1.0, 1.0])

loose = data.rollings(3, min_periods=1).max(2).mean()
assert loose["A"].iloc[:2].isna().all()
assert np.allclose(loose["A"].iloc[2:], [2.5, 3.5, 4.5])
```

`apply()` calls the function as `function(values, axis=0)` and expects one value
per column. Lowering `min_periods` filters complete windows; it does not create
results before the first full window.

## 5. Series rank

```python
series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="S")
series_rank = series.rollings(3).ts_rank()
assert isinstance(series_rank, pd.Series)
assert series_rank.iloc[2] == 1.0
```

Series `ts_rank()` returns a Series. The current Series `max()` and `min()` paths
raise AttributeError because the operation object has no `iloc`.

---

# 示例: 滚动窗口操作 (rollings)

这些示例只使用内存中的 DataFrame. 请在能成功 `import quanta` 的环境中运行;
示例不会读取或写入数据库或网络服务.

## 1. 最大/最小选择

```python
import numpy as np
import pandas as pd
import quanta

data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
rolled = data.rollings(3, min_periods=3)

max_mean = rolled.max(2).mean()
assert max_mean["A"].iloc[:2].isna().all()
assert np.allclose(max_mean["A"].iloc[2:], [2.5, 3.5, 4.5])

min_sum = rolled.min(2).sum()
assert np.allclose(min_sum["A"].iloc[2:], [3.0, 5.0, 7.0])
```

前两行是 NaN, 因为三行窗口尚未形成. `max(2)` 每窗取最大的两个值;
`min(2)` 每窗取最小的两个值.

## 2. 原始所选值

```python
values = rolled.max(2).values
assert np.allclose(values["A"].to_numpy(), [2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
assert values.index.get_level_values("RANGE").tolist() == [0, 1, 0, 1, 0, 1]
```

`values` 从第一个完整窗口开始, 不应用 `min_periods`. 每窗多个值使用
`(input index, RANGE)` 多级索引, 窗口内升序排列.

## 3. 时序排名

```python
rank_data = pd.DataFrame({"A": [3.0, 1.0, 2.0, 2.0]})
rank = rank_data.rollings(3).ts_rank()
assert np.isclose(rank["A"].iloc[2], 2.0 / 3.0)
assert np.isclose(rank["A"].iloc[3], 1.0)

with_nan = pd.DataFrame({"A": [1.0, 2.0, np.nan, 3.0, 4.0]})
nan_rank = with_nan.rollings(3, min_periods=1).ts_rank()
assert nan_rank["A"].iloc[2] == 0.0
assert np.isclose(nan_rank["A"].iloc[3], 1.0)
```

`ts_rank()` 统计小于等于当前行值的元素个数, 并列值也计入. 当前值为 NaN 且窗口
存在有效值时排名为 0.

## 4. 自定义归约与 min_periods

```python
spread = rolled.max(2).apply(
    lambda x, axis: np.nanmax(x, axis=axis) - np.nanmin(x, axis=axis)
)
assert np.allclose(spread["A"].iloc[2:], [1.0, 1.0, 1.0])

loose = data.rollings(3, min_periods=1).max(2).mean()
assert loose["A"].iloc[:2].isna().all()
assert np.allclose(loose["A"].iloc[2:], [2.5, 3.5, 4.5])
```

`apply()` 以 `function(values, axis=0)` 调用函数, 期望每列返回一个值. 降低
`min_periods` 只过滤完整窗口, 不会在首个完整窗口之前生成结果.

## 5. Series 排名

```python
series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="S")
series_rank = series.rollings(3).ts_rank()
assert isinstance(series_rank, pd.Series)
assert series_rank.iloc[2] == 1.0
```

Series 的 `ts_rank()` 返回 Series. Series 的 `max()` 和 `min()` 当前会因操作
对象没有 `iloc` 而抛出 AttributeError.
