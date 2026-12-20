# Sample/Demo: Utility Tools (tools)

These examples use only in-memory objects. Run them in an environment where
`import quanta` works; they do not read or write a database or network service.

## 1. Row alignment

```python
import numpy as np
import pandas as pd
import quanta

source = pd.DataFrame({"A": [10.0, np.nan, 50.0]}, index=[1, 3, 5])
aligned = source.tools.fillna([0, 2, 4, 6])
assert aligned.index.tolist() == [0, 2, 4, 6]
assert pd.isna(aligned.loc[0, "A"])
assert aligned.loc[2, "A"] == 10.0
assert pd.isna(aligned.loc[4, "A"])
assert aligned.loc[6, "A"] == 50.0
```

`fillna()` aligns rows to the sorted target labels using the latest source row at
or before each label. It does not fill a source row's NaN cells.

## 2. Shift columns ending in NaN

```python
frame = pd.DataFrame(
    {
        "A": [1.0, 2.0, 3.0, np.nan],
        "B": [1.0, 2.0, np.nan, np.nan],
    },
    index=["D1", "D2", "D3", "D4"],
)
out = frame.tools.shift(2)
assert out is frame
assert np.allclose(frame["A"].to_numpy(), [np.nan, 1.0, 2.0, 3.0], equal_nan=True)
assert np.allclose(frame["B"].to_numpy(), [np.nan, np.nan, 1.0, 2.0], equal_nan=True)
```

`shift()` modifies the input in place. A column stops shifting once its last row
is no longer NaN.

## 3. Logarithmic transform

```python
values = pd.DataFrame({"A": [-2.0, -1.0, 0.0, 1.0, 2.0]})
signed_log = values.tools.log()
assert np.allclose(
    signed_log["A"],
    [-np.log(3.0), -np.log(2.0), 0.0, np.log(2.0), np.log(3.0)],
)

series_log = pd.Series([-1.0, 0.0, 2.0]).tools.log()
assert isinstance(series_log, pd.Series)
```

The default `abs_adj=True` computes
`sign(x) * log(abs(x + sign(x) * bias_adj))` with `bias_adj=1`.

## 4. Halflife weights

```python
weights = pd.tools.halflife(3, 1)
assert weights.dtype == np.float32
assert np.allclose(weights, [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0], atol=1e-6)
```

The weights are ordered from oldest to newest and normalized to sum to one.

## 5. Sliding array view

```python
array = np.arange(8).reshape(4, 2)
windows = pd.tools.array_roll(array, 3)
assert windows.shape == (2, 3, 2)
assert windows[1].tolist() == [[2, 3], [4, 5], [6, 7]]
assert np.shares_memory(windows, array)

frame_windows = pd.DataFrame(array).tools.array_roll(3)
assert frame_windows.shape == (2, 3, 2)
```

`array_roll()` returns a strided view along axis 0; each window contains consecutive
rows.

---

# 示例: 实用工具 (tools)

这些示例只使用内存对象. 请在能成功 `import quanta` 的环境中运行; 示例不会读取
或写入数据库或网络服务.

## 1. 行对齐

```python
import numpy as np
import pandas as pd
import quanta

source = pd.DataFrame({"A": [10.0, np.nan, 50.0]}, index=[1, 3, 5])
aligned = source.tools.fillna([0, 2, 4, 6])
assert aligned.index.tolist() == [0, 2, 4, 6]
assert pd.isna(aligned.loc[0, "A"])
assert aligned.loc[2, "A"] == 10.0
assert pd.isna(aligned.loc[4, "A"])
assert aligned.loc[6, "A"] == 50.0
```

`fillna()` 按排序后的目标标签, 为每个标签取不晚于它的最新源行. 它不会填充
源行内已有的 NaN 单元格.

## 2. 下移末行为 NaN 的列

```python
frame = pd.DataFrame(
    {
        "A": [1.0, 2.0, 3.0, np.nan],
        "B": [1.0, 2.0, np.nan, np.nan],
    },
    index=["D1", "D2", "D3", "D4"],
)
out = frame.tools.shift(2)
assert out is frame
assert np.allclose(frame["A"].to_numpy(), [np.nan, 1.0, 2.0, 3.0], equal_nan=True)
assert np.allclose(frame["B"].to_numpy(), [np.nan, np.nan, 1.0, 2.0], equal_nan=True)
```

`shift()` 原地修改输入. 一列的末行不再是 NaN 后, 该列停止移动.

## 3. 对数变换

```python
values = pd.DataFrame({"A": [-2.0, -1.0, 0.0, 1.0, 2.0]})
signed_log = values.tools.log()
assert np.allclose(
    signed_log["A"],
    [-np.log(3.0), -np.log(2.0), 0.0, np.log(2.0), np.log(3.0)],
)

series_log = pd.Series([-1.0, 0.0, 2.0]).tools.log()
assert isinstance(series_log, pd.Series)
```

默认 `abs_adj=True`, 在 `bias_adj=1` 时计算
`sign(x) * log(abs(x + sign(x) * bias_adj))`.

## 4. 半衰期权重

```python
weights = pd.tools.halflife(3, 1)
assert weights.dtype == np.float32
assert np.allclose(weights, [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0], atol=1e-6)
```

权重从旧到新排列, 归一化后总和为 1.

## 5. 滑动数组视图

```python
array = np.arange(8).reshape(4, 2)
windows = pd.tools.array_roll(array, 3)
assert windows.shape == (2, 3, 2)
assert windows[1].tolist() == [[2, 3], [4, 5], [6, 7]]
assert np.shares_memory(windows, array)

frame_windows = pd.DataFrame(array).tools.array_roll(3)
assert frame_windows.shape == (2, 3, 2)
```

`array_roll()` 返回沿轴 0 的步长视图; 每个窗口包含连续行.
