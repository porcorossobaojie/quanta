# Sample/Demo: Generation and Grouping (gen)

These examples use only in-memory DataFrames. Run them in an environment where
`import quanta` works; they do not read or write a database, broker account or
network service.

## 1. Grouping and portfolio returns

```python
import numpy as np
import pandas as pd
import quanta

dates = pd.date_range("2024-01-02", periods=2, freq="B")
assets = ["A", "B", "C", "D"]
factor = pd.DataFrame(
    [[4.0, 3.0, 2.0, 1.0],
     [1.0, 2.0, 3.0, 4.0]],
    index=dates,
    columns=assets,
)
labels = factor.gen.group(rule=2, order=False)
assert labels.iloc[0].tolist() == [2.0, 2.0, 1.0, 1.0]
assert labels.iloc[1].tolist() == [1.0, 1.0, 2.0, 2.0]

returns = pd.DataFrame(0.01, index=dates, columns=assets)
portfolio = factor.gen.group_return(
    returns=returns,
    rule=2,
    order=False,
    shift=0,
    roll=1,
    fillna=False,
)
assert portfolio.columns.tolist() == [1.0, 2.0]
assert np.allclose(portfolio.to_numpy(), 0.01)
```

`group_return(..., shift=0)` uses same-row labels; in a typical backtest the
default `shift=1` uses the prior row's signal. `roll` is a forward mean window,
not a trailing one.

## 2. Weighting and selection

```python
raw = pd.DataFrame([[2.0, 4.0], [np.nan, 6.0]], columns=["A", "B"])
weighted = raw.gen.weight()
expected_weighted = pd.DataFrame(
    [[1.0, 2.0], [np.nan, 6.0]], columns=["A", "B"]
)
pd.testing.assert_frame_equal(weighted, expected_weighted)

selection = pd.DataFrame(
    [[5.0, 4.0, 3.0, 2.0],
     [5.0, 1.0, 4.0, 3.0]],
    columns=["A", "B", "C", "D"],
)
cut = selection.gen.cut(
    right=2, rng_right=1, left=1, rng_left=0, pct=False
)
assert cut.iloc[0].tolist() == [True, True, False, False]
assert cut.iloc[1].tolist() == [True, False, False, False]

dynamic = selection.gen.d_cut(count=2, max_count=1)
assert dynamic.iloc[0].tolist() == [1.0, 2.0, 0.0, 0.0]
assert dynamic.iloc[1].tolist() == [1.0, 0.0, 2.0, 0.0]
```

`weight()` defaults to equal weights when `w_df=None`. `cut()` here uses the
accessor argument order `(right, rng_right, left, rng_left)` and `pct=False`.
`d_cut()` returns current full-row ranks for selected names and 0 otherwise.

## 3. Event windows

```python
from quanta.libs._pandas.gen.event import event_window

series = pd.DataFrame({"A": [70, 80, 90, 100, 120, 150, 150, 150]})
window = event_window(series, periods=6)
assert window.lag(0).iat[-1, 0] == 150
assert window.lag(4).iat[-1, 0] == 80
assert window.diff(4).iat[-1, 0] == 70
assert window.sum(3).iat[-1, 0] == 370
assert np.isclose(window.mean(3, offset=1).iat[-1, 0], (120 + 100 + 90) / 3)
assert np.isclose(window.std(3, offset=2).iat[-1, 0], 10)
```

Repeated 150 values do not create new events: event detection compares adjacent
inputs and only an absolute change above the threshold creates an event. When
the flow accessor is registered, `series.f.event(periods=6)` is the equivalent
accessor entry point.

## 4. Rolling weighted mean

```python
smooth_input = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]})
smooth = smooth_input.gen.roll_weight([0.5, 0.5, 0.25], fillna=0)
expected_smooth = pd.DataFrame({"A": [np.nan, np.nan, 1.8, 2.8]})
pd.testing.assert_frame_equal(smooth, expected_smooth)
```

Weights are ordered oldest to newest. The numerator fills missing inputs with
`fillna`; the denominator sums weights only over originally non-null cells. The
first `len(weights) - 1` output rows are NaN.

These calls exercise the Numba-backed grouping, portfolio and event paths. The
first invocation can include Numba compilation time; `cache=True` caches compiled
code, not results.

---

# 示例:生成与分组 (gen)

这些示例只使用内存中的 DataFrame. 请在能成功 `import quanta` 的环境中运行;
示例不会读取或写入数据库, 券商账户或网络服务.

## 1. 分组与组合收益

```python
import numpy as np
import pandas as pd
import quanta

dates = pd.date_range("2024-01-02", periods=2, freq="B")
assets = ["A", "B", "C", "D"]
factor = pd.DataFrame(
    [[4.0, 3.0, 2.0, 1.0],
     [1.0, 2.0, 3.0, 4.0]],
    index=dates,
    columns=assets,
)
labels = factor.gen.group(rule=2, order=False)
assert labels.iloc[0].tolist() == [2.0, 2.0, 1.0, 1.0]
assert labels.iloc[1].tolist() == [1.0, 1.0, 2.0, 2.0]

returns = pd.DataFrame(0.01, index=dates, columns=assets)
portfolio = factor.gen.group_return(
    returns=returns,
    rule=2,
    order=False,
    shift=0,
    roll=1,
    fillna=False,
)
assert portfolio.columns.tolist() == [1.0, 2.0]
assert np.allclose(portfolio.to_numpy(), 0.01)
```

`group_return(..., shift=0)` 使用当日标签; 典型回测中默认 `shift=1` 使用前一行
信号. `roll` 是向前平均窗口, 不是滚动过去窗口.

## 2. 加权与筛选

```python
raw = pd.DataFrame([[2.0, 4.0], [np.nan, 6.0]], columns=["A", "B"])
weighted = raw.gen.weight()
expected_weighted = pd.DataFrame(
    [[1.0, 2.0], [np.nan, 6.0]], columns=["A", "B"]
)
pd.testing.assert_frame_equal(weighted, expected_weighted)

selection = pd.DataFrame(
    [[5.0, 4.0, 3.0, 2.0],
     [5.0, 1.0, 4.0, 3.0]],
    columns=["A", "B", "C", "D"],
)
cut = selection.gen.cut(
    right=2, rng_right=1, left=1, rng_left=0, pct=False
)
assert cut.iloc[0].tolist() == [True, True, False, False]
assert cut.iloc[1].tolist() == [True, False, False, False]

dynamic = selection.gen.d_cut(count=2, max_count=1)
assert dynamic.iloc[0].tolist() == [1.0, 2.0, 0.0, 0.0]
assert dynamic.iloc[1].tolist() == [1.0, 0.0, 2.0, 0.0]
```

`w_df=None` 时 `weight()` 默认使用等权. 这里的 `cut()` 使用访问器参数顺序
`(right, rng_right, left, rng_left)` 和 `pct=False`. `d_cut()` 对选中标的返回
当前完整行排名, 其余为 0.

## 3. 事件窗口

```python
from quanta.libs._pandas.gen.event import event_window

series = pd.DataFrame({"A": [70, 80, 90, 100, 120, 150, 150, 150]})
window = event_window(series, periods=6)
assert window.lag(0).iat[-1, 0] == 150
assert window.lag(4).iat[-1, 0] == 80
assert window.diff(4).iat[-1, 0] == 70
assert window.sum(3).iat[-1, 0] == 370
assert np.isclose(window.mean(3, offset=1).iat[-1, 0], (120 + 100 + 90) / 3)
assert np.isclose(window.std(3, offset=2).iat[-1, 0], 10)
```

重复的 150 不会产生新事件: 事件识别比较相邻输入, 只有超过阈值的绝对变化才会
触发事件. 注册 flow 访问器后, `series.f.event(periods=6)` 是等价的访问器入口.

## 4. 滚动加权均值

```python
smooth_input = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]})
smooth = smooth_input.gen.roll_weight([0.5, 0.5, 0.25], fillna=0)
expected_smooth = pd.DataFrame({"A": [np.nan, np.nan, 1.8, 2.8]})
pd.testing.assert_frame_equal(smooth, expected_smooth)
```

权重从旧到新排列. 分子用 `fillna` 填充缺失输入; 分母只对原始非空单元格累加
权重. 前 `len(weights) - 1` 行输出为 NaN.

这些调用会触发由 Numba 支持的分组, 组合和事件路径. 首次调用可能包含 Numba
编译时间; `cache=True` 缓存编译代码, 不缓存计算结果.
