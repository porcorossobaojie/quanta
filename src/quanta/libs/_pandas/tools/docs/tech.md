# Tech: Utility Tools (tools)

## Architecture

`tools` is a small collection of pandas and NumPy helpers:

```
tools/
├── core.py    # fillna, shift, log, halflife and array_roll
├── main.py    # DataFrame.tools, Series.tools and pd.tools binding
├── dev.py     # development placeholder
└── docs/      # this four-file manual
```

The implementation uses pandas and NumPy operations. There are no Numba kernels.

The call paths are:

```
DataFrame.tools.fillna    -> core.fillna(self._obj, fill_list)
DataFrame.tools.shift     -> core.shift(self._obj, n)
DataFrame.tools.log       -> core.log(self._obj, bias_adj, abs_adj)
DataFrame.tools.array_roll -> core.array_roll(self._obj.values, periods)

Series.tools.log          -> core.log(self._obj, bias_adj, abs_adj)
pd.tools.halflife         -> class_obj.halflife -> core.halflife
pd.tools.array_roll       -> class_obj.array_roll -> core.array_roll
```

## Composition and responsibilities

| Layer | Code | Responsibility | Output |
|---|---|---|---|
| DataFrame accessor | `main.py` | Forward fill_list, n, bias/abs flags and periods | DataFrame or ndarray |
| Series accessor | `main.py` | Forward log arguments only | Series |
| pandas helper class | `main.py` | Bind two static helpers as `pd.tools` | Function objects |
| Row alignment | `core.fillna` | Sort indices, find latest prior source rows, preserve NaNs | DataFrame |
| End shifting | `core.shift` | Find columns ending in NaN and shift them | Same DataFrame object |
| Log transform | `core.log` | Apply signed or standard logarithm | DataFrame or Series |
| Decay weights | `core.halflife` | Build normalized old-to-new weights | float32 ndarray |
| Sliding view | `core.array_roll` | Build a row-axis window view with strides | ndarray view |

The accessors are direct wrappers:

```python
# main.py
return fillna(self._obj, fill_list)
return shift(self._obj, n)
return log(self._obj, bias_adj, abs_adj)
return array_roll(self._obj.values, periods)

# Series accessor
return log(self._obj, bias_adj, abs_adj)
```

At import time, `main.py` exposes the two standalone helpers on pandas:

```python
class class_obj:
    halflife = staticmethod(halflife)
    array_roll = staticmethod(array_roll)

setattr(pd, MODULE_DIR, class_obj)
```

`MODULE_DIR` is `'tools'`, so the entry points are `pd.tools.halflife` and
`pd.tools.array_roll`.

## Row alignment: fillna

Despite the name, `core.fillna` performs row alignment rather than cell filling.
It sorts the source index, sorts the target labels, and builds the union of both
indices:

```python
df_obj = df_obj.sort_index()
index = sorted(fill_list)
if index and len(df_obj) and index[-1] >= df_obj.index[0]:
    new_idx = sorted(set(df_obj.index) | set(index))
    pos = {v: i for i, v in enumerate(new_idx)}
    position = [pos[i] for i in df_obj.index] + [len(new_idx)]
    repeats = np.diff(position)
    arr = np.repeat(df_obj.values, repeats, axis=0)
    lst = pd.DataFrame(
        arr, columns=df_obj.columns,
        index=new_idx[position[0]:]
    ).reindex(index)
else:
    lst = pd.DataFrame(np.nan, index=index, columns=df_obj.columns)
```

Each sorted source row is repeated for every union label until the next source
row. Reindexing to the sorted target labels keeps the latest prior source row;
labels before the first source row become NaN after reindexing. Source NaN cells
are repeated as-is and are never filled. If the target is empty, the source is
empty, or every target is earlier than the first source label, the result is an
all-NaN frame with the target labels.

The result index name is taken from `fill_list.name` when present, otherwise
from the source index:

```python
lst.index.name = getattr(fill_list, 'name', df_obj.index.name)
```

```python
source = pd.DataFrame({"A": [10.0, np.nan, 50.0]}, index=[1, 3, 5])
aligned = source.tools.fillna([0, 2, 4, 6])
assert np.isnan(aligned.loc[0, "A"])
assert aligned.loc[2, "A"] == 10.0
assert np.isnan(aligned.loc[4, "A"])
assert aligned.loc[6, "A"] == 50.0
```

Target 2 uses source row 1; target 4 uses source row 3 whose value is NaN; target
6 uses source row 5. Target 0 has no earlier source row.

## Shifting columns that end in NaN

`shift` finds the columns whose final value is null, then applies pandas shift to
those columns until the limit is reached:

```python
bools = df_obj.iloc[-1].isnull()
while n > 0 and bools.any():
    n -= 1
    df_obj.loc[:, bools] = df_obj.loc[:, bools].shift()
    bools = df_obj.iloc[-1].isnull()
return df_obj
```

The default pandas shift inserts NaN at the top and moves existing values down.
After each pass the last-row mask is recomputed, so a column stops once its last
row is no longer NaN. The operation modifies the input in place and returns the
same object. A non-positive `n` performs no shift.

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

A needs one shift, while B needs two because it ends with two NaNs.

## Signed and standard logarithms

`log` selects one of two formulas:

```python
if abs_adj:
    sign = np.sign(df_obj).replace(0, 1)
    x = sign * np.log((df_obj + sign * bias_adj).abs())
else:
    x = np.log(bias_adj + df_obj)
return x
```

With `abs_adj=True`, positive and negative values use symmetric sign-preserving
log magnitudes, and zero has sign +1. With the default `bias_adj=1`, zero maps to
0. With `abs_adj=False`, the function is a standard `log(bias_adj + x)` without
a domain guard.

```python
values = pd.DataFrame({"A": [-2.0, -1.0, 0.0, 1.0, 2.0]})
out = values.tools.log()
assert np.allclose(
    out["A"],
    [-np.log(3.0), -np.log(2.0), 0.0, np.log(2.0), np.log(3.0)],
)
```

A Series input follows the same arithmetic and returns a Series.

## Halflife weights

`halflife` constructs decay weights from oldest to newest:

```python
w = 0.5 ** (np.arange(window)[::-1] / halflife).astype('float32')
w = w / w.sum()
return w
```

Reversing `arange(window)` puts lag `window - 1` first and lag 0 last. The
unnormalized weight at lag `k` is `0.5 ** (k / halflife)`, and the final array is
normalized to sum to one in float32.

```python
weights = pd.tools.halflife(3, 1)
assert weights.dtype == np.float32
assert np.allclose(weights, [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0], atol=1e-6)
```

For a three-element window with halflife 1, the raw weights are 0.25, 0.5 and 1.

## Sliding array view

`array_roll` builds a strided view along axis 0:

```python
new_shape = list(array_2D.shape)
new_shape[0] = [periods, new_shape[0] - periods + 1]
new_shape = tuple(flatten_list(new_shape))
new_strides = list(array_2D.strides)
new_strides[0] = [array_2D.strides[0], array_2D.strides[0]]
new_strides = tuple(flatten_list(new_strides))
window = as_strided(array_2D, shape=new_shape, strides=new_strides)
return window.transpose(1, 0, 2)
```

The first axis before the transpose enumerates window positions; the second
enumerates rows inside a window. Transposing swaps them so the result has shape
`(n_rows - periods + 1, periods, n_columns)`. No copy is made; the returned array
shares memory with the input. `periods` is expected to satisfy
`1 <= periods <= n_rows`.

```python
array = np.arange(8).reshape(4, 2)
windows = pd.tools.array_roll(array, 3)
assert windows.shape == (2, 3, 2)
assert windows[1].tolist() == [[2, 3], [4, 5], [6, 7]]
assert np.shares_memory(windows, array)
```

`DataFrame.tools.array_roll` passes `self._obj.values` to the same function and
therefore returns the same kind of NumPy view.

## Invariants

- `fillna` sorts the source and target labels and never fills a source row's
  internal NaN cells. Its result is indexed by the sorted target labels.
- `shift` is in-place, returns the same object, and only continues with columns
  that still end in NaN. `n <= 0` performs no shifts.
- `log` preserves shape and uses sign `+1` for zero in the signed branch. The
  standard branch does not guard the logarithm domain.
- `halflife` returns a normalized float32 array in oldest-to-newest order.
- `array_roll` returns a view; modifying it modifies the input array. The caller
  must supply a valid 2D input and period range.
- `pd.tools` is attached when `main.py` is imported. The module contains no
  Numba kernels.

## Source map

| Component | Source |
|---|---|
| fillna | [core.py](../core.py#L18-L74) |
| shift | [core.py](../core.py#L77-L131) |
| log | [core.py](../core.py#L134-L194) |
| halflife | [core.py](../core.py#L197-L242) |
| array_roll | [core.py](../core.py#L245-L295) |
| DataFrame accessor | [main.py](../main.py#L18-L60) |
| Series accessor | [main.py](../main.py#L64-L84) |
| pd.tools binding | [main.py](../main.py#L87-L99) |

---

# 技术说明: 实用工具 (tools)

## 架构

`tools` 是一组较小的 pandas 与 NumPy 辅助函数:

```
tools/
├── core.py    # fillna, shift, log, halflife 和 array_roll
├── main.py    # DataFrame.tools, Series.tools 与 pd.tools 绑定
├── dev.py     # 开发占位文件
└── docs/      # 本四文件手册
```

实现使用 pandas 和 NumPy 运算, 不包含 Numba 内核.

调用路径:

```
DataFrame.tools.fillna    -> core.fillna(self._obj, fill_list)
DataFrame.tools.shift     -> core.shift(self._obj, n)
DataFrame.tools.log       -> core.log(self._obj, bias_adj, abs_adj)
DataFrame.tools.array_roll -> core.array_roll(self._obj.values, periods)

Series.tools.log          -> core.log(self._obj, bias_adj, abs_adj)
pd.tools.halflife         -> class_obj.halflife -> core.halflife
pd.tools.array_roll       -> class_obj.array_roll -> core.array_roll
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 输出 |
|---|---|---|---|
| DataFrame 访问器 | `main.py` | 转发 fill_list, n, bias/abs 标志和 periods | DataFrame 或 ndarray |
| Series 访问器 | `main.py` | 只转发 log 参数 | Series |
| pandas 辅助类 | `main.py` | 将两个静态辅助函数绑定为 `pd.tools` | 函数对象 |
| 行对齐 | `core.fillna` | 排序索引, 找最新先前源行, 保留 NaN | DataFrame |
| 末行位移 | `core.shift` | 找到末行为 NaN 的列并移动 | 同一 DataFrame 对象 |
| 对数变换 | `core.log` | 应用符号保留或普通对数 | DataFrame 或 Series |
| 衰减权重 | `core.halflife` | 生成从旧到新的归一化权重 | float32 ndarray |
| 滑动视图 | `core.array_roll` | 用步长构造行轴窗口视图 | ndarray 视图 |

访问器直接转发:

```python
# main.py
return fillna(self._obj, fill_list)
return shift(self._obj, n)
return log(self._obj, bias_adj, abs_adj)
return array_roll(self._obj.values, periods)

# Series accessor
return log(self._obj, bias_adj, abs_adj)
```

导入时, `main.py` 将两个独立辅助函数暴露到 pandas:

```python
class class_obj:
    halflife = staticmethod(halflife)
    array_roll = staticmethod(array_roll)

setattr(pd, MODULE_DIR, class_obj)
```

`MODULE_DIR` 为 `'tools'`, 因此入口为 `pd.tools.halflife` 和
`pd.tools.array_roll`.

## 行对齐: fillna

`core.fillna` 虽然名为 fillna, 实际是行对齐而非单元格填充. 它先排序源索引和
目标标签, 并构造两个索引的并集:

```python
df_obj = df_obj.sort_index()
index = sorted(fill_list)
if index and len(df_obj) and index[-1] >= df_obj.index[0]:
    new_idx = sorted(set(df_obj.index) | set(index))
    pos = {v: i for i, v in enumerate(new_idx)}
    position = [pos[i] for i in df_obj.index] + [len(new_idx)]
    repeats = np.diff(position)
    arr = np.repeat(df_obj.values, repeats, axis=0)
    lst = pd.DataFrame(
        arr, columns=df_obj.columns,
        index=new_idx[position[0]:]
    ).reindex(index)
else:
    lst = pd.DataFrame(np.nan, index=index, columns=df_obj.columns)
```

每个有序源行会重复到下一个源行之前的全部并集标签. 再索引到排序后的目标标签,
就得到不晚于目标的最新源行. 首个源行之前的目标标签在重索引后为 NaN. 源行内
NaN 原样重复, 不会被填充. 目标为空, 源为空, 或所有目标都早于首个源标签时,
返回全 NaN 框架.

结果索引名优先取 `fill_list.name`, 没有时取源索引:

```python
lst.index.name = getattr(fill_list, 'name', df_obj.index.name)
```

```python
source = pd.DataFrame({"A": [10.0, np.nan, 50.0]}, index=[1, 3, 5])
aligned = source.tools.fillna([0, 2, 4, 6])
assert np.isnan(aligned.loc[0, "A"])
assert aligned.loc[2, "A"] == 10.0
assert np.isnan(aligned.loc[4, "A"])
assert aligned.loc[6, "A"] == 50.0
```

目标 2 取源行 1; 目标 4 取源行 3, 其值为 NaN; 目标 6 取源行 5. 目标 0 没有
更早的源行.

## 移动末行为 NaN 的列

`shift` 对末行为空的列循环执行 pandas 平移:

```python
bools = df_obj.iloc[-1].isnull()
while n > 0 and bools.any():
    n -= 1
    df_obj.loc[:, bools] = df_obj.loc[:, bools].shift()
    bools = df_obj.iloc[-1].isnull()
return df_obj
```

默认平移在顶部插入 NaN, 并把现有值向下移动. 每轮重新计算末行掩码, 所以某列
末行一旦不再是 NaN 就停止. 操作原地修改输入并返回同一对象. `n` 非正时不做
任何移动.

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

A 只需要一次平移; B 末尾有两个 NaN, 需要两次.

## 符号保留与普通对数

`log` 选择两种公式:

```python
if abs_adj:
    sign = np.sign(df_obj).replace(0, 1)
    x = sign * np.log((df_obj + sign * bias_adj).abs())
else:
    x = np.log(bias_adj + df_obj)
return x
```

`abs_adj=True` 时正负值对称地保留符号, 零的符号取 +1. 默认 `bias_adj=1`,
所以零映射为 0. `abs_adj=False` 时是标准的 `log(bias_adj + x)`, 没有定义域
保护.

```python
values = pd.DataFrame({"A": [-2.0, -1.0, 0.0, 1.0, 2.0]})
out = values.tools.log()
assert np.allclose(
    out["A"],
    [-np.log(3.0), -np.log(2.0), 0.0, np.log(2.0), np.log(3.0)],
)
```

Series 输入执行相同算术并返回 Series.

## 半衰期权重

`halflife` 从旧到新构造衰减权重:

```python
w = 0.5 ** (np.arange(window)[::-1] / halflife).astype('float32')
w = w / w.sum()
return w
```

反转 `arange(window)` 使滞后 `window - 1` 在前, 滞后 0 在后. 滞后 `k` 的未归一化
权重为 `0.5 ** (k / halflife)`, 最终数组在 float32 下归一化到总和为 1.

```python
weights = pd.tools.halflife(3, 1)
assert weights.dtype == np.float32
assert np.allclose(weights, [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0], atol=1e-6)
```

三元素窗口, 半衰期 1 的原始权重为 0.25, 0.5 和 1.

## 滑动数组视图

`array_roll` 沿轴 0 构造步长视图:

```python
new_shape = list(array_2D.shape)
new_shape[0] = [periods, new_shape[0] - periods + 1]
new_shape = tuple(flatten_list(new_shape))
new_strides = list(array_2D.strides)
new_strides[0] = [array_2D.strides[0], array_2D.strides[0]]
new_strides = tuple(flatten_list(new_strides))
window = as_strided(array_2D, shape=new_shape, strides=new_strides)
return window.transpose(1, 0, 2)
```

转置前第一轴枚举窗口位置, 第二轴枚举窗口内行; 转置后形状为
`(n_rows - periods + 1, periods, n_columns)`. 不复制数据, 返回数组与原数组共享
内存. `periods` 需满足 `1 <= periods <= n_rows`.

```python
array = np.arange(8).reshape(4, 2)
windows = pd.tools.array_roll(array, 3)
assert windows.shape == (2, 3, 2)
assert windows[1].tolist() == [[2, 3], [4, 5], [6, 7]]
assert np.shares_memory(windows, array)
```

`DataFrame.tools.array_roll` 将 `self._obj.values` 传给同一函数, 返回同类 NumPy
视图.

## 不变量

- `fillna` 排序源索引和目标标签, 不填充源行内的 NaN; 结果按排序后的目标标签
  索引.
- `shift` 原地修改并返回同一对象, 只继续处理仍以 NaN 结尾的列; `n <= 0` 时不
  移动.
- `log` 保持形状, 符号保留分支中零值符号取 +1; 普通分支不保护对数定义域.
- `halflife` 返回从旧到新的归一化 float32 数组.
- `array_roll` 返回视图; 修改视图会修改输入数组. 调用者必须提供二维输入和
  有效窗口范围.
- `pd.tools` 在导入 `main.py` 时绑定. 模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| fillna | [core.py](../core.py#L18-L74) |
| shift | [core.py](../core.py#L77-L131) |
| log | [core.py](../core.py#L134-L194) |
| halflife | [core.py](../core.py#L197-L242) |
| array_roll | [core.py](../core.py#L245-L295) |
| DataFrame 访问器 | [main.py](../main.py#L18-L60) |
| Series 访问器 | [main.py](../main.py#L64-L84) |
| pd.tools 绑定 | [main.py](../main.py#L87-L99) |
