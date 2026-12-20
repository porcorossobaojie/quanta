# Tech: Rolling Window Operations (rollings)

## Architecture

`rollings` separates accessors, the rolling container, operation objects and the
low-level masked-array helpers:

```
rollings/
├── base.py    # ts_rank_unit, ts_sort_unit, ts_argsort_unit
├── core.py    # _meta, _max, _min, _rank and _rolls
├── main.py    # Series.rollings and DataFrame.rollings accessors
├── dev.py     # development placeholder
└── docs/      # this four-file manual
```

The implementation uses NumPy masked arrays and Python loops over full windows.
It does not contain Numba kernels. Lazy caches are limited to the masked panel and
the full-window non-null counts.

The call paths are:

```
DataFrame.rollings(window, min_periods) -> _rolls
Series.rollings(window, min_periods)    -> _rolls -> one-column DataFrame

_rolls.max(count) -> _max -> mean/std/sum/apply/values
_rolls.min(count) -> _min -> inherited aggregation methods
_rolls.ts_rank(pct) -> _rank -> _meta._rolling_obj -> ts_rank_unit

_max/_min.mean() -> _meta._rolling_obj -> ts_sort_unit -> selected values
values property  -> _meta._rolling_obj -> all selected rows
```

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Accessors | `main.py` | Register `.rollings`, forward window and min_periods | `_rolls` |
| Container | `_rolls.__init__` | Convert Series to a frame, set min_periods, create operation objects | `_rolls` |
| Window engine | `_meta._rolling_obj` | Loop over full windows, call the unit function, combine rows | DataFrame |
| Selection units | `base.ts_sort_unit` | Masked sort and positive/negative cut | selected values |
| Rank unit | `base.ts_rank_unit` | Compare the last value with the window | rank vector |
| Maximum operation | `_max` | Largest-count selection and aggregations | DataFrame |
| Minimum operation | `_min` | Same methods with the smallest-count selection | DataFrame |
| Rank operation | `_rank` | Apply time-series rank and filter by min_periods | DataFrame |
| Argsort support | `base.ts_argsort_unit` | Masked argsort with the same cut rule | index array |

`_rolls` constructs the operation objects once:

```python
self._is_series = True if isinstance(pandas_obj, pd.Series) else False
self._obj = pandas_obj.to_frame() if self._is_series else pandas_obj
self.window = window
self.min_periods = min_periods if min_periods is not None else window
self._max_class = _max(self._obj, self.window, self.min_periods)
self._min_class = _min(self._obj, self.window, self.min_periods)
self._rank_class = _rank(self._obj, self.window, self.min_periods)
```

`_max` and `_min` are stateful operation objects. Their `count` property defaults
to `window`; calling `max(count)` or `min(count)` sets `_count` and returns the
object. Aggregation methods then use that count.

## Window loop and output index

`_meta._rolling_obj` is the common engine for selection, aggregation and rank:

```python
idx_0, idx_1 = array_obj.shape
outer = []
window = self.window
ascending = self._ascending
count = self.count * (1 if ascending else -1)
for i in range(window, idx_0 + 1):
    obj = self._ts_func(
        array_obj[i - window: i],
        cut=count,
        pct=pct,
        func=group_func,
        **kwargs,
    )
    outer.append(obj)
df = np.ma.concatenate(outer).reshape(-1, idx_1)
lens = int(df.shape[0] / (idx_0 - window + 1))
index = pd.MultiIndex.from_product(
    [self._obj.index[window - 1:], range(lens)],
    names=[self._obj.index.name, 'RANGE']
) if lens > 1 else self._obj.index[window - 1:]
```

Only complete windows enter the loop. With five rows and a window of three, the
first result row corresponds to the window at index 2. A reduction returns one
row per window; `values` or a custom multi-row function returns `lens > 1` rows
per window and therefore uses the `(input index, RANGE)` MultiIndex.

`_max` sets `_ascending=False`, so its cut is negative. `_min` sets
`_ascending=True`, so its cut is positive. In `ts_sort_unit`:

```python
endwith = True if cut > 0 else False
x = np.ma.sort(array_obj, axis=0, endwith=endwith)
x = x[:cut] if endwith else x[cut:]
x = func(x, axis=0, **kwargs) if func is not None else x
```

Positive cut selects the smallest values; negative cut selects the largest.
Both branches return the selected block in ascending order. When `count` exceeds
the number of valid observations, masked entries can enter the selected block.

## Aggregations, apply and values

`_max.mean` and its siblings delegate to `_rolling_obj`, then restore the input
index and apply the min-period mask:

```python
x = self._rolling_obj(self._masked_obj, False, np.nanmean)
x = x.reindex(self._obj.index)
x = x[self._min_periods_mask >= self.min_periods]
```

`mean`, `std` and `sum` use `np.nanmean`, `np.nanstd` and `np.nansum`. `std` uses
NumPy's default ddof=0. `apply` uses `_apply`, which calls the user function
through the same rolling engine:

```python
x = self._apply(self._masked_obj, function, **func_kwds)
x = x.reindex(self._obj.index)
x = x[self._min_periods_mask >= self.min_periods]
```

The callable receives masked selected values as `function(values, axis=0,
**func_kwds)` and must reduce each column to one value for the ordinary
date-indexed result. `values` skips both the reindex and the min-period filter:

```python
@property
def values(self):
    x = self._rolling_obj(self._masked_obj, False, None)
    return x
```

### Example: window selection

```python
data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
rolled = data.rollings(3, min_periods=3)
max_mean = rolled.max(2).mean()
assert np.allclose(max_mean["A"].iloc[2:], [2.5, 3.5, 4.5])
```

The windows are `[1, 2, 3]`, `[2, 3, 4]` and `[3, 4, 5]`; the two largest values
are `[2, 3]`, `[3, 4]` and `[4, 5]`. The corresponding means are 2.5, 3.5 and
4.5. The first two output rows are NaN because no complete window exists there.

```python
values = rolled.max(2).values
assert np.allclose(values["A"].to_numpy(), [2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
assert values.index.get_level_values("RANGE").tolist() == [0, 1, 0, 1, 0, 1]
```

`values` begins at the first full window and does not apply `min_periods`.

## Time-series rank

`ts_rank_unit` compares the last row with all rows in the window:

```python
x = (array_obj <= array_obj[-1]).sum(axis=0)
nans = (~np.isnan(array_obj)).sum(axis=0)
x = np.where(nans == 0, np.nan, x)
if pct:
    x = x / nans
return x
```

The comparison counts values less than or equal to the current value, including
ties and the current value. If the current value is NaN, comparisons are false
and the result is 0 when valid values exist. If the whole window is NaN, `nans`
is zero and the result is NaN. `_rank.__call__` passes raw values through
`_rolling_obj` and then applies the same index and min-period filtering:

```python
x = self._rolling_obj(self._obj.values, pct, None)
x = x.reindex(self._obj.index)
x = x[self._min_periods_mask >= self.min_periods]
```

```python
rank_data = pd.DataFrame({"A": [3.0, 1.0, 2.0, 2.0]})
rank = rank_data.rollings(3).ts_rank()
assert np.isclose(rank["A"].iloc[2], 2.0 / 3.0)
assert np.isclose(rank["A"].iloc[3], 1.0)
```

At the first full window `[3, 1, 2]`, the current value 2 has two values less than
or equal to it, giving `2 / 3`. At the next window `[1, 2, 2]`, all three values
are counted.

With a NaN current value:

```python
with_nan = pd.DataFrame({"A": [1.0, 2.0, np.nan, 3.0, 4.0]})
rank = with_nan.rollings(3, min_periods=1).ts_rank()
assert rank["A"].iloc[2] == 0.0
assert np.isclose(rank["A"].iloc[3], 1.0)
```

The first full window is `[1, 2, NaN]`, so the current NaN gives zero; the next
window `[2, NaN, 3]` has two valid values and the current 3 counts both.

## min_periods, masked values and Series

The non-null count is computed only for full windows:

```python
obj = self._obj.notnull().rolling(self.window, min_periods=self.window).sum()
```

The leading `window - 1` rows are NaN. Aggregation methods compare this count
with `self.min_periods`; therefore lowering `min_periods` filters complete
windows but still does not create results before the first complete window.
`values` ignores this mask.

`_max._masked_obj` creates a masked array once and caches it:

```python
obj = self._obj.values
self._masked_obj_ = np.ma.array(obj, mask=np.isnan(obj))
```

The selection units operate on masked arrays, and `np.ma.sort` with `endwith`
controls whether masked values sit at the end (positive cut) or the beginning
(negative cut).

Series inputs are converted to one-column DataFrames by `_rolls.__init__`.
`ts_rank` returns a Series through `x.iloc[:, 0]`. The `max` and `min` methods on
a Series currently reach the same `iloc` call on an operation object, which has no
`iloc`, so they raise AttributeError. The intended branch is visible in:

```python
x = self._max_class(count)
if self._is_series:
    # _max has no iloc; this Series path raises AttributeError.
    x = x.iloc[:, 0]
```

`base.ts_argsort_unit` implements the same masked sort/cut rule for argsort
indices. It is a low-level support function and is not used by the current
`_rolls` methods.

## Invariants

- Aggregations and `ts_rank` keep the input index; full-window non-null counts
  below `min_periods` are masked to NaN. The first full window is at index
  `window - 1`.
- `values` ignores `min_periods` and starts at the first full window. It uses an
  `(input index, RANGE)` MultiIndex when each window contributes multiple rows.
- `max`/`min` selected values are sorted ascending within each window even though
  `max` chooses the largest values. `count` defaults to `window`; out-of-range
  counts can include masked entries.
- `std` is population standard deviation (ddof=0). `apply` must reduce each
  column to one scalar; it receives masked selected values.
- `ts_rank` counts `<=` the current value. A NaN current value gives 0 with valid
  peers; all-NaN windows give NaN. `pct` divides by the non-null count.
- Series `max`/`min` raise AttributeError; Series `ts_rank` works. No Numba code
  exists in this module.

## Source map

| Component | Source |
|---|---|
| Rank, sort and argsort units | [base.py](../base.py#L14-L218) |
| _meta, _max, _min, _rank, _rolls | [core.py](../core.py#L16-L775) |
| Series and DataFrame accessors | [main.py](../main.py#L15-L122) |
| Series accessor | [main.py](../main.py#L15-L68) |
| DataFrame accessor | [main.py](../main.py#L71-L122) |

---

# 技术说明: 滚动窗口操作 (rollings)

## 架构

`rollings` 将访问器, 滚动容器, 操作对象和底层掩码数组辅助函数分离:

```
rollings/
├── base.py    # ts_rank_unit, ts_sort_unit, ts_argsort_unit
├── core.py    # _meta, _max, _min, _rank 和 _rolls
├── main.py    # Series.rollings 与 DataFrame.rollings 访问器
├── dev.py     # 开发占位文件
└── docs/      # 本四文件手册
```

实现使用 NumPy 掩码数组和 Python 完整窗口循环, 不包含 Numba 内核. 惰性缓存只有
掩码面板和完整窗口非空计数.

调用路径:

```
DataFrame.rollings(window, min_periods) -> _rolls
Series.rollings(window, min_periods)    -> _rolls -> 单列 DataFrame

_rolls.max(count) -> _max -> mean/std/sum/apply/values
_rolls.min(count) -> _min -> 继承的聚合方法
_rolls.ts_rank(pct) -> _rank -> _meta._rolling_obj -> ts_rank_unit

_max/_min.mean() -> _meta._rolling_obj -> ts_sort_unit -> 所选值
values 属性       -> _meta._rolling_obj -> 所有所选行
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 访问器 | `main.py` | 注册 `.rollings`, 转发 window 和 min_periods | `_rolls` |
| 容器 | `_rolls.__init__` | Series 转单列 DataFrame, 设置 min_periods, 创建操作对象 | `_rolls` |
| 窗口引擎 | `_meta._rolling_obj` | 遍历完整窗口, 调用单元函数, 拼接结果 | DataFrame |
| 选择单元 | `base.ts_sort_unit` | 掩码排序和正负 cut | 所选值 |
| 排名单元 | `base.ts_rank_unit` | 将末值与窗口比较 | 排名向量 |
| 最大值操作 | `_max` | 选择最大 count 个值并聚合 | DataFrame |
| 最小值操作 | `_min` | 同样方法但选择最小 count 个值 | DataFrame |
| 排名操作 | `_rank` | 应用时序排名并按 min_periods 过滤 | DataFrame |
| argsort 支撑 | `base.ts_argsort_unit` | 使用相同 cut 规则的掩码 argsort | 索引数组 |

`_rolls` 只构造一次操作对象:

```python
self._is_series = True if isinstance(pandas_obj, pd.Series) else False
self._obj = pandas_obj.to_frame() if self._is_series else pandas_obj
self.window = window
self.min_periods = min_periods if min_periods is not None else window
self._max_class = _max(self._obj, self.window, self.min_periods)
self._min_class = _min(self._obj, self.window, self.min_periods)
self._rank_class = _rank(self._obj, self.window, self.min_periods)
```

`_max` 和 `_min` 是有状态的. `count` 属性默认返回 `window`; 调用 `max(count)`
或 `min(count)` 设置 `_count` 并返回对象, 后续聚合使用该数量.

## 窗口循环与输出索引

`_meta._rolling_obj` 是选择, 聚合和排名的公共引擎:

```python
idx_0, idx_1 = array_obj.shape
outer = []
window = self.window
ascending = self._ascending
count = self.count * (1 if ascending else -1)
for i in range(window, idx_0 + 1):
    obj = self._ts_func(
        array_obj[i - window: i],
        cut=count,
        pct=pct,
        func=group_func,
        **kwargs,
    )
    outer.append(obj)
df = np.ma.concatenate(outer).reshape(-1, idx_1)
lens = int(df.shape[0] / (idx_0 - window + 1))
index = pd.MultiIndex.from_product(
    [self._obj.index[window - 1:], range(lens)],
    names=[self._obj.index.name, 'RANGE']
) if lens > 1 else self._obj.index[window - 1:]
```

只有完整窗口进入循环. 五行数据配窗口 3 时, 第一行结果对应索引 2 上的窗口.
归约每个窗口返回一行; `values` 或自定义多行函数返回 `lens > 1` 行, 因此使用
`(input index, RANGE)` 多级索引.

`_max` 设置 `_ascending=False`, 所以 cut 为负; `_min` 设置
`_ascending=True`, 所以 cut 为正. `ts_sort_unit` 中:

```python
endwith = True if cut > 0 else False
x = np.ma.sort(array_obj, axis=0, endwith=endwith)
x = x[:cut] if endwith else x[cut:]
x = func(x, axis=0, **kwargs) if func is not None else x
```

正 cut 选择最小值; 负 cut 选择最大值. 两个分支都以升序返回所选块. `count`
超过有效观测数时, 所选块可能包含掩码项.

## 聚合, apply 与 values

`_max.mean` 和其他方法委托给 `_rolling_obj`, 再恢复输入索引并应用
min_periods 掩码:

```python
x = self._rolling_obj(self._masked_obj, False, np.nanmean)
x = x.reindex(self._obj.index)
x = x[self._min_periods_mask >= self.min_periods]
```

`mean`, `std` 和 `sum` 使用 `np.nanmean`, `np.nanstd`, `np.nansum`. `std` 使用
NumPy 默认 ddof=0. `apply` 通过 `_apply` 在同一滚动引擎中调用用户函数:

```python
x = self._apply(self._masked_obj, function, **func_kwds)
x = x.reindex(self._obj.index)
x = x[self._min_periods_mask >= self.min_periods]
```

可调用对象收到掩码后的所选值, 调用方式为 `function(values, axis=0,
**func_kwds)`, 普通日期索引结果要求每列归约为一个值. `values` 不做重索引和
min_periods 过滤:

```python
@property
def values(self):
    x = self._rolling_obj(self._masked_obj, False, None)
    return x
```

### 示例: 窗口选择

```python
data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
rolled = data.rollings(3, min_periods=3)
max_mean = rolled.max(2).mean()
assert np.allclose(max_mean["A"].iloc[2:], [2.5, 3.5, 4.5])
```

窗口为 `[1, 2, 3]`, `[2, 3, 4]`, `[3, 4, 5]`; 最大两个值为 `[2, 3]`,
`[3, 4]`, `[4, 5]`, 均值分别为 2.5, 3.5, 4.5. 前两行没有完整窗口, 结果为 NaN.

```python
values = rolled.max(2).values
assert np.allclose(values["A"].to_numpy(), [2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
assert values.index.get_level_values("RANGE").tolist() == [0, 1, 0, 1, 0, 1]
```

`values` 从第一个完整窗口开始, 不应用 `min_periods`.

## 时序排名

`ts_rank_unit` 将最后一行与窗口所有行比较:

```python
x = (array_obj <= array_obj[-1]).sum(axis=0)
nans = (~np.isnan(array_obj)).sum(axis=0)
x = np.where(nans == 0, np.nan, x)
if pct:
    x = x / nans
return x
```

比较统计小于等于当前值的元素个数, 包含并列值和当前值. 当前值为 NaN 时比较为假,
若存在有效值则结果为 0; 全 NaN 窗口的 `nans` 为 0, 结果为 NaN.
`_rank.__call__` 通过 `_rolling_obj` 处理原始值, 再应用索引和 min_periods 过滤:

```python
x = self._rolling_obj(self._obj.values, pct, None)
x = x.reindex(self._obj.index)
x = x[self._min_periods_mask >= self.min_periods]
```

```python
rank_data = pd.DataFrame({"A": [3.0, 1.0, 2.0, 2.0]})
rank = rank_data.rollings(3).ts_rank()
assert np.isclose(rank["A"].iloc[2], 2.0 / 3.0)
assert np.isclose(rank["A"].iloc[3], 1.0)
```

第一个完整窗口 `[3, 1, 2]` 的当前值为 2, 小于等于它的有两个, 因此为 `2 / 3`.
下一个窗口 `[1, 2, 2]` 中, 三个值都被计入.

当前值为 NaN:

```python
with_nan = pd.DataFrame({"A": [1.0, 2.0, np.nan, 3.0, 4.0]})
rank = with_nan.rollings(3, min_periods=1).ts_rank()
assert rank["A"].iloc[2] == 0.0
assert np.isclose(rank["A"].iloc[3], 1.0)
```

第一个完整窗口为 `[1, 2, NaN]`, 当前 NaN 得到 0; 下一个窗口
`[2, NaN, 3]` 有两个有效值, 当前值 3 被计入两个.

## min_periods, 掩码值与 Series

非空计数只对完整窗口计算:

```python
obj = self._obj.notnull().rolling(self.window, min_periods=self.window).sum()
```

前 `window - 1` 行为 NaN. 聚合方法把该计数与 `self.min_periods` 比较; 降低
`min_periods` 只过滤完整窗口, 仍不会在首个完整窗口之前生成结果. `values`
忽略该掩码.

`_max._masked_obj` 创建一次掩码数组并缓存:

```python
obj = self._obj.values
self._masked_obj_ = np.ma.array(obj, mask=np.isnan(obj))
```

选择单元操作掩码数组, `np.ma.sort` 的 `endwith` 控制掩码值位于末尾 (正 cut)
还是开头 (负 cut).

Series 输入由 `_rolls.__init__` 转成单列 DataFrame. `ts_rank` 通过
`x.iloc[:, 0]` 返回 Series. Series 的 `max` 和 `min` 当前会对操作对象调用
`iloc`, 但操作对象没有该属性, 因此抛出 AttributeError. 分支代码为:

```python
x = self._max_class(count)
if self._is_series:
    # _max has no iloc; this Series path raises AttributeError.
    x = x.iloc[:, 0]
```

`base.ts_argsort_unit` 为同样的掩码排序/cut 规则实现 argsort 索引. 它是底层
支撑函数, 当前 `_rolls` 方法不使用.

## 不变量

- 聚合与 `ts_rank` 保持输入索引; 完整窗口非空计数低于 `min_periods` 的位置为
  NaN. 首个完整窗口位于索引 `window - 1`.
- `values` 忽略 `min_periods`, 从第一个完整窗口开始. 每窗多行时使用
  `(input index, RANGE)` 多级索引.
- `max`/`min` 所选值在每个窗口内升序排列. `count` 默认 `window`; 超过有效数的
  count 可能包含掩码项.
- `std` 为总体标准差 (ddof=0). `apply` 必须把每列归约为一个标量, 收到掩码后的
  所选值.
- `ts_rank` 统计 `<=` 当前值的个数. 当前 NaN 且有有效同伴时为 0; 全 NaN 窗口为
  NaN. `pct` 除以非空计数.
- Series 的 `max`/`min` 抛出 AttributeError; Series 的 `ts_rank` 可用. 本模块
  没有 Numba 代码.

## 源码地图

| 组件 | 源码 |
|---|---|
| 排名, 排序和 argsort 单元 | [base.py](../base.py#L14-L218) |
| _meta, _max, _min, _rank, _rolls | [core.py](../core.py#L16-L775) |
| Series 与 DataFrame 访问器 | [main.py](../main.py#L15-L122) |
| Series 访问器 | [main.py](../main.py#L15-L68) |
| DataFrame 访问器 | [main.py](../main.py#L71-L122) |
