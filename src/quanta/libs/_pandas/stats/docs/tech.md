# Tech: Statistical Modeling (stats)

## Architecture

`stats` has three layers: pandas accessors in `main.py`, orchestration and
public functions in `core.py`, and specialized helpers in `_neutral.py`,
`_regression.py` and `_residual.py`.

```
stats/
├── core.py       # z, standard, OLS, const, fast_std, neutral, expose
├── main.py       # DataFrame.stats and Series.stats accessors
├── _neutral.py   # input alignment and neutralization dispatch
├── _regression.py # Numba simple and multiple regression kernels
├── _residual.py  # residual kernels and lazy rolling_residual
├── dev.py        # development placeholder
└── docs/         # this four-file manual
```

At import time, `core.py` configures the Numba runtime:

```python
os.environ.pop('NUMBA_DISABLE_JIT', None)
os.environ['NUMBA_NUM_THREADS'] = f'{os.cpu_count()}'
os.environ['NUMBA_THREADING_LAYER'] = 'tbb'
```

The main call paths are:

```
DataFrame.stats.standard -> core.standard
DataFrame.stats.z        -> core.z
DataFrame.stats.const    -> core.const
DataFrame.stats.OLS      -> core.OLS -> per-window statsmodels WLS
DataFrame.stats.neutral  -> core.neutral -> _neutral.neutral
                              -> _array -> simple/multiple
                              -> _residual / rolling_residual
DataFrame.stats.expose   -> accessor neutral -> one-factor neutral/shift loop
Series.stats.*           -> core.* with axis 0
```

## Composition and responsibilities

| Layer | Code | Responsibility | Output / handoff |
|---|---|---|---|
| Accessors | `main.py` | Register DataFrame/Series accessors, apply defaults and forward arguments | Calls the matching core function |
| Simple transforms | `core.z`, `core.standard`, `core.const` | Use pandas mean/std, rank or get_dummies directly | Series/DataFrame of transformed values |
| Window OLS | `core.OLS` | Slice windows, insert const, call statsmodels WLS | statsmodels result in a dict or list |
| Neutral orchestration | `_neutral.neutral` | Validate axes and periods, align inputs, choose rolling or cross-section path | `params` and optional residual object |
| Regression kernels | `_regression.simple`, `multiple` | Accumulate enough statistics and solve OLS/WLS | coefficient array |
| Residual kernels | `_residual` | Compute residuals, RMS and per-window summaries | residual array or lazy object |
| Exposure | `core.expose` | Repeatedly neutralize and shift toward target correlations | adjusted DataFrame |

The accessors are thin delegations:

```python
# main.py
def standard(self, method='gauss', rank=(-5, 5), axis=1):
    return standard(self._obj, method=method, rank=rank, axis=axis)

def neutral(self, const=True, neu_axis=1, periods=None, w=None,
            l2=1e-7, resid=True, dtype=None, **key_factors):
    return neutral(self._obj, const, neu_axis, periods, w, l2, resid,
                   dtype, **key_factors)

def z(self, periods=None, min_periods=None):
    return z(self._obj, periods, min_periods)
```

`Series.stats.standard` calls core `standard` with `axis=None`, which becomes
axis 0. `DataFrame.stats.OLS` changes the core default `returns=dict` to
`returns=list`. `DataFrame.stats.neutral` changes core defaults `l2=0, resid=False`
to `l2=1e-7, resid=True`.

The central handoff is the neutralization result:

- `params`: DataFrame with one column per fitted term; rolling uses a MultiIndex.
- `resid`: DataFrame for nonrolling fits, rolling_residual for rolling fits.

## z, standard and const

Examples in this document assume `import numpy as np`, `import pandas as pd` and
`import quanta` so that the `.stats` accessors are registered.

`z()` has two branches:

```python
if periods is None:
    return (df_obj - df_obj.mean()) / df_obj.std()
x = df_obj.rolling(
    periods,
    min_periods=(periods // 4) if min_periods is None else periods,
)
return (df_obj - x.mean()) / x.std()
```

Both branches use pandas std, so ddof is 1. With a non-None `min_periods`, the
code uses `periods` rather than the supplied value. This is visible in the
following example:

```python
values = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0]})
out = values.stats.z()
assert out.to_numpy().tolist() == [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]
```

`standard()` computes:

```python
axis = 0 if axis is None else axis
if method == 'gauss':
    y = df_obj.sub(df_obj.mean(axis=axis), axis=0 if axis or isinstance(df_obj, pd.Series) else 1).div(df_obj.std(axis=axis), axis=0 if axis or isinstance(df_obj, pd.Series) else 1)
    y = y.clip(*rank)
elif method == 'uniform':
    y = df_obj.rank(pct=True, axis=axis)
    rank = (0 if rank[0] is None else rank[0], 1 if rank[1] is None else rank[1])
    y = y * (rank[1] - rank[0]) + rank[0]
else:
    y = df_obj
```

The DataFrame accessor defaults to axis 1, while core and Series default to axis
0. `uniform` replaces a `None` rank bound with 0 or 1; `gauss` passes the bounds
to pandas `clip`. An unknown method returns the input object.

```python
raw = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
assert np.allclose(raw.stats.standard().iloc[0], [-0.70710678, 0.70710678])
assert np.allclose(
    raw.stats.standard(method="uniform", rank=(0, 1)).iloc[0], [0.5, 1.0]
)
```

`const()` is a direct wrapper around `pd.get_dummies`:

```python
dummies = pd.Series(["a", "b", "a"], name="s").stats.const(prefix="ind", sep="_")
assert dummies.columns.tolist() == ["ind_a", "ind_b"]
```

## Window OLS

`core.OLS` works with the first column as response and the remaining columns as
predictors:

```python
df = df_obj.copy()
roll = len(df) if roll is None or roll > len(df) else roll
min_periods = 0 if min_periods is None else min_periods
if const:
    df.insert(1, 'const', 1)
for i in range(len(df) - roll + 1):
    y = df.iloc[i: i + roll]
    w = weight.iloc[i: i + roll] if weight is not None else 1.0
    key = y.index[keys[1]] if keys[0] == 0 else y.columns[keys[1]]
    if len(y.dropna()) >= min_periods:
        dic[key] = sm.WLS(
            y.iloc[:, 0].astype(float),
            y.iloc[:, 1:].astype(float),
            weights=w,
            missing='drop',
        ).fit()
    elif dropna is False:
        dic[key] = None
```

The loop steps one row at a time. A window with insufficient complete rows is
omitted with `dropna=True` and stored as None with `dropna=False`; fitting always
uses `missing='drop'`. The key selector uses the row index when `keys[0] == 0`
and window columns otherwise. Weights are sliced positionally with the window.

```python
ols_data = pd.DataFrame({
    "y": [1.0, 3.0, 5.0, 7.0],
    "x": [0.0, 1.0, 2.0, 3.0],
})
results = ols_data.stats.OLS(roll=2, min_periods=2)
assert len(results) == 3
assert np.allclose([r.params["x"] for r in results], 2.0)
```

The accessor default `returns=list` collects all windows. Core `returns=dict`
returns immediately after the first window. A dict instance passed to core
collects all windows because the early return checks `returns is dict`, while the
final return checks `isinstance(returns, dict)`.

## Neutralization

### Alignment and sample threshold

`_neutral.neutral` accepts the response, factors and weights separately. `_array`
aligns DataFrames on both axes, reindexes Series to the sample axis and turns a
1-D vector into either a shared row or a window-relative row:

```python
if isinstance(value, pd.DataFrame):
    if not value.index.equals(df.index) or not value.columns.equals(df.columns):
        value = value.reindex(index=df.index, columns=df.columns)
    if not rolling:
        return value
elif isinstance(value, pd.Series) and not value.index.equals(labels):
    value = value.reindex(labels)
...
if value.ndim == 1 and len(value) in (p, len(labels)):
    value = value[None, :]
elif value.shape == df.shape:
    value = value if axis == 1 else value.T
```

For rolling fits the response and factors are snapshotted with
`_buffer(..., snapshot=resid)`. Random inputs become contiguous arrays. For a
nonrolling fit, `_cross` processes groups in batches of `1_048_576 // n` and calls
`simple` for one predictor or `multiple` for several.

The minimum sample count is:

```python
minimum = 2 * (len(names) + int(not rolling)) + 1
```

`names` includes `const` when requested. Rolling needs `2K+1` samples and
nonrolling needs `2(K+1)+1`, where K is the number of fitted terms including the
intercept. If no factor is supplied, a single shared ones vector is used and
`const` is switched off.

### Numba: simple and multiple regression

Both kernels are `@njit(cache=True, parallel=True)` and loop over groups with
`prange(groups)`. `_at` resolves a shared row, a per-group row or a
window-relative vector; `_weight` returns 0 for nonpositive or nonfinite weights.

`simple` keeps five weighted sums:

```python
sw = sx = sy = sxx = sxy = 0.0
```

For each window it can rebuild, slide by removing the old sample and adding the
new one, or apply a geometric decay:

```python
rebuild = decay == 0.0 or start % p == 0
...
sw *= decay
sx *= decay
sy *= decay
sxx *= decay
sxy *= decay
```

With an intercept (`const=True`) it fits around the weighted mean:

```python
mean = sx / sw
variance = sxx - mean * sx
covariance = sxy - mean * sy
penalty = ridge * mean / (sw + ridge)
denominator = variance + ridge + penalty * sx
slope = (covariance + penalty * sy) / denominator
out[g, start, 0] = (sy - slope * sx) / (sw + ridge)
out[g, start, 1] = slope
```

When `variance` is small relative to `sxx`, the kernel rescans the window around
the mean to avoid cancellation; a constant predictor with `ridge == 0` returns
NaN. Without an intercept the slope is `sxy / (sxx + ridge)`.

`multiple` accumulates the upper triangle of `X.T W X` and `X.T W y` without
materializing a factor panel:

```python
for i in range(k):
    z = a * row[i]
    rhs[i] += z * v
    for h in range(i, k):
        gram[i, h] += z * row[h]
```

The upper triangle is copied to the lower triangle, `ridge` is added to the
diagonal and the system is solved with `np.linalg.solve`. With `ridge == 0`, a
rank-deficient window is set to NaN instead of aborting the panel. `multiple` can
slide only when the weights do not decay across windows; otherwise it rebuilds
each window.

Cross-section example:

```python
index = pd.to_datetime(["2024-01-02"])
assets = list("ABCDEFG")
x = pd.DataFrame([np.arange(7.0)], index=index, columns=assets)
y = 1.0 + 2.0 * x
fit = y.stats.neutral(x=x, const=True, neu_axis=1, l2=0, resid=True)
assert np.allclose(fit.params.iloc[0].to_numpy(), [1.0, 2.0])
assert np.allclose(fit.resid.to_numpy(), 0.0)
```

### Example: rolling one-factor neutralization

```python
index = pd.Index(["D1", "D2", "D3", "D4", "D5", "D6"])
y = pd.DataFrame({"A": [1.0, 3.0, 5.0, 7.0, 9.0, 12.0]}, index=index)
market = pd.Series(np.arange(6.0), index=index)
fit = y.stats.neutral(
    market=market, neu_axis=0, periods=5, l2=0, dtype="float64"
)
assert np.allclose(fit.params[("const", "A")].iloc[-2:], [1.0, 0.6])
assert np.allclose(fit.params[("market", "A")].iloc[-2:], [2.0, 2.2])
```

Four leading parameter rows are NaN because a five-row window has not completed.
The first fitted window ends at D5 with `(const, market) = (1, 2)`; the next ends
at D6 with `(0.6, 2.2)`. The rolling parameter columns use a MultiIndex of
`(factor, input column)`.

### Residual computation and rolling_residual

For a nonrolling fit, `cross_residual` writes `y - X beta` once per group and row.
For rolling fits, `rolling_residual` stores the oriented response, factors and
coefficient array and computes residuals on demand. Its block builder uses
`sliding_window_view`:

```python
fitted = np.zeros((*coef.shape[:2], self._p), dtype=self._y.dtype)
if self._const:
    fitted[:] = coef[:, :, :1]
for i, x in enumerate(self._xs):
    data = x if len(x) == 1 else x[group]
    fitted += sliding_window_view(data, self._p, axis=1) * coef[:, :, i + int(self._const), None]
np.subtract(sliding_window_view(self._y[group], self._p, axis=1), fitted, out=fitted)
```

The residual cube is oriented by `_orient`: `neu_axis=0` gives shape
`(windows, groups, periods)` and `neu_axis=1` gives
`(groups, windows, periods)`. `rolling_residual.values` builds the whole cube
without caching; `iter_blocks` yields chunks.

`rolling_residual.std()` returns an uncentered, unweighted RMS per window. With a
single full-length predictor it uses `_rolling_std`, which slides sums of
`y`, `x`, `y^2`, `xy` and `x^2` and evaluates:

```python
total = syy + alpha * (count * alpha - 2 * sy) + beta * (
    beta * sxx + 2 * (alpha * sx - sxy)
)
```

It falls back to `_direct_std` when cancellation makes `total` near zero. Multiple
factors or window-relative predictors use `_window_std`. `std(values)` instead
calls the Numba `fast_std`, which squares each non-NaN element along the last axis
and returns NaN when fewer than two values are present.

```python
from quanta.libs._pandas.stats.core import fast_std

arr = np.array([[[1.0, 2.0, 3.0], [np.nan, np.nan, 2.0]]])
assert np.allclose(fast_std(arr)[0, 0], np.sqrt(14.0 / 3.0))
assert np.isnan(fast_std(arr)[0, 1])
```

`centered_std()` uses
blockwise `nanstd` with ddof=0 by default; `mean`, `skew`, `kurt` and `apply` use
the same block iteration.

```python
resid = fit.resid
assert resid.values.shape == (2, 1, 5)
assert np.allclose(resid.std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.centered_std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.values[1, 0], [0.2, 0.0, -0.2, -0.4, 0.4])
```

`_blocks` chooses a default block size of
`max(1, 1_000_000 // (p * coef.shape[1]))` groups. This bounds temporary arrays
without changing the returned values.

### Composing neutral with OLS and expose

`core.neutral` only dispatches to `_neutral.neutral`; it does not use
`core.OLS`. `OLS` uses statsmodels WLS and returns result objects, whereas
`neutral` uses the custom kernels and returns `params` plus an optional residual
container. `core.expose` calls the pandas accessor `df_obj.stats.neutral` for the
initial residual and `y.stats.neutral(fac=x)` for each one-factor adjustment.

## Exposure adjustment

`expose` starts by neutralizing against all supplied factor/target pairs. The
inner one-factor step is:

```python
y = y.stats.neutral(fac=x).resid
y_std = y.std(axis=1)
beta = (y_std * v) / (x.std(axis=1) * (1 - v ** 2))
hat = y + x.mul(beta, axis=0)
```

The outer loop repeats while `itered <= max_iter` and any factor differs from its
target by more than `limit`. It checks
`abs(df_neu.corrwith(factor, axis=1).mean() - target)`, then prints the final mean
correlation for every factor. The correlation target is not a regression beta,
and the target is not guaranteed to be reached within the pass limit.

## Invariants

- `z()` always standardizes along axis 0. `standard` uses axis 0 by default in
  core/Series and axis 1 in the DataFrame accessor.
- `OLS` includes only complete rows in its `min_periods` count; WLS always drops
  missing rows. Positional weight slices must match window rows.
- `neutral` uses nonpositive/nonfinite weights as zero. The minimum sample count
  is `2(K+1)+1` nonrolling and `2K+1` rolling, where K includes the intercept; the
  all-intercept path uses one shared predictor vector.
- Nonrolling `neutral` returns DataFrames. Rolling parameters reserve leading
  positions as NaN and residuals are lazy. `.std()` is uncentered RMS, not pandas
  standard deviation.
- `_rolling_std` is available only for a single full-length predictor; multiple
  factors and window-relative templates use `_window_std`.
- Numba kernels use `cache=True`; this saves compiled artifacts, not fitted
  results. `fast_std` uses `fastmath=False` to preserve NaN checks.

## Source map

| Component | Source |
|---|---|
| z, standard, OLS, const, fast_std, neutral, expose | [core.py](../core.py#L20-L551) |
| Accessor wrappers | [main.py](../main.py#L32-L151) |
| Alignment and neutralization dispatch | [_neutral.py](../_neutral.py#L16-L151) |
| One-factor and multi-factor kernels | [_regression.py](../_regression.py#L7-L158) |
| Residual kernels and rolling_residual | [_residual.py](../_residual.py#L11-L192) |

---

# 技术说明: 统计建模 (stats)

## 架构

`stats` 分为三层: `main.py` 中的 pandas 访问器, `core.py` 中的编排与公开函数,
以及 `_neutral.py`, `_regression.py`, `_residual.py` 中的专用辅助实现.

```
stats/
├── core.py       # z, standard, OLS, const, fast_std, neutral, expose
├── main.py       # DataFrame.stats 与 Series.stats 访问器
├── _neutral.py   # 输入对齐与中性化分发
├── _regression.py # simple 与 multiple Numba 回归内核
├── _residual.py  # 残差内核与延迟 rolling_residual
├── dev.py        # 开发占位文件
└── docs/         # 本四文件手册
```

导入时, `core.py` 设置 Numba 运行环境:

```python
os.environ.pop('NUMBA_DISABLE_JIT', None)
os.environ['NUMBA_NUM_THREADS'] = f'{os.cpu_count()}'
os.environ['NUMBA_THREADING_LAYER'] = 'tbb'
```

主要调用路径:

```
DataFrame.stats.standard -> core.standard
DataFrame.stats.z        -> core.z
DataFrame.stats.const    -> core.const
DataFrame.stats.OLS      -> core.OLS -> 逐窗 statsmodels WLS
DataFrame.stats.neutral  -> core.neutral -> _neutral.neutral
                              -> _array -> simple/multiple
                              -> _residual / rolling_residual
DataFrame.stats.expose   -> 访问器 neutral -> 单因子中性化与平移循环
Series.stats.*           -> 轴 0 的 core.*
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 输出/交接 |
|---|---|---|---|
| 访问器 | `main.py` | 注册 DataFrame/Series 访问器, 应用默认值并转发参数 | 调用对应 core 函数 |
| 简单变换 | `core.z`, `core.standard`, `core.const` | 直接用 pandas 均值/标准差, rank 或 get_dummies | 变换后的 Series/DataFrame |
| 窗口 OLS | `core.OLS` | 切窗口, 插入 const, 调用 statsmodels WLS | dict 或 list 中的 statsmodels 结果 |
| 中性化编排 | `_neutral.neutral` | 校验轴与窗口, 对齐输入, 选择滚动或截面路径 | `params` 与可选残差对象 |
| 回归内核 | `_regression.simple`, `multiple` | 累计充分统计量并求解 OLS/WLS | 系数数组 |
| 残差内核 | `_residual` | 计算残差, RMS 与逐窗统计 | 残差数组或延迟对象 |
| 暴露处理 | `core.expose` | 反复中性化和平移以接近目标相关 | 调整后的 DataFrame |

访问器只是薄转发:

```python
# main.py
def standard(self, method='gauss', rank=(-5, 5), axis=1):
    return standard(self._obj, method=method, rank=rank, axis=axis)

def neutral(self, const=True, neu_axis=1, periods=None, w=None,
            l2=1e-7, resid=True, dtype=None, **key_factors):
    return neutral(self._obj, const, neu_axis, periods, w, l2, resid,
                   dtype, **key_factors)

def z(self, periods=None, min_periods=None):
    return z(self._obj, periods, min_periods)
```

`Series.stats.standard` 以 `axis=None` 调用 core `standard`, 再转为轴 0.
`DataFrame.stats.OLS` 把 core 默认的 `returns=dict` 改为 `returns=list`.
`DataFrame.stats.neutral` 把 core 默认的 `l2=0, resid=False` 改为
`l2=1e-7, resid=True`.

中性化结果是最重要的交接物:

- `params`: 每个拟合项一列的 DataFrame; 滚动模式使用 MultiIndex.
- `resid`: 非滚动为 DataFrame; 滚动为 rolling_residual.

## z, standard 与 const

本文示例默认已执行 `import numpy as np`, `import pandas as pd` 和
`import quanta`, 从而注册 `.stats` 访问器.

`z()` 有两条分支:

```python
if periods is None:
    return (df_obj - df_obj.mean()) / df_obj.std()
x = df_obj.rolling(
    periods,
    min_periods=(periods // 4) if min_periods is None else periods,
)
return (df_obj - x.mean()) / x.std()
```

两条分支都使用 pandas 标准差, 因此 ddof 为 1. `min_periods` 不为 None 时,
代码使用 `periods` 而不是传入值. 例如:

```python
values = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0]})
out = values.stats.z()
assert out.to_numpy().tolist() == [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]
```

`standard()` 的核心计算:

```python
axis = 0 if axis is None else axis
if method == 'gauss':
    y = df_obj.sub(df_obj.mean(axis=axis), axis=0 if axis or isinstance(df_obj, pd.Series) else 1).div(df_obj.std(axis=axis), axis=0 if axis or isinstance(df_obj, pd.Series) else 1)
    y = y.clip(*rank)
elif method == 'uniform':
    y = df_obj.rank(pct=True, axis=axis)
    rank = (0 if rank[0] is None else rank[0], 1 if rank[1] is None else rank[1])
    y = y * (rank[1] - rank[0]) + rank[0]
else:
    y = df_obj
```

DataFrame 访问器默认轴 1, core 与 Series 默认轴 0. `uniform` 将 `None` rank
边界替换为 0 或 1; `gauss` 把边界交给 pandas `clip`. 未知 method 原样返回输入.

```python
raw = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
assert np.allclose(raw.stats.standard().iloc[0], [-0.70710678, 0.70710678])
assert np.allclose(
    raw.stats.standard(method="uniform", rank=(0, 1)).iloc[0], [0.5, 1.0]
)
```

`const()` 直接包装 `pd.get_dummies`:

```python
dummies = pd.Series(["a", "b", "a"], name="s").stats.const(prefix="ind", sep="_")
assert dummies.columns.tolist() == ["ind_a", "ind_b"]
```

## 窗口 OLS

`core.OLS` 以第一列为响应, 其余列为自变量:

```python
df = df_obj.copy()
roll = len(df) if roll is None or roll > len(df) else roll
min_periods = 0 if min_periods is None else min_periods
if const:
    df.insert(1, 'const', 1)
for i in range(len(df) - roll + 1):
    y = df.iloc[i: i + roll]
    w = weight.iloc[i: i + roll] if weight is not None else 1.0
    key = y.index[keys[1]] if keys[0] == 0 else y.columns[keys[1]]
    if len(y.dropna()) >= min_periods:
        dic[key] = sm.WLS(
            y.iloc[:, 0].astype(float),
            y.iloc[:, 1:].astype(float),
            weights=w,
            missing='drop',
        ).fit()
    elif dropna is False:
        dic[key] = None
```

循环每次移动一行. 完整行不足的窗口在 `dropna=True` 时省略, 在
`dropna=False` 时保存为 None; 拟合始终使用 `missing='drop'`. 键选择在
`keys[0] == 0` 时取行索引, 否则取窗口列. 权重按窗口位置切片.

```python
ols_data = pd.DataFrame({
    "y": [1.0, 3.0, 5.0, 7.0],
    "x": [0.0, 1.0, 2.0, 3.0],
})
results = ols_data.stats.OLS(roll=2, min_periods=2)
assert len(results) == 3
assert np.allclose([r.params["x"] for r in results], 2.0)
```

访问器默认 `returns=list` 收集所有窗口. core 默认 `returns=dict` 在首个窗口
后立即返回. 向 core 传入 dict 实例会收集所有窗口, 因为提前返回检查
`returns is dict`, 而最终返回检查 `isinstance(returns, dict)`.

## 中性化

### 对齐与样本阈值

`_neutral.neutral` 分别接收响应, 因子和权重. `_array` 对 DataFrame 按双轴
对齐, 对 Series 按样本轴重索引, 将一维向量转为共享行或窗口相对行:

```python
if isinstance(value, pd.DataFrame):
    if not value.index.equals(df.index) or not value.columns.equals(df.columns):
        value = value.reindex(index=df.index, columns=df.columns)
    if not rolling:
        return value
elif isinstance(value, pd.Series) and not value.index.equals(labels):
    value = value.reindex(labels)
...
if value.ndim == 1 and len(value) in (p, len(labels)):
    value = value[None, :]
elif value.shape == df.shape:
    value = value if axis == 1 else value.T
```

滚动拟合用 `_buffer(..., snapshot=resid)` 保存响应和因子快照. 一维向量按长度
选择共享行或窗口相对行; 完整数组按 `axis` 转为 `(groups, samples)`. 非滚动
拟合由 `_cross` 按 `1_048_576 // n` 的批次处理组, 单因子调用 `simple`, 多因子
调用 `multiple`.

最小样本数为:

```python
minimum = 2 * (len(names) + int(not rolling)) + 1
```

`names` 在启用截距时包含 `const`. 滚动模式需要 `2K+1` 个样本, 非滚动模式需要
`2(K+1)+1` 个, K 是包含截距的拟合项数. 没有因子时使用一条共享全 1 向量并关闭
`const`.

### Numba: simple 与 multiple 回归

两个内核都使用 `@njit(cache=True, parallel=True)`, 通过
`prange(groups)` 按组并行. `_at` 解析共享行, 每组一行或窗口相对向量;
`_weight` 对非正或非有限权重返回 0.

`simple` 维护五个加权和:

```python
sw = sx = sy = sxx = sxy = 0.0
```

每个窗口可全量重建, 也可移出旧样本并加入新样本, 或按几何比例衰减:

```python
rebuild = decay == 0.0 or start % p == 0
...
sw *= decay
sx *= decay
sy *= decay
sxx *= decay
sxy *= decay
```

有截距时围绕加权均值求解:

```python
mean = sx / sw
variance = sxx - mean * sx
covariance = sxy - mean * sy
penalty = ridge * mean / (sw + ridge)
denominator = variance + ridge + penalty * sx
slope = (covariance + penalty * sy) / denominator
out[g, start, 0] = (sy - slope * sx) / (sw + ridge)
out[g, start, 1] = slope
```

当 `variance` 相对 `sxx` 很小时, 内核围绕均值重新扫描窗口以避免相消误差;
常数预测因子且 `ridge == 0` 时返回 NaN. 无截距时斜率为 `sxy / (sxx + ridge)`.

`multiple` 只累计 `X.T W X` 的上三角和 `X.T W y`, 不物化因子面板:

```python
for i in range(k):
    z = a * row[i]
    rhs[i] += z * v
    for h in range(i, k):
        gram[i, h] += z * row[h]
```

上三角复制到下三角, 对角线加 `ridge`, 再用 `np.linalg.solve` 求解.
`ridge == 0` 且秩不足时把该窗口设为 NaN, 不让整个面板中断. 当权重不随窗口
衰减时 `multiple` 才能滑动, 否则每窗重建.

截面示例:

```python
index = pd.to_datetime(["2024-01-02"])
assets = list("ABCDEFG")
x = pd.DataFrame([np.arange(7.0)], index=index, columns=assets)
y = 1.0 + 2.0 * x
fit = y.stats.neutral(x=x, const=True, neu_axis=1, l2=0, resid=True)
assert np.allclose(fit.params.iloc[0].to_numpy(), [1.0, 2.0])
assert np.allclose(fit.resid.to_numpy(), 0.0)
```

### 示例: 滚动单因子中性化

```python
index = pd.Index(["D1", "D2", "D3", "D4", "D5", "D6"])
y = pd.DataFrame({"A": [1.0, 3.0, 5.0, 7.0, 9.0, 12.0]}, index=index)
market = pd.Series(np.arange(6.0), index=index)
fit = y.stats.neutral(
    market=market, neu_axis=0, periods=5, l2=0, dtype="float64"
)
assert np.allclose(fit.params[("const", "A")].iloc[-2:], [1.0, 0.6])
assert np.allclose(fit.params[("market", "A")].iloc[-2:], [2.0, 2.2])
```

前四个参数行是 NaN, 因为五行窗口尚未完成. 第一个完整窗口结束于 D5,
`(const, market) = (1, 2)`; 下一个结束于 D6, 结果为 `(0.6, 2.2)`.
滚动参数列使用 `(factor, input column)` 多级索引.

### 残差计算与 rolling_residual

非滚动拟合由 `cross_residual` 每组每行写一次 `y - X beta`. 滚动拟合由
`rolling_residual` 保存定向后的响应, 因子和系数数组, 按需计算残差. 块构造器
使用 `sliding_window_view`:

```python
fitted = np.zeros((*coef.shape[:2], self._p), dtype=self._y.dtype)
if self._const:
    fitted[:] = coef[:, :, :1]
for i, x in enumerate(self._xs):
    data = x if len(x) == 1 else x[group]
    fitted += sliding_window_view(data, self._p, axis=1) * coef[:, :, i + int(self._const), None]
np.subtract(sliding_window_view(self._y[group], self._p, axis=1), fitted, out=fitted)
```

残差立方体由 `_orient` 定向: `neu_axis=0` 时形状为
`(windows, groups, periods)`, `neu_axis=1` 时为
`(groups, windows, periods)`. `rolling_residual.values` 展开整个立方体且不缓存;
`iter_blocks` 按块产出.

`rolling_residual.std()` 返回每个窗口未去均值, 未加权的均方根. 单因子且预测
因子为全长序列时使用 `_rolling_std`, 滑动累计 `y`, `x`, `y^2`, `xy`, `x^2`
的和并计算:

```python
total = syy + alpha * (count * alpha - 2 * sy) + beta * (
    beta * sxx + 2 * (alpha * sx - sxy)
)
```

当 `total` 接近零导致相消误差时退回 `_direct_std`. 多因子或窗口相对模板使用
`_window_std`. `std(values)` 改用 Numba `fast_std`, 对最后一个轴的非 NaN 元素
求平方均值; 有效值少于两个时返回 NaN.

```python
from quanta.libs._pandas.stats.core import fast_std

arr = np.array([[[1.0, 2.0, 3.0], [np.nan, np.nan, 2.0]]])
assert np.allclose(fast_std(arr)[0, 0], np.sqrt(14.0 / 3.0))
assert np.isnan(fast_std(arr)[0, 1])
```

`centered_std()` 按块调用 `nanstd`,
默认 ddof=0; `mean`, `skew`, `kurt` 和 `apply` 使用同一块迭代.

```python
resid = fit.resid
assert resid.values.shape == (2, 1, 5)
assert np.allclose(resid.std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.centered_std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.values[1, 0], [0.2, 0.0, -0.2, -0.4, 0.4])
```

`_blocks` 的默认块大小为
`max(1, 1_000_000 // (p * coef.shape[1]))` 组. 它限制临时数组大小, 不改变返回
值.

### neutral 与 OLS, expose 的组合关系

`core.neutral` 只分发给 `_neutral.neutral`, 不使用 `core.OLS`. `OLS` 使用
statsmodels WLS 并返回结果对象; `neutral` 使用自定义内核并返回 `params` 和
可选残差容器. `core.expose` 调用 pandas 访问器 `df_obj.stats.neutral` 计算
初始残差, 每个单因子调整调用 `y.stats.neutral(fac=x)`.

## 暴露调整

`expose` 先对所有输入因子/目标配对做中性化. 单因子调整步骤为:

```python
y = y.stats.neutral(fac=x).resid
y_std = y.std(axis=1)
beta = (y_std * v) / (x.std(axis=1) * (1 - v ** 2))
hat = y + x.mul(beta, axis=0)
```

外层循环在 `itered <= max_iter` 且仍有因子超出阈值时继续. 它检查
`abs(df_neu.corrwith(factor, axis=1).mean() - target)`, 最后打印每个因子的
平均相关. 目标是相关系数, 不是回归 beta; 在轮次上限内不保证达到目标.

## 不变量

- `z()` 始终沿轴 0 标准化. core 和 Series 的 `standard` 默认轴 0, DataFrame
  访问器默认轴 1.
- `OLS` 的 `min_periods` 只统计完整行; WLS 始终丢弃缺失行. 权重按窗口位置切片,
  行必须对应窗口行.
- `neutral` 把非正或非有限权重当作 0. 非滚动最低样本数为 `2(K+1)+1`, 滚动为
  `2K+1`, K 包含截距; 全截距路径使用一条共享预测向量.
- 非滚动 `neutral` 返回 DataFrame. 滚动参数前部留 NaN, 残差为延迟对象.
  `.std()` 是未去均值均方根, 不是 pandas 标准差.
- `_rolling_std` 仅用于单个全长预测因子; 多因子和窗口相对模板使用 `_window_std`.
- Numba 内核使用 `cache=True`, 缓存编译产物而不是拟合结果. `fast_std` 使用
  `fastmath=False` 保留 NaN 检查.

## 源码地图

| 组件 | 源码 |
|---|---|
| z, standard, OLS, const, fast_std, neutral, expose | [core.py](../core.py#L20-L551) |
| 访问器包装 | [main.py](../main.py#L32-L151) |
| 对齐与中性化分发 | [_neutral.py](../_neutral.py#L16-L151) |
| 单因子与多因子内核 | [_regression.py](../_regression.py#L7-L158) |
| 残差内核与 rolling_residual | [_residual.py](../_residual.py#L11-L192) |
