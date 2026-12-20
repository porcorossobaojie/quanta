# API: Statistical Modeling (stats)

The public surface consists of DataFrame and Series accessors, their core
functions and the lazy `rolling_residual` object returned by rolling
neutralization.

## Accessors

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.stats | standard(method, rank, axis) | Gaussian or uniform standardization; accessor defaults axis=1 |
|  | const(columns, prefix, sep) | Dummy variables for selected columns |
|  | OLS(const, roll, min_periods, dropna, keys, returns, weight) | Per-window OLS/WLS with statsmodels; accessor default returns=list |
|  | neutral(const, neu_axis, periods, w, l2, resid, dtype, **key_factors) | OLS/WLS neutralization; accessor defaults l2=1e-7 and resid=True |
|  | expose(*xs, limit, max_iter) | Adjust toward target mean row-wise correlations of factor/target pairs |
|  | z(periods, min_periods) | Full-sample or rolling z-score along axis 0 |
| Series.stats | standard(method, rank) | Gaussian or uniform standardization along axis 0 |
|  | const(prefix, sep) | Dummy DataFrame from a Series |
|  | z(periods, min_periods) | Full-sample or rolling z-score along axis 0 |

## Core functions

| Owner | Signature or property | Description |
|---|---|---|
| stats.core | z(df_obj, periods, min_periods) | Full-sample or rolling z-score along axis 0 |
|  | standard(df_obj, method, rank, axis) | Gaussian or uniform standardization; axis=None means 0 |
|  | OLS(df_obj, const, roll, min_periods, dropna, keys, returns, weight) | Per-window statsmodels OLS/WLS; core default returns=dict |
|  | const(df_obj, columns, prefix, sep) | Dummy variables through pandas.get_dummies |
|  | fast_std(arr) | Uncentered RMS over the last axis of a 3D array; NaN with fewer than 2 valid values |
|  | neutral(df_obj, const, neu_axis, periods, w, l2, resid, dtype, **key_factors) | Fast OLS/WLS neutralization; core defaults l2=0 and resid=False |
|  | expose(df_obj, *xs, limit, max_iter) | Iterative exposure adjustment |

## Rolling residual

`neutral(..., periods=...)` returns a `rolling_residual` object when residuals are
requested.

| Owner | Signature or property | Description |
|---|---|---|
| rolling_residual | values | Materialize the full residual array; no caching |
|  | iter_blocks(block_size) | Yield oriented residual blocks |
|  | std(values) | Uncentered, unweighted RMS per window; values input uses fast_std |
|  | mean() | Mean per window, ignoring NaN |
|  | centered_std(ddof=0) | Centered standard deviation per window; default ddof=0 |
|  | skew() | Skewness per window, ignoring NaN |
|  | kurt() | Kurtosis per window, ignoring NaN |
|  | apply(func) | Apply a scalar-returning function to each 1D window |

## Behavior

- `z()` uses pandas mean and standard deviation (ddof=1). Full-sample mode uses
  the whole axis 0. With `periods`, a non-None `min_periods` is replaced by
  `periods`; `None` uses `periods // 4`. Full-sample mode ignores `min_periods`.
- `standard()` uses pandas mean/std (ddof=1) and clipping for `gauss`, or
  `rank(pct=True)` mapped to the rank interval for `uniform`. Core and Series
  default to axis 0; DataFrame.stats.standard defaults to axis 1. An unknown
  method returns the input unchanged.
- `OLS()` uses the first column as the response and the remaining columns as
  predictors. With `const=True`, a `const` column of ones is inserted after the
  response. Windows step one row at a time. `roll` is clamped to the frame length;
  `min_periods` counts complete rows. The fit always uses `missing='drop'`.
  `dropna=True` omits a window below the threshold; `dropna=False` stores None.
  Window weights are sliced by position, not reindexed by labels. With
  `returns=dict` (the core default), the function returns after the first window;
  the accessor default `returns=list` collects all windows and returns a single
  result when only one exists.
- `neutral()` aligns DataFrames on both axes. Series align to the sample axis;
  one-dimensional arrays match that axis or act as shared/window-relative vectors.
  Nonpositive or nonfinite weights are excluded. Core defaults are `l2=0`,
  `resid=False`; accessor defaults are `l2=1e-7`, `resid=True`. `dtype=None`
  uses float32 for rolling fits and float64 for nonrolling fits. Nonrolling
  residuals are DataFrames; rolling residuals are lazy `rolling_residual` objects.
  Rolling parameter columns use a `(factor, input column)` MultiIndex with leading
  window slots left as NaN.
- `expose()` initializes from the residual after neutralization against all
  supplied factors, then applies one-factor residualize-and-shift steps to factors
  whose mean row-wise correlation differs from the target by more than `limit`.
  `max_iter=2` allows up to three passes because the loop condition is
  `itered <= max_iter`. Final mean correlations and targets are printed. The
  target is not guaranteed to be reached.
- `rolling_residual.values` has shape `(windows, groups, periods)` for
  `neu_axis=0` and `(groups, windows, periods)` for `neu_axis=1`. `.std()`
  returns uncentered, unweighted RMS; `.centered_std()` returns a centered
  standard deviation with ddof=0 by default. `.values` materializes the full cube
  on each access and does not cache it.

---

# API: 统计建模 (stats)

公共接口包括 DataFrame 与 Series 访问器, 它们的核心函数, 以及滚动中性化返回的
延迟 `rolling_residual` 对象.

## 访问器

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.stats | standard(method, rank, axis) | 高斯或均匀标准化; 访问器默认 axis=1 |
|  | const(columns, prefix, sep) | 为选定列生成虚拟变量 |
|  | OLS(const, roll, min_periods, dropna, keys, returns, weight) | 基于 statsmodels 的逐窗 OLS/WLS; 访问器默认 returns=list |
|  | neutral(const, neu_axis, periods, w, l2, resid, dtype, **key_factors) | OLS/WLS 中性化; 访问器默认 l2=1e-7, resid=True |
|  | expose(*xs, limit, max_iter) | 将因子/目标配对的逐行平均相关调整到目标附近 |
|  | z(periods, min_periods) | 沿轴 0 的全样本或滚动 z-score |
| Series.stats | standard(method, rank) | 沿轴 0 的高斯或均匀标准化 |
|  | const(prefix, sep) | 由 Series 生成的虚拟变量 DataFrame |
|  | z(periods, min_periods) | 沿轴 0 的全样本或滚动 z-score |

## 核心函数

| Owner | Signature or property | Description |
|---|---|---|
| stats.core | z(df_obj, periods, min_periods) | 沿轴 0 的全样本或滚动 z-score |
|  | standard(df_obj, method, rank, axis) | 高斯或均匀标准化; axis=None 使用 0 |
|  | OLS(df_obj, const, roll, min_periods, dropna, keys, returns, weight) | 基于 statsmodels 的逐窗 OLS/WLS; 核心默认 returns=dict |
|  | const(df_obj, columns, prefix, sep) | 通过 pandas.get_dummies 生成虚拟变量 |
|  | fast_std(arr) | 三维数组末轴的未去均值均方根; 有效值少于 2 返回 NaN |
|  | neutral(df_obj, const, neu_axis, periods, w, l2, resid, dtype, **key_factors) | 快速 OLS/WLS 中性化; 核心默认 l2=0, resid=False |
|  | expose(df_obj, *xs, limit, max_iter) | 迭代暴露调整 |

## 滚动残差

`neutral(..., periods=...)` 在请求残差时返回 `rolling_residual` 对象.

| Owner | Signature or property | Description |
|---|---|---|
| rolling_residual | values | 展开完整残差数组; 不缓存 |
|  | iter_blocks(block_size) | 产出按块组织的残差 |
|  | std(values) | 每个窗口的未去均值, 未加权均方根; 传入 values 时使用 fast_std |
|  | mean() | 每个窗口忽略 NaN 的均值 |
|  | centered_std(ddof=0) | 每个窗口的去均值标准差; 默认 ddof=0 |
|  | skew() | 每个窗口忽略 NaN 的偏度 |
|  | kurt() | 每个窗口忽略 NaN 的峰度 |
|  | apply(func) | 对每个一维窗口应用返回标量的函数 |

## 行为说明

- `z()` 使用 pandas 均值和标准差 (ddof=1). 全样本模式使用整条轴 0. 指定
  `periods` 时, 非 None 的 `min_periods` 会被替换为 `periods`; None 使用
  `periods // 4`. 全样本模式忽略 `min_periods`.
- `standard()` 的高斯模式使用 pandas 均值/标准差 (ddof=1) 并裁剪, 均匀模式使用
  `rank(pct=True)` 映射到 rank 区间. 核心函数和 Series 默认 axis=0;
  DataFrame.stats.standard 默认 axis=1. 未知 method 原样返回输入.
- `OLS()` 第一列为响应, 其余为自变量. `const=True` 时在响应后插入名为 `const`
  的全 1 列. 窗口每次移动一行. `roll` 会被限制到表长; `min_periods` 统计完整
  行数. 拟合始终使用 `missing='drop'`. `dropna=True` 省略低于门槛的窗口;
  `dropna=False` 保存 None. 窗口权重按位置切片, 不按标签重索引.
  `returns=dict` (核心默认) 在首个窗口后即返回; 访问器默认 `returns=list`
  收集全部窗口, 只有一个结果时返回单个结果.
- `neutral()` 对 DataFrame 按双轴对齐. Series 按样本轴对齐; 一维数组匹配该轴,
  或作为共享/窗口相对向量. 非正或非有限权重不参与拟合. 核心默认 `l2=0`,
  `resid=False`; 访问器默认 `l2=1e-7`, `resid=True`. `dtype=None` 时滚动使用
  float32, 非滚动使用 float64. 非滚动残差为 DataFrame; 滚动残差为延迟
  `rolling_residual` 对象. 滚动参数列使用 `(factor, input column)` 多级索引,
  前部窗口位置为 NaN.
- `expose()` 的初始值是所有输入因子同时中性化后的残差, 然后对逐行平均相关与
  目标差异超过 `limit` 的因子执行单因子残差化和平移. `max_iter=2` 最多执行三
  轮, 因为循环条件是 `itered <= max_iter`. 函数最后打印平均相关和目标值.
  不保证达到目标.
- 对 `neu_axis=0`, `rolling_residual.values` 形状为
  `(windows, groups, periods)`; 对 `neu_axis=1` 为
  `(groups, windows, periods)`. `.std()` 返回未去均值, 未加权均方根;
  `.centered_std()` 默认以 ddof=0 计算去均值标准差. `.values` 每次访问都会
  展开完整立方体, 不缓存.
