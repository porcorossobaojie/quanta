# Statistical Modeling (stats)

Summary
-------
    `stats` provides standardization, dummy variables, z-scores, OLS/WLS,
    neutralization and exposure adjustment through the `.stats` accessor.
    DataFrame exposes standard, const, OLS, neutral, expose and z; Series
    exposes standard, const and z.

    neutral() returns params and optional residuals. Nonrolling residuals are
    DataFrames; rolling residuals are lazy rolling_residual objects. See
    regression.md for the regression design and residual shapes.

Module Structure
----------------

```text
stats/
├── __init__.py             # Package marker
├── core.py                 # Standardization, OLS, neutral, expose and z
├── main.py                 # Register DataFrame.stats and Series.stats
├── _neutral.py             # Alignment and neutralization dispatch
├── _regression.py          # OLS/WLS numerical kernels
├── _residual.py            # Cross residual and lazy rolling residuals
├── dev.py                  # Development placeholder
└── regression.md           # Regression design and shape guide
```

Public API
----------

    z() uses full-sample or rolling statistics along axis 0 and pandas std
    (ddof=1). With periods set, a non-None min_periods is replaced by periods;
    None uses periods // 4. Full-sample mode ignores min_periods.

    standard() uses pandas mean/std (ddof=1) and clipping for 'gauss', or pandas
    rank(pct=True) mapped to rank for 'uniform'. Core and Series default to
    axis=0; DataFrame.stats.standard defaults to axis=1. An unknown method returns
    the input unchanged.

    OLS() fits windows with the first column as response using sm.WLS. roll is
    clamped to len(df). min_periods counts complete rows. dropna=True omits a
    window below that threshold; dropna=False stores None. The fit always uses
    missing='drop'. Passing the dict class (core default) returns immediately
    after the first window; the accessor default list collects all fitted windows
    and returns a single result when only one exists.

    neutral() core defaults are l2=0 and resid=False; the DataFrame accessor
    defaults are l2=1e-7 and resid=True. DataFrames align on both axes. Series align
    to the sample axis; 1-D arrays match that axis or are window-relative vectors.
    Nonpositive or nonfinite weights are excluded. Nonrolling resid is a DataFrame;
    rolling resid is a lazy rolling_residual object with the methods below.

    expose() adjusts toward target mean row-wise Pearson correlations and prints
    final values. max_iter=2 allows up to 3 passes; reaching the target is not
    guaranteed. rolling_residual.std() is the uncentered, unweighted RMS along the
    last axis; centered_std(ddof=0) is the centered standard deviation with ddof=0
    by default. fast_std returns NaN for slices with fewer than two valid values.

    See [regression.md](regression.md) for the full regression derivation.

```text
# main.py
DataFrame.stats   standard(method, rank, axis)                  Gaussian or uniform; defaults axis=1
                  const(columns, prefix, sep)                   Dummy variables via pd.get_dummies
                  OLS(const, roll, min_periods, dropna, keys,   Per-window OLS/WLS; defaults returns=list
                      returns, weight)
                  neutral(const, neu_axis, periods, w, l2,      Fit factors; defaults l2=1e-7, resid=True
                      resid, dtype, **key_factors)
                  expose(*xs, limit, max_iter)                  Adjust row-wise correlations toward targets
                  z(periods, min_periods)                       Full-sample or rolling z-score along axis 0
Series.stats      standard(method, rank)                        Gaussian or uniform along axis 0
                  const(prefix, sep)                            Dummy DataFrame from a Series
                  z(periods, min_periods)                       Full-sample or rolling z-score along axis 0

# core.py
stats.core        z(df_obj, periods, min_periods)               Full-sample or rolling z-score along axis 0
                  standard(df_obj, method, rank, axis)          Gaussian or uniform; axis=None uses 0
                  OLS(df_obj, const, roll, min_periods,         Per-window OLS/WLS; dict default returns first window
                      dropna, keys, returns, weight)
                  const(df_obj, columns, prefix, sep)           Dummy variables via pd.get_dummies
                  fast_std(arr)                                 Uncentered RMS; NaN with fewer than 2 valid values
                  neutral(df_obj, const, neu_axis, periods, w,  Fit factors; defaults l2=0, resid=False
                      l2, resid, dtype, **key_factors)
                  expose(df_obj, *xs, limit, max_iter)          Adjust row-wise correlations toward targets

# _residual.py - lazy rolling residual
rolling_residual  values                                        Materialize full residuals on demand
                  iter_blocks(block_size)                       Yield oriented residual blocks
                  std(values)                                   Uncentered RMS; values input uses fast_std
                  mean()                                        Mean per window, ignoring NaNs
                  centered_std(ddof)                            Centered std; default ddof=0
                  skew()                                        Skewness per window, ignoring NaNs
                  kurt()                                        Kurtosis per window, ignoring NaNs
                  apply(func)                                   Apply a scalar-returning function per window
```

---

# 统计建模 (stats)

概要
----
    `stats` 通过 `.stats` 访问器提供标准化, 虚拟变量, z-score, OLS/WLS,
    中性化和暴露调整. DataFrame 提供 standard, const, OLS, neutral, expose 和 z;
    Series 提供 standard, const 和 z.

    neutral() 返回 params 和可选残差. 非滚动残差为 DataFrame; 滚动残差为延迟
    计算的 rolling_residual 对象. 回归设计和残差形状见 regression.md.

模块结构
--------

```text
stats/
├── __init__.py             # 包初始化文件
├── core.py                 # 标准化, OLS, 中性化, expose 和 z
├── main.py                 # 注册 DataFrame.stats 和 Series.stats
├── _neutral.py             # 对齐与中性化分发
├── _regression.py          # OLS/WLS 数值内核
├── _residual.py            # 截面残差与延迟滚动残差
├── dev.py                  # 开发占位文件
└── regression.md           # 回归设计与形状说明
```

公开接口
--------

    z() 沿轴 0 使用全样本或滚动统计量, 标准差为 pandas 标准差 (ddof=1).
    periods 不为 None 时, 非 None 的 min_periods 会被替换为 periods;
    None 时使用 periods // 4. 全样本模式忽略 min_periods.

    standard() 的 'gauss' 使用 pandas 均值/标准差 (ddof=1) 后裁剪;
    'uniform' 使用 pandas rank(pct=True) 并映射到 rank 区间. 核心函数和 Series
    默认 axis=0; DataFrame.stats.standard 默认 axis=1. 未知 method 返回原输入.

    OLS() 以第一列为响应, 用 sm.WLS 拟合窗口. roll 会被限制在 len(df) 内.
    min_periods 统计完整行数. dropna=True 会省略低于门槛的窗口;
    dropna=False 保存 None. 拟合始终使用 missing='drop'. 核心函数传入 dict 类时
    在首个窗口后立即返回; 访问器默认 list 会收集全部已拟合窗口, 只有一个窗口
    时返回单个结果.

    neutral() 核心默认 l2=0, resid=False; DataFrame 访问器默认 l2=1e-7,
    resid=True. DataFrame 按双轴对齐. Series 按样本轴对齐; 一维数组匹配该轴,
    或作为窗口内相对向量. 非正或非有限权重不参与拟合. 非滚动 resid 为
    DataFrame; 滚动 resid 为延迟计算的 rolling_residual 对象, 方法见下表.

    expose() 将逐行 Pearson 相关的均值调整到目标附近, 并打印最终值.
    max_iter=2 最多允许 3 轮; 不保证达到目标. rolling_residual.std() 沿末尾轴
    返回未去均值, 未加权的均方根; centered_std(ddof=0) 默认返回 ddof=0 的
    去均值标准差. 有效值少于两个时, fast_std 返回 NaN.

    完整回归推导见 [regression.md](regression.md).

```text
# main.py
DataFrame.stats   standard(method, rank, axis)                  高斯或均匀标准化; 默认 axis=1
                  const(columns, prefix, sep)                   用 pd.get_dummies 创建虚拟变量
                  OLS(const, roll, min_periods, dropna, keys,   逐窗 OLS/WLS; 默认 returns=list
                      returns, weight)
                  neutral(const, neu_axis, periods, w, l2,      拟合因子; 默认 l2=1e-7, resid=True
                      resid, dtype, **key_factors)
                  expose(*xs, limit, max_iter)                  将逐行相关调整到目标附近
                  z(periods, min_periods)                       沿轴 0 的全样本或滚动 z-score
Series.stats      standard(method, rank)                        沿轴 0 的高斯或均匀标准化
                  const(prefix, sep)                            由 Series 创建虚拟变量 DataFrame
                  z(periods, min_periods)                       沿轴 0 的全样本或滚动 z-score

# core.py
stats.core        z(df_obj, periods, min_periods)               沿轴 0 的全样本或滚动 z-score
                  standard(df_obj, method, rank, axis)          高斯或均匀标准化; axis=None 使用 0
                  OLS(df_obj, const, roll, min_periods,         逐窗 OLS/WLS; dict 默认只返回首个窗口
                      dropna, keys, returns, weight)
                  const(df_obj, columns, prefix, sep)           用 pd.get_dummies 创建虚拟变量
                  fast_std(arr)                                 末尾轴未去均值均方根; 少于 2 个值返回 NaN
                  neutral(df_obj, const, neu_axis, periods, w,  拟合因子; 默认 l2=0, resid=False
                      l2, resid, dtype, **key_factors)
                  expose(df_obj, *xs, limit, max_iter)          将逐行相关调整到目标附近

# _residual.py - lazy rolling residual
rolling_residual  values                                        按需展开完整残差
                  iter_blocks(block_size)                       产出按块组织的残差
                  std(values)                                   未去均值均方根; 传入 values 时使用 fast_std
                  mean()                                        每个窗口忽略 NaN 的均值
                  centered_std(ddof)                            去均值标准差; 默认 ddof=0
                  skew()                                        每个窗口忽略 NaN 的偏度
                  kurt()                                        每个窗口忽略 NaN 的峰度
                  apply(func)                                   对每个窗口应用返回标量的函数
```
