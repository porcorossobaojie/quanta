# API: Quantitative Analysis (analysis)

## Accessors

| Owner | Signature or property | Description |
|---|---|---|
| Series.analysis | maxdown(iscumprod) | Maximum drawdown and peak/trough statistics; default iscumprod=True |
|  | sharpe(iscumprod, periods) | Sharpe ratio; default iscumprod=False |
| DataFrame.analysis | maxdown(iscumprod) | Per-column maximum drawdown; default iscumprod=False |
|  | sharpe(iscumprod, periods) | Per-column Sharpe ratio; default iscumprod=False |
|  | effective() | Adjacent-column group score; columns must be ordered |

## Core functions

| Owner | Signature or property | Description |
|---|---|---|
| analysis.core | maxdown(df_obj, iscumprod) | Per-column maximum drawdown; default iscumprod=True |
|  | sharpe(df_obj, iscumprod, periods) | Per-column Sharpe ratio; default iscumprod=True |
|  | effective(df_obj) | Adjacent-column group score |

## Behavior

- `maxdown()` interprets values as cumulative levels when `iscumprod=True`, and as
  periodic returns when `iscumprod=False`. In returns mode, values are compounded
  into a wealth index and original missing rows are restored to NA. Zero levels,
  and zero wealth after compounding, are treated as missing; a zero periodic
  return itself is not missing. A column with no valid values gets NaN statistics.
- `maxdown()` returns a DataFrame with index labels
  `start`, `start_value`, `end`, `end_value` and `pct`, and one column per input
  column. `start` and `end` are input index labels. `pct` is the peak-to-trough
  fractional return, for example -0.25 for a 25 percent decline. Equal minimum
  drawdowns keep the first trough and the earliest matching peak.
- `sharpe()` uses the mean divided by the sample standard deviation (ddof=1).
  With `iscumprod=True`, cumulative levels are converted to periodic returns
  through `pct_change(fill_method=None)`; with `iscumprod=False`, the input is
  treated as periodic returns. With `periods=None`, annualization is skipped.
  Otherwise the result is multiplied by `sqrt(min(len(x), periods))` and named
  `sharpe_ratio(periods=<effective periods>)`.
- `effective()` takes first differences along axis 1, applies
  `sign(diff) * diff ** 2` and sums across adjacent columns for each row. Columns
  must already be ordered from low to high factor group. The first column has no
  predecessor and does not contribute.
- Core `maxdown()` and `Series.analysis.maxdown()` default `iscumprod=True`;
  `DataFrame.analysis.maxdown()` defaults to `False`. Core `sharpe()` defaults
  to `iscumprod=True`; both accessors default to `False`.
- The core module uses a Numba max-down kernel when Numba is importable and a
  NumPy fallback otherwise.

---

# API: 量化分析 (analysis)

## 访问器

| Owner | Signature or property | Description |
|---|---|---|
| Series.analysis | maxdown(iscumprod) | 最大回撤及峰谷统计; 默认 iscumprod=True |
|  | sharpe(iscumprod, periods) | 夏普比率; 默认 iscumprod=False |
| DataFrame.analysis | maxdown(iscumprod) | 逐列最大回撤; 默认 iscumprod=False |
|  | sharpe(iscumprod, periods) | 逐列夏普比率; 默认 iscumprod=False |
|  | effective() | 相邻列分组得分; 列须已排序 |

## 核心函数

| Owner | Signature or property | Description |
|---|---|---|
| analysis.core | maxdown(df_obj, iscumprod) | 逐列最大回撤; 默认 iscumprod=True |
|  | sharpe(df_obj, iscumprod, periods) | 逐列夏普比率; 默认 iscumprod=True |
|  | effective(df_obj) | 相邻列分组得分 |

## 行为说明

- `maxdown()` 在 `iscumprod=True` 时把值解释为累计净值, 在 `iscumprod=False`
  时解释为周期收益. 收益模式先复利成净值, 再把原始缺失行恢复为 NA. 零净值,
  以及收益模式复利后的零财富, 视为缺失; 零周期收益本身不视为缺失. 没有有效值
  的列得到 NaN 统计量.
- `maxdown()` 返回行索引为 `start`, `start_value`, `end`, `end_value`,
  `pct` 的 DataFrame, 列与输入列一致. `start` 与 `end` 是输入索引标签.
  `pct` 是峰值到谷值的分数收益, 例如下跌 25% 时为 -0.25. 相同最小回撤保留
  首个谷值和对应峰值的最早位置.
- `sharpe()` 使用均值除以样本标准差 (ddof=1). `iscumprod=True` 时通过
  `pct_change(fill_method=None)` 把累计净值转换为周期收益; `iscumprod=False`
  时直接按周期收益处理. `periods=None` 不做年化. 否则乘以
  `sqrt(min(len(x), periods))`, 结果名为
  `sharpe_ratio(periods=<有效周期数>)`.
- `effective()` 沿轴 1 求一阶差分, 计算 `sign(diff) * diff ** 2`, 再按行求和.
  列须已按因子分组从低到高排序. 第一列没有相邻前项, 不参与求和.
- 核心 `maxdown()` 和 `Series.analysis.maxdown()` 默认 `iscumprod=True`;
  `DataFrame.analysis.maxdown()` 默认 `False`. 核心 `sharpe()` 默认
  `iscumprod=True`; 两个访问器默认 `False`.
- 核心模块在可导入 Numba 时使用 Numba 回撤内核, 否则使用 NumPy 回退实现.
