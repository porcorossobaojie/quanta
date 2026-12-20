# Summary: Quantitative Analysis (analysis)

`analysis` provides quantitative performance diagnostics through pandas
`.analysis` accessors:

- Per-column maximum drawdown with peak and trough labels, values and the
  peak-to-trough fraction.
- Per-column Sharpe ratio using mean divided by sample standard deviation.
- The `effective` group-return score based on adjacent ordered columns.

DataFrame exposes `maxdown`, `sharpe` and `effective`; Series exposes `maxdown`
and `sharpe`. Core maxdown and Series maxdown default `iscumprod=True`, while
DataFrame maxdown defaults to `False`. Core sharpe defaults to `True`;
both sharpe accessors default to `False`.

Design points:
- `core.py` owns the calculations. `main.py` only registers accessors and
  forwards arguments.
- `maxdown` uses a Numba kernel for the default runtime path and a NumPy
  fallback when Numba is unavailable.
- `maxdown` returns a five-row named DataFrame; `sharpe` and `effective`
  return Series.

---

# 概要: 量化分析 (analysis)

`analysis` 通过 pandas `.analysis` 访问器提供量化绩效诊断:

- 逐列最大回撤, 包含峰值和谷值的标签, 数值及峰谷分数收益;
- 逐列夏普比率, 使用均值除以样本标准差;
- 由有序相邻列差异计算的分组收益 `effective` 得分.

DataFrame 提供 `maxdown`, `sharpe` 和 `effective`; Series 提供 `maxdown` 和
`sharpe`. 核心 maxdown 与 Series maxdown 默认 `iscumprod=True`, DataFrame
maxdown 默认 `False`. 核心 sharpe 默认 `True`; 两个 sharpe 访问器默认 `False`.

设计要点:
- `core.py` 负责计算. `main.py` 只注册访问器并转发参数.
- `maxdown` 默认走 Numba 内核, 无 Numba 时走 NumPy 回退实现.
- `maxdown` 返回五行命名 DataFrame; `sharpe` 和 `effective` 返回 Series.
