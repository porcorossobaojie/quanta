# Summary: Statistical Modeling (stats)

`stats` provides statistical preprocessing and regression tools through pandas
`.stats` accessors. DataFrame exposes `standard`, `const`, `OLS`, `neutral`,
`expose` and `z`; Series exposes `standard`, `const` and `z`.

The module covers:
- Gaussian and uniform standardization with configurable axis and range.
- Dummy variables from categorical columns.
- Full-sample and rolling z-scores.
- Per-window OLS/WLS with statsmodels.
- Aligned OLS/WLS neutralization with optional residuals.
- Iterative exposure adjustment toward target row-wise correlations.
- Lazy rolling residual cubes and per-window residual statistics.

Design points:
- Accessor methods are thin wrappers over `core` functions. `OLS` uses
  statsmodels; `neutral` uses dedicated alignment, regression and residual
  modules backed by Numba kernels.
- Nonrolling neutral residuals are DataFrames. Rolling residuals are
  `rolling_residual` objects that compute blocks on demand and materialize the
  full cube only when `.values` is requested.
- Regression output preserves input labels. Rolling parameter columns use a
  `(factor, input column)` MultiIndex and reserve leading positions as NaN.

---

# 概要: 统计建模 (stats)

`stats` 通过 pandas `.stats` 访问器提供统计预处理与回归工具. DataFrame 提供
`standard`, `const`, `OLS`, `neutral`, `expose` 和 `z`; Series 提供
`standard`, `const` 和 `z`.

模块覆盖:
- 可配置轴和范围的高斯/均匀标准化;
- 分类列的虚拟变量;
- 全样本与滚动 z-score;
- 基于 statsmodels 的逐窗口 OLS/WLS;
- 带可选残差的对齐 OLS/WLS 中性化;
- 向目标逐行相关系数迭代调整的暴露处理;
- 延迟计算的滚动残差立方体和逐窗口残差统计.

设计要点:
- 访问器方法是 `core` 函数的薄包装. `OLS` 使用 statsmodels; `neutral` 使用
  专用对齐, 回归和残差模块, 数值内核由 Numba 编译.
- 非滚动中性化残差为 DataFrame. 滚动残差为 `rolling_residual` 对象, 按块
  按需计算, 只有请求 `.values` 时才展开完整立方体.
- 回归输出保留输入标签. 滚动参数使用 `(factor, input column)` 多级列索引,
  前部窗口位置留 NaN.
