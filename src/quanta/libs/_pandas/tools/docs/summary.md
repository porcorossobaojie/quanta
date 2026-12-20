# Summary: Utility Tools (tools)

`tools` provides row alignment, end-of-column shifting, logarithmic
transformations and NumPy rolling helpers.

Public entry points:
- DataFrame.tools: fillna, shift, log and array_roll.
- Series.tools: log.
- pd.tools: halflife and array_roll.
- tools.core exposes the standalone implementations.

Design points:
- `fillna()` is row alignment, not cell-value filling: each target label gets
  the latest source row at or before that label, and source NaNs stay in place.
- `shift()` modifies the input DataFrame in place and shifts only columns whose
  last row is NaN.
- `array_roll()` returns a strided view, not a copy.
- The module uses NumPy and pandas operations; it contains no Numba kernels.

---

# 概要: 实用工具 (tools)

`tools` 提供行对齐, 列末位移, 对数变换和 NumPy 滚动辅助函数.

公共入口:
- DataFrame.tools: fillna, shift, log 和 array_roll.
- Series.tools: log.
- pd.tools: halflife 和 array_roll.
- tools.core 提供独立实现.

设计要点:
- `fillna()` 是行对齐, 不是单元格值填充: 每个目标标签取不晚于它的最新源行,
  源行内的 NaN 保持不动.
- `shift()` 原地修改输入 DataFrame, 只移动末行为 NaN 的列.
- `array_roll()` 返回步长视图而非副本.
- 模块使用 NumPy 与 pandas 运算, 不包含 Numba 内核.
