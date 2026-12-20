# API: Utility Tools (tools)

## Accessors and pandas helpers

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.tools | fillna(fill_list) | Align rows to sorted target labels using the latest prior source row |
|  | shift(n) | Shift columns ending in NaN down; default n=1, in place |
|  | log(bias_adj, abs_adj) | Signed log by default; returns a DataFrame |
|  | array_roll(periods) | Sliding view of DataFrame.values along axis 0 |
| Series.tools | log(bias_adj, abs_adj) | Signed log by default; returns a Series |
| pd.tools | halflife(window, halflife) | Normalized old-to-new decay weights |
|  | array_roll(array_2D, periods) | Sliding-window view of a 2D NumPy array |

## Core functions

| Owner | Signature or property | Description |
|---|---|---|
| tools.core | fillna(df_obj, fill_list) | Row alignment using the latest prior source row |
|  | shift(df_obj, n) | In-place downward shift of end-NaN columns |
|  | log(df_obj, bias_adj, abs_adj) | Signed or standard logarithmic transform |
|  | halflife(window, halflife) | Normalized float32 decay weights, oldest to newest |
|  | array_roll(array_2D, periods) | Strided sliding-window view |

## Behavior

- `fillna()` sorts the source index and the target labels. Each target label
  receives the latest source row with index less than or equal to it. Source
  NaNs are not filled. Labels before the first source label receive NaN. An
  empty target returns an empty frame; an empty source or targets entirely
  before the first source label return all-NaN rows. The result is indexed by
  the sorted target labels.
- `shift()` modifies the input in place and returns the same object. On each
  pass it shifts only columns whose last row is NaN; after the shift the last-row
  NaN mask is recomputed and only still-ending columns continue. Non-positive
  `n` performs no shifts. Core `shift` requires `n`; DataFrame.tools.shift
  defaults `n` to 1.
- `log()` uses `sign(x) * log(abs(x + sign(x) * bias_adj))` when `abs_adj=True`,
  with zero sign treated as +1. Defaults are `bias_adj=1`, `abs_adj=True`, so
  zero maps to 0. With `abs_adj=False`, it computes `log(bias_adj + x)`. No
  domain guard is added for non-positive arguments in the standard branch.
- `halflife()` returns a float32 array ordered oldest to newest. The element at
  lag `k` from the newest position has unnormalized weight
  `0.5 ** (k / halflife)`; the array is divided by its sum. `halflife` is
  expected to be positive.
- `array_roll()` returns a view with shape
  `(n_rows - periods + 1, periods, n_columns)`; window t contains rows t through
  t + periods - 1. It requires a 2D input and `1 <= periods <= n_rows`.
- `pd.tools` is bound when the module is imported. It exposes the static helpers
  `halflife` and `array_roll`.

---

# API: 实用工具 (tools)

## 访问器与 pandas 辅助入口

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.tools | fillna(fill_list) | 按排序后的目标标签取最新先前源行进行对齐 |
|  | shift(n) | 下移末行为 NaN 的列; n 默认 1, 原地修改 |
|  | log(bias_adj, abs_adj) | 默认符号保留对数; 返回 DataFrame |
|  | array_roll(periods) | 沿轴 0 对 DataFrame.values 生成滑动视图 |
| Series.tools | log(bias_adj, abs_adj) | 默认符号保留对数; 返回 Series |
| pd.tools | halflife(window, halflife) | 从旧到新的归一化衰减权重 |
|  | array_roll(array_2D, periods) | 二维 NumPy 数组的滑动窗口视图 |

## 核心函数

| Owner | Signature or property | Description |
|---|---|---|
| tools.core | fillna(df_obj, fill_list) | 使用最新先前源行做行对齐 |
|  | shift(df_obj, n) | 原地向下移动末行为 NaN 的列 |
|  | log(df_obj, bias_adj, abs_adj) | 符号保留或普通对数变换 |
|  | halflife(window, halflife) | 从旧到新的 float32 归一化衰减权重 |
|  | array_roll(array_2D, periods) | 步长滑动窗口视图 |

## 行为说明

- `fillna()` 先排序源索引与目标标签. 每个目标标签取索引不大于它的最新源行.
  源行内的 NaN 不做填充. 首个源标签之前的目标标签得到 NaN. 目标为空返回空
  框架; 源为空或所有目标都早于首个源标签时返回全 NaN 行. 结果索引为排序后的
  目标标签.
- `shift()` 原地修改输入并返回同一对象. 每轮只移动末行为 NaN 的列; 移动后重新
  计算末行 NaN 掩码, 只有仍以 NaN 结尾的列继续. `n` 非正时不移动. 核心
  `shift` 需要 `n`; DataFrame.tools.shift 默认 `n=1`.
- `log()` 在 `abs_adj=True` 时计算
  `sign(x) * log(abs(x + sign(x) * bias_adj))`, 零值符号按 +1 处理. 默认
  `bias_adj=1`, `abs_adj=True`, 因此零值映射为 0. `abs_adj=False` 时计算
  `log(bias_adj + x)`. 普通分支没有额外的定义域保护.
- `halflife()` 返回从旧到新的 float32 数组. 距最新位置滞后 `k` 的未归一化权重为
  `0.5 ** (k / halflife)`; 结果再除以总和. `halflife` 应为正数.
- `array_roll()` 返回形状为
  `(n_rows - periods + 1, periods, n_columns)` 的视图; 第 t 个窗口包含第 t 行到
  第 t + periods - 1 行. 要求输入为二维且 `1 <= periods <= n_rows`.
- 模块导入时绑定 `pd.tools`, 暴露静态辅助函数 `halflife` 与 `array_roll`.
