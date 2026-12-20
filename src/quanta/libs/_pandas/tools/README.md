# Utility Tools (tools)

Summary
-------
    `tools` provides row alignment, end-of-column shifting, log transformations
    and NumPy rolling helpers. DataFrame exposes fillna, shift, log and
    array_roll; Series exposes only log. halflife is bound to pd.tools, and
    array_roll is also available there for NumPy arrays.

Module Structure
----------------

```text
tools/
├── __init__.py             # Package marker
├── core.py                 # Row alignment, shifting, log and array helpers
├── main.py                 # Register accessors and bind pd.tools helpers
└── dev.py                  # Development placeholder
```

Public API
----------

```text
# core.py
tools.core        fillna(df_obj, fill_list)              Align rows by latest prior source row; no value fill
                  shift(df_obj, n)                       Shift end-NaN columns down, in-place
                  log(df_obj, bias_adj, abs_adj)         Signed or plain log; defaults bias=1, abs=True
                  halflife(window, halflife)             Normalized old-to-new decay weights (float32)
                  array_roll(array_2D, periods)          Row-wise sliding view; shape (n-w+1, w, cols)

# main.py
DataFrame.tools   fillna(fill_list)                      Output index is fill_list; source NaNs stay
                  shift(n)                               Default n=1; modifies and returns this frame
                  log(bias_adj, abs_adj)                 Signed log by default; same shape as input
                  array_roll(periods)                    Uses DataFrame.values; returns a NumPy view
Series.tools      log(bias_adj, abs_adj)                 Signed log by default; returns a Series
pd.tools          halflife(window, halflife)             Standalone normalized decay weights
                  array_roll(array_2D, periods)          Standalone NumPy sliding-window view
```

---

# 实用工具 (tools)

概要
----
    `tools` 提供行对齐, 列末位移, 对数变换及 NumPy 滚动辅助函数.
    DataFrame 提供 fillna, shift, log 和 array_roll; Series 仅提供 log.
    halflife 绑定到 pd.tools, array_roll 也可通过该入口操作 NumPy 数组.

模块结构
--------

```text
tools/
├── __init__.py             # 包初始化文件
├── core.py                 # 行对齐, 位移, 对数及数组辅助函数
├── main.py                 # 注册访问器并绑定 pd.tools 辅助函数
└── dev.py                  # 开发占位文件
```

公开接口
--------

```text
# core.py
tools.core        fillna(df_obj, fill_list)              按此前最新源行对齐; 不填充行内缺失值
                  shift(df_obj, n)                       将末行 NaN 的列下移; 原地修改
                  log(df_obj, bias_adj, abs_adj)         符号保留或普通对数; 默认 bias=1, abs=True
                  halflife(window, halflife)             从旧到新且归一化的衰减权重 (float32)
                  array_roll(array_2D, periods)          按行生成的窗口视图; 形状 (n-w+1, w, 列数)

# main.py
DataFrame.tools   fillna(fill_list)                      输出索引为 fill_list; 源 NaN 保留
                  shift(n)                               n 默认 1; 原地修改并返回当前框架
                  log(bias_adj, abs_adj)                 默认符号保留对数; 形状与输入一致
                  array_roll(periods)                    使用 DataFrame.values; 返回 NumPy 视图
Series.tools      log(bias_adj, abs_adj)                 默认符号保留对数; 返回 Series
pd.tools          halflife(window, halflife)             独立的归一化衰减权重
                  array_roll(array_2D, periods)          独立的 NumPy 滑动窗口视图
```
