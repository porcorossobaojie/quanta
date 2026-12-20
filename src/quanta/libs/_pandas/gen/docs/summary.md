# Summary: Generation and Grouping (gen)

`gen` is the pandas generation and factor-to-portfolio layer. It combines
cross-sectional grouping, weight and selection helpers, group return aggregation,
rolling weighted means, peak marking and event windows. Its public surface is
exposed through `DataFrame.gen`, `Series.gen`, `DataFrame.f.event` and the
subpackage functions.

Main capability areas:
- Grouping: `group`, `group_codes`, `GroupResult` and `DataFrame.gen.group`.
- Portfolio aggregation: `portfolio`, `group_return`, `PortfolioResult` and the
  `gen.portfolio` accessors.
- Event windows: `event_window` and `DataFrame.f.event`.
- Weighting and selection: `weight`, `cut`, `d_cut`, `roll_weight`.
- Peak marking: `peaks`.

Design intent:
- Page-level inputs are dates by assets. Group labels and codes are computed per
  date, independently of other rows.
- Grouping stores packed integer codes internally and builds string or float
  labels only when requested.
- Portfolio and event calculations align to an explicit calendar and use Numba
  kernels for date or column parallel work.
- Accessors expose the common pandas entry points; module functions and result
  containers support direct use from other modules.

Scope boundaries:
- This module does not load market data or choose strategy trades; those are in
  data, faclib, strategies and trade.
- Numba kernels expect valid shapes and dtypes. Validation, DataFrame alignment
  and label construction happen in Python before the compiled calls.

Documents: [API](api.md), [Tech](tech.md), [Sample/Demo](sample-demo.md)
---

# 概要:生成与分组 (gen)

`gen` 是 pandas 侧的因子生成与组合层. 它组合了横截面分组, 权重与筛选辅助,
分组收益聚合, 滚动加权均值, 峰值标记及事件窗口. 公共入口包括
`DataFrame.gen`, `Series.gen`, `DataFrame.f.event` 以及子包函数.

主要能力:
- 分组: `group`, `group_codes`, `GroupResult` 和 `DataFrame.gen.group`.
- 组合聚合: `portfolio`, `group_return`, `PortfolioResult` 及
  `gen.portfolio` 访问器.
- 事件窗口: `event_window` 和 `DataFrame.f.event`.
- 权重与筛选: `weight`, `cut`, `d_cut`, `roll_weight`.
- 峰值标记: `peaks`.

设计意图:
- 页面级输入为日期乘资产. 分组标签和编码按日期独立计算, 不依赖其他行.
- 分组内部保存紧凑整数编码, 只有需要时才构造成字符串或浮点标签.
- 组合与事件计算对齐到明确的日历, 并使用 Numba 内核按日期或按列并行.
- 访问器提供常用 pandas 入口; 模块函数和结果容器支持其他模块直接调用.

范围边界:
- 本模块不加载行情数据, 也不选择策略交易; 这些属于 data, faclib,
  strategies 和 trade.
- Numba 内核要求有效的形状和 dtype. 校验, DataFrame 对齐与标签构造均在
  Python 层完成后再调用编译函数.

文档: [接口](api.md), [技术说明](tech.md), [示例](sample-demo.md)
