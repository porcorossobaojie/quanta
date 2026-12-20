# Summary: Factor Library (faclib)

`faclib` provides Barra-style risk factors for CN6 and US4 models plus a
technical RSI indicator. Factor methods return date-by-asset DataFrames through
the `quanta.flow` data accessors and the project's flow/factors configuration.

Capability groups:
- Shared benchmark resolution and weighted benchmark returns.
- Barra base descriptors: size, value, beta, volatility, momentum, liquidity,
  leverage, quality and growth.
- CN6 wrappers plus `summary()`, `neutral()` and `merge()`.
- US4 wrappers and composite factors.
- Technical RSI.

Design points:
- Factor methods are classmethods; many use `functools.lru_cache` per method.
- Calculation methods rely on `flow` accessors, `settings('flow')` and
  `settings('factors')` mappings, plus the pandas `stats`, `gen`, `tools` and `f`
  accessors.
- `cn6.summary()` returns a nested catalog of factor methods, not computed values.
  `neutral()` calls `DataFrame.stats.neutral(..., l2=1e-7)`.
- Current `cn6._group` constructs a weighted subgroup table but has no return
  statement, so subgroup aggregate entries exposed through `summary()` return
  None; individual descriptors and `merge()` remain available.
- The module contains no Numba kernels.

---

# 概要: 因子库 (faclib)

`faclib` 提供 CN6 与 US4 两种 Barra 风格风险因子以及 RSI 技术指标. 因子方法通过
`quanta.flow` 数据访问器和项目的 flow/factors 配置返回日期 × 证券的 DataFrame.

能力分组:
- 共享基准解析与加权基准收益.
- Barra 基础因子: 市值, 估值, Beta, 波动率, 动量, 流动性, 杠杆, 质量和成长.
- CN6 包装方法以及 `summary()`, `neutral()` 和 `merge()`.
- US4 包装方法和复合因子.
- RSI 技术指标.

设计要点:
- 因子方法是类方法, 很多使用 `functools.lru_cache` 按方法缓存.
- 计算方法依赖 `flow` 访问器, `settings('flow')` 与 `settings('factors')` 映射,
  以及 pandas 的 `stats`, `gen`, `tools`, `f` 访问器.
- `cn6.summary()` 返回嵌套的因子方法目录, 不是计算结果. `neutral()` 调用
  `DataFrame.stats.neutral(..., l2=1e-7)`.
- 当前 `cn6._group` 会构造加权子组表但没有 return 语句, 因此 `summary()` 暴露的
  子组合入口返回 None; 单项因子和 `merge()` 仍可使用.
- 模块不包含 Numba 内核.
