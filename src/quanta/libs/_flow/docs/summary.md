# Summary: Research Flow Layer (flow)

`from quanta import flow` exposes the `astock`, `afund` and `aindex` data
readers, shared calendars and field mappings. The module also registers pandas
extensions (`pd.f`, `DataFrame.f`, `Series.f`) and supplies a position-accounting
and backtest layer.

Capability groups:
- Data access: cross-table field lookup, daily and report-date reads,
  point-in-time financial replay, listing/status masks and code normalization.
- Pandas extensions: filtered universes, factor analysis, cross-sectional
  correlation, portfolio returns, event and trend windows, backtests.
- Position accounting: metadata-carrying pandas Series/DataFrame subclasses,
  weight/assets/share conversion, order/trade/settlement states, `Unit` and
  `Chain`.
- Numeric kernels: Numba-compiled point-in-time financial state updates and
  parallel trend slopes.

Design points:
- Table metadata is discovered at import and organized by portfolio type. The
  default pandas accessor is `f` (from config).
- `finance()` replays announcements on the first trading day after their
  announcement date and supports strict, cumulative and legacy missing policies.
- Stateful position metadata is preserved by custom pandas subclasses; unit/state
  conversions are dispatched by method names.
- This module uses Numba; see the Tech document for kernels and caching behavior.

---

# 概要: 研究流层 (flow)

`from quanta import flow` 暴露 `astock`, `afund`, `aindex` 数据读取器, 共享日历和
字段映射. 模块还注册 pandas 扩展 (`pd.f`, `DataFrame.f`, `Series.f`), 并提供
持仓核算与回测层.

能力分组:
- 数据读取: 跨表字段查询, 日频和报告期读取, 按公告时点回放财报, 上市/状态掩码
  和代码标准化.
- pandas 扩展: 股票池过滤, 因子分析, 截面相关, 组合收益, 事件窗口, 趋势窗口和
  回测.
- 持仓核算: 带元数据的 pandas Series/DataFrame 子类, 权重/市值/股数转换,
  订单/交易/结算状态, `Unit` 与 `Chain`.
- 数值内核: Numba 编译的按公告更新财报状态以及并行趋势斜率.

设计要点:
- 导入时发现表元数据并按资产类型组织. 默认 pandas 扩展名由配置决定, 为 `f`.
- `finance()` 在公告日之后的第一个交易日回放公告, 支持 strict, cumulative 和
  legacy 缺失策略.
- 持仓元数据由自定义 pandas 子类保留; 单位/状态转换通过方法名分发.
- 本模块使用 Numba; 内核与缓存行为见技术说明.
