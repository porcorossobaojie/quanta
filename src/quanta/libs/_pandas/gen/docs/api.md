# API: Generation and Grouping (gen)

The tables below index the module-level entry points. Implementations and
detailed caveats are in [Tech](tech.md); granular leaf references remain at
[group README](../group/README.md), [portfolio README](../portfolio/README.md)
and [event README](../event/README.md). `gen.core` also re-exports `group`,
`portfolio` and `group_return` from the source subpackages.

## Accessors

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.gen | group(rule, order) | Accessor; ten bins and order=False by default |
|  | weight(w_df, fillna, pct) | Row weighting; w_df=None gives equal weights |
|  | portfolio(returns, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | Aggregate existing labels; accessor fillna=True |
|  | group_return(returns, rule, order, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | Build codes then aggregate; rule=10, order=False |
|  | cut(right, rng_right, left, rng_left, pct, ascending) | Rank selection with hysteresis; accessor pct=False |
|  | d_cut(count, max_count, delay) | Dynamic top-N with buffer and holding; delay=1 |
|  | roll_weight(weight_array, fillna) | Rolling weighted mean; default fillna=0 |
|  | peaks(periods, top, bottom, median, standard, smooth) | Peak, trough and neutral labels |
| Series.gen | roll_weight(weight_array, fillna) | Series rolling weighted mean |
| DataFrame.f | event(periods, *, mask, threshold, min_periods) | Event windows implemented in gen/event |

## Supporting APIs

| Owner | Signature or property | Description |
|---|---|---|
| gen.core | weight(df, w_df, fillna, pct) | Standalone weighting; w_df optional |
|  | cut(df_obj, left, right, rng_left, rng_right, pct, ascending) | Standalone rank selection; core order, pct=True |
|  | d_cut(df_obj, count, max_count, delay) | Standalone dynamic top-N; delay required |
|  | roll_weight(df_obj, weight_array, fillna) | Standalone rolling weighted mean; returns DataFrame |
|  | peaks(df_obj, periods, top, bottom, median, standard, smooth) | Standalone peaks; periods required, None disables |
| group | group(df, rule, order) | Standalone grouping; order=True by default |
|  | group_codes(df, rule, order) | Packed GroupResult codes |
| GroupResult | codes, index, columns, radices, multi; labels(unique); frame() | Packed codes and decoding helpers |
| portfolio | portfolio(df_obj, returns, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | Standalone label aggregation; fillna=False |
|  | group_return(df, returns, rule, order, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | Standalone group returns; rule=10 |
| PortfolioResult | returns, count, valid_count, weight_sum; coverage | Same-axis outputs and coverage property |
| event_window | event_window(frame, periods, *, mask, threshold, min_periods) | Construct an event window |
|  | from_source(source, periods, min_periods) | Bind a prevalidated event source |
|  | lag, diff, pct_change, count, mean, sum, std, min, max, variation, slope, trend, values, to_frame | Per-event queries and expansions |

## Defaults and key behavior

- `DataFrame.gen.group` defaults to ten equal bins and `order=False`; standalone
  `group()` defaults to `order=True`, while `group_codes()` requires `order`.
  Dict rules select and order factors for two-level `(factor, asset)` columns;
  bins are right-closed and equal values get sequential ranks that can cross a
  boundary.
- `order=True` ranks the first factor independently and later factors within
  each valid parent. A missing first factor excludes the asset; a missing later
  factor writes digit 0 and stops later ranking. `order=False` ranks each factor
  independently and excludes any incomplete combination.
- `DataFrame.gen.portfolio` defaults to `fillna=True`; standalone `portfolio()`
  defaults to `fillna=False`. `group_return()` defaults to `rule=10`,
  `order=False`, `fillna=True`. `roll` is the forward mean of the current and
  next `roll-1` rows; rows without a complete window are NaN. Output rows without
  an assigned member are omitted and columns are sorted labels, with strings
  sorted lexicographically. `return_stats=True` returns `PortfolioResult`.
- Event windows track each column independently with newest event at position 0.
  `DataFrame.f.event` and `event_window` share the same implementation; only
  finite values trigger events. Statistics use `[offset, offset + count)`;
  `count` defaults to `periods` and `offset + count` must not exceed `periods`.
- `DataFrame.gen.cut` uses argument order `(right, rng_right, left, rng_left)`
  and defaults `pct=False`; core `cut()` uses `(left, right, rng_left,
  rng_right)` and defaults `pct=True`. `DataFrame.gen.d_cut` defaults `delay=1`;
  core `d_cut()` requires it. `DataFrame.gen.peaks` defaults to `periods=15`,
  `top=0.5`, `bottom=0.5`, `median=0.3`; core `peaks()` requires `periods` and
  disables an optional detection with `None`.
- `weight()` uses equal weights when `w_df=None`; with a weight table, NaN cells
  in the input are masked and `pct=True` normalizes valid weights by row sum.
  `roll_weight()` orders weights oldest to newest, fills only the numerator with
  `fillna`, and divides by weights of originally non-null cells.

---

# API: 生成与分组 (gen)

下表索引模块级入口. 实现方式与详细边界见 [技术说明](tech.md); 更细的叶级参考
保留在 [group README](../group/README.md), [portfolio README](../portfolio/README.md)
和 [event README](../event/README.md). `gen.core` 也从各自的子包重新导出
`group`, `portfolio` 和 `group_return`.

## 访问器

| Owner | Signature or property | Description |
|---|---|---|
| DataFrame.gen | group(rule, order) | 访问器; 默认十等分且 order=False |
|  | weight(w_df, fillna, pct) | 按行加权; w_df=None 时等权 |
|  | portfolio(returns, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | 聚合现有标签; 访问器 fillna=True |
|  | group_return(returns, rule, order, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | 生成编码再聚合; rule=10, order=False |
|  | cut(right, rng_right, left, rng_left, pct, ascending) | 带迟滞的排名筛选; 访问器 pct=False |
|  | d_cut(count, max_count, delay) | 带缓冲与持有的动态 Top-N; delay=1 |
|  | roll_weight(weight_array, fillna) | 滚动加权均值; 默认 fillna=0 |
|  | peaks(periods, top, bottom, median, standard, smooth) | 峰值, 谷值与中性标签 |
| Series.gen | roll_weight(weight_array, fillna) | Series 滚动加权均值 |
| DataFrame.f | event(periods, *, mask, threshold, min_periods) | 由 gen/event 实现的事件窗口 |

## 支撑接口

| Owner | Signature or property | Description |
|---|---|---|
| gen.core | weight(df, w_df, fillna, pct) | 独立加权; w_df 可选 |
|  | cut(df_obj, left, right, rng_left, rng_right, pct, ascending) | 独立排名筛选; 核心参数顺序, pct=True |
|  | d_cut(df_obj, count, max_count, delay) | 独立动态 Top-N; 必须传入 delay |
|  | roll_weight(df_obj, weight_array, fillna) | 独立滚动加权均值; 返回 DataFrame |
|  | peaks(df_obj, periods, top, bottom, median, standard, smooth) | 独立峰值标记; 要求 periods, None 关闭 |
| group | group(df, rule, order) | 独立分组; 默认 order=True |
|  | group_codes(df, rule, order) | 返回紧凑 GroupResult 编码 |
| GroupResult | codes, index, columns, radices, multi; labels(unique); frame() | 组合编码与解码辅助 |
| portfolio | portfolio(df_obj, returns, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | 独立标签聚合; fillna=False |
|  | group_return(df, returns, rule, order, weight, shift, roll, fillna, return_stats, weight_shift, min_count) | 独立分组收益; rule=10 |
| PortfolioResult | returns, count, valid_count, weight_sum; coverage | 同轴输出与 coverage 属性 |
| event_window | event_window(frame, periods, *, mask, threshold, min_periods) | 构建事件窗口 |
|  | from_source(source, periods, min_periods) | 绑定已校验事件源 |
|  | lag, diff, pct_change, count, mean, sum, std, min, max, variation, slope, trend, values, to_frame | 逐事件查询与展开 |

## 默认值与关键行为

- `DataFrame.gen.group` 默认十等分且 `order=False`; 独立函数 `group()` 默认
  `order=True`, `group_codes()` 必须传入 `order`. 两级 `(factor, asset)` 列的
  字典规则选择因子并决定顺序; 分箱为右闭区间, 相同数值获得连续排名, 可能跨越边界.
- `order=True` 时首因子独立排名, 后续因子在各有效父组内排名. 首因子缺失排除
  资产; 后续因子缺失写入 0 位并停止后续排名. `order=False` 时各因子独立排名,
  任一因子缺失即排除该组合.
- `DataFrame.gen.portfolio` 默认 `fillna=True`; 独立函数 `portfolio()` 默认
  `fillna=False`. `group_return()` 默认 `rule=10`, `order=False`, `fillna=True`.
  `roll` 对当前行及之后 `roll-1` 行取向前均值; 不足完整窗口为 NaN. 没有分配
  成员的日期不输出, 列按标签排序, 字符串按字典序. `return_stats=True` 返回
  `PortfolioResult`.
- 事件窗口按列独立维护, 最新事件位置为 0. `DataFrame.f.event` 与
  `event_window` 共用实现; 只有有限值可触发事件. 统计窗口为
  `[offset, offset + count)`; `count` 默认等于 `periods`, 且 `offset + count`
  不得超过 `periods`.
- `DataFrame.gen.cut` 的参数顺序为 `(right, rng_right, left, rng_left)`,
  默认 `pct=False`; 核心 `cut()` 使用 `(left, right, rng_left, rng_right)`,
  默认 `pct=True`. `DataFrame.gen.d_cut` 默认 `delay=1`; 核心 `d_cut()` 必须传入.
  `DataFrame.gen.peaks` 默认 `periods=15`, `top=0.5`, `bottom=0.5`,
  `median=0.3`; 核心 `peaks()` 要求 `periods`, 并用 `None` 关闭可选检测.
- `weight()` 在 `w_df=None` 时使用等权; 提供权重表时, 输入中的 NaN 单元格被遮蔽,
  `pct=True` 按有效权重的行和归一化. `roll_weight()` 的权重从旧到新排列, 仅用
  `fillna` 填充分子, 分母为原始非空单元格的权重和.
