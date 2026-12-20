# Portfolio Aggregation (portfolio)

Summary
-------
    `portfolio` aggregates asset returns by existing group labels with
    configurable signal lags, forward windows and optional weights. `group_return`
    creates group codes from factor inputs and aggregates them without building a
    string label table. Both can return a PortfolioResult with count, valid_count,
    weight_sum and coverage.

Module Structure
----------------

```text
portfolio/
├── __init__.py      # PortfolioResult, alignment, portfolio and group_return
└── _aggregate.py    # Parallel weighted group reduction
```

Public API
----------

    fillna=True aligns entire signal and weight rows to the return calendar; it
    does not fill missing cells within an existing row. Signal shift defaults to 1
    and is applied after calendar expansion when fillna is True, otherwise before
    alignment. weight_shift defaults to 0, is applied after weight alignment to the
    return calendar, and must be a nonnegative integer. It is independent of shift;
    a positive weight_shift requires a weight table.

    roll is a forward arithmetic mean over the current and next roll-1 rows;
    trailing rows without a complete window are NaN. roll=1 keeps returns unchanged.

    portfolio() takes existing labels and does not create groups. group_return()
    uses group_codes and follows the same grouping rules: dict rule keys select and
    order factors, bins are right-closed, equal values get sequential ranks, and
    order=True ranks the first factor independently then later factors within each
    parent. Asset columns are the sorted intersection. Output rows with no assigned
    members are omitted; columns are sorted labels (lexicographic for string labels).

    Weights are raw and not normalized or clipped. NaN weights skip a member and
    zero weights still count as valid members. count includes assigned members
    before return or weight checks, including missing-factor bucket 0. valid_count
    requires a non-missing return and required weight. min_count masks only returns,
    not statistics. coverage is valid_count / count with NaN for an empty group.

    Standalone portfolio() defaults fillna=False; the accessor defaults to True.
    group_return() defaults rule=10, order=False and fillna=True. weight_shift and
    min_count must be integers in their allowed ranges.

```text
# ../main.py
DataFrame.gen   portfolio(returns, weight, shift, roll,         Aggregate existing labels; accessor fillna=True
                    fillna, return_stats, weight_shift,
                    min_count)
                group_return(returns, rule, order, weight,      Group factors then aggregate; defaults rule=10, order=False
                    shift, roll, fillna, return_stats,
                    weight_shift, min_count)

# __init__.py
portfolio       portfolio(df_obj, returns, weight, shift,       Aggregate existing labels; standalone fillna=False
                    roll, fillna, return_stats, weight_shift,
                    min_count)
group_return    group_return(df, returns, rule, order, weight,  Build codes then aggregate; defaults rule=10, order=False
                    shift, roll, fillna, return_stats,
                    weight_shift, min_count)
PortfolioResult returns, count, valid_count, weight_sum         Same-axis output tables
                coverage                                        valid_count / count; NaN for empty groups

# _aggregate.py
_aggregate      aggregate(returns, codes, weights, remap,       Parallel weighted reduction; returns result and row mask
                    groups, counts, valid, sums, minimum)
```

---

# 组合收益聚合 (portfolio)

概要
----
    `portfolio` 按现有分组标签聚合资产收益, 支持信号滞后, 向前窗口和可选权重.
    `group_return` 直接从因子输入生成分组编码并聚合, 不构建字符串标签表.
    两者都可通过 PortfolioResult 返回 count, valid_count, weight_sum 和 coverage.

模块结构
--------

```text
portfolio/
├── __init__.py      # PortfolioResult, 对齐, portfolio 和 group_return
└── _aggregate.py    # 并行加权分组聚合
```

公开接口
--------

    fillna=True 按整行将信号及权重延续到收益日历, 不填补原有行内的缺失值.
    分组 shift 默认为 1. fillna=True 时先扩展至收益日历再移位, 否则先按原始行移位.
    weight_shift 默认为 0, 在权重对齐收益日历后移位, 必须为非负整数. 它与 shift
    独立; weight_shift 为正时必须提供权重表.

    roll 对当前行及之后 roll-1 行取向前算术均值; 末尾不足完整窗口的行为 NaN.
    roll=1 保持收益不变.

    portfolio() 接收现有分组标签, 不创建分组. group_return() 使用 group_codes,
    并遵循相同规则: 字典 rule 的键选择因子并决定顺序; 分箱为右闭区间; 相同数值
    获得连续排名; order=True 时首因子独立排名, 后续因子在各父组内排名.
    资产列取所选因子列的交集并排序. 没有分配成员的日期不输出; 列按标签排序,
    字符串标签按字典序.

    权重为原始权重, 不做归一化或裁剪. NaN 权重跳过该成员, 零权重仍计为有效成员.
    count 在检查收益和权重前统计已分配成员, 包含缺失因子组 0. valid_count 要求
    收益和所需权重均非缺失. min_count 只遮蔽收益, 不影响统计量. coverage 为
    valid_count / count, 空组为 NaN.

    独立函数 portfolio() 默认 fillna=False; 访问器默认 True.
    group_return() 默认 rule=10, order=False, fillna=True. weight_shift 和
    min_count 必须是对应范围内的整数.

```text
# ../main.py
DataFrame.gen   portfolio(returns, weight, shift, roll,         聚合现有标签; 访问器 fillna=True
                    fillna, return_stats, weight_shift,
                    min_count)
                group_return(returns, rule, order, weight,      先分组再聚合; 默认 rule=10, order=False
                    shift, roll, fillna, return_stats,
                    weight_shift, min_count)

# __init__.py
portfolio       portfolio(df_obj, returns, weight, shift,       聚合现有标签; 独立函数 fillna=False
                    roll, fillna, return_stats, weight_shift,
                    min_count)
group_return    group_return(df, returns, rule, order, weight,  生成编码再聚合; 默认 rule=10, order=False
                    shift, roll, fillna, return_stats,
                    weight_shift, min_count)
PortfolioResult returns, count, valid_count, weight_sum         同轴输出表
                coverage                                        有效数 / 成员数; 空组为 NaN

# _aggregate.py
_aggregate      aggregate(returns, codes, weights, remap,       并行加权聚合; 返回收益和行掩码
                    groups, counts, valid, sums, minimum)
```

