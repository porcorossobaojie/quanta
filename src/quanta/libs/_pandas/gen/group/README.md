# Grouping and Ranking (group)

Summary
-------
    `group` assigns cross-sectional factor bins by date. It accepts one factor or
    aligned multi-factor columns, integer bin counts or explicit percentile edges,
    and independent or conditional ordering. DataFrame.gen.group() returns labels
    directly; group_codes() returns a GroupResult.

Module Structure
----------------

```text
group/
├── __init__.py      # GroupResult, bin rules, group_codes and group
└── _rank.py         # Parallel cross-sectional ranking kernels
```

Public API
----------

    rule may be a positive int (evenly spaced edges), an explicit strictly
    increasing 1-D array from 0 to 1, or a dict on multi-factor columns. Bins are
    right-closed: a percentile equal to an edge stays in that bin. Equal values
    receive separate sequential ranks (not averaged ranks), so a boundary can split
    equal values. A dict selects factors and their order; otherwise all factor
    columns use first-appearance order.

    order=True ranks the first factor independently and later factors within each
    parent. A missing first factor excludes the asset. A missing later factor
    assigns digit 0 and stops ranking remaining factors, e.g. 1_0_0. order=False
    ranks every factor independently; any missing factor excludes the asset. order
    has no effect for a single factor.

    The accessor defaults to ten equal bins and order=False; standalone group()
    defaults to order=True and rule is required. Asset columns are the sorted
    intersection across selected factors. Single-factor labels are floats;
    multi-factor labels are underscore-separated strings; excluded positions are
    NaN. GroupResult codes encodes -1 for exclusion and digit 0 for a missing
    conditional bin; frame() creates the labeled table on demand.

```text
# ../main.py
DataFrame.gen  group(rule, order)                             Accessor; ten bins and order=False by default

# __init__.py
group          group(df, rule, order)                         Standalone grouping; order=True by default
               group_codes(df, rule, order)                   Return packed GroupResult codes
               GroupResult(codes, index, columns, radices,    Packed codes and metadata
                   multi)
GroupResult    labels(unique)                                 Decode distinct packed codes
               frame()                                        Build labeled DataFrame; -1 becomes NaN

# _rank.py
_rank          rank_into(values, codes, edges, conditional,   In-place per-date rank digit kernel
                   previous_radix, parent_count)
```

---

# 分组与排名 (group)

概要
----
    `group` 按日期为因子截面分配组号. 它支持单因子或对齐的多因子列,
    整数分组数或显式百分位边界, 以及独立或条件排序.
    DataFrame.gen.group() 直接返回标签; group_codes() 返回 GroupResult.

模块结构
--------

```text
group/
├── __init__.py      # GroupResult, 分箱规则, group_codes 和 group
└── _rank.py         # 并行截面排名内核
```

公开接口
--------

    rule 可为正整数组数 (等距边界), 从 0 到 1 的严格递增一维数组, 或多因子列的
    规则字典. 分箱为右闭区间: 百分位等于边界时留在该组. 相同数值获得各自连续排名
    而非平均排名, 因此边界可能拆分并列值. 字典键选择因子并决定顺序; 否则所有因子列
    按首次出现顺序处理.

    order=True 时首因子独立排名, 后续因子在各父组内排名. 首因子缺失排除资产;
    后续因子缺失赋予 0 位并停止后续排名, 如 1_0_0. order=False 时每个因子独立
    排名; 任一因子缺失排除资产. 单因子时 order 不起作用.

    访问器默认十等分且 order=False; 独立函数 group() 默认 order=True, rule 必填.
    资产列为所选因子列的交集并按升序排列. 单因子标签为浮点数; 多因子标签为下划线
    连接的字符串; 排除位置为 NaN. GroupResult 的编码用 -1 表示排除, 0 位表示条件
    分组缺失; frame() 按需生成标签表.

```text
# ../main.py
DataFrame.gen  group(rule, order)                             访问器; 默认十等分且 order=False

# __init__.py
group          group(df, rule, order)                         独立分组; 默认 order=True
               group_codes(df, rule, order)                   返回组合编码 GroupResult
               GroupResult(codes, index, columns, radices,    组合编码与元数据
                   multi)
GroupResult    labels(unique)                                 解码去重后的组合编码
               frame()                                        构建标签表; -1 变为 NaN

# _rank.py
_rank          rank_into(values, codes, edges, conditional,   逐日原地写入排名位的内核
                   previous_radix, parent_count)
```

