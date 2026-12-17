# Generation & Grouping (gen)

[Event windows / 事件驱动窗口：`df.f.event()`](./event/event.md) — 按事件位置读取历史，支持自定义触发条件和带偏移的窗口统计。

## 分组与组合收益 / Group returns

```python
factors = pd.concat({'size': size, 'value': value}, axis=1)
rule = {'size': 2, 'value': [0, 0.3, 0.7, 1]}
labels = factors.gen.group(rule, order=True)
portfolio = labels.gen.portfolio(ret, weight=cap)
# Same result, without materializing the string panel:
portfolio = factors.gen.group_return(ret, rule=rule, order=True, weight=cap)
```

- [group](./group/__init__.py)：整数表示等分组数；显式边界从 0 到 1 严格递增。多因子按指定因子的股票列交集对齐，按规则键顺序分组。修正旧版 `value_counts()` 对相同计数重排导致的股票列错配。
- `order=False`（访问器默认）按每个因子的有效截面独立排名，任一因子缺失则最终标签缺失。`order=True` 在父组内排名；首因子缺失时排除，后续因子缺失时保留 `0` 组，剩余层也记 `0`。
- [portfolio](./portfolio/__init__.py)：`fillna=True` 先按收益日历延续整行信号再 `shift`；关闭时先按原始行移位。权重默认不移位，可通过 `weight_shift` 独立设置；`roll` 是未来窗口算术均值。`group_return` 使用相同参数和时点口径。

### 组合统计与权重时点

```python
result = factors.gen.group_return(
    ret, rule=rule, order=True, weight=cap, shift=1,
    weight_shift=1, min_count=20, return_stats=True,
)
# 等价入口：labels.gen.portfolio(ret, cap, weight_shift=1, min_count=20, return_stats=True)
```

两个入口默认只返回收益表。`return_stats=True` 返回同轴的 `PortfolioResult`：

- `count`：信号对齐和移位后、收益表股票池内的成员数，含条件分组的 `0` 组。
- `valid_count`：收益（使用 roll 后的值）和所需权重均非缺失的成员数。权重为 0 仍是非缺失观测。
- `coverage`：有效数 / 成员数，无成员时为 NaN。
- `weight_sum`：有效成员的原始权重之和；等权时等于有效数。
- `returns`：有效数小于 `min_count`（默认 1）时记 NaN，统计量不受门槛影响。

`weight_shift` 默认 0，仅在指定权重时使用正值。先按 `fillna` 规则对齐权重，再按收益表行数滞后，与分组的 `shift` 独立。已提前滞后的权重无需再次移动。

Summary
-------
    The `gen` submodule provides tools for cross-sectional grouping, ranking, 
    and portfolio construction. It is designed to handle factor binning and 
    portfolio return calculations with support for advanced features like 
    hysteresis (to reduce turnover) and rolling weighted averages.

    Accessed via the `.gen` accessor on a Pandas DataFrame.

Key Functions
-------------
    I   Grouping & Ranking
        -- `.gen.group()`: Ranks and bins data into groups based on quantiles 
            or specified boundaries. Supports sequential grouping.
        -- `.gen.cut()`: Selects assets based on rank with a hysteresis 
            mechanism (buffer zones) to stabilize portfolio membership.
        -- `.gen.d_cut()`: Dynamic top-N selection with a mandatory holding 
            period and buffer zone to reduce turnover.

    II  Portfolio Construction
        -- `.gen.weight()`: Applies asset weights with support for 
            normalization and forward-filling.
        -- `.gen.portfolio()`: Calculates aggregate returns for groups, 
            accounting for rebalancing lags and rolling return windows.
        -- `.gen.roll_weight()`: Computes rolling weighted averages, 
            correctly handling missing values in the window.

Examples
--------
    # Group a factor into 10 deciles
    groups = factor_df.gen.group(rule=np.linspace(0, 1, 11))

    # Calculate portfolio returns with a 1-day lag
    port_rets = groups.gen.portfolio(returns=asset_returns, shift=1)

---

# 生成与分组 (gen)

概要
----
    `gen` 子模块提供了用于横截面分组, 排名和投资组合构建的工具. 它旨在
    处理因子分箱和组合收益计算, 并支持迟滞机制 (以减少换手率) 和滚动
    加权平均等高级功能.

    通过 Pandas DataFrame 上的 `.gen` 访问器进行调用.

核心函数
--------
    I   分组与排名
        -- `.gen.group()`: 根据分位数或指定边界对数据进行排名和分箱. 
            支持顺序分组.
        -- `.gen.cut()`: 基于带有迟滞机制 (缓冲带) 的排名选择资产, 
            以稳定组合成员.
        -- `.gen.d_cut()`: 带强制持有期和缓冲区的动态 Top-N 选择, 
            以降低换手率.

    II  投资组合构建
        -- `.gen.weight()`: 应用资产权重, 支持归一化和前向填充.
        -- `.gen.portfolio()`: 计算各组的聚合收益, 考虑调仓滞后和
            滚动收益窗口.
        -- `.gen.roll_weight()`: 计算滚动加权平均值, 正确处理窗口中
            的缺失值.

示例
----
    # 将因子分为 10 组
    groups = factor_df.gen.group(rule=np.linspace(0, 1, 11))

    # 计算滞后 1 期的组合收益
    port_rets = groups.gen.portfolio(returns=asset_returns, shift=1)
