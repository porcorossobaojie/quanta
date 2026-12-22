# 从五个因子到 A 股每日目标组合

[English](case-study.md) · [首页](../README.md) · [用户指南](guide.zh-CN.md) · [完整代码](../examples/multi_factor/main.py)

**因子能区分股票强弱，最高分组却仍然亏损，可能吗？** 本例中最高组日均比最低组多赚 3.83 个基点，但累计仍亏损 4.57%。下面从数据准备开始复现这个结果，检查因子暴露，再把最后一期排名转换成目标权重。文中结果全部来自模拟，不代表真实 A 股表现。

## 1. 选择数据来源

安装[项目依赖](../pyproject.toml)后，在仓库根目录运行：

```bash
python examples/multi_factor/main.py --mode synthetic --seed 42 --output artifacts/case
```

[模拟器](../examples/multi_factor/panels.py)生成 504 个工作日、300 只虚拟股票，包含共同市场波动、弱短期反转、随机股票池剔除和延迟披露的季报。工作日不是交易所日历。无需私有代码、账户或已有数据库。脚本用临时 DuckDB 配置注册 Quanta 的 pandas 访问器。临时空库可能提示可选模块缺少 `aindexeodprices`，不影响本例。首次运行包含 JIT 编译。

**已有本地数据时**，显式指定 DuckDB 文件。省略 `--output` 只打印研究结果：

```bash
python examples/multi_factor/main.py --mode local --database D:/data/Locals.duckdb --start 2023-01-01 --end 2024-12-31
```

脚本以 `read_only=True` 打开源库，不同步数据、不加载券商账户、不写委托。指定 `--output` 时仅输出下文列出的研究文件，建议每次使用独立目录。`jq_data` 下需要三张表：

| 表 | 字段 |
|---|---|
| `astockeodprices` | `trade_dt`, `astock_code`, `close_adj`, `avgprice_adj`, `volume` |
| `astockeodderivativeindicator` | `trade_dt`, `astock_code`, `val_mv` |
| `astockbalancesheet` | `id_key`, `astock_code`, `ann_dt`, `report_period`, `total_assets`, `total_liability` |

两张日表按日期和代码内连接，每只股票每天应只有一条记录。请先检查是否缺少整个交易日，否则滞后一行不一定是下一交易日。起止日期均包含在内，至少准备 63 个交易日和 30 只数据完整的股票，前期数据用于窗口预热。

## 2. 在同一股票池构建五个因子

宽表以交易日为行、证券代码为列。本地模式要求当日成交量和市值为正、五个信号均有效。有效股票不足 30 只的日期不打分。这里没有完整模拟 ST、上市天数或涨跌停限制。

| 因子 | 高分代表 | 在 t 日收盘后计算 |
|---|---|---|
| Momentum 动量 | 前期走势强 | t−5 日收盘价 / t−60 日收盘价 − 1 |
| Reversal 反转 | 近期跌幅大 | 五日收益率取负 |
| Low risk 低波动 | 波动较小 | 近 20 日日收益标准差取负 |
| Quality 财务质量 | 杠杆较低 | 1 − 总负债 / 总资产 |
| Intraday 日内偏离 | 收盘相对均价弱 | 1 − 复权收盘价 / 复权成交均价 |

日内因子用日表 VWAP 近似，不依赖分钟库。`quality_asof` 只处理存量指标：公告日之后首个交易日起可见，晚到的旧报告不能覆盖新报告，同报告期修订只影响后续日期。距报告期末超过 180 个自然日后失效。累计利润等流量指标需要额外的季度差分，参见[财务 PIT 指南](guide.zh-CN.md#zh-pit)。

## 3. 等权合成并消除线性市值暴露

[research()](../examples/multi_factor/main.py) 先在每日截面内标准化五个因子，等权平均后做 10 日平滑，至少需要两个有效观测。再次应用当日股票池，再将结果对市值对数做带截距回归，取残差作为最终得分。

```python
factors = {k: v.where(universe).stats.standard(axis=1) for k, v in raw.items()}
before = (sum(factors.values()) / len(factors)).rolling(10, min_periods=2).mean().where(universe)
score = before.stats.neutral(size=size, l2=0).resid
```

![股票池规模、分组收益覆盖率、因子相关性和市值暴露](images/case_diagnostics.png)

反转和日内偏离的日均截面相关系数约为 **0.43**，等权不意味着五个信号相互独立。本次运行中，残差与市值对数的每日相关系数绝对值均低于 `1e-12`。但重新排序和分组后，实际持仓未必仍然市值中性。

## 4. 用次日收益检验信号

```python
ret = p.close.pct_change(fill_method=None)
labels = score.gen.group(rule=10)
stats = labels.gen.portfolio(ret, shift=1, fillna=False, return_stats=True)
ic = score.shift(1).corrwith(ret, axis=1)
```

组合接口内部移动分组标签，Pearson IC 则显式移动得分，两者都只滞后一次。t 日得分对应截至 t+1 日的收盘到收盘收益。脚本仅保留十组都有收益的日期，并用 pandas 独立计算昨日最高组成员的当日平均收益，核对第十组结果。组内有多少成员实际具备收益数据，可查看 `coverage`。

![每日和累计 IC、十分组收益、最高分组累计收益与回撤](images/case_performance.png)

| 固定种子 42，2023-03-29 至 2024-12-05 | 结果 |
|---|---:|
| 有效收益日 | 442 |
| 合成因子平均 IC | 0.006699 |
| 最低组 / 最高组日均收益 | −4.62 / −0.79 基点 |
| 最高组费前累计收益 | −4.57% |
| 最高组最大回撤 | −18.84% |

日内偏离的平均 IC 最高（0.058015）。模拟器有意加入了短期反转，平滑可能削弱这种短期效应。可更换 `--seed` 比较结论是否稳定。累计 IC 是相关系数之和，不是净值。这里未模拟手续费、滑点、成交以及交易约束，收盘后生成信号也不等于可以按当日收盘价成交。

## 5. 查看最新目标权重

`--output` 输出七份 CSV：`case_universe`、`case_coverage`、`case_correlation`、`case_exposure`、`case_ic`、`case_returns`、`case_signal`，以及[两张 PNG 图表](../examples/multi_factor/plots.py)。收益以小数表示。生成最新目标不需要下一日收益。

```python
import pandas as pd
signal = pd.read_csv('artifacts/case/case_signal.csv', index_col=0)
assert abs(signal.target.sum() - 1) < 1e-10
print(signal.nlargest(5, 'delta'))
```

`target` 是最新最高分组的等权目标，`delta` 是相对上一次有效目标的变化，不是与实际持仓的差额。目标为零且变化为负的股票表示从组合中剔除。文件只含研究权重，不含股数或券商指令。
