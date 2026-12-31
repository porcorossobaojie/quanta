# Quanta

[English](README.md) · [用户指南](docs/guide.zh-CN.md) · [API 索引](docs/api.md) · [技术架构](docs/architecture.zh-CN.md) · [多因子实战](docs/case-study.zh-CN.md) · [性能基准](docs/benchmarks.zh-CN.md)

[![PyPI](https://img.shields.io/pypi/v/python-quanta?label=python-quanta)](https://pypi.org/project/python-quanta/) ![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue) ![License](https://img.shields.io/badge/license-MIT-green)

## 1. Why Quanta

**Quanta 是基于 pandas 的 A 股因子研究框架。** 研究员可以直接用“交易日 × 股票”宽表，在全市场历史样本上批量构造因子、检验预测能力并进行分组回测。数据源和字段映射配置完成后，研究代码只需指定金融字段，无需为每个因子重复编写 SQL、拼接数据表或逐只股票循环计算。

**数据维护与因子研究相互独立。** 配置好数据更新任务后，研究员只需定义股票池、因子公式和收益评价窗口，无需在每个研究脚本中处理数据下载与入库、财报公告日到交易日的映射，或按指定滞后期手动对齐信号与收益。

## 2. 核心研究场景

### 2.1 数据维护、股票池与时点对齐

| 量化研究场景 | 对应模块与接口 | Quanta 负责的处理 |
| --- | --- | --- |
| 每日更新全市场行情，检查数据缺口 | `data.daily()`、`data.check()`、`libs.db` | 同步聚宽数据至本地数据库，检查符合条件但整行字段缺失的记录 |
| 动态股票池与白名单对齐 | `.f.index_members()`、`.f.filtered()` | 按交易日和证券代码将历史指数成分白名单对齐至因子面板，叠加上市时长、ST 和可交易状态约束，统一多因子研究的样本范围 |
| 财报数据清洗与时点还原（PIT） | `flow.astock.finance()` | 区分报告期、公告日与生效交易日；将年内累计流量还原为单季值，按指定规则处理缺季、迟报与财报更正，避免后续披露改写历史样本 |

### 2.2 因子构造、中性化与风险暴露

| 量化研究场景 | 对应模块与接口 | Quanta 负责的处理 |
| --- | --- | --- |
| 全市场因子构造与预处理 | `flow.astock()`、`.rollings()`、`.stats.standard()` | 基于行情与财务面板批量构造动量、波动率和盈利质量等因子，沿时间轴计算滚动特征，按交易日进行截面标准化 |
| 行业与风格中性化 | `.stats.neutral()` | 以行业哑变量、对数市值等为解释变量，逐日进行多元截面回归，以残差作为剔除指定线性风险暴露后的因子得分 |
| Barra 风格因子暴露分析 | `faclib.barra`、`.f.expose()` | 以规模、市场 Beta、账面市值比等风格因子为解释变量，估计选股因子的逐日截面暴露系数，比较中性化前后的风格偏移 |

### 2.3 因子检验与组合回测

| 量化研究场景 | 对应模块与接口 | Quanta 负责的处理 |
| --- | --- | --- |
| 检验因子对次日收益的预测能力 | `.f.ic(shift=1)`、`.f.ir()` | 按指定滞后期匹配信号与收益，计算每日截面相关性及其稳定性指标 |
| 对比等权与市值加权的十分组组合 | `.gen.group()`、`.gen.portfolio()`、`.analysis.maxdown()` | 复用每日组别，按权重聚合收益，统计有效样本覆盖率并计算最大回撤 |

## 3. 与 pandas、Qlib 的比较

### 3.1 计算效率

在大规模面板上，Quanta 将截面分组和回归等重复计算交给专用数值内核。下表比较相同输入及输出口径下的预热耗时。

| 任务 | 样本规模 | 参考实现 | 参考耗时 | Quanta | 加速比 |
| --- | --- | --- | ---: | ---: | ---: |
| 60 日滚动线性回归 | 3,000 日 × 1,000 只 | pandas 滚动协方差与方差 | 1,436.31 ms | 68.44 ms | **20.99×** |
| 十因子截面中性化 | 1,500 日 × 5,500 只 | NumPy 逐日最小二乘 | 1,651.23 ms | 250.24 ms | **6.60×** |
| 每日十等分组 | 3,000 日 × 5,500 只 | pandas 排名 + NumPy 分组 | 2,092.59 ms | 386.62 ms | **5.41×** |

数据来自 Quanta 0.9.0 的历史测试，使用 i5-13600KF、4 个 Numba 线程，取预热后 5 次运行的中位数。倍率仅适用于表中任务，不代表端到端回测或相对 Qlib 的加速比。已有组号时，NumPy 参考实现的收益聚合更快。[完整七项基准、首次编译开销与复现方法](docs/benchmarks.zh-CN.md)

### 3.2 量化研究工作流

以已有因子得分和日收益两张宽表为例，三种实现的区别主要在于输入形式和研究者需要自行处理的步骤。

| 工具 | 从因子得分到分组收益 |
| --- | --- |
| pandas | 保留宽表，自行定义排名、分组边界、信号滞后、权重归一化及缺失值规则。 |
| [Qlib 分组报告](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/report/analysis_model/analysis_model_performance.py#L293-L320) | 将预测分数与前瞻收益整理为按证券和日期索引的 `score`、`label` 两列，接入模型评价报告。 |
| **Quanta** | 直接调用 `score.gen.group_return(returns, rule=10, shift=1)`。若需核查持仓，可先用 `.gen.group()` 保留每日组号，再用 `.gen.portfolio()` 计算收益及覆盖率。 |

Quanta 将股票池、信号滞后、分组和权重作为显式研究参数。已有 Qlib 模型时，可[直接接入预测分数](docs/guide.zh-CN.md#zh-scores)，保留原有训练流程。跨框架比较结果时，应统一[分组余数处理](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/report/analysis_model/analysis_model_performance.py#L21-L55)和收益日期口径。

## 4. 示例：20 日动量因子的次日收益检验

### 4.1 运行环境与数据准备

安装 `python -m pip install python-quanta`，并[配置本地 A 股行情及股票状态数据](docs/guide.zh-CN.md#zh-config)。没有本地数据库时，可在仓库根目录运行 `python examples/quickstart.py`，使用[模拟数据](examples/quickstart.py)验证分组和收益对齐。

#### 可选: 设置访问器默认参数

`qt` 和 `pd.f` 共用进程内设置. 以下示例记录默认分组数, 临时修改它, 再恢复默认值.

```python
import quanta as qt

rule = qt.get_options('gen.rule', default=True)
qt.set_options({'gen.rule': 5})
qt.set_options({'returns.shift': 2})
assert qt.get_options('gen.rule') == 5
assert qt.get_options('gen.rule', default=True) == rule
qt.reset_options()
assert qt.get_options('gen.rule') == rule
```

| 接口 | 行为 |
| --- | --- |
| `qt.get_options(key=None, *, default=False)` | 省略键返回独立字典. `default=True` 读取上次合并的 YAML 默认值. 未知键抛出 `KeyError`. |
| `qt.set_options(values)` | 只更新传入的键. 空字典不做更改. 任一项无效则整次更新不生效. |
| `qt.reset_options()` | 清除运行时覆盖项, 不读取磁盘. |
| `qt.reload_options(path=None)` | 重新读取模板和项目配置. 可指定文件替代本次项目配置. 成功时清除覆盖项, 失败时保留原状态. |

`pd.f.options` 和 `pd.f.default_options` 分别是当前值和默认值的只读快照. `pd.f` 也提供 `set_options()`, `reset_options()` 和 `reload_options()`. 优先级从高到低为: 显式位置或关键字参数 (包括 `None`) > 运行时覆盖 > 项目配置 > 包内模板.

- `gen.rule` 设置默认分组数, 适用于 `.gen.group()`, `.gen.group_return()` 和 `.f.port()`; 自定义分组边界仍在调用时传入.
- `returns.shift` 和 `returns.fillna` 同时影响 IC, IR 和分组收益. `flow.test.shift` 单独控制 `.f.test()` 的执行滞后. 设置正的 `returns.weight_shift` 时, 组合计算需要提供权重.
- 仅已接入的访问器读取这些默认值, 不改变独立数值函数的默认值. 完整参数及约束见 [options.yaml](src/quanta/config/options.yaml).

Quanta 导入时读取项目 `.env/options.yaml`. 只需填写要覆盖的值. 编辑后调用 `qt.reload_options()` 使更改生效:

```yaml
gen:
    rule: 5
returns:
    shift: 2
stats:
    neutral:
        l2: 0
flow:
    listing: {limit: 126}
    not_st: {value: 1}
    filtered: {tradestatus: true}
    tradestatus: {periods: 126, min_periods: null}
    ir: {periods: 126}
    test: {shift: 1, cost: 0.001}
    chain: {cash: 10000, trade_cost: true}
    cap: {trade_cost: 0.00075}
    finance:
        drop_zero: true
        missing_policy: strict
mins:
    window: 5
    table: eodprices
    calendar: trade_days
    n: 1
```

`flow.listing.limit`, `flow.not_st.value` 由底层筛选函数和 `df.f` 共用. `flow.not_st.value` 默认为 1, 保留状态值小于阈值的股票. 设为 `None` (YAML 写 `null`) 关闭 ST 过滤, `0` 不是关闭. 单次调用可传 `.f.filtered(drop_st=None)` 跳过筛选, 或传 `drop_st=2` 显式指定阈值. 旧配置请删除 `flow.filtered.not_st`; 若原为 `false`, 将 `flow.not_st.value` 改为 `null`.

**交易状态过滤**: A 股的 `tradestatus()`, `filtered()`, IC, IR 和未传 `ret` 的 `port()` 默认要求当日可交易, 且最近 126 个交易日内至少 64 天可交易. `.f.filtered(periods=None)` 可单独只查当日. `flow.ir.periods` 仅控制 IR 计算. 显式提供 `ret` 的 `port()` 仍跳过自动过滤.

**旧配置迁移** (导入前完成):

- 单项查询 `get_option(key)` 改为 `get_options(key)`. 原 `get_default_options(key)` 改为 `get_options(key, default=True)`. 省略键可获取完整副本; 未知键抛出 `KeyError`.
- 原先用 `set_options({})` 清空覆盖项的代码改用 `reset_options()`; 若每次实验都需从默认值开始, 先重置再设置. `get_recommend_options()` / `pd.f.recommend_options` 改为 `get_options(default=True)` / `pd.f.default_options`.
- YAML 使用上面的嵌套结构, 不接受点号键. 移除 `_pandas` 外层, 将 `_flow`, `_mins` 改为 `flow`, `mins`, 原 `_pandas.f` 下的回测参数移至 `flow`.
- Python 参数名使用点号路径. `test.*`, `chain.*`, `cap.*` 加 `flow.` 前缀; `filter.listing_limit`, `filter.drop_st`, `filter.tradestatus` 分别改为 `flow.listing.limit`, `flow.not_st.value`, `flow.filtered.tradestatus`. 旧键不再接受.

`flow.cap.trade_cost` 是持仓费率, `flow.chain.trade_cost` 是开关, `flow.test.cost` 是快速回测费率. 已创建的 Chain 保留自己的参数. 旧 `flow.yaml` 的 `cap.recommend_settings` 下六个标量应迁至 `options.yaml` 的 `flow.cap`, 价格映射放在 `flow.yaml` 的 `cap.price_mapping`.

`flow.finance.drop_zero` 和 `flow.finance.missing_policy` 仅影响省略对应参数的 `.finance()` 调用 (包括因子库内部调用). `mins.window`, `mins.table` 是分钟读取默认值; `mins.n` 和 `mins.calendar` 用于 `.shift()`, 平移沿用最近窗口. 按起止日期读取时仍需显式指定 `window=None`.

### 4.2 因子构造与次日收益检验

```python
from quanta import flow

# 全市场复权收盘价 → 20 日动量 → 股票池过滤与截面标准化
close = flow.astock('close_adj').loc['2023':'2024']
momentum = close.pct_change(20, fill_method=None)
score = momentum.f.filtered().stats.standard(axis=1)

# 用 t 日得分检验 t+1 日收益，按收益实现日对齐
ic = score.f.ic(shift=1).dropna()
deciles = score.f.port(rule=10, shift=1).reindex(ic.index)

print('Mean IC:', round(ic.mean(), 4))
print('Daily return by decile (bp):', (deciles.mean() * 10_000).round(2))
```

### 4.3 样本结果与解释

[指南记录的 463 个有效收益日](docs/guide.zh-CN.md#zh-momentum)中，日均 IC 为 **−0.0213**。最低动量组和最高动量组的日均收益分别为 **3.64** 和 **−13.23** 个基点。中间组收益并未单调下降，负向关系主要集中在最高动量组。上述结果为等权、费前分组收益，不包含成交约束。

[继续阅读：从五个因子到目标持仓](docs/case-study.zh-CN.md)
