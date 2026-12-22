<a id="zh"></a>

# quanta 使用指南

[English](guide.md) · [简体中文](guide.zh-CN.md) · [首页](../README.zh-CN.md) · [设计架构](architecture.zh-CN.md) · [实战案例](case-study.zh-CN.md) · [接口索引](api.md)

首次使用请按 **安装 → 环境配置 → 数据维护 → 数据读取 → DataFrame 分析** 的顺序操作。已有本地库可跳过第 3 节；仅使用 pandas 宽表可从 [2.1 最小配置](#zh-quick) 直接进入 [5.1 模拟面板](#zh-sample)。

[1. 安装与验证](#zh-install) · [2. 环境配置](#zh-config) · [3. 数据维护与更新](#zh-store) · [4. 数据读取接口：EOD、PIT 与 Minute](#zh-readers) · [5. DataFrame 访问器与量化研究场景](#zh-features) · [6. 综合案例：因子检验与组合回测](#zh-why) · [7. 策略验证与调仓信号](#zh-trade) · [8. 接口索引与复现](#zh-reference)

<a id="zh-start"></a>

<a id="zh-install"></a>

## 1. 安装与验证

使用 Python 3.11 及以上版本的独立环境，以下安装方式二选一。

```bash
pip install python-quanta

# 或者直接对着仓库开发
git clone https://github.com/porcorossobaojie/quanta.git
cd quanta
pip install -e .
```

在源码仓库根目录执行 `python examples/quickstart.py`。脚本使用临时 DuckDB 配置，验证十分组、次日收益对齐和滚动回归。预期为 **231 个收益日 × 10 组**。在自己的 Notebook 中首次导入前，按第 2 节选择配置。

<a id="zh-config"></a>

## 2. 环境配置

```text
project/
└── .env/
    ├── account.yaml    # 聚宽账户凭据      (可选)
    ├── libs.yaml       # 数据库与存储引擎  (必填)
    └── trade.yaml      # 券商 / 策略账户   (可选)
```

配置有两条互斥的起步路径：仅使用已有 DataFrame 时采用 2.1；接入本地行情时采用 2.2。引擎在导入阶段确定，更换配置后需重启解释器。

<a id="zh-quick"></a>

### 2.1 仅使用 pandas 面板：最小配置

无需下载行情或注册聚宽账号. 当前版本在导入时选择数据库引擎. 在空工作目录中创建下方的 `.env/libs.yaml`, 再从该目录运行 Python. 已有可用配置时请跳过这一步.

```yaml
# .env/libs.yaml
db:
  recommend_settings: DuckDB
  DuckDB:
    recommend_settings:
      path: "."
      database: Sandbox
      schema: jq_data
      parquet: minute_freq
```

> 空库缺少 `aindexeodprices` 等行情表时, 可能出现 `optional imports partially failed` 提示. 上面的 pandas 示例仍可运行. 导入时可能在本地创建 DuckDB 文件和分钟数据目录.

在仓库根目录执行 `python examples/quickstart.py`（[源码](../examples/quickstart.py)）。

配置完成后直接进入 [5.1 模拟面板](#zh-sample)，跳过数据同步与行情读取。

<a id="zh-local"></a>

### 2.2 本地行情库与聚宽账户

在项目根目录建 `.env/` —— `.env/` 会从当前目录逐级向上查找, 因此 notebook, 脚本与子包
共用同一份配置:

```yaml
# .env/account.yaml
joinquant:
    username: 'your_user_name'
    password: 'your_password'
```

```yaml
# .env/libs.yaml
db:
    recommend_settings: DuckDB            # 推荐使用的存储引擎
    DuckDB:
        recommend_settings:
            path: 'E:/ProgramData/DuckDB' # 本地数据库存放路径
            database: Locals              # 数据库文件名
            schema: jq_data               # Schema 名称
            parquet: minute_freq          # 分钟频 parquet 文件存放子目录
```

底层数据库抽象详见 [数据库抽象层](../src/quanta/libs/db/README.md); 所有配置字段详见
[配置定义详解](../src/quanta/config/README.md).

<a id="zh-account"></a>

### 2.3 可选：策略账户与结算目录

仅在需要本地结算或委托文件时配置以下字段。先使用独立测试目录。

```yaml
# .env/trade.yaml
system:
    path: 'd:/strategys'                 # 策略文件根目录
    order: order
    settle: settle
strategy_001:
    YOUR_ID:
        name: YOUR_ID
        pipeline: tonghua                # 经纪商流水线名称
        broker: guotai                   # 经纪商名称 (如 guotai, pingan)
        init_assets: 1_000_000
        strategy: strategy_001
        portfolio_count: 40
        portfolio_range: 250
        status: running
```

<a id="zh-store"></a>

## 3. 数据维护与更新

将同步任务与研究脚本分开运行。数据源、字段和更新频率由数据维护任务统一管理；研究脚本只读取已入库的数据。每次研究仍需核对数据截止日和样本覆盖率。

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `quanta.data` | `daily()` | 同步日频行情、财报与基础资料 |
| `quanta.data` | `minute()` | 单独更新分钟分区 |
| `quanta.data` | `check(tables, start_date, limit)` | 检查符合条件但字段全部缺失的记录 |

<a id="zh-sync"></a>

### 3.1 日频、分钟数据更新

已有本地库可跳过同步。同步会登录聚宽、消耗额度并写入数据，请按需执行。凭据不要提交到版本库。如果空库使 `quanta.data` 未加载，请显式导入 `quanta.data` 并检查首个缺失依赖。

```python
import quanta.data

quanta.data.daily()
# quanta.data.minute()
```

将 `daily()` 放入独立的更新任务；使用分钟研究时再单独启用 `minute()`。两者均是显式调用，导入 `quanta` 不会定时刷新数据。首次同步完成后重启研究进程，以重新加载交易日历。

<a id="zh-check"></a>

### 3.2 数据完整性与更新验收

```python
import quanta.data

missing = quanta.data.check()
print(missing)
```

`minute()` 单独更新分钟分区. `daily()` 同步日频数据: 交易数据 (股票 / 指数 / ETF), 财务报表与基金份额, 参考数据
(指数权重, 申万行业树, 概念, 上市状态), 股东与公司事件 (港股持仓, 融资融券, 质押, 解禁).
`check()` 检查满足条件但数据列全空的本地行; `quanta.duckui.launch_ui()` 在 `duckdb.exe`
与数据库文件存在时打开配置的本地 DuckDB UI.

<p align="center"><img src="images/data_inventory.png" alt="53 张表, 一个 schema" width="100%"></p>

`check()` 不检查每个字段的局部缺失。还需核对最新交易日、证券覆盖率和关键字段缺失比例。下节给出只读检查代码。

<a id="zh-readers"></a>

## 4. 数据读取接口：EOD、PIT 与 Minute

| 数据口径 | 常用入口 | 输出与时间基准 |
| --- | --- | --- |
| [EOD](#zh-eod) | `flow.astock()` | 交易日 × 证券面板 |
| [PIT](#zh-pit) | `flow.astock.finance()` | 按公告生效日维护的财报事件窗口 |
| [Minute](#zh-minutes) | `mins.astock()` | 指定交易日范围内的分钟记录 |

<a id="zh-eod"></a>

### 4.1 EOD：日频行情与跨表取数

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `flow.astock` | `help(col)` | 按关键字检索字段 |
| `flow` | `astock(columns, end=...)` | 读取单字段日频宽表或跨表多字段面板 |

```python
from quanta import flow

print(flow.astock.help('close'))
prices_all = flow.astock('close_adj')
print(prices_all.index.max(), prices_all.count(axis=1).tail())
print(prices_all.isna().mean(axis=1).tail())
close = prices_all.loc['2023':'2024']
panel = flow.astock(['close_adj', 'roe'])
print(panel.columns.names)
```

单字段 `close_adj` 返回复权收盘价宽表。跨表查询保留表、字段、证券代码三个列层级；先检查列标签再选取字段。`.loc` 在读取后切片，并不限制底层查询的数据量。

<a id="zh-pit"></a>

### 4.2 PIT：财报清洗、时点还原与季度差分

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `flow.astock` | `finance(column, quarter_adj, quarter_diff, periods, missing_policy)` | 按公告生效日生成财报窗口 |
| `events` | `lag(n=0) / diff(n=1) / pct_change(n=1)` | 读取相对季度、差分或变化率 |
| `events` | `sum(count) / mean(count) / std(count)` | 在窗口内按有效观测聚合 |
| `events` | `to_frame()` | 展开为日期和相对期间的多级索引 |

报告期决定数据归属，公告日决定信息何时公开。Quanta 从公告日后的首个交易日起使用该信息。同一报告期发生修订时，修订生效前的历史值保持不变。

资产负债表存量通常保留原值（`quarter_adj=False`）。年内累计利润可用 `quarter_adj=3` 指定一季度为年内首期，后续季度减去同年上季累计值。`drop_zero=True` 默认先将零值视为缺失；若零值具有经济含义，应显式设置 `drop_zero=False`。

```python
from quanta import flow

profit = flow.astock.finance(
    'income-net_profit', quarter_adj=3, quarter_diff=1,
    periods=4, missing_policy='strict',
)
latest = profit.lag(0)
print(latest.loc['2024-08-20':'2024-08-26'].shape)
```

四个自然季度中，缺季仍占一个位置。`lag(0)` 可能为空，不会自动回退到上一个非空季度。`finance(shift=...)` 调整季度过期边界，不改变公告生效日。

<a id="zh-revisions"></a>

#### 4.2.1 迟报、缺季与历史修订

独立练习：在仓库根目录运行 `python examples/financial_pit.py`。[脚本](../examples/financial_pit.py)用临时日历和三条模拟公告，验证半年累计利润为 200 时，一季度利润由 80 更正为 90，二季度单季利润在更正生效后由 120 变为 110。`to_frame()` 展开后，行索引为日期和相对季度；用 `.unstack('period')` 将各季度并排查看。空配置可能出现可选模块初始化警告，不影响这个练习。

假设一季度净利润为 100 万元, 8 月 20 日披露上半年累计净利润 230 万元. 虽然二季度在 6 月 30 日结束, 单季利润 **130 万元** 要到 8 月 21 日才能用于信号. 8 月 23 日周五, 公司将半年累计值更正为 250 万元. 周五选股仍用 **130 万元**, 下周一 8 月 26 日才用 **150 万元**.

<p align="center"><img src="images/pit_timeline_zh.png" alt="二季度单季利润在 8 月 20 日尚不可见, 21 至 23 日为 130 万元, 26 日为 150 万元" width="100%"></p>

**一季报缺失时的处理：** 8 月 21 日, `strict` 返回 `NaN`; `cumulative` 保留 230, 它是半年累计值, 不能当作单季利润. `legacy` 按已披露记录回溯, 本例找不到前一条记录, 也返回 230. 回放仅能重建数据源保留的历史版本. [财报回放实现](../src/quanta/libs/_flow/docs/tech.md)

<a id="zh-minutes"></a>

### 4.3 Minute：分钟窗口与交易日平移

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `mins` | `astock(end, window, start, table)` | 按结束日和窗口长度或起止日期读取分钟记录 |
| `mins.astock` | `shift(n, calendar, table)` | 沿日历移动窗口并重新读取 |

分钟分区就绪后，可指定 `window` 或显式起点（此时 `window=None`）。先读取一个窗口，再移动当前窗口。

```python
from quanta import mins

bars = mins.astock(end="2024-08-23", window=1)
print(bars.shape)
```

```python
previous = mins.astock.shift(n=-1)
interval = mins.astock(start='2024-08-19', end='2024-08-23', window=None)
print(previous.shape, interval.shape)
```

`shift(-1)` 从上次窗口的结束日向前移动一个交易日，重新读取分钟数据；它不是将已读数据向前移动一行。显式给出 `start` 时必须设置 `window=None`。

<a id="zh-features"></a>

## 5. DataFrame 访问器与量化研究场景

下表及各小节列出常用接口和主要参数，不表示所有参数都必须传入。完整签名与默认值见 [API 索引](api.md#api-2)。示例中 `df`、`s` 和 `pd` 分别代表 DataFrame、Series 和 pandas。

<a id="zh-accessors"></a>

| 入口 | 用途 | 常用接口 |
| --- | --- | --- |
| [`.gen`](../src/quanta/libs/_pandas/gen/docs/api.md) | 分组与选股 | `group`, `group_return`, `portfolio`, `cut`, `d_cut`, `peaks` |
| [`.stats`](../src/quanta/libs/_pandas/stats/docs/api.md) | 回归与中性化 | `standard`, `z`, `OLS`, `neutral`, `expose` |
| [`.rollings`](../src/quanta/libs/_pandas/rollings/docs/api.md) | 窗口统计 | `max`, `min`, `ts_rank` |
| [`.analysis`](../src/quanta/libs/_pandas/analysis/docs/api.md) | 绩效指标 | `sharpe`, `maxdown`, `effective` |
| [`.tools`](../src/quanta/libs/_pandas/tools/docs/api.md) | 数组变换 | `log`, `shift`, `fillna`, `array_roll` |
| [`.db`](../src/quanta/libs/db/docs/api.md) | 面板写入 | `write`, `write_parquet` |
| [`.f`](../src/quanta/libs/_flow/docs/api.md) | 股票池与因子研究 | `filtered`, `ic`, `port`, `test`, `chain` |

[完整 API 索引](api.md) · [模块依赖与扩展指南](architecture.zh-CN.md)

标注“模拟”的代码可沿用 5.1 的输入；“本地”示例需要第 4 节的数据。`df` 代表普通 pandas DataFrame。

<a id="zh-sample"></a>

### 5.1 模拟面板与接口约定

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.stats` | `standard(axis=1)` | 按交易日做截面标准化 |
| `DataFrame.gen` | `group(rule, order)` | 将得分转换为组号 |
| `DataFrame.gen` | `portfolio(returns, shift=1)` | 匹配下一交易日收益 |
| `DataFrame.analysis` | `sharpe(periods=252)` | 计算各组夏普比率 |

**示例：从模拟价格计算动量分组收益**

```python
import numpy as np
import pandas as pd
import quanta

rng = np.random.default_rng(42)
prices = pd.DataFrame(
    rng.normal(0, 0.02, (252, 100)),
    index=pd.bdate_range("2025-01-01", periods=252),
).add(1).cumprod()

returns = prices.pct_change(fill_method=None)
momentum = prices.pct_change(20, fill_method=None)
factor = momentum.stats.standard(axis=1)
groups = factor.gen.group(rule=10)
portfolio = groups.gen.portfolio(returns, shift=1)
print(portfolio.shape)
print(portfolio.analysis.sharpe(periods=252).round(2))
```

输出为 `(231, 10)` 和每组的夏普比率. 252 行数据扣除 20 行动量窗口和 1 行信号滞后, 剩下 231 行. 模拟收益仅用于验证流程.

<a id="zh-panels"></a>

- 行是升序且唯一的交易日期，列是唯一的证券代码。先核对时间戳、时区和代码后缀，再对齐面板。缺失行情不等于零收益。
- 使用同一口径的复权价格计算收益，不将其当作成交价。`pct_change(fill_method=None)` 不会自动填补缺失价格。`axis=1` 表示逐日跨证券标准化。
- 输入按实现日记录的日收益，而非未来标签。`shift=1` 将昨日信号与今日收益配对，这是研究口径，不保证实际成交。另用 `weight_shift` 控制权重时点。财报的 `finance(shift=...)` 则按季度调整过期边界。
- `stats.neutral` 截面拟合默认 float64，滚动拟合默认 float32。可指定 `dtype="float64"` 核对精度。默认 `l2=1e-7` 含正则项，无惩罚回归需指定 `l2=0`。

```python
assert prices.index.is_monotonic_increasing and prices.index.is_unique
assert prices.columns.is_unique
assert factor.index.equals(returns.index) and factor.columns.equals(returns.columns)
print(factor.count(axis=1).tail())
```

<a id="zh-tools"></a>

### 5.2 `df.tools`：收益率变换（模拟）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.tools` | `log(bias_adj, abs_adj)` | 带偏置的对数变换，可保留符号 |
| `DataFrame.tools` | `shift(n)` | 仅对末行为空的列逐次下移，最多 n 行；原地修改输入 |
| `DataFrame.tools` | `fillna(fill_list)` | 按目标日期取不晚于该日的最近一行，保留行内缺失值 |
| `DataFrame.tools` | `array_roll(periods)` | 生成滚动窗口数组 |
| `Series.tools` | `log(bias_adj, abs_adj)` | 对单序列做对数变换 |
| `pd.tools` | `array_roll(array_2D, periods)` | 沿第 0 轴构造滑动窗口视图 |
| `pd.tools` | `halflife(window, halflife)` | 按半衰期生成衰减权重 |

将简单收益率转换为对数收益率时，显式关闭默认的带符号变换。计算域要求简单收益率大于 −1。

**示例：对数收益率**

```python
log_ret = returns.where(returns > -1).tools.log(bias_adj=1, abs_adj=False)
np.testing.assert_allclose(log_ret, np.log1p(returns), atol=1e-12)
```

**示例：将低频观测对齐至交易日。** 1 月 3 日沿用 1 月 2 日的数值；1 月 4 日已有记录但值为空，仍保留 `NaN`。统一滞后信号请用 pandas 的 `df.shift(1)`，不要用原地修改数据的 `df.tools.shift(1)`。

```python
sessions = pd.bdate_range('2024-01-02', periods=3)
observed = pd.DataFrame({'A': [10.0, np.nan]}, index=sessions[[0, 2]])
aligned = observed.tools.fillna(sessions.tolist())
np.testing.assert_allclose(aligned['A'], [10.0, 10.0, np.nan], equal_nan=True)
```

<a id="zh-rolling"></a>

### 5.3 `df.rollings`：滚动波动率与极值统计（模拟）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame` | `rollings(window, min_periods)` | 创建滚动窗口 |
| `DataFrame.rollings(w)` | `max(count) / min(count)` | 在每个窗口内选取最大或最小的若干个观测 |
| `selected` | `mean() / std() / sum()` | 对选中的极值求均值、标准差或合计 |
| `selected` | `apply(function, **func_kwds)` | 将自定义函数用于选中值 |
| `selected` | `values / count` | 属性：选中值与选取数量，不加括号 |
| `DataFrame.rollings(w)` | `ts_rank(pct=True)` | 逐列计算当前值在窗口中的分位排名 |
| `Series.rollings(w)` | `ts_rank(pct=True)` | 单序列的时间序列排名 |

用 pandas 的 `rolling(20)` 计算过去 20 期全部收益的标准差；用 Quanta 的 `rollings(21).max(3).mean()` 只对窗口内最大的三个观测取均值。二者的样本选择不同。

**示例：窗口极值与分位排名**

```python
low_vol = -returns.rolling(20, min_periods=20).std()
vol_score = low_vol.stats.standard(axis=1)
one = prices.iloc[:, 0]
selected = one.to_frame().rollings(21).max(3)
hi3 = selected.mean()   # DataFrame 访问器: 前 3 大均值
lo3  = one.to_frame().rollings(21).min(3).mean()   # 后 3 小均值
rank = one.rollings(21).ts_rank()                  # Series 访问器: 当日分位
```

`DataFrame.rollings` 支持 `max` 和 `min`; `Series.rollings.max()` 与 `min()` 当前会抛
`AttributeError`, `ts_rank()` 可作用于 Series.

<p align="center"><img src="images/roll_family.png" alt="rollings: max / min / ts_rank" width="100%"></p>

<a id="zh-regression"></a>

### 5.4 `df.stats`：截面回归与滚动回归（模拟）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.stats` | `standard(method, rank, axis)` | 截面或指定轴标准化 |
| `DataFrame.stats` | `z(periods, min_periods)` | 沿时间轴计算 Z 分数；省略 periods 使用全样本，不适用于历史信号 |
| `DataFrame.stats` | `const(columns, prefix, sep)` | 将分类字段转换为哑变量 |
| `DataFrame.stats` | `OLS(const, roll, min_periods, dropna, keys, returns, weight)` | 普通或滚动回归，返回拟合结果集合 |
| `DataFrame.stats` | `neutral(const, neu_axis, periods, w, l2, resid, dtype, **key_factors)` | 截面或滚动回归，支持权重和 L2 正则化 |
| `DataFrame.stats` | `expose(*xs, limit, max_iter)` | 迭代调整信号与指定因子的平均截面相关性 |
| `Series.stats` | `standard(method, rank) / const(prefix, sep) / z(periods, min_periods)` | 单序列标准化、哑变量与 Z 分数 |

沿用模拟收益。以每只股票上一期收益为解释变量，分别查看逐日截面残差和滚动时间序列回归系数。

**示例：截面与滚动回归**

```python
lagged = returns.shift(1)
cross = returns.stats.neutral(lagged=lagged, resid=True)
rolling = returns.stats.neutral(neu_axis=0, periods=60, lagged=lagged, resid=False)
print(cross.resid.tail())
print(type(rolling.params))
```

`cross.resid` 是每日跨股票拟合后的残差；`rolling.params` 则按证券给出每个时间窗口的回归系数。这里的解释变量是个股自身滞后收益，不是市场收益，斜率不能解释为市场 Beta。

**场景：剔除动量得分中的低波动暴露。** 使用 5.1 和 5.3 的模拟面板。逐日拟合含截距的一元回归，通过残差与低波动得分的截面相关性验证中性化效果。

```python
fit = factor.stats.neutral(neu_axis=1, low_vol=vol_score, l2=0, resid=True)
valid = fit.resid.notna().sum(axis=1).ge(3)
rho = fit.resid.loc[valid].corrwith(vol_score.loc[valid], axis=1)
assert rho.notna().any() and rho.abs().max() < 1e-8
```

**窗口口径。** 当前 `stats.z(periods=w)` 默认使用 `w // 4` 个最少观测；显式传入 `min_periods` 时实现采用完整窗口 `w`，并不采用所传数值。需要其他门槛时，用 pandas `rolling(w, min_periods=k)` 分别计算均值和标准差。

<p align="center"><img src="images/stats_family.png" alt="stats: standard / z / neutral" width="100%"></p>

<a id="zh-neutral"></a>

### 5.5 `df.stats.neutral`：行业与市值中性化（本地）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.stats` | `neutral(neu_axis=1, w=None, resid=True, **key_factors)` | 以当前面板为因变量，逐日拟合风险暴露 |
| `fit` | `params` | 属性：截距与各解释变量的系数 |
| `fit` | `resid` | 属性：中性化后的残差面板 |

以下使用本地行情、市值及历史行业分类。以 20 日动量为因变量、对数市值和行业哑变量为解释变量。含截距时省略一个基准行业；行业缺失的证券不应被误分到基准行业。

**示例：行业与市值中性化**

```python
import numpy as np
from quanta import flow

px = flow.astock('close_adj').loc['2023':'2024']
cap = flow.astock('val_mv').reindex_like(px)
industry = flow.astock('swl1_code').reindex_like(px)
y = px.pct_change(20, fill_method=None).f.filtered()
y = y.where(industry.notna() & cap.gt(0))
size = np.log(cap.where(cap.gt(0)))
levels = sorted(industry.stack().dropna().unique(), key=str)
controls = {f'ind_{i}': industry.eq(level).astype(float)
            for i, level in enumerate(levels[1:])}
fit = y.stats.neutral(neu_axis=1, size=size, resid=True, **controls)
neutral_score = fit.resid
print(neutral_score.count(axis=1).tail())
```

`.stats.neutral()` 用 Numba 编译的截面回归内核逐日拟合, 同时返回残差与系数面板;
参考图展示 1,673 个日期 × 5,483 只股票 × 9 个解释变量的全市场运行.

<p align="center"><img src="images/neutralise.png" alt="中性化: 市值与行业暴露被剔除" width="100%"></p>

截面回归同时纳入 8 个申万一级行业哑变量与市值，图中对比中性化前后的因子暴露。

可用访问器与指标的完整参考: [专业分析扩展详解](../src/quanta/libs/_pandas/README.md).

<a id="zh-universe"></a>

### 5.6 `df.f`：动态股票池与白名单对齐（本地）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.f` | `index_members(index_code, invert=False)` | 按历史指数成分筛选，支持反选 |
| `DataFrame.f` | `listing(limit) / not_st(value) / tradestatus()` | 分别筛选上市时长、ST 状态与交易状态 |
| `DataFrame.f` | `filtered(listing_limit, drop_st, tradestatus, periods, min_periods)` | 组合多个股票池约束 |
| `DataFrame.f` | `label(code, label_df, portfolio_type)` | 按标签展开并筛选面板 |
| `Series.f` | `info(column) / day_shift(shift, copy)` | 查询证券信息或移动交易日期 |

下面以沪深 300 为例。先计算全市场历史涨幅，再用信号日有效的指数成分和交易状态筛选。若在计算涨幅前就剔除非成分股，新调入股票可能失去窗口起点的价格。

**示例：沪深 300 动态股票池**

```python
from quanta import flow

close = flow.astock('close_adj').loc['2023':'2024']
raw = close.pct_change(20, fill_method=None)
selected = raw.f.index_members('300').f.filtered()
print(selected.count(axis=1).tail())
```

自定义白名单 `allowed` 应是按日记录的布尔宽表。用 `raw.where(allowed.reindex_like(raw).fillna(False))` 对齐日期和证券代码，未匹配的记录不入池。对多个因子复用同一白名单，并单独报告各自的缺失率。

<p align="center"><img src="images/funnel.png" alt="股票池漏斗: 上市 / ST / 可交易 / filtered / 指数成分" width="100%"></p>

同一条链随时间变化: 5,224 个价格序列 → 上市满 126 日 5,189 → 剔除 ST 4,995 → 可交易 4,994,
指数成分则单独取.

<a id="zh-events"></a>

### 5.7 `df.f.event`：事件窗口（本地）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.f` | `event(periods, mask=..., min_periods=...)` | 针对每只股票独立构建事件窗口 |
| `events` | `lag(n) / count() / mean()` | 读取历史事件、有效次数与均值 |

沿用 4.1 的 `close`。各证券分别跟踪事件；窗口保留最近四次涨跌幅绝对值超过 3% 的收益，**不是**最近四个交易日。两次事件之间沿用上次结果。

**示例：大幅波动事件**

```python
ret = close.pct_change(fill_method=None)
events = ret.f.event(periods=4, mask=ret.abs().gt(0.03), min_periods=2)
print(events.lag(0).tail())
print(events.mean().tail())
```

<a id="zh-barra"></a>

### 5.8 `df.f.expose`：Barra 风格暴露（本地）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `barra.cn6` | `month_turnover() / size() / beta()` | 构造换手率、规模和市场 Beta 面板 |
| `barra.us4` | `momentum() / liquidity() / growth()` | 读取动量、流动性和成长风格因子 |
| `DataFrame.f` | `expose(standard=True, **kwargs)` | 估计指定风险因子的截面暴露，读取结果的 params |

以下可选示例要求 `quanta.faclib` 可导入且本地因子字段齐全。若初始化时缺少 `tech` 模块，先跳过 Barra 示例，使用前文纯面板回归。

**示例：规模暴露诊断**

```python
from quanta.faclib import barra

turn = barra.cn6.month_turnover()
size = barra.cn6.size().reindex_like(turn)
fit = turn.stats.standard(axis=1).stats.neutral(size=size, resid=True)
residual = fit.resid
```

<p align="center"><img src="images/factor_zoo.png" alt="Barra CN6 因子的 IC-IR" width="100%"></p>

```python
before = turn.f.expose(size=size).params
after = residual.f.expose(size=size).params
print(before.tail(), after.tail())
```

中性化使用残差生成可继续检验的信号；暴露分析读取系数，检验风险控制是否达到预期。上例仅估计规模暴露，不是完整 Barra 风险模型。比较前后系数时，应保持样本、标准化和回归权重一致。

<a id="zh-selection"></a>

### 5.9 `df.gen`：分组收益、排名选股与持有缓冲区（模拟）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.gen` | `group(rule, order)` | 按截面排名分组，支持整数、分位点序列或字典规则 |
| `DataFrame.gen` | `portfolio(returns, weight, shift, roll, return_stats=...)` | 根据已有组号聚合收益，可返回样本覆盖率 |
| `DataFrame.gen` | `group_return(returns, rule, order, weight, shift, roll)` | 从连续得分直接计算分组收益 |
| `DataFrame.gen` | `weight(w_df, fillna, pct)` | 构造权重并按需归一化 |
| `DataFrame.gen` | `cut(right, rng_right, left, rng_left, pct, ascending)` | 按排名区间选股，可设置持有缓冲区 |
| `DataFrame.gen` | `d_cut(count, max_count, delay)` | 动态选股，设置数量上限和持有期 |
| `DataFrame.gen` | `roll_weight(weight_array, fillna)` | 按给定窗口权重计算滚动均值 |
| `DataFrame.gen` | `peaks(periods, top, bottom, median)` | 标记峰、谷与中性区间；依赖后续观测，适合事后分析 |
| `Series.gen` | `roll_weight(weight_array, fillna)` | 单序列滚动加权均值 |

沿用模拟示例中的 `factor` 和 `prices`, 在同一组得分上分别应用两种选股规则.

**示例：十分组收益与选股缓冲区**

```python
groups = factor.gen.group(rule=10)
result = groups.gen.portfolio(returns, shift=1, return_stats=True)
print(result.returns.tail(), result.coverage.tail())

top40 = factor.gen.cut(right=40)
buffered = factor.gen.d_cut(40, 60, delay=5)
one = prices.iloc[:, 0]
smoothed = one.gen.roll_weight([0.2, 0.3, 0.5])
```

<p align="center"><img src="images/gen_family.png" alt="gen: cut / d_cut / group / portfolio / roll_weight" width="100%"></p>

上图为历史样本: `cut()` 日均更换 2.9 只股票, 加入持有期与缓冲区的 `d_cut()` 日均更换 0.8 只. 模拟数据的结果会不同.

<a id="zh-analysis"></a>

### 5.10 `df.analysis`：夏普比率与最大回撤（模拟）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.analysis` | `sharpe(iscumprod, periods)` | 逐列计算夏普比率 |
| `DataFrame.analysis` | `maxdown(iscumprod=False)` | 逐列计算最大回撤及起止点 |
| `DataFrame.analysis` | `effective()` | 按低分到高分的列顺序汇总相邻组收益差的带符号平方 |
| `Series.analysis` | `sharpe(iscumprod=False, periods=252) / maxdown(iscumprod=True)` | 单序列绩效，注意两种方法的默认输入不同 |

对 5.1 的分组日收益直接调用绩效接口。输入为累计净值曲线时应显式指定 `iscumprod=True`，避免重复复利。

**示例：分组绩效**

```python
sharpe = portfolio.analysis.sharpe(periods=252)
drawdown = portfolio.analysis.maxdown()
print(sharpe.round(2), drawdown.head())
print(portfolio.analysis.effective().tail())
```

<a id="zh-export"></a>

### 5.11 `df.db`：保存研究结果（可选）

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.db` | `write(table, if_exists, index)` | 写入配置的数据库，指定同名表处理策略 |
| `DataFrame.db` | `write_parquet(path, file_name)` | 将研究结果导出为 Parquet |

将日期索引转为显式列。确认目标库和表名后才启用写入；`if_exists="fail"` 用于避免覆盖同名表。

**示例：整理待写入的收益表**

```python
report = portfolio.rename_axis('date').reset_index()
report.columns = ['date'] + [f'decile_{i}' for i in range(1, 11)]
# report.db.write(table='momentum_deciles', if_exists='fail', index=False)
```

<a id="zh-why"></a>

## 6. 综合案例：因子检验与组合回测

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `DataFrame.f` | `ic(shift=1)` | 检验信号与下一交易日收益的截面相关性 |
| `DataFrame.f` | `ir()` | 滚动 IC 均值与标准差之比；当前版本的参数传递问题见 6.1 |
| `DataFrame.f` | `port(rule=..., weight=..., shift=..., weight_shift=...)` | 按指定规则分组，分别控制信号与权重时点 |

<a id="zh-momentum"></a>

### 6.1 20 日动量：IC 与分组单调性

以交易日为行、证券代码为列，检验过去 20 个交易日的涨幅与次日收益的截面关系。先筛选股票池，再对动量进行截面标准化，最后比较十个等权组合的收益。

以下示例需要已配置并同步的本地 A 股行情、上市信息、ST 和交易状态数据.

```python
from quanta import flow

close = flow.astock("close_adj").loc["2023":"2024"]
momentum = close.pct_change(20, fill_method=None)
eligible = momentum.f.filtered()
score = eligible.stats.standard(axis=1)

ic = score.f.ic(shift=1).dropna()
deciles = score.f.port(rule=10, shift=1).reindex(ic.index)

mean_bp = deciles.mean() * 10_000
print(len(ic), round(ic.mean(), 4))
print(mean_bp.round(2))
```

两个结果均以收益实现日为索引: *t* 日的得分在下一交易日评估.

`ic` 衡量每天的因子得分与下一交易日收益的截面相关性. `deciles` 展示按得分分成十组后的收益. 两者放在一起看, 可以区分收益是否随得分逐组变化, 还是主要集中在极端组.

`eligible.count(axis=1)` 统计每日有效股票数。检验反转效应时，将 `momentum` 取负后重新计算得分、IC 和分组收益。

**样本结果：** 2023-02-08 至 2024-12-31 共 463 个有效收益日, 日均 IC 为 **−0.0213**. 涨幅最高的一组次日表现最弱, 但收益并没有随动量得分逐组下降. 差异主要集中在高分端.

| 动量分组 (从低到高) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 日均收益 (基点) | 3.64 | 3.78 | 3.73 | 4.55 | 4.70 | 4.88 | 4.30 | 3.03 | 0.02 | −13.23 |

以上为等权分组的费前收益, 并非可直接交易的多空回测. 1 个基点等于 0.01%.

**示例：基于次日 IC 显式计算滚动 ICIR。** 当前 [`df.f.ir()`](../src/quanta/libs/_flow/_extra_pandas/main.py#L241-L249) 按位置调用 `ic()` 时将 `listing_limit` 传到了 `shift`，默认值 126 会变成信号滞后期。因此使用带关键字的 `ic(shift=1)`，在原始日期序列上滚动，保留缺失日期。下例取 126 行、至少 31 个有效观测，不做年化。

```python
ic_daily = score.f.ic(shift=1)
window = ic_daily.rolling(126, min_periods=31)
icir = window.mean() / window.std().replace(0, float('nan'))
print(icir.tail())
```

<a id="zh-weights"></a>

### 6.2 权重时点与样本覆盖率

使用本地市值字段 `val_mv` 和第 6.1 节的 `score`。先固定组别，再比较等权与市值加权。信号和市值均滞后一日，避免用收益实现日收盘后的市值决定当日权重。

```python
ret = close.pct_change(fill_method=None)
labels = score.gen.group(rule=10)
cap = flow.astock('val_mv').reindex_like(score)
equal = labels.gen.portfolio(ret, shift=1, return_stats=True)
weighted = labels.gen.portfolio(ret, weight=cap.where(cap.gt(0)),
                                shift=1, weight_shift=1, return_stats=True)
print(equal.returns.mean(), weighted.returns.mean())
print(weighted.valid_count.tail(), weighted.coverage.tail())
```

权重缺失也会改变有效样本。若两组覆盖率不同，先在共同有效样本上重算，再解释权重差异。下图另以月换手率为例。

<p align="center"><img src="images/decile_spread.png" alt="month_turnover 十分组 (2020-2026)" width="100%"></p>

`fac.f.port()` 默认过滤股票池并等权分组. 传入收益 DataFrame 会跳过自动过滤. `start_date=None` 保留全部日期. 可对照 `result.returns`, `result.valid_count` 和 `result.coverage` 检查收益与样本覆盖.

```python
from quanta.faclib import barra

fac = barra.cn6.month_turnover()
result = fac.f.port(rule=5, weight="val_mv", weight_shift=1, return_stats=True)
```

<a id="zh-qlib"></a>

<a id="zh-scores"></a>

### 6.3 Qlib 预测分数接入与收益对齐

根据手头已有的数据选择入口:

| 已有数据 | 调用方式 | 处理方式 |
|---|---|---|
| 连续预测分数和收益面板 | `signal.gen.group_return(returns, rule=10)` | 每天按分数排名分组, 再计算各组收益. |
| 已分配的组号和收益面板 | `labels.gen.portfolio(returns)` | 沿用原分组, 适合固定成分后比较不同权重. |
| A 股因子和已同步的本地库 | `factor.f.port(rule=10)` | 自动读取收益, 按默认股票池规则过滤后分组. |

以下示例沿用[快速开始](#zh-quick)的配置, 用四只虚构股票演示. 如果已有按 `datetime` 和 `instrument` 建立双层索引的 Qlib 预测表, 把示例中的 `scores` 换成 `pred["score"]` 即可. 收益面板应使用**按实现日记录、尚未移位的日收益率**, 不要传入训练时已提前对齐的未来收益标签. 两份数据的时间戳与证券代码需一致.

```python
import pandas as pd
import quanta

scores = pd.Series(
    [0.1, 0.2, 0.8, 0.9, 0.9, 0.8, 0.2, 0.1],
    index=pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03"]), list("ABCD")],
        names=["datetime", "instrument"],
    ),
    name="score",
)
returns = pd.DataFrame(
    [[None] * 4, [0.01, -0.01, 0.02, None], [0.03, 0.01, -0.02, 0.00]],
    index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    columns=list("ABCD"), dtype=float,
)

signal = scores.unstack("instrument")
result = signal.gen.group_return(
    returns, rule=2, shift=1, min_count=2, return_stats=True,
)
print(result.returns)
print(result.coverage)
```

`shift=1` 表示用前一个交易日的分数分组. 第 1 组为低分组, 第 2 组为高分组. 下表把代码输出的小数收益率换算为百分比.

| 收益实现日 | 低分组成分 | 低分组收益 | 高分组成分 | 高分组收益 | 高分组覆盖率 |
|---|---|---:|---|---:|---:|
| 1 月 3 日 | A, B | 0% | C, D | `NaN` | 1/2 |
| 1 月 4 日 | C, D | −1% | A, B | 2% | 2/2 |

1 月 3 日, C 上涨 2%, D 的收益缺失. 高分组仍有两只成分股 (`count=2`), 但只有一条有效收益 (`valid_count=1`). `min_count=2` 会将该组收益标为缺失, 同时保留成员统计. 若将门槛降至 1, 看到的 2% 就只来自 C. 到了 1 月 4 日, 两组样本都齐全, 高分组与低分组的费前收益相差 **3 个百分点**.

<a id="zh-trade"></a>

## 7. 策略验证与调仓信号

| 访问入口 | 方法或属性（主要参数） | 研究用途 |
| --- | --- | --- |
| `strategy` | `factor() / pool()` | 计算因子与筛选股票池 |
| `strategy` | `rebalance() / signal()` | 比较实际和目标持仓，提取股数变化 |
| `strategy` | `write()` | 通过账户管道写出委托文件 |
| `account` | `settle()` | 读取结算持仓 |

### 7.1 从分组收益到交易约束

分组收益用于检验排序能力，不能直接替代考虑换手、费用和可成交性的策略回测。下列历史图使用独立的低换手策略，不是第 6 节动量案例的回测结果。

<p align="center"><img src="images/engines.png" alt="weight/share/assets 与 Chain 逐日结算" width="100%"></p>

组合核算： `weight → share → assets` 同时保证现金, 整数股与成交价一致;
`pd.f.chain(...)` 把目标权重表沿日历逐步推进, 每一步是一个 `Unit` (示例中 58 步,
1,000,000 → 1,191,641).

<p align="center"><img src="images/backtest.png" alt="快速回测: 低换手多头 vs 等权基准" width="100%"></p>

图中样本为 2020 年至 2026 年 11 月. 月末选取过滤后股票池中换手率最低的 40 只, 向前填充目标仓位并滞后一个交易日执行. `pos.f.test().summary()` 考虑涨跌停限制, 成本按 `换手率 × 0.00075` 计算. 等权基准为过滤后股票池的每日平均收益. 历史年化收益率 / 夏普比率为 **12.1% / 0.89**, 基准为 **8.9% / 0.48**.

### 7.2 策略实例、再平衡与委托文件

**运行前提：** 策略基类导入时依赖 `faclib`。当前源码若因缺少 `tech` 导入失败，本节仅供查阅，不能直接实例化策略。

<p align="center"><img src="images/workflow.png" alt="从研究到委托单" width="100%"></p>

使用前文[交易配置](#zh-account)和已有行情库, 将账户指向测试目录. 实例化账户会创建目录. 确认需要生成委托文件后再解除 `write()` 的注释.

```python
from quanta import account, config, flow
from quanta import strategies as StrategyBase

class MomentumStrategy(StrategyBase):
    @classmethod
    def factor(cls):
        return flow.astock("close_adj").pct_change(20, fill_method=None).f.filtered()

settings = config.settings("trade")["strategy_001"]["YOUR_ID"]
strategy = MomentumStrategy(account(**settings))
# strategy.write()
```

先检查 `strategy.rebalance()`，再调用 `strategy.signal()` 获取股数变化。委托文件不代表券商成交，请用交割记录核对。

**下一步：** [多因子实战](case-study.zh-CN.md) · [入口脚本](../examples/multi_factor/main.py)

<a id="zh-reference"></a>

## 8. 接口索引与复现

<a id="zh-troubleshooting"></a>

### 8.1 常见问题与检查顺序

**访问器未注册。** 确认已在同一解释器中 `import quanta`。若只有 `flow` 或 `mins` 缺失，先读导入时打印的第一条错误，再核对工作目录和交易日历表。改动引擎配置后重启进程。

**组合收益为空。** 依次检查证券代码、日期交集、信号滞后及 `min_count`。设置 `return_stats=True`，区分无成员、成员缺少有效收益和低于样本门槛。

**接口版本核对。** 用 [API 索引](api.md) 跳转源码；在仓库根目录执行 `python docs/generate_api.py --check` 检查索引是否过期。

<a id="zh-bench"></a>

[基准测试方法与耗时](benchmarks.zh-CN.md)

<a id="zh-modules"></a>

<a id="zh-docs"></a>

### 8.2 模块手册与源码入口

[带源码链接的 API 签名](api.md) · [实现结构](architecture.zh-CN.md)

| 模块 | 概述 | 接口 | 实现 | 示例 |
| --- | --- | --- | --- | --- |
| `config` | [概述](../src/quanta/config/docs/summary.md) | [接口](../src/quanta/config/docs/api.md) | [实现](../src/quanta/config/docs/tech.md) | [示例](../src/quanta/config/docs/sample-demo.md) |
| `data` | [概述](../src/quanta/data/docs/summary.md) | [接口](../src/quanta/data/docs/api.md) | [实现](../src/quanta/data/docs/tech.md) | [示例](../src/quanta/data/docs/sample-demo.md) |
| `db` | [概述](../src/quanta/libs/db/docs/summary.md) | [接口](../src/quanta/libs/db/docs/api.md) | [实现](../src/quanta/libs/db/docs/tech.md) | [示例](../src/quanta/libs/db/docs/sample-demo.md) |
| `utils` | [概述](../src/quanta/libs/utils/docs/summary.md) | [接口](../src/quanta/libs/utils/docs/api.md) | [实现](../src/quanta/libs/utils/docs/tech.md) | [示例](../src/quanta/libs/utils/docs/sample-demo.md) |
| `flow` | [概述](../src/quanta/libs/_flow/docs/summary.md) | [接口](../src/quanta/libs/_flow/docs/api.md) | [实现](../src/quanta/libs/_flow/docs/tech.md) | [示例](../src/quanta/libs/_flow/docs/sample-demo.md) |
| `mins` | [概述](../src/quanta/libs/_mins/docs/summary.md) | [接口](../src/quanta/libs/_mins/docs/api.md) | [实现](../src/quanta/libs/_mins/docs/tech.md) | [示例](../src/quanta/libs/_mins/docs/sample-demo.md) |
| `gen` | [概述](../src/quanta/libs/_pandas/gen/docs/summary.md) | [接口](../src/quanta/libs/_pandas/gen/docs/api.md) | [实现](../src/quanta/libs/_pandas/gen/docs/tech.md) | [示例](../src/quanta/libs/_pandas/gen/docs/sample-demo.md) |
| `stats` | [概述](../src/quanta/libs/_pandas/stats/docs/summary.md) | [接口](../src/quanta/libs/_pandas/stats/docs/api.md) | [实现](../src/quanta/libs/_pandas/stats/docs/tech.md) | [示例](../src/quanta/libs/_pandas/stats/docs/sample-demo.md) |
| `analysis` | [概述](../src/quanta/libs/_pandas/analysis/docs/summary.md) | [接口](../src/quanta/libs/_pandas/analysis/docs/api.md) | [实现](../src/quanta/libs/_pandas/analysis/docs/tech.md) | [示例](../src/quanta/libs/_pandas/analysis/docs/sample-demo.md) |
| `rollings` | [概述](../src/quanta/libs/_pandas/rollings/docs/summary.md) | [接口](../src/quanta/libs/_pandas/rollings/docs/api.md) | [实现](../src/quanta/libs/_pandas/rollings/docs/tech.md) | [示例](../src/quanta/libs/_pandas/rollings/docs/sample-demo.md) |
| `tools` | [概述](../src/quanta/libs/_pandas/tools/docs/summary.md) | [接口](../src/quanta/libs/_pandas/tools/docs/api.md) | [实现](../src/quanta/libs/_pandas/tools/docs/tech.md) | [示例](../src/quanta/libs/_pandas/tools/docs/sample-demo.md) |
| `faclib` | [概述](../src/quanta/faclib/docs/summary.md) | [接口](../src/quanta/faclib/docs/api.md) | [实现](../src/quanta/faclib/docs/tech.md) | [示例](../src/quanta/faclib/docs/sample-demo.md) |
| `strategies` | [概述](../src/quanta/strategies/docs/summary.md) | [接口](../src/quanta/strategies/docs/api.md) | [实现](../src/quanta/strategies/docs/tech.md) | [示例](../src/quanta/strategies/docs/sample-demo.md) |
| `trade` | [概述](../src/quanta/trade/docs/summary.md) | [接口](../src/quanta/trade/docs/api.md) | [实现](../src/quanta/trade/docs/tech.md) | [示例](../src/quanta/trade/docs/sample-demo.md) |

<a id="zh-figures"></a>

### 8.3 图表复现与反馈

反馈或申请测试数据请联系 [porcorossobaojie@gmail.com](mailto:porcorossobaojie@gmail.com).

在已配置本地库的源码仓库中运行. `--render` 需要已有缓存.

```bash
python docs/make_figures.py --diagrams # 仅绘制财报时间轴与模块依赖图, 无需数据库或缓存
python docs/make_figures.py            # 计算 + 渲染 (约 5 分钟)
python docs/make_figures.py --render   # 仅用缓存重新渲染
```
