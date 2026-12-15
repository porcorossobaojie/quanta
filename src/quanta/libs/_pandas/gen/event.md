# 事件窗口 `df.f.event()`

`rolling(3)` 统计最近三行，`df.f.event(3)` 统计每列最近三次有效事件。事件发生日即可使用该值，直到下一次事件前结果保持不变。输入是按时间升序、索引和列名唯一的数值 DataFrame。每列独立记录事件，不要求所有股票同时更新。

## 1. 位置和数量

```python
import numpy as np
import pandas as pd
import quanta  # 注册 df.f

df = pd.DataFrame({'A': [70, 80, 90, 100, 120, 150, 150, 150]})
e = df.f.event(periods=6)
assert e.lag(0).iat[-1, 0] == 150
assert e.lag(4).iat[-1, 0] == 80
assert e.diff(4).iat[-1, 0] == 70
assert e.sum(3).iat[-1, 0] == 370
assert np.isclose(e.mean(3, offset=1).iat[-1, 0], (120 + 100 + 90) / 3)
assert np.isclose(e.std(3, offset=2).iat[-1, 0], 10)
```

最后一天的 `lag` 顺序是 `[150, 120, 100, 90, 80, 70]`。重复出现的两个 150 不会自动产生新事件。

| 调用 | 位置或范围 | 取到的值 |
|---|---|---|
| `e.lag(0)` | 0 | 最新事件 150 |
| `e.lag(4)` | 4 | 往前第四次事件 80 |
| `e.mean(3)` | `[0:3]` | 150、120、100 |
| `e.mean(3, offset=1)` | `[1:4]` | 120、100、90 |
| `e.std(3, offset=2)` | `[2:5]` | 100、90、80 |
| `e.mean()` | `[0:6]` | 使用构造时的默认窗口 6 |

**`lag(n)` 的 n 是位置，统计函数的 `count` 是数量。** 统计窗口为 `[offset:offset+count]`，不含右端。`count` 省略时等于 `periods`，因此使用正偏移时要显式缩短 `count`。超出 `periods` 的请求报错，不会悄悄截短。

## 2. 定义什么算一次事件

```python
# 模式一：相邻交易行的绝对变化严格超过阈值
panel = df.f.event(periods=9, threshold=0.001, min_periods=1)

# 模式二：由外部信号决定事件，触发变量可以不同于统计变量
amount = pd.DataFrame({'A': [20, 40, 20, 10, 50, 60, 80, 10]})
selected = df.f.event(3, mask=amount > 30)
assert selected.sum().iat[-1, 0] == 120 + 150 + 150
```

- 默认识别条件等价于浮点面板上的 `df.diff().fillna(df).abs() > threshold`，`threshold` 默认为 0。第一行或紧接缺失值的行用当前值的绝对值来判断，因此首个 0 默认不触发。比较的是相邻输入行，不是上次事件值；小变化不累计。
- `mask` 必须是布尔 DataFrame，按日期和列名对齐，缺失位置视为 False。每个 True 都独立触发，包括连续 True、重复数值和零值。不要同时传入非零 `threshold`。
- 仅有限数值计入事件。未触发或数值无效时，沿用上次状态。构造对象时保存事件快照，之后修改原始表不会改变已经建立的历史。
- `min_periods` 是窗口统计所需的最少事件数，默认 1。要求完整 4 期时，可用 `df.f.event(5, min_periods=4).mean(4, offset=1)`。`lag`、`diff`、`pct_change` 只检查所需位置；`count` 始终返回实际数量，事件前为 0。

## 3. 输出和计算方向

下列方法均返回与输入同索引、同列名的 DataFrame。每个统计量都只在事件位置计算，再按生效区间写回交易日。

| 方法 | 含义 |
|---|---|
| `lag(n=0)` | 最新值往前数 n 次，不存在则为 NaN |
| `diff(n=1)` | `lag(0) - lag(n)` |
| `pct_change(n=1)` | `lag(0) / lag(n) - 1`，分母为 0 时为 NaN；不是绝对值分母 |
| `mean`、`sum`、`min`、`max`、`count` | 支持 `count` 和关键字 `offset`，如 `e.max(3, offset=1)` |
| `std(count=None, *, offset=0, ddof=1)` | 默认样本标准差，实际个数不大于 `ddof` 时为 NaN |
| `variation(count=None, *, offset=0)` | 先除以窗口均值再求样本标准差，均值为零或不足两个有效值时为空 |
| `slope(count=None, *, offset=0, normalize=None, min_periods=None, l2=0.0, dtype='float64')` | 支持 `mean` 或 `abs_mean` 归一化、岭惩罚和 `float32`；拟合保留缺口，最少有效值取 2、窗口门槛、拟合门槛中的最大值 |
| `trend(count=None, *, offset=0, method='corr')` | 按**从旧到新**的事件序号计算 Pearson 相关系数或 `method='slope'` 的含截距 OLS 斜率；至少两次事件。常数序列的相关系数为 NaN。也可用 `periods=` 指定数量 |

`trend` 使用的是事件间距，不是自然日间距。即使相邻两次事件之间隔了 60 天，趋势回归的横坐标仍只增加 1。

## 4. 在财务因子中使用

`flow.astock.finance()` 和 `df.f.event()` 都返回 `event_window`，共享取值、统计、趋势接口。`obj.lag(4)` 在财务对象中代表往前四个**自然季度位置**，在普通事件中代表往前四次**有效事件**。财务的 `shift`、`quarter_adj` 等不属于普通事件参数。详见 [财务数据源、窗口有效期与迁移](../../_flow/_main/_finance.md)。

财务源字段仍由 `flow.astock.finance()` 按披露时间和报告期处理。下游可以先算 ROE 等衍生指标，再对日频结果做变化事件统计。**一次变化不一定等于一份财报**：连续两季同值可能只计一次，同一季修订可能计多次。需要按真实季度回看时，继续使用 PIT 财报窗口。

```python
# raw 是已经按可用时间对齐的日频指标表
panel = raw.f.event(9, threshold=0.001)
n = 4
latest = panel.lag(0)
base = panel.lag(n).abs().replace(0, np.nan)
pct = latest.div(base) - 1

# 原版 range(n + 1)：0 到 4 共五个位置，包含最新一期
mean = panel.mean(n + 1)
std = panel.std(n + 1).replace(0, np.nan)
unexpect = (latest - mean) / std
robust = panel.diff(n) / std
comp = panel.trend(n + 1, method='slope') / mean.abs().replace(0, np.nan)

# 另一种研究口径：只用前四次事件估计历史基准，不含最新一期
past_mean = panel.mean(4, offset=1)
past_std = panel.std(4, offset=1).replace(0, np.nan)
surprise = (latest - past_mean) / past_std
```

## 5. 需要整张历史表时才展开

下面是普通事件的展开规则。财务对象的 `to_frame()` 默认保留全日历和空行，单期直接返回日期索引，多期保留原财务面板的第二层标签。

- `e.values`：形状 `(日期数, 股票数, periods)`，最后一维从旧到新，最新值在 `[..., -1]`。不足的历史前补 NaN。
- `e.to_frame()`：索引为 `(原始日期, report_period)`，历史位置按 `1-periods, ..., -1, 0` 升序，默认丢弃所有股票都为空的行，仿照旧版 `stack()`。普通 `lag` 和统计方法始终保留完整日期索引。
- `e.to_frame(dropna=False)`：每个交易日保留完整 `periods` 行，可用于需要规则窗口的后续计算。

这两种展开都不缓存，约需 `日期数 × 股票数 × periods × 8` 字节的数组空间，另有表格和索引开销。只需要单期或统计结果时，直接用 `.lag()`、`.mean()` 等接口即可。

[事件识别和窗口接口](./_event.py) · [事件统计与区间写回](./_event_stats.py) · [独立对照测试](../../../../../tests/test_event.py)
