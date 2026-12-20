# Tech: Quantitative Analysis (analysis)

## Architecture

`analysis` separates public accessors from three core calculations:

```
analysis/
├── core.py    # maxdown, sharpe, effective
├── main.py    # Series.analysis and DataFrame.analysis accessors
├── dev.py     # development placeholder
└── docs/      # this four-file manual
```

`core.py` imports Numba optionally:

```python
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
```

When Numba is available, `maxdown` uses `_maxdown_numba`, decorated with
`@njit(cache=True)`. Otherwise the NumPy fallback `_maxdown_numpy` is used.

## Composition and responsibilities

| Layer | Code | Responsibility | Output / handoff |
|---|---|---|---|
| Series accessors | `main.py` | Convert a Series to a one-column DataFrame and forward defaults | DataFrame or Series |
| DataFrame accessors | `main.py` | Forward DataFrame arguments | DataFrame or Series |
| Drawdown orchestration | `core.maxdown` | Prepare levels/returns, call the selected kernel, map positions back to labels | Five-row DataFrame |
| Numba drawdown kernel | `_maxdown_numba` | Scan each column for peak, trough and best drawdown | Position/value arrays |
| NumPy fallback | `_maxdown_numpy` | Compute the same quantities with running maxima and vectorized reductions | Position/value arrays |
| Sharpe | `core.sharpe` | Convert levels to returns, compute mean/std and annualize | Series |
| Effective score | `core.effective` | Difference adjacent ordered columns and sum signed squares | Series |

The accessor calls are direct:

```python
# main.py
# Series.analysis
return maxdown(self._obj.to_frame(), iscumprod=iscumprod)
return sharpe(self._obj.to_frame(), iscumprod, periods)

# DataFrame.analysis
return maxdown(self._obj, iscumprod=iscumprod)
return sharpe(self._obj, iscumprod, periods)
return effective(self._obj)
```

The core outputs are:

- `maxdown`: DataFrame with rows `start`, `start_value`, `end`, `end_value`
  and `pct`, and one column per input column.
- `sharpe`: Series indexed by input columns with a name containing the effective
  annualization periods.
- `effective`: Series indexed like the input rows.

## Maximum drawdown

`maxdown()` first chooses the input representation:

```python
if not iscumprod:
    x = df_obj.add(1, fill_value=0).cumprod().replace(0, np.nan)
    x[df_obj.isnull()] = pd.NA
else:
    x = df_obj.replace(0, np.nan)
```

In levels mode the input is used directly, with zeros treated as missing. In
returns mode missing returns temporarily act as a factor of 1.0 during
compounding, and the original missing rows are restored to NA afterward. Wealth
values equal to zero are treated as missing. The selected Numba or NumPy path
receives a float64 array with NaN for missing entries.

The Numba kernel keeps a running peak per column:

```python
peak = -np.inf
best_dd, best_i, peak_at_best = np.inf, -1, np.nan
for i in range(n):
    v = vals[i, j]
    if v != v:
        continue
    if v > peak:
        peak = v
    dd = v / peak - 1.0
    if dd < best_dd:
        best_dd, best_i, peak_at_best = dd, i, peak
```

The strict `dd < best_dd` comparison keeps the first trough when several
drawdowns are equal. A second pass finds the earliest occurrence of the peak
before that trough:

```python
up_i = -1
for i in range(best_i + 1):
    if vals[i, j] == peak_at_best:
        up_i = i
        break
```

The stored `pct` is the peak-to-trough fraction, so a fall from 120 to 90 yields
`90 / 120 - 1 = -0.25`. A column with no valid values receives -1 positions and
NaN values. The Numba kernel is a serial column loop and caches compiled code; it
does not use `parallel=True`.

The NumPy fallback builds a running maximum and a drawdown array:

```python
fill = vals.copy()
fill[np.isnan(vals)] = -np.inf
np.maximum.accumulate(fill, axis=0, out=fill)
dd = vals / fill - 1.0
dd_min = np.nanmin(dd, axis=0)
```

It finds the first trough where `dd == dd_min` with `np.argmax` over boolean
equality, then uses `np.searchsorted` on the running maximum to recover the
earliest peak position. Both paths return the same five quantities: peak
position, trough position, peak value, trough value and drawdown fraction.

### Example: drawdown from levels

```python
levels = pd.DataFrame(
    {"A": [100.0, 120.0, 90.0, 110.0]},
    index=["D1", "D2", "D3", "D4"],
)
out = levels.analysis.maxdown(iscumprod=True)
assert out.loc["start", "A"] == "D2"
assert out.loc["end", "A"] == "D3"
assert out.loc["start_value", "A"] == 120.0
assert out.loc["end_value", "A"] == 90.0
assert np.isclose(out.loc["pct", "A"], -0.25)
```

With returns instead of levels:

```python
returns = pd.DataFrame({"A": [0.10, 0.20, -0.25]}, index=["D1", "D2", "D3"])
out = returns.analysis.maxdown()
assert np.isclose(out.loc["start_value", "A"], 1.32)
assert np.isclose(out.loc["end_value", "A"], 0.99)
assert np.isclose(out.loc["pct", "A"], -0.25)
```

The wealth index is `1.10`, `1.32`, `0.99`; the peak-to-trough decline is 25
percent. `DataFrame.analysis.maxdown()` defaults to this returns mode.

## Sharpe ratio

`sharpe()` uses:

```python
x = df_obj if not iscumprod else df_obj.pct_change(fill_method=None)
y = x.mean() / x.std()
if periods is not None:
    periods = min(len(x), periods)
    y = y * (periods ** 0.5)
y.name = f'sharpe_ratio(periods={periods})'
return y
```

The ratio uses sample standard deviation (ddof=1). With `iscumprod=True`, the
input is treated as cumulative levels and converted with `pct_change`; missing
observations are not forward-filled. With `iscumprod=False`, the input is treated
as periodic returns. Annualization uses `sqrt(min(len(x), periods))`, so a short
sample limits the multiplier even when a longer `periods` is requested.
`periods=None` skips annualization; the name still records `periods=None`.

```python
returns = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]})
raw = returns.analysis.sharpe(periods=None)
annualized = returns.analysis.sharpe(periods=4)
assert np.isclose(raw["A"], 1.9364916731)
assert np.isclose(annualized["A"], 3.8729833462)
```

The first value is `mean / std`, and the second multiplies it by `sqrt(4)`.
The function does not add a separate guard for zero volatility.

## Effective group score

`effective()` assumes columns are already ordered from low to high factor group:

```python
x = df_obj.diff(axis=1)
x = np.sign(x) * x ** 2
x = x.sum(axis=1)
return x
```

Each row is the sum of signed squared changes between adjacent columns. The first
column has no predecessor. Increasing group returns produce a positive score;
decreasing returns produce a negative score.

```python
groups = pd.DataFrame(
    {"low": [0.10, 0.30], "mid": [0.20, 0.20], "high": [0.30, 0.10]},
    index=["R1", "R2"],
)
score = groups.analysis.effective()
assert np.allclose(score.to_numpy(), [0.02, -0.02])
```

Row R1 has adjacent changes 0.1 and 0.1, giving two positive 0.01 contributions.
Row R2 has two negative 0.1 changes, giving two negative 0.01 contributions.

## Invariants

- `maxdown()` returns one column per input column and always uses the named rows
  `start`, `start_value`, `end`, `end_value`, `pct`.
- `pct` is negative for a decline. Equal best drawdowns retain the first trough
  and the earliest peak position.
- Zero levels and zero wealth after compounding are missing. A zero periodic
  return itself is not missing. In returns mode original missing rows are restored
  to NA after wealth compounding.
- Core and Series maxdown default to levels mode; DataFrame maxdown defaults to
  returns mode. Core sharpe defaults to levels mode; both sharpe accessors default
  to returns mode.
- `effective()` never sorts columns. Callers supply the ordering.
- Numba caching stores compiled code, not computed results. The NumPy fallback is
  used when Numba cannot be imported.

## Source map

| Component | Source |
|---|---|
| Numba maxdown kernel | [core.py](../core.py#L20-L100) |
| NumPy maxdown fallback | [core.py](../core.py#L102-L152) |
| maxdown orchestration | [core.py](../core.py#L154-L236) |
| sharpe | [core.py](../core.py#L239-L308) |
| effective | [core.py](../core.py#L311-L355) |
| Series accessor | [main.py](../main.py#L16-L46) |
| DataFrame accessor | [main.py](../main.py#L50-L85) |

---

# 技术说明: 量化分析 (analysis)

## 架构

`analysis` 将公开访问器与三个核心计算分离:

```
analysis/
├── core.py    # maxdown, sharpe, effective
├── main.py    # Series.analysis 与 DataFrame.analysis 访问器
├── dev.py     # 开发占位文件
└── docs/      # 本四文件手册
```

`core.py` 可选导入 Numba:

```python
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
```

有 Numba 时, `maxdown` 使用 `@njit(cache=True)` 装饰的 `_maxdown_numba`;
否则使用 NumPy 回退 `_maxdown_numpy`.

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 输出/交接 |
|---|---|---|---|
| Series 访问器 | `main.py` | 将 Series 转成单列 DataFrame 并转发默认值 | DataFrame 或 Series |
| DataFrame 访问器 | `main.py` | 转发 DataFrame 参数 | DataFrame 或 Series |
| 回撤编排 | `core.maxdown` | 准备净值/收益, 调用内核, 把位置映射回标签 | 五行 DataFrame |
| Numba 回撤内核 | `_maxdown_numba` | 逐列扫描峰值, 谷值和最佳回撤 | 位置和数值数组 |
| NumPy 回退 | `_maxdown_numpy` | 用运行最大值和向量化归约计算同样结果 | 位置和数值数组 |
| 夏普比率 | `core.sharpe` | 净值转收益, 计算均值/标准差并年化 | Series |
| effective 得分 | `core.effective` | 对相邻有序列求带符号平方和 | Series |

访问器直接调用:

```python
# main.py
# Series.analysis
return maxdown(self._obj.to_frame(), iscumprod=iscumprod)
return sharpe(self._obj.to_frame(), iscumprod, periods)

# DataFrame.analysis
return maxdown(self._obj, iscumprod=iscumprod)
return sharpe(self._obj, iscumprod, periods)
return effective(self._obj)
```

核心输出:

- `maxdown`: 行名为 `start`, `start_value`, `end`, `end_value`, `pct` 的
  DataFrame, 列与输入列一致.
- `sharpe`: 以输入列为索引的 Series, 名称中包含有效年化周期数.
- `effective`: 与输入行索引一致的 Series.

## 最大回撤

`maxdown()` 先确定输入表示:

```python
if not iscumprod:
    x = df_obj.add(1, fill_value=0).cumprod().replace(0, np.nan)
    x[df_obj.isnull()] = pd.NA
else:
    x = df_obj.replace(0, np.nan)
```

净值模式直接使用输入, 零净值视为缺失. 收益模式在复利时把缺失收益暂时视为
因子 1.0, 复利后再把原始缺失行恢复为 NA. 零周期收益本身不缺失, 复利后的零
财富视为缺失. 选中的 Numba 或
NumPy 路径接收一个缺失处为 NaN 的 float64 数组.

Numba 内核为每列维护运行峰值:

```python
peak = -np.inf
best_dd, best_i, peak_at_best = np.inf, -1, np.nan
for i in range(n):
    v = vals[i, j]
    if v != v:
        continue
    if v > peak:
        peak = v
    dd = v / peak - 1.0
    if dd < best_dd:
        best_dd, best_i, peak_at_best = dd, i, peak
```

严格 `dd < best_dd` 保证多个相同回撤时保留首个谷值. 第二次扫描在谷值之前寻找
该峰值的首次出现:

```python
up_i = -1
for i in range(best_i + 1):
    if vals[i, j] == peak_at_best:
        up_i = i
        break
```

`pct` 是峰谷之间的分数收益, 从 120 跌到 90 时是
`90 / 120 - 1 = -0.25`. 全无有效值的列得到 -1 位置和 NaN 数值. Numba 内核是
逐列串行循环, 只缓存编译产物, 未使用 `parallel=True`.

NumPy 回退先构造运行最大值和回撤数组:

```python
fill = vals.copy()
fill[np.isnan(vals)] = -np.inf
np.maximum.accumulate(fill, axis=0, out=fill)
dd = vals / fill - 1.0
dd_min = np.nanmin(dd, axis=0)
```

它用布尔等式和 `np.argmax` 找到首个与 `dd_min` 相等的谷值, 再在运行最大值上
用 `np.searchsorted` 找回最早峰值位置. 两条路径都返回峰值位置, 谷值位置,
峰值, 谷值和回撤比例.

### 示例: 由净值计算回撤

```python
levels = pd.DataFrame(
    {"A": [100.0, 120.0, 90.0, 110.0]},
    index=["D1", "D2", "D3", "D4"],
)
out = levels.analysis.maxdown(iscumprod=True)
assert out.loc["start", "A"] == "D2"
assert out.loc["end", "A"] == "D3"
assert out.loc["start_value", "A"] == 120.0
assert out.loc["end_value", "A"] == 90.0
assert np.isclose(out.loc["pct", "A"], -0.25)
```

由周期收益计算:

```python
returns = pd.DataFrame({"A": [0.10, 0.20, -0.25]}, index=["D1", "D2", "D3"])
out = returns.analysis.maxdown()
assert np.isclose(out.loc["start_value", "A"], 1.32)
assert np.isclose(out.loc["end_value", "A"], 0.99)
assert np.isclose(out.loc["pct", "A"], -0.25)
```

净值依次为 `1.10`, `1.32`, `0.99`, 峰谷跌幅为 25%.
`DataFrame.analysis.maxdown()` 默认采用收益模式.

## 夏普比率

`sharpe()` 的核心是:

```python
x = df_obj if not iscumprod else df_obj.pct_change(fill_method=None)
y = x.mean() / x.std()
if periods is not None:
    periods = min(len(x), periods)
    y = y * (periods ** 0.5)
y.name = f'sharpe_ratio(periods={periods})'
return y
```

比率使用样本标准差 (ddof=1). `iscumprod=True` 时把输入当作累计净值并用
`pct_change` 转成收益, 不做前向填充; `iscumprod=False` 时直接按周期收益处理.
年化乘数为 `sqrt(min(len(x), periods))`, 因此短样本会限制年化倍数.
`periods=None` 不做年化; 名称仍记录 `periods=None`.

```python
returns = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]})
raw = returns.analysis.sharpe(periods=None)
annualized = returns.analysis.sharpe(periods=4)
assert np.isclose(raw["A"], 1.9364916731)
assert np.isclose(annualized["A"], 3.8729833462)
```

第一个值是 `mean / std`, 第二个再乘以 `sqrt(4)`. 函数没有为零波动率添加单独
保护.

## effective 分组得分

`effective()` 假定列已经按因子分组从低到高排序:

```python
x = df_obj.diff(axis=1)
x = np.sign(x) * x ** 2
x = x.sum(axis=1)
return x
```

每行是相邻列带符号平方差之和. 第一列没有前项. 组收益递增产生正分, 递减产生
负分.

```python
groups = pd.DataFrame(
    {"low": [0.10, 0.30], "mid": [0.20, 0.20], "high": [0.30, 0.10]},
    index=["R1", "R2"],
)
score = groups.analysis.effective()
assert np.allclose(score.to_numpy(), [0.02, -0.02])
```

R1 行的相邻变化为 0.1 和 0.1, 贡献两个正 0.01; R2 行为两个负 0.1, 贡献两个
负 0.01.

## 不变量

- `maxdown()` 对每个输入列返回一列, 行名固定为
  `start`, `start_value`, `end`, `end_value`, `pct`.
- `pct` 表示下跌时为负. 相同最佳回撤保留首个谷值和最早峰值位置.
- 零净值及收益模式复利后的零财富视为缺失; 零周期收益本身不缺失. 收益模式在
  复利后把原始缺失行恢复为 NA.
- 核心和 Series maxdown 默认净值模式; DataFrame maxdown 默认收益模式. 核心
  sharpe 默认净值模式, 两个 sharpe 访问器默认收益模式.
- `effective()` 不会排序; 排序由调用者保证.
- Numba 缓存编译产物而非计算结果. 无法导入 Numba 时使用 NumPy 回退.

## 源码地图

| 组件 | 源码 |
|---|---|
| Numba 回撤内核 | [core.py](../core.py#L20-L100) |
| NumPy 回退回撤 | [core.py](../core.py#L102-L152) |
| maxdown 编排 | [core.py](../core.py#L154-L236) |
| sharpe | [core.py](../core.py#L239-L308) |
| effective | [core.py](../core.py#L311-L355) |
| Series 访问器 | [main.py](../main.py#L16-L46) |
| DataFrame 访问器 | [main.py](../main.py#L50-L85) |
