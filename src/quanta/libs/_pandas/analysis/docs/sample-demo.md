# Sample/Demo: Quantitative Analysis (analysis)

These examples use only in-memory Series and DataFrames. Run them in an
environment where `import quanta` works; they do not read or write a database or
network service.

## 1. Maximum drawdown from levels

```python
import numpy as np
import pandas as pd
import quanta

levels = pd.DataFrame(
    {"A": [100.0, 120.0, 90.0, 110.0]},
    index=["D1", "D2", "D3", "D4"],
)
drawdown = levels.analysis.maxdown(iscumprod=True)
assert drawdown.loc["start", "A"] == "D2"
assert drawdown.loc["start_value", "A"] == 120.0
assert drawdown.loc["end", "A"] == "D3"
assert drawdown.loc["end_value", "A"] == 90.0
assert np.isclose(drawdown.loc["pct", "A"], -0.25)
```

`Series.analysis.maxdown()` defaults to `iscumprod=True` and returns the same
five-row statistics as a one-column DataFrame.

## 2. Maximum drawdown from periodic returns

```python
returns = pd.DataFrame(
    {"A": [0.10, 0.20, -0.25]},
    index=["D1", "D2", "D3"],
)
drawdown = returns.analysis.maxdown()
assert np.isclose(drawdown.loc["start_value", "A"], 1.32)
assert np.isclose(drawdown.loc["end_value", "A"], 0.99)
assert np.isclose(drawdown.loc["pct", "A"], -0.25)
```

`DataFrame.analysis.maxdown()` defaults to `iscumprod=False`, so returns are
compounded into a wealth index before the drawdown scan.

## 3. Sharpe ratio

```python
returns = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]})
raw = returns.analysis.sharpe(periods=None)
annualized = returns.analysis.sharpe(periods=4)
assert np.isclose(raw["A"], 1.9364916731)
assert np.isclose(annualized["A"], 3.8729833462)
```

Both accessors default to `iscumprod=False`. With four observations, the
effective annualization multiplier is `sqrt(min(4, periods))`. `periods=None`
skips annualization.

## 4. Effective group score

```python
groups = pd.DataFrame(
    {"low": [0.10, 0.30], "mid": [0.20, 0.20], "high": [0.30, 0.10]},
    index=["R1", "R2"],
)
score = groups.analysis.effective()
assert np.allclose(score.to_numpy(), [0.02, -0.02])
```

The columns are already ordered from low to high factor group. Each row sums
`sign(diff) * diff ** 2` over adjacent columns; the first column has no
predecessor.

---

# 示例: 量化分析 (analysis)

这些示例只使用内存中的 Series 和 DataFrame. 请在能成功 `import quanta` 的
环境中运行; 示例不会读取或写入数据库或网络服务.

## 1. 由净值计算最大回撤

```python
import numpy as np
import pandas as pd
import quanta

levels = pd.DataFrame(
    {"A": [100.0, 120.0, 90.0, 110.0]},
    index=["D1", "D2", "D3", "D4"],
)
drawdown = levels.analysis.maxdown(iscumprod=True)
assert drawdown.loc["start", "A"] == "D2"
assert drawdown.loc["start_value", "A"] == 120.0
assert drawdown.loc["end", "A"] == "D3"
assert drawdown.loc["end_value", "A"] == 90.0
assert np.isclose(drawdown.loc["pct", "A"], -0.25)
```

`Series.analysis.maxdown()` 默认 `iscumprod=True`, 返回同样的五行统计量
单列 DataFrame.

## 2. 由周期收益计算最大回撤

```python
returns = pd.DataFrame(
    {"A": [0.10, 0.20, -0.25]},
    index=["D1", "D2", "D3"],
)
drawdown = returns.analysis.maxdown()
assert np.isclose(drawdown.loc["start_value", "A"], 1.32)
assert np.isclose(drawdown.loc["end_value", "A"], 0.99)
assert np.isclose(drawdown.loc["pct", "A"], -0.25)
```

`DataFrame.analysis.maxdown()` 默认 `iscumprod=False`, 因此先把收益复利成
净值再扫描回撤.

## 3. 夏普比率

```python
returns = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]})
raw = returns.analysis.sharpe(periods=None)
annualized = returns.analysis.sharpe(periods=4)
assert np.isclose(raw["A"], 1.9364916731)
assert np.isclose(annualized["A"], 3.8729833462)
```

两个访问器默认 `iscumprod=False`. 四个观测下, 有效年化乘数为
`sqrt(min(4, periods))`. `periods=None` 不做年化.

## 4. effective 分组得分

```python
groups = pd.DataFrame(
    {"low": [0.10, 0.30], "mid": [0.20, 0.20], "high": [0.30, 0.10]},
    index=["R1", "R2"],
)
score = groups.analysis.effective()
assert np.allclose(score.to_numpy(), [0.02, -0.02])
```

列已按因子分组从低到高排序. 每行对相邻列计算
`sign(diff) * diff ** 2` 并求和; 第一列没有前项.
