# Sample/Demo: Statistical Modeling (stats)

These examples use only in-memory DataFrames. Run them in an environment where
`import quanta` works; they do not read or write a database or network service.

## 1. Standardization, z-scores and dummies

```python
import numpy as np
import pandas as pd
import quanta

values = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0]})
z = values.stats.z()
assert np.allclose(z.to_numpy(), [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])

raw = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
gauss = raw.stats.standard()
assert np.allclose(gauss.iloc[0], [-0.70710678, 0.70710678])
uniform = raw.stats.standard(method="uniform", rank=(0, 1))
assert np.allclose(uniform.iloc[0], [0.5, 1.0])

dummies = pd.Series(["a", "b", "a"], name="s").stats.const(prefix="ind", sep="_")
assert dummies.columns.tolist() == ["ind_a", "ind_b"]
```

DataFrame.stats.standard defaults to `axis=1`; `z()` uses full-sample pandas
mean/std (ddof=1) along axis 0 when `periods` is None.

## 2. Window OLS

```python
ols_data = pd.DataFrame({
    "y": [1.0, 3.0, 5.0, 7.0],
    "x": [0.0, 1.0, 2.0, 3.0],
})
results = ols_data.stats.OLS(roll=2, min_periods=2)
assert len(results) == 3
assert np.allclose([r.params["x"] for r in results], 2.0)
assert np.allclose([r.params["const"] for r in results], 1.0)
```

The first column is the response. The accessor default `returns=list` collects all
windows; each result is a statsmodels WLS result object.

## 3. Cross-sectional neutralization

```python
index = pd.to_datetime(["2024-01-02"])
assets = list("ABCDEFG")
x = pd.DataFrame([np.arange(7.0)], index=index, columns=assets)
y = 1.0 + 2.0 * x
fit = y.stats.neutral(x=x, const=True, neu_axis=1, l2=0, resid=True)
assert np.isclose(fit.params.loc[index[0], "const"], 1.0)
assert np.isclose(fit.params.loc[index[0], "x"], 2.0)
assert np.allclose(fit.resid.to_numpy(), 0.0)
```

Seven assets give the minimum sample count for an intercept plus one factor in
nonrolling mode. The accessor default `l2=1e-7` is overridden with `l2=0` for the
exact fit.

## 4. Rolling neutralization and lazy residuals

```python
index = pd.Index(["D1", "D2", "D3", "D4", "D5", "D6"])
y = pd.DataFrame({"A": [1.0, 3.0, 5.0, 7.0, 9.0, 12.0]}, index=index)
market = pd.Series(np.arange(6.0), index=index)
fit = y.stats.neutral(
    market=market, neu_axis=0, periods=5, l2=0, dtype="float64"
)
assert np.allclose(fit.params[("const", "A")].iloc[-2:], [1.0, 0.6])
assert np.allclose(fit.params[("market", "A")].iloc[-2:], [2.0, 2.2])

resid = fit.resid
assert resid.values.shape == (2, 1, 5)
assert np.allclose(resid.std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.centered_std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.values[1, 0], [0.2, 0.0, -0.2, -0.4, 0.4])
```

`fit.resid` is a lazy `rolling_residual`. `.std()` is the uncentered, unweighted
RMS; `.centered_std()` uses ddof=0 by default. `.values` materializes the full
window cube on each access.

## 5. Exposure adjustment

```python
index = pd.to_datetime(["2024-01-02"])
assets = list("ABCDEFGHI")
factor = pd.DataFrame([np.arange(9.0)], index=index, columns=assets)
value = pd.DataFrame(
    [[1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0]],
    index=index,
    columns=assets,
)
adjusted = value.stats.expose((factor, 0.5), max_iter=1)
assert adjusted.shape == value.shape
```

The call prints `factor_1: expose -> <0.5547> with hope <0.5>` for this synthetic
case. The printed correlation need not equal the target within the pass limit.

---

# 示例: 统计建模 (stats)

这些示例只使用内存中的 DataFrame. 请在能成功 `import quanta` 的环境中运行;
示例不会读取或写入数据库或网络服务.

## 1. 标准化, z-score 与虚拟变量

```python
import numpy as np
import pandas as pd
import quanta

values = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0]})
z = values.stats.z()
assert np.allclose(z.to_numpy(), [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])

raw = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
gauss = raw.stats.standard()
assert np.allclose(gauss.iloc[0], [-0.70710678, 0.70710678])
uniform = raw.stats.standard(method="uniform", rank=(0, 1))
assert np.allclose(uniform.iloc[0], [0.5, 1.0])

dummies = pd.Series(["a", "b", "a"], name="s").stats.const(prefix="ind", sep="_")
assert dummies.columns.tolist() == ["ind_a", "ind_b"]
```

DataFrame.stats.standard 默认 `axis=1`; `periods` 为 None 时, `z()` 沿轴 0
使用全样本 pandas 均值和标准差 (ddof=1).

## 2. 窗口 OLS

```python
ols_data = pd.DataFrame({
    "y": [1.0, 3.0, 5.0, 7.0],
    "x": [0.0, 1.0, 2.0, 3.0],
})
results = ols_data.stats.OLS(roll=2, min_periods=2)
assert len(results) == 3
assert np.allclose([r.params["x"] for r in results], 2.0)
assert np.allclose([r.params["const"] for r in results], 1.0)
```

第一列是响应. 访问器默认 `returns=list`, 收集所有窗口; 每个结果是 statsmodels
WLS 结果对象.

## 3. 横截面中性化

```python
index = pd.to_datetime(["2024-01-02"])
assets = list("ABCDEFG")
x = pd.DataFrame([np.arange(7.0)], index=index, columns=assets)
y = 1.0 + 2.0 * x
fit = y.stats.neutral(x=x, const=True, neu_axis=1, l2=0, resid=True)
assert np.isclose(fit.params.loc[index[0], "const"], 1.0)
assert np.isclose(fit.params.loc[index[0], "x"], 2.0)
assert np.allclose(fit.resid.to_numpy(), 0.0)
```

七只资产满足非滚动模式下截距加一个因子的最低样本数. 访问器默认
`l2=1e-7`, 这里用 `l2=0` 得到精确拟合.

## 4. 滚动中性化与延迟残差

```python
index = pd.Index(["D1", "D2", "D3", "D4", "D5", "D6"])
y = pd.DataFrame({"A": [1.0, 3.0, 5.0, 7.0, 9.0, 12.0]}, index=index)
market = pd.Series(np.arange(6.0), index=index)
fit = y.stats.neutral(
    market=market, neu_axis=0, periods=5, l2=0, dtype="float64"
)
assert np.allclose(fit.params[("const", "A")].iloc[-2:], [1.0, 0.6])
assert np.allclose(fit.params[("market", "A")].iloc[-2:], [2.0, 2.2])

resid = fit.resid
assert resid.values.shape == (2, 1, 5)
assert np.allclose(resid.std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.centered_std()[:, 0], [0.0, np.sqrt(0.08)])
assert np.allclose(resid.values[1, 0], [0.2, 0.0, -0.2, -0.4, 0.4])
```

`fit.resid` 是延迟 `rolling_residual`. `.std()` 返回未去均值, 未加权均方根;
`.centered_std()` 默认以 ddof=0 计算去均值标准差. `.values` 每次访问都会展开
## 5. 暴露调整

```python
index = pd.to_datetime(["2024-01-02"])
assets = list("ABCDEFGHI")
factor = pd.DataFrame([np.arange(9.0)], index=index, columns=assets)
value = pd.DataFrame(
    [[1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0]],
    index=index,
    columns=assets,
)
adjusted = value.stats.expose((factor, 0.5), max_iter=1)
assert adjusted.shape == value.shape
```

该调用在合成数据上打印
`factor_1: expose -> <0.5547> with hope <0.5>`. 在轮次上限内, 最终相关不保证
等于目标值.
