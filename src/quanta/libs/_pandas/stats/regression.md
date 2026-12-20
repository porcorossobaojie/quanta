# Regression：从 `neutral_old` 到 `neutral`

## 摘要：原来的代码想做什么？

**给定一张「交易日 × 股票」的表 `y`，用一个或多个因子解释它，既保留解释关系，也保留没有被解释的部分。** 前者是回归系数 `params`，后者是残差 `resid`。两种常见用法的区别在于，哪些观测被放进同一次回归。

| 想回答的问题 | 调用 | 一次回归用哪些样本 | 通常取什么结果 |
|---|---|---|---|
| 今天的反转因子里，有多少和最近三日收益有关？ | `factor.stats.neutral(ret3=returns.rolling(3).mean())` | 同一天的多只股票 | `.resid`：每只股票剔除该暴露后的因子值 |
| 同一只股票在过去 252 天对市场有多敏感？ | `returns.stats.neutral(market=market, neu_axis=0, periods=252)` | 同一只股票连续 252 个交易行 | `.params.market`：滚动 Beta；`.resid.std()`：窗口内残差均方根 |

用一个解释变量表示，两者都在做 `y = α + βx + e`。例如，今天某只股票的原始因子为 8，模型用截距和因子暴露解释了 7，那么残差就是 `8 - 7 = 1`。这个 `1` 本身就可以继续参与排序、合成或下一次回归，因此**残差不是只能用来算波动率的中间变量**。

新版改变的是计算过程：原版把数据拼成三维数组，逐窗口重新求解，再根据需要一次性生成全部残差；新版把各输入分开保存，能复用的窗口统计量就复用，最后按调用者需要返回残差。以下讨论的是 [DataFrame 的 `stats.neutral` 接口](./main.py#L64-L96)，不是另一个 `stats.OLS` 接口。

## 1. 原版代码：先看数据怎样从 `raw` 变成 `params` 和 `resids`

以下为 [测试目录中的 `neutral_old`](../../../../../tests/neutral_reference.py#L242-L388)，仅省略双语 docstring。注意这里是**底层函数**，默认 `l2=0, resid=False`。生产环境只保留 `df.stats.neutral()`。测试模块的 `legacy.neutral(frame, ...)` 复现旧访问器的默认参数，两者均为 `l2=1e-7, resid=True`。下文手算会显式传入 `l2=0`，便于核对。

```python
def neutral_old(
    df_obj: pd.DataFrame,
    const: bool = True,
    neu_axis: int = 1,
    periods: Optional[int] = None,
    w: Optional[np.ndarray] = None,
    l2: float = 0,
    resid: bool = False,
    dtype: Any = None,
    **key_factors: pd.DataFrame
) -> Any:
    # 数据对齐
    dtype = 'float32' if periods is not None else ('float64' if dtype is None else dtype)
    l2 = np.array(l2).astype(dtype)
    raw = (
        {'__y__': df_obj} |
        ({'const': pd.DataFrame().reindex_like(df_obj).fillna(1)} if const else {}) |
        {i:j.reindex_like(df_obj) for i,j in key_factors.items()}
    )
    # 权重调整成3d并对齐(jit传入的数组的维度必须一致,不能一个3d一个1d)
    if isinstance(w, pd.DataFrame):
        w = w.reindex_like(df_obj).fillna(0).values[np.newaxis, :, :].astype(dtype)
    else:
        if w is not None:
            if w.ndim == 1:
                w = np.array(w)[np.newaxis, :, np.newaxis] if neu_axis==0 else np.array(w)[np.newaxis, np.newaxis, :].astype(dtype)
            elif w.ndim == 2:
                w = np.array(w)[np.newaxis, :, :].astype(dtype)

    # 根据neu_axis进行转置
    trans_dic = {
        (0, 3, 0): [1, 2, 0],
        (1, 3, 0): [2, 1, 0],
        (0, 3, 1): [2, 1, 0],
        (1, 3, 1): [1, 2, 0],
    }
    vals = np.array([i.values for i in raw.values()], dtype=dtype)
    vals = vals.transpose(*trans_dic.get((neu_axis, vals.ndim, periods is None)))
    w = w.transpose(*trans_dic.get((neu_axis, w.ndim, periods is None))) if w is not None else w

    # 根据权重情况决定调用函数

    labels = {
        1: {'index': df_obj.columns, 'columns':df_obj.index},
        0: {'index': df_obj.index, 'columns':df_obj.columns},
    }

    if periods is not None:
        func_dic = {
            None: fast_ols_3d,
            3:fast_wls_w3d
        }
        func = func_dic.get(w if w is None else w.ndim, fast_ols_3d)
        params = np.full((vals.shape[0], vals.shape[1], vals.shape[2]-1), np.nan, dtype=dtype)
        for p in range(periods, vals.shape[0] + 1):
            data_3d = vals[p-periods:p, :, :]
            weights = w[p-periods:p, :, :] if (w is not None and w.shape[0] != periods) else w
            params[p-1, :, :] = func(data_3d, weights, l2)
        if resid:
            resids = (
                sliding_window_view(vals[:, :, 0], window_shape=periods, axis=0) -
                np.einsum(
                    "rckw, rck -> rcw",
                    sliding_window_view(vals[:, :, 1:], window_shape=periods, axis=0), params[periods-1:], optimize=True)
                )
            resids = resids.transpose(1, 0, 2) if neu_axis == 1 else resids
            resids = dict_to_dataclass({'index': df_obj.index[-resids.shape[0]:], 'columns': df_obj.columns[-resids.shape[1]:], 'values': resids, 'std': fast_std}, name='resid')
        params = {
            j: pd.DataFrame(
                params[:, :, i],
                index=labels[neu_axis]['index'],
                columns=labels[neu_axis]['columns']
            )
            for i,j in enumerate(list(raw.keys())[1:])
            }
        if neu_axis == 1:
            params = {i:j.T for i,j in params.items()}
        params = pd.concat(params, axis=1)
    else:
        params = fast_wls(vals, w, l2)
        if resid:
            resids = vals[:, :, 0] - np.einsum("rck, rk -> rc", vals[:, :, 1:], params)
            resids = resids if neu_axis == 1 else resids.T
            resids = pd.DataFrame(resids, index=df_obj.index, columns=df_obj.columns)
        params = pd.DataFrame(params, index=df_obj.axes[int(not bool(neu_axis))], columns=list(raw.keys())[1:])

    result = dict_to_dataclass({'params':params, 'resid': resids if resid else None}, name='Neutral')
    return result
```

原版最值得跟踪的是这几个变量。假设输入有 `T` 个交易日、`S` 只股票，`K` 是待估系数个数，包含启用的截距，`P` 是窗口长度。

| 原版变量 | 例子 | 它代表什么 |
|---|---|---|
| `raw` | `{'__y__': y, 'const': ones, 'market': x}` | 把响应变量、截距、因子放在同一个字典里，顺序决定后面每一列的含义 |
| `vals` | 堆叠后、转置前为 `(K+1, T, S)` | 第 0 层是 `y`，其余是设计矩阵 `X` 的各列 |
| `data_3d` | `neu_axis=0` 时为 `(P, S, K+1)` | 当前窗口内全部股票的数据；`data_3d[:, s, :]` 是股票 `s` 的一次回归 |
| `params[p-1]` | 当前窗口结束行的 `S × K` 个系数 | 旧循环里小写 `p` 是切片右端，不是固定窗口长度 `periods` |
| `resids` | 不滚动时为 `T × S`；沿日期滚动时为 `(T-P+1, S, P)` | 一个样本只有一个非滚动残差；滚动时同一天可被多套系数解释 |

原版循环里 `func(...)` 才是真正求系数的地方。以 [原版滚动 OLS](../../../../../tests/neutral_reference.py#L151-L162) 为例，下面是它通过有效样本检查后的求解部分：

```python
y = slice_data[valid_mask, 0]
x = slice_data[valid_mask, 1:]
xTx = x.T @ x
xTy = x.T @ y

if l2_bool:
    betas[i] = np.linalg.solve(xTx, xTy)
else:
    for j in range(xTx.shape[0]):
        xTx[j,j] = l2 + xTx[j,j]
    betas[i] = np.linalg.solve(xTx, xTy)
```

读新版时，只要追踪三件事：`xTx` 和 `xTy` 在哪里累加？哪一天写入这组系数？最后如何得到 `y - Xβ`？

## 2. 新版如何逐段复现原版？

新版入口仍是 [core.neutral](./core.py#L368-L460)。它把原来一个函数中的工作拆成三部分：[_neutral.py](./_neutral.py#L93-L151) 组织数据和输出，[_regression.py](./_regression.py#L19-L158) 求系数，[_residual.py](./_residual.py#L10-L192) 计算残差。下面按旧代码的执行顺序看，不必按文件顺序读。

### 2.1 `raw` 和 `reindex_like` → `y`、`xs`、`weights`

原版把 `y`、常数面板和所有因子当成同样大小的表。新版保留标签对齐，但不要求所有输入都先扩成整张表。

```python
# _neutral.py：每个输入单独对齐
names = (['const'] if const else []) + list(key_factors)
y = _array(df, df, neu_axis, p, dtype, rolling)
xs = tuple(_array(x, df, neu_axis, p, dtype, rolling) for x in key_factors.values())
weights = np.ones((1, 1), dtype=dtype) if w is None else _array(w, df, neu_axis, p, dtype, rolling)
```

| 原版做法 | 新版对应物 | 为什么可以这样做 |
|---|---|---|
| `raw['__y__']` | `y` | 单独保存响应变量，不需要从堆叠后的第 0 列再拆出来 |
| `raw['const']` 是整张 1 | `const=True` 时在公式或单行设计向量中加入截距 | 每个样本的这一列永远是 1；仅截距模型另用共享常数向量 |
| `j.reindex_like(df_obj)` | `_array(...)` | DataFrame 按两轴标签对齐；标签相同则跳过重排 |
| 将市场指数复制到每只股票 | `market` 直接传带日期索引的 Series，内部只存一行 | 每只股票取同一天的市场收益，取到的值相同 |
| `w` 扩成三维 | `weights` 单独存放 | 无权重等价于全体权重为 1，传一个 `1 × 1` 的数组即可 |

[取值函数 `_at`](./_regression.py#L6-L16) 实际上只回答两个问题：是否各组共享第 0 行？应该按样本位置 `t` 还是按窗内位置 `t-start` 取数？

- **跟着日期走**：`market` 是某日真实市场收益，即使窗口移动，某日的数值也不变。`Series` 会先按样本轴的标签对齐。
- **跟着窗口走**：`np.arange(P)` 是每个窗口从 0 重新开始的趋势序号。同一天在下一个窗口里的序号会变。此时用长度 `P` 的一维 NumPy 数组，而不是日期索引的 Series。

### 2.2 `trans_dic` → 统一为「组 × 样本」

原版要按 `neu_axis` 和是否滚动选择四种转置方式。新版只区分两件事：**一组独立拟合一次，样本是这次回归沿哪个方向取数。**

| 原表 `y` 为日期 × 股票 | 谁是一组 | 组内样本 | 进入内核的 `y` |
|---|---|---|---|
| `neu_axis=1` | 一个交易日 | 当天所有股票 | `(T, S)`，不滚动时分批送入 |
| `neu_axis=0` | 一只股票 | 该股票的历史交易日 | `(S, T)`，不滚动时分批送入 |

`periods=None` 表示组内所有样本一起拟合；指定 `periods=P` 才沿样本轴滚动。**沿日期滚动要同时指定 `neu_axis=0`**，只填 `periods` 不会自动改成时间序列回归。

[非滚动 `_cross`](./_neutral.py#L64-L90) 先按组切块再转换数组。比如每天独立做一次截面回归，把 100 天分成两批计算，并不会把不同日期的股票混进同一条回归。

### 2.3 `fast_ols_3d`、`fast_wls_w3d`、`fast_wls` → `simple` 或 `multiple`

旧代码主要按「滚不滚动、有没有权重」选择函数。新版先看**解释变量的个数**（不把截距当一个额外因子），再判断统计量能否滚动更新。

设第 `i` 个样本的设计向量为 `rᵢ`，带截距的两因子情形是 `[1, sizeᵢ, bmᵢ]`。三个旧函数都可用下式理解：

```text
目标：最小化 Σ wᵢ (yᵢ - rᵢ β)² + λ Σ βⱼ²       λ = l2

原版 xTx  ↔  新版 gram = Σ wᵢ rᵢᵀ rᵢ = XᵀWX
原版 xTy  ↔  新版 rhs  = Σ wᵢ rᵢᵀ yᵢ = XᵀWy
求解：       (gram + λI) β = rhs
```

`w=None` 时各权重为 1。这里正则项也作用于截距。原版 [WLS](../../../../../tests/neutral_reference.py#L72-L92) 先将 `X` 和 `y` 同时乘 `sqrt(w)`，再做矩阵乘法；新版直接将每条贡献乘一次 `w`。两者都是 `w`，不是 `w²`。例如某个样本的 `x=2, y=3, w=4`，旧算法的 `xTy` 贡献为 `(2×2)×(3×2)=24`，新算法为 `4×2×3=24`。

#### 一个解释变量：用五个数代替矩阵

[一元内核 `simple`](./_regression.py#L19-L98) 中，最重要的五个变量可以直接填回原版矩阵：

```text
sw  = Σw       sx  = Σwx       sy  = Σwy
sxx = Σwx²     sxy = Σwxy

             ┌ sw   sx  ┐                 ┌ sy  ┐
XᵀWX       = │          │       XᵀWy    = │     │
             └ sx   sxx ┘                 └ sxy ┘
```

当 `const=True, l2=0` 时，把这个二元方程组消元，就得到下面的斜率和截距：

```python
mean = sx / sw
variance = sxx - mean * sx
covariance = sxy - mean * sy
slope = covariance / variance
intercept = (sy - slope * sx) / sw
```

这就是 `simple` 为什么不需要每个窗口都调用一次 `np.linalg.solve`。当 `l2 > 0` 时，源码的 `penalty` 对应两个对角元素都加上 `l2` 后的消元式；不带截距则直接算 `sxy / (sxx + l2)`。若 `x` 几乎不变，两个大数相减容易损失精度，内核会按中心化后的数据重新计算。

#### 多个解释变量：仍然解原来的方程组

[多元内核 `multiple`](./_regression.py#L101-L158) 的 `row` 就是原来 `x` 中的一行，`a` 是它的权重，`v` 是这条样本的 `y`。下面这几行对应原来的两次矩阵乘法：

```python
for i in range(k):
    z = a * row[i]
    rhs[i] += z * v                 # 原 x.T @ y 的第 i 项
    for h in range(i, k):
        gram[i, h] += z * row[h]    # 原 x.T @ x 的第 i、h 项
```

`gram[i,h]` 和 `gram[h,i]` 相同，所以只累计上三角。求解前再补下三角、加正则项，然后仍然调用 `np.linalg.solve(system, rhs)`。复用的是统计量，不是上一期的回归系数。

### 2.4 `for p in range(...)` → 移出旧样本，加入新样本

原版每走一天，都会把 `vals[p-periods:p]` 交给回归函数。相邻两个 252 日窗口共享 251 天，如果这些样本对方程组的贡献没有变化，就不必重新加 251 次。

```text
上一窗  [ A  B  C  D  E ]       统计量：A + B + C + D + E
下一窗     [ B  C  D  E  F ]    新统计量 = 旧统计量 - A 的贡献 + F 的贡献
```

这里的 A 到 F 代表每条样本对五个和、或对 `gram` 与 `rhs` 的贡献，不是对收益率直接做减法。实际选择见 [衰减识别](./_neutral.py#L50-L61) 与 [内核分派](./_neutral.py#L128-L138)。

| 窗口移动后，保留的样本发生什么变化？ | 一元 `simple` | 多元 `multiple` |
|---|---|---|
| 等权，或权重跟着固定样本走，解释变量也固定 | 减旧加新 | 减旧加新 |
| 正的等比窗口权重，越近越重，解释变量固定 | 减旧 → 保留部分乘衰减系数 → 加新 | 逐窗重算 |
| 任意非等比窗口权重，或解释变量是窗内位置模板 | 逐窗重算 | 逐窗重算 |

例：权重模板 `[0.25, 0.5, 1]` 向前移动一格，原来的 `0.5, 1` 变为 `0.25, 0.5`，统一乘 `0.5` 即可。不能用同一个乘数得到新权重时，直接重算才正确。可递推的路径也会在 `start % P == 0` 时重建，避免浮点误差长期累积。

### 2.5 `params[p-1]` 和 `pd.concat` → 写回原始标签

假设 `P=5`，第一个窗口包含第 0 到第 4 行。原版写入 `params[4]`；新版内核将这组系数写到 `coef[group, 0, :]`，再在[组装结果时](./_neutral.py#L139-L151)补回前 4 个空位。

| `neu_axis=0` 的滚动输出 | 形状 | 第一组结果在哪里？ |
|---|---|---|
| `fit.params.market` | `(T, S)` | 第 `P-1` 行，前 `P-1` 行为 NaN |
| `fit.resid.std()` | `(T-P+1, S)` | 第 0 行，对应 `fit.resid.index[0] == y.index[P-1]` |
| `fit.resid.values` | `(T-P+1, S, P)` | `[0, s, :]` 是股票 `s` 首个窗口全部残差 |

因此滚动回归**包含系数所在行当天**。需要和日期对齐时，用 `pd.DataFrame(fit.resid.std(), index=fit.resid.index, columns=fit.resid.columns)`，而不是直接套全长的 `y.index`。

### 2.6 `einsum` → 非滚动仍返回表，滚动按需计算

原版的两条 `einsum` 都是在算 `y - Xβ`，差别是同一个样本要用几套系数解释。

**非滚动：** [cross_residual](./_residual.py#L10-L20) 把每一格的 `y` 减去截距和各因子贡献，直接写入和输入同形状的 DataFrame。假设你要在中性化后继续做排名，可以照旧写：

```python
fit = factor.stats.neutral(size=size, bm=bm)
ranked = fit.resid.rank(axis=1, pct=True)
```

**滚动：** 假设窗口为 5 天，第 3 天同时出现在第 0–4 天和第 1–5 天两个窗口中。它的 `x` 和 `y` 相同，但两个窗口的 `α` 和 `β` 可能不同，因此有两个残差。只保留每天一个末端残差，就无法复现原版的全部窗口统计。

新版的 [rolling_residual](./_residual.py#L110-L192) 保留输入快照和系数，等你选择用途。延迟生成不等于完全不占内存，它避免的是默认分配整个三维结果。

| 你的目的 | 新版写法 | 实际行为 |
|---|---|---|
| 只要参数 | `y.stats.neutral(..., resid=False)` | `fit.resid` 为 `None`，不为延迟残差保存输入快照 |
| 复现原版 `r.std(r.values)` | `r.std()` | 返回二维数组，计算未去均值的残差均方根，不生成整个三维数组 |
| 真正去均值后的标准差 | `r.centered_std(ddof=0)` | 分块调用 `nanstd` |
| 继续对每个窗口做其他计算 | `r.mean()`、`r.skew()`、`r.kurt()`、`r.apply(func)` | 分块计算，`func` 接收一维残差并返回标量 |
| 逐块读取完整窗口 | `r.iter_blocks()` | 每次只构造部分组的残差 |
| 确实需要全部原始残差 | `r.values` | 每次访问都展开完整三维数组，不缓存 |

这里 `r = fit.resid` 指滚动结果。**滚动的 `r.std()` 和非滚动 DataFrame 的 `.std()` 不是同一种统计量。** 前者沿用原版 `fast_std` 的 `sqrt(mean(e²))`，跳过 NaN，至少需要两个非空残差，不对残差再加权。后者仍是 Pandas 的标准差。比如残差 `[1, 3]`，均方根为 `√5`，去均值的总体标准差为 `1`。

为什么滚动一元回归算 `std()` 也能提速？[源码](./_residual.py#L36-L87) 把残差平方和展开，维护的是**未加权**的样本和：

```text
Σ(y - α - βx)² = Σy² - 2αΣy - 2βΣxy + nα² + 2αβΣx + β²Σx²
```

当解释变量随日期固定时，只需更新 `n、Σx、Σy、Σx²、Σxy、Σy²`，代入当前窗口的系数即可。接近完美拟合时会退回直接求残差平方和；多因子或窗口模板则[逐窗求平方和](./_residual.py#L90-L107)，也无需保留整块三维结果。

## 3. 用同一组数字手算两次回归

设一只股票有 6 个交易日，窗口 `P=5`，带截距、等权、`l2=0`。前 5 天完全符合 `y = 1 + 2x`，第 6 天的 `y` 比原直线高 1。

| 交易日 | D1 | D2 | D3 | D4 | D5 | D6 |
|---|---:|---:|---:|---:|---:|---:|
| 市场 `x` | 0 | 1 | 2 | 3 | 4 | 5 |
| 股票 `y` | 1 | 3 | 5 | 7 | 9 | 12 |

| 五个统计量 | `sw` | `sx` | `sy` | `sxx` | `sxy` |
|---|---:|---:|---:|---:|---:|
| D1–D5 | 5 | 10 | 25 | 30 | 70 |
| 移出 D1，减去 | 1 | 0 | 1 | 0 | 0 |
| 加入 D6，加上 | 1 | 5 | 12 | 25 | 60 |
| D2–D6 | 5 | 15 | 36 | 55 | 130 |

**原版**对第二个窗口重新构造矩阵，再解方程组：

```text
 5α + 15β = 36
15α + 55β = 130      →  α = 0.6，β = 2.2
```

**新版**用更新后的五个数直接代入：

```text
β = (130 - 15 × 36 / 5) / (55 - 15² / 5) = 2.2
α = (36 - 2.2 × 15) / 5                  = 0.6
```

两版首窗都得到 `(α, β) = (1, 2)`，第二窗都得到 `(0.6, 2.2)`。看看 **D2**：首窗解释它时，残差是 `3 - (1 + 2 × 1) = 0`；第二窗解释它时，变成 `3 - (0.6 + 2.2 × 1) = 0.2`。这就是为什么滚动残差必须保留“属于哪一个窗口”这一维。

第二窗的完整残差为 `[0.2, 0, -0.2, -0.4, 0.4]`，平方和为 `0.4`，因此 `r.std()` 的第二项为 `√(0.4/5) ≈ 0.282843`。

## 4. 可以直接运行的新旧版对照

下面的代码只依赖本地安装的 Quanta、NumPy 和 Pandas，不需要行情数据库。只在这个小例子中展开 `.values` 来核对结果。

```python
import numpy as np
import pandas as pd
import quanta  # 注册 .stats

index = pd.Index(['D1', 'D2', 'D3', 'D4', 'D5', 'D6'])
y = pd.DataFrame({'A': [1., 3., 5., 7., 9., 12.]}, index=index)
market = pd.Series(np.arange(6, dtype=float), index=index)
args = dict(neu_axis=0, periods=5, l2=0, const=True, resid=True)

# 旧版传同形 DataFrame；新版直接传共享 Series。
# 在 Quanta 仓库根目录运行，仅对照测试需要此导入。
import sys
sys.path.insert(0, 'tests')
import neutral_reference as legacy
before = legacy.neutral(y, market=market.to_frame('A'), **args)
after = y.stats.neutral(market=market, dtype='float64', **args)
np.testing.assert_allclose(after.params, before.params, atol=1e-5, rtol=1e-5)
np.testing.assert_allclose(after.resid.values, before.resid.values, atol=1e-5)
np.testing.assert_allclose(after.params.const['A'].iloc[4:], [1., 0.6])
np.testing.assert_allclose(after.params.market['A'].iloc[4:], [2., 2.2])
np.testing.assert_allclose(after.resid.std()[:, 0], [0., np.sqrt(0.08)], atol=1e-12)
print(after.params)
print(after.resid.values.round(6))

# 非滚动截面：一天七只股票，残差可以继续当 DataFrame 处理。
x = pd.DataFrame([np.arange(7, dtype=float)], columns=list('ABCDEFG'))
signal = 1 + 2 * x + np.array([[1., -2., 1., 0., 0., 0., 0.]])
fit = signal.stats.neutral(size=x, l2=0)
assert isinstance(fit.resid, pd.DataFrame)
np.testing.assert_allclose(fit.resid.iloc[0], [1, -2, 1, 0, 0, 0, 0], atol=1e-12)
print(fit.resid)
```

## 5. 对照时最容易误判的几处差异

1. **样本数门槛。** 设 `K` 包括截距。滚动至少需要 `2K+1` 条有效样本，非滚动至少需要 `2(K+1)+1` 条。带截距的一元模型分别是 5 和 7，这正是上面两个例子的长度。不是有两条数据就一定能得到一条直线。
2. **哪些样本参与拟合。** 新版要求 `y`、所有解释变量及权重有限，且权重为正。旧滚动实现只在部分输入上检查 NaN，因此异常权重或无穷值下不保证新旧逐值相同。权重用于拟合，不直接作为残差的掩码；只要预测和观测可用，零权重样本也可以有残差。
3. **数据精度。** 旧滚动实现强制 `float32`；新版滚动默认 `float32`，可显式选 `float64`，非滚动默认 `float64`。累加顺序也不同。比较时先对齐标签和 NaN 位置，再用浮点容差核对系数和残差。
4. **奇异窗口。** 当 `l2=0` 且带截距的 `x` 完全恒定时，截距与斜率无法分别识别。新版将相应窗口标为 NaN，不应把它理解为斜率为 0。

## 6. 阅读与回归测试入口

| 想核对的内容 | 代码位置 |
|---|---|
| 公开参数、默认值、新旧入口 | [main.py](./main.py#L64-L96) · [core.py](./core.py#L368-L460) · [旧访问器对照](../../../../../tests/neutral_reference.py#L391-L394) |
| 样本标签、权重、截面分块和滚动分派 | [_neutral.py](./_neutral.py#L16-L151) |
| 一元五个和、多元上三角累加 | [_regression.py](./_regression.py#L19-L158) |
| 非滚动残差、滚动统计和分块展开 | [_residual.py](./_residual.py#L10-L192) |
| 用独立 `lstsq` 检查 WLS、两个轴以及不同窗口模式 | [test_neutral.py](../../../../../tests/test_neutral.py#L13-L66) |
| 旧版布局、共享向量、延迟残差与滑窗重建 | [test_neutral.py](../../../../../tests/test_neutral.py#L69-L160) |

在 Quanta 项目根目录运行：

```bash
python -m pytest tests/test_neutral.py tests/test_fast_std.py -q
```
