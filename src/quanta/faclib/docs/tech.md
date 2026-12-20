# Tech: Factor Library (faclib)

## Architecture

`faclib` layers shared benchmark resolution, Barra descriptors, model wrappers
and a technical indicator:

```
faclib/
├── __init__.py          # exports barra and tech
├── _base/
│   ├── __init__.py
│   └── main.py          # benchmark resolution and benchmark returns
├── barra/
│   ├── __init__.py      # exports cn6 and us4
│   ├── _base.py         # shared Barra descriptors
│   ├── cn6.py           # CN6 wrappers, catalog, neutralize, merge
│   ├── us4.py           # US4 wrappers and composites
│   ├── guide_base.md    # descriptor guide
│   └── guide_us4.md     # US4 guide
└── tech/
    ├── __init__.py
    └── main.py          # RSI
```

The implementation uses pandas, NumPy, `quanta.flow` data accessors and the
configured `stats`, `gen`, `tools` and `f` pandas accessors. It contains no Numba
kernels. Factor methods are classmethods; many use the standard
`functools.lru_cache`, not the FIFO cache in `utils`.

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Shared base | `faclib._base.main` | Load config mappings and resolve benchmark returns | Series |
| Barra base | `barra._base.main` | Calculate shared descriptors from flow data | DataFrame |
| CN6 | `barra.cn6.main` | Expose descriptors, catalog, neutralization and subgroup merge | DataFrame or catalog |
| US4 | `barra.us4.main` | Expose selected descriptors and composite factors | DataFrame |
| Technical | `tech.rsi` | Compute signed-loss RSI with trading-status filtering | DataFrame |

The shared base stores class-level mappings:

```python
class main:
    index_mapping = settings('flow').index_mapping
    trade = settings('flow').trade_keys
    finance = settings('factors').finance_keys
```

`barra._base.main` inherits this base and uses `flow.astock`, `flow.afund` and
`flow.aindex` accessors. CN6 and US4 hold a reference to the base class and
delegate writes to it.

## Benchmark resolution

`faclib._base.main.bench` is cached with `functools.lru_cache(maxsize=16)`:

```python
code = cls.index_mapping.get(code, code)
code = code.split('-')
if len(code) == 1:
    x = flow.aindex(cls.trade.returns)[code[0]]
elif len(code) == 2:
    x = flow.astock.multilize(code[0])[int(code[1]) if code[1].isdigit() else code[1]]
    x = flow.astock(cls.trade.returns).reindex(x)[x]
    if weight is not None:
        weight = flow.astock(weight).reindex_like(x)[x.notnull()]
        x = (x * weight ** 0.5).sum(axis=1, min_count=1) / weight.sum(axis=1, min_count=1)
    else:
        x = x.mean(axis=1)
```

A three-part specification uses:

```python
source = getattr(flow, code[0])
x = source.multilize(code[1])[int(code[2]) if code[2].isdigit() else code[2]]
x = source(cls.trade.returns).reindex_like(x)[x]
```

For a benchmark group, the two-part and three-part branches select a universe
with `multilize`, align returns and either average equally or apply weighted
returns. The weighted formula is:

```
sum(return * sqrt(weight)) / sum(weight)
```

For example, returns `0.10` and `0.20` with weights `1` and `4` give
`(0.10 * 1 + 0.20 * 2) / 5 = 0.10`. The final Series name is the last code
component.

## Shared Barra descriptors

The base descriptors are classmethods using `flow.astock` financial fields and
the pandas accessors. The base calculations are:

```python
# size
x = (flow.astock(cls.finance.val_mv) * 1e8).tools.log()

# bm
x = flow.astock(cls.finance.pb) ** -1
x = x.stats.neutral(fac=cls.size()).resid

# non_size
size = cls.size()
residual = (size ** 3).stats.neutral(me=size, w=np.sqrt(size)).resid
return residual.tools.log().stats.standard()
```

`bm` and `non_size` are cached with `functools.lru_cache(maxsize=1)`. The
descriptors operate on date-by-asset panels and use the stats neutralization
pipeline.

### Beta and residual volatility

`_beta` is the shared rolling regression kernel:

```python
halflife = periods // 4 if halflife is None else halflife
ret = getattr(flow, portfolio_type)(cls.trade.returns).astype('float32').f.tradestatus()
market = cls.bench(bench)
w = pd.tools.halflife(periods, halflife).astype('float32')
fit = ret.stats.neutral(beta=market, neu_axis=0, w=w, periods=periods)
errors = fit.resid
factors = {
    'alpha': fit.params.const,
    'beta': fit.params.beta,
    'resid': pd.DataFrame(errors.std(), index=errors.index, columns=errors.columns),
}
return pd.concat({
    name: values.f.tradestatus(periods=periods, min_periods=halflife)
    for name, values in factors.items()
}, axis=1)
```

The shared benchmark is passed as a factor to the rolling neutralization.
`hsigma` neutralizes the residual RMS against size and default beta, `dastd`
uses weighted squared deviations, and `cmra` uses cumulative range samples.
The base methods repeatedly compose `flow`, `stats.neutral`, `w.f.tradestatus`
and `halflife` weights rather than writing one monolithic regression.

```python
x = cls._beta(periods=periods, halflife=halflife, bench=bench,
              portfolio_type=portfolio_type).resid
x = x.stats.neutral(me=cls.size(), beta=cls.beta()).resid
```

`dastd` calls `gen.roll_weight` twice: once to subtract the weighted rolling
mean and once to average the squared deviations. `cmra` samples every 21st
position of a rolling cumulative return range. `_turnover` divides turnover by
100, rolls a sum and takes a log; the quarterly and annual versions divide by
3 and 12. `_growth_slope` calls the `slope` accessor with normalized quarters and
minimum observations.

## CN6 wrapper and composition

`barra.cn6.main` delegates descriptors to `barra._base.main` using classmethod
wrappers and `doc_inherit`. Its group weights are:

```python
_group_info = {
    'residual_volatility': {'dastd': 0.74, 'cmra': 0.16, 'hsigma': 0.10},
    'liquidity': {
        'month_turnover': 0.25,
        'quarter_turnover': 0.25,
        'annual_turnover': 0.25,
        'annual_weight_turnover': 0.25,
    },
    'leverage': {
        'market_leverage': 0.38,
        'debt_to_asset_ratio': 0.35,
        'book_leverage': 0.27,
    },
}
```

`summary()` returns a nested generated catalog of factor methods:

```python
summary = cls.summary()
# summary.size.size.size is a callable
# summary.volatility.beta.beta is a callable
```

The catalog structure follows risk categories and subgroups. It does not invoke
factor calculations. `transform` of the catalog is performed by
`dict_to_dataclass`, so keys are accessed as fields.

`_group` normally combines subgroup methods by multiplying weights and summing:

```python
df = {i: getattr(cls, i)() * j for i, j in dic.items()}
df = pd.concat(df, axis=1)
df = df.groupby(df.columns.get_level_values(1), axis=1).sum(min_count=len(dic))
```

The current function has no return statement. Therefore the aggregate
`_group` callable exposed through `summary()` returns None. The individual
descriptors and the `merge()` path remain usable.

`neutral` gathers requested factor panels and calls the stats accessor:

```python
factors = {i: getattr(cls, i)() for i in factors_name}
x = df.stats.neutral(**factors, l2=1e-7).resid
return x
```

Default CN6 neutral factors are `size`, `non_size`, `beta` and `bm`.

`merge` fixes the summary navigation:

```python
summary = cls.summary()
keys = key.split('.')
x = filter_class_attrs(getattr(getattr(summary, keys[0]), keys[1]))
df = {i: j() for i, j in x.items() if i != '_group'}
df = pd.f.merge(*df.values())
return df
```

It excludes `_group` and combines the remaining descriptors through the flow
`merge` accessor.

## US4 wrappers and composites

`barra.us4.main` delegates the shared descriptors and adds composite factors.
`momentum` computes weighted log returns, subtracts benchmark weighted log
returns, shifts by the short window and filters by trading status.

`resid_volatility`, `earnings`, `growth` and `leverage` are weighted sums:

```python
return 0.74 * dastd + 0.16 * cmra + 0.10 * hsigma
return 0.21 * cp + 0.11 * ep + 0.68 * ex_ep
return 0.24 * net_profit_slope + 0.47 * oper_rev_slope
return 0.38 * market_leverage + 0.35 * debt_to_asset_ratio + 0.27 * book_leverage
```

`liquidity` takes the mean of the monthly, quarterly and annual turnover
factors. The US4 `neutral` default includes `size`, `non_size`, `beta`, `bm`,
`earnings` and `momentum`; it also calls `df.stats.neutral(..., l2=1e-7)`.

## Technical RSI

`tech.rsi` operates on a return frame and uses signed loss sums:

```python
ag = ret[ret > 0].rolling(periods).sum()
al = ret[ret <= 0].rolling(periods).sum().replace(0, np.nan)
rs = ag / al
rsi = 100 - (100 / (1 + rs.fillna(0))).f.tradestatus()
return rsi
```

Positive and non-positive return sums are computed separately because the loss
branch keeps negative values. Zero loss sums become NaN, missing ratios are
filled with zero before the RSI transform, and the final frame passes through
the trading-status accessor. The `ret` input must support `.f.tradestatus()`.

## Invariants

- Factor outputs are date-by-asset panels; `bench` returns a Series. Methods
  depend on the local flow data and config mappings.
- `bench` supports index, two-part stock-group and three-part source/group/index
  specifications. Weighted returns use the square root of weights in the
  numerator and raw weights in the denominator.
- Many factor methods are cached with `functools.lru_cache`; cache keys include
  class and arguments. `cn6._group` currently returns None; do not infer an
  aggregate from the summary call.
- CN6 `neutral` defaults to size, non_size, beta and bm with `l2=1e-7`; US4
  neutral defaults add earnings and momentum. CN6 `merge` excludes `_group` and
  delegates to `pd.f.merge`.
- US4 composite weights are fixed as listed above. The RSI loss branch keeps
  signed non-positive returns and requires the `.f.tradestatus()` accessor.
- No Numba kernels exist in this module.

## Source map

| Component | Source |
|---|---|
| Package exports | [__init__.py](../__init__.py#L1-L2) |
| Shared benchmark | [_base/main.py](../_base/main.py#L15-L94) |
| Barra descriptors | [barra/_base.py](../barra/_base.py#L14-L1007) |
| CN6 wrapper and composition | [barra/cn6.py](../barra/cn6.py#L15-L458) |
| US4 wrapper and composites | [barra/us4.py](../barra/us4.py#L17-L279) |
| Technical RSI | [tech/main.py](../tech/main.py#L11-L49) |
| Flow/factor mappings | [config/flow.yaml](../../config/flow.yaml), [config/factors.yaml](../../config/factors.yaml) |

---

# 技术说明: 因子库 (faclib)

## 架构

`faclib` 分为共享基准解析, Barra 基础因子, 模型包装和技术指标:

```
faclib/
├── __init__.py          # 导出 barra 与 tech
├── _base/
│   ├── __init__.py
│   └── main.py          # 基准解析与基准收益
├── barra/
│   ├── __init__.py      # 导出 cn6 与 us4
│   ├── _base.py         # 公共 Barra 因子
│   ├── cn6.py           # CN6 包装, 目录, 中性化与合并
│   ├── us4.py           # US4 包装与复合因子
│   ├── guide_base.md    # 基础因子指南
│   └── guide_us4.md     # US4 指南
└── tech/
    ├── __init__.py
    └── main.py          # RSI
```

实现使用 pandas, NumPy, `quanta.flow` 数据访问器及配置的 `stats`, `gen`,
`tools`, `f` pandas 访问器. 模块不包含 Numba 内核. 因子方法是类方法, 很多使用
标准 `functools.lru_cache`, 不是 `utils` 中的 FIFO 缓存.

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 共享基类 | `faclib._base.main` | 读取配置映射, 解析基准收益 | Series |
| Barra 基础 | `barra._base.main` | 从 flow 数据计算公共因子 | DataFrame |
| CN6 | `barra.cn6.main` | 暴露描述因子, 目录, 中性化和子组合并 | DataFrame 或目录 |
| US4 | `barra.us4.main` | 暴露选定描述因子和复合因子 | DataFrame |
| 技术指标 | `tech.rsi` | 计算保留亏损符号的 RSI 并过滤交易状态 | DataFrame |

共享基类保存类级映射:

```python
class main:
    index_mapping = settings('flow').index_mapping
    trade = settings('flow').trade_keys
    finance = settings('factors').finance_keys
```

`barra._base.main` 继承该基类, 使用 `flow.astock`, `flow.afund` 和
`flow.aindex` 访问器. CN6 与 US4 持有基类引用并委托计算.

## 基准解析

`faclib._base.main.bench` 使用 `functools.lru_cache(maxsize=16)`:

```python
code = cls.index_mapping.get(code, code)
code = code.split('-')
if len(code) == 1:
    x = flow.aindex(cls.trade.returns)[code[0]]
elif len(code) == 2:
    x = flow.astock.multilize(code[0])[int(code[1]) if code[1].isdigit() else code[1]]
    x = flow.astock(cls.trade.returns).reindex(x)[x]
    if weight is not None:
        weight = flow.astock(weight).reindex_like(x)[x.notnull()]
        x = (x * weight ** 0.5).sum(axis=1, min_count=1) / weight.sum(axis=1, min_count=1)
    else:
        x = x.mean(axis=1)
```

三段规格:

```python
source = getattr(flow, code[0])
x = source.multilize(code[1])[int(code[2]) if code[2].isdigit() else code[2]]
x = source(cls.trade.returns).reindex_like(x)[x]
```

两段和三段分支先用 `multilize` 选证券池, 对齐收益, 然后等权平均或按权重计算.
加权公式为:

```
sum(return * sqrt(weight)) / sum(weight)
```

例如收益 `0.10`, `0.20`, 权重 `1`, `4`, 结果为
`(0.10 * 1 + 0.20 * 2) / 5 = 0.10`. 最后 Series 名称为代码的最后一段.

## 公共 Barra 因子

基础因子是使用 `flow.astock` 财务字段和 pandas 访问器的类方法:

```python
# size
x = (flow.astock(cls.finance.val_mv) * 1e8).tools.log()

# bm
x = flow.astock(cls.finance.pb) ** -1
x = x.stats.neutral(fac=cls.size()).resid

# non_size
size = cls.size()
residual = (size ** 3).stats.neutral(me=size, w=np.sqrt(size)).resid
return residual.tools.log().stats.standard()
```

`bm` 和 `non_size` 使用 `functools.lru_cache(maxsize=1)`. 这些因子操作日期 ×
证券面板, 通过 stats 中性化管线.

### Beta 与残差波动率

`_beta` 是共享滚动回归内核:

```python
halflife = periods // 4 if halflife is None else halflife
ret = getattr(flow, portfolio_type)(cls.trade.returns).astype('float32').f.tradestatus()
market = cls.bench(bench)
w = pd.tools.halflife(periods, halflife).astype('float32')
fit = ret.stats.neutral(beta=market, neu_axis=0, w=w, periods=periods)
errors = fit.resid
factors = {
    'alpha': fit.params.const,
    'beta': fit.params.beta,
    'resid': pd.DataFrame(errors.std(), index=errors.index, columns=errors.columns),
}
return pd.concat({
    name: values.f.tradestatus(periods=periods, min_periods=halflife)
    for name, values in factors.items()
}, axis=1)
```

共享基准作为因子传入滚动中性化. `hsigma` 将残差均方根再对市值和默认 Beta
中性化, `dastd` 使用加权平方偏差, `cmra` 使用累计收益范围采样. 基础方法组合
`flow`, `stats.neutral`, `.f.tradestatus` 和半衰期权重, 而非一个整体回归.

```python
x = cls._beta(periods=periods, halflife=halflife, bench=bench,
              portfolio_type=portfolio_type).resid
x = x.stats.neutral(me=cls.size(), beta=cls.beta()).resid
```

`dastd` 调用两次 `gen.roll_weight`: 一次减去加权滚动均值, 一次对平方偏差做加权
平均. `cmra` 每 21 个位置采样滚动累计收益极差. `_turnover` 先除以 100,
滚动求和并取对数; 季度和年度版本分别除以 3 和 12. `_growth_slope` 用规整后的
自然季度调用 `slope` 访问器, 并设置最低观测数.

## CN6 包装与组合

`barra.cn6.main` 通过类方法包装和 `doc_inherit` 委托给 `barra._base.main`.
子组权重为:

```python
_group_info = {
    'residual_volatility': {'dastd': 0.74, 'cmra': 0.16, 'hsigma': 0.10},
    'liquidity': {
        'month_turnover': 0.25,
        'quarter_turnover': 0.25,
        'annual_turnover': 0.25,
        'annual_weight_turnover': 0.25,
    },
    'leverage': {
        'market_leverage': 0.38,
        'debt_to_asset_ratio': 0.35,
        'book_leverage': 0.27,
    },
}
```

`summary()` 返回嵌套的因子方法目录:

```python
summary = cls.summary()
# summary.size.size.size 可调用
# summary.volatility.beta.beta 可调用
```

目录按风险大类和子组组织, 不触发因子计算; 由 `dict_to_dataclass` 生成, 键通过
字段访问.

`_group` 原本按权重和子组方法求和:

```python
df = {i: getattr(cls, i)() * j for i, j in dic.items()}
df = pd.concat(df, axis=1)
df = df.groupby(df.columns.get_level_values(1), axis=1).sum(min_count=len(dic))
```

当前函数没有 return 语句, 因此通过 `summary()` 暴露的 `_group` 聚合入口返回
None. 单项因子和 `merge()` 路径仍可用.

`neutral` 收集指定因子面板并调用 stats 访问器:

```python
factors = {i: getattr(cls, i)() for i in factors_name}
x = df.stats.neutral(**factors, l2=1e-7).resid
return x
```

CN6 默认中性化因子为 `size`, `non_size`, `beta`, `bm`.

`merge` 的目录导航为:

```python
summary = cls.summary()
keys = key.split('.')
x = filter_class_attrs(getattr(getattr(summary, keys[0]), keys[1]))
df = {i: j() for i, j in x.items() if i != '_group'}
df = pd.f.merge(*df.values())
return df
```

它排除 `_group`, 通过 flow 的 `merge` 访问符合并其余描述因子.

## US4 包装与复合因子

`barra.us4.main` 委托公共描述因子并增加复合因子. `momentum` 计算加权对数收益,
减去基准加权对数收益, 按短周期平移后通过交易状态过滤.

`resid_volatility`, `earnings`, `growth` 和 `leverage` 为加权和:

```python
return 0.74 * dastd + 0.16 * cmra + 0.10 * hsigma
return 0.21 * cp + 0.11 * ep + 0.68 * ex_ep
return 0.24 * net_profit_slope + 0.47 * oper_rev_slope
return 0.38 * market_leverage + 0.35 * debt_to_asset_ratio + 0.27 * book_leverage
```

`liquidity` 取月度, 季度和年度换手因子的均值. US4 `neutral` 默认因子包括
`size`, `non_size`, `beta`, `bm`, `earnings`, `momentum`, 同样调用
`df.stats.neutral(..., l2=1e-7)`.

## 技术指标 RSI

`tech.rsi` 操作带交易状态访问器的收益表, 并保留亏损负号:

```python
ag = ret[ret > 0].rolling(periods).sum()
al = ret[ret <= 0].rolling(periods).sum().replace(0, np.nan)
rs = ag / al
rsi = 100 - (100 / (1 + rs.fillna(0))).f.tradestatus()
return rsi
```

正收益和非正收益分别求和, 因为亏损分支保留负值. 零亏损和变为 NaN, 缺失比率先
填零再做 RSI 变换, 最后由交易状态访问器过滤. 输入 `ret` 必须支持
`.f.tradestatus()`.

## 不变量

- 因子输出为日期 × 证券面板; `bench` 返回 Series. 方法依赖本地 flow 数据与
  配置映射.
- `bench` 支持指数, 两段股票组合和三段 source/group/index 规格. 加权收益分子
  使用权重平方根, 分母使用原始权重.
- 很多因子使用 `functools.lru_cache`; 缓存键包含类与参数. `cn6._group` 当前
  返回 None, 不要从 summary 聚合调用推断结果.
- CN6 `neutral` 默认使用 size, non_size, beta, bm 且 `l2=1e-7`; US4 还加入
  earnings 和 momentum. CN6 `merge` 排除 `_group` 并委托 `pd.f.merge`.
- US4 复合权重固定如上. RSI 亏损分支保留非正收益, 并要求 `.f.tradestatus()`
  访问器.
- 本模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 包导出 | [__init__.py](../__init__.py#L1-L2) |
| 共享基准 | [_base/main.py](../_base/main.py#L15-L94) |
| Barra 描述因子 | [barra/_base.py](../barra/_base.py#L14-L1007) |
| CN6 包装与组合 | [barra/cn6.py](../barra/cn6.py#L15-L458) |
| US4 包装与复合 | [barra/us4.py](../barra/us4.py#L17-L279) |
| RSI | [tech/main.py](../tech/main.py#L11-L49) |
| flow/factor 映射 | [config/flow.yaml](../../config/flow.yaml), [config/factors.yaml](../../config/factors.yaml) |
