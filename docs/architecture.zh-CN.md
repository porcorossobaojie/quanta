# Quanta 技术架构与扩展指南

[English](architecture.md) / [项目首页](../README.zh-CN.md) / [用户指南](guide.zh-CN.md) / [性能报告](benchmarks.zh-CN.md)

Quanta 在研究接口上用 pandas 保留日期与证券代码, 在存储层把本地记录转换成面板, 在适合加速的计算环节使用数组. **因子面板是研究与交易的分界点**: 同一份因子既可以用来评价历史收益, 也可以结合账户持仓生成调仓目标, 前者不会触发后者. 本文沿两条路径介绍实现, 并说明新增功能时应该修改哪一层.

[1. 设计原则与模块边界](#design) / [API 调用路径](#api-map) / [2. 配置与初始化](#startup) / [3. 数据更新与持久化](#storage) / [4. 数据读取: EOD, PIT 与 Minute](#readers) / [5. 面板计算与风险控制](#compute) / [6. 分组, 收益对齐与组合诊断](#portfolio) / [7. 策略, 账户与委托文件](#trade) / [8. 扩展点与验收标准](#extensions) / [9. 验证, 兼容性与性能测量](#verification)

阅读约定: 表格只列主要参数, 完整签名见 [API 索引](api.md). "模拟" 示例使用 [最小配置](guide.zh-CN.md#zh-quick). "本地" 示例需要已同步的数据. 各节示例独立执行, 标注前置对象的除外.

<a id="design"></a>

## 1. 设计原则与模块边界

<a id="contracts"></a>

### 1.1 宽表, 事件与持仓的边界

| 数据对象 | 索引与单位 | 设计约束 |
| --- | --- | --- |
| 行情与因子 | 交易日 x 证券; 价格, 收益率或得分 | 保留 pandas 标签. 相同形状不代表日期与证券顺序一致. |
| 财报事件 | 证券, 公告日, 报告期 | 报告期确定归属, 公告日决定可见性. 先保留历史版本, 再按需展开. |
| 分钟记录 | 证券, 日内时间戳 | 先定义信号截止时间和日内聚合方法, 再并入日频面板. |
| 组合与账户 | 组号, 目标权重, 持仓股数 | 研究组合不直接生成委托. 目标股数与已结算股数之差才是待调仓数量. |

<a id="flow"></a>

### 1.2 从一行研究代码开始

假设你已经有两张 pandas 表: `score` 存每天给每只股票打的分, `ret` 存每只股票当天实现的收益率. 两张表的行都是交易日, 列都是证券代码. 要看高分股票第二天表现如何, 下面用两天, 十只股票模拟这两张表. 最后一行计算的是周一各组在周二的收益:

```python
import numpy as np
import pandas as pd
import quanta

days = pd.bdate_range('2024-01-08', periods=2)
stocks = list('ABCDEFGHIJ')
score = pd.DataFrame([range(10, 0, -1), range(1, 11)], index=days, columns=stocks)
ret = pd.DataFrame(0.0, index=days, columns=stocks)
ret.loc[days[1], 'A'] = 0.02
result = score.gen.group_return(ret, rule=10, shift=1, return_stats=True)
```

这里的 `gen` 是 Quanta 注册在 DataFrame 上的访问器. 它让你直接对 `score` 调用分组方法, 不需要先创建 Quanta 专用的数据对象. `rule=10` 表示每天按分数分成十组, `shift=1` 表示用上一期的组号统计今天的收益. `result.returns` 的每一列是一个组, 不再是一只股票. A 在周一得分最高, 周二得分最低. 周二的 2% 收益归入周一的第 10 组, 不是周二的第 1 组.

| 你已有的数据 | 从哪里开始 | 还需要做什么 |
| --- | --- | --- |
| 本地行情 | `flow.astock(...)` | 读取价格, 计算 `score` 和 `ret`. |
| 得分和收益 | `score.gen.group_return(ret, ...)` | 生成组号并计算收益. |
| 组号和收益 | `labels.gen.portfolio(ret, ...)` | 直接计算收益. |

这三行是不同起点, 不需要依次调用. 没有数据时先看 [第 3 节](#storage). 想跟读上面这行代码, 直接去 [1.5](#api-map). 想用两只股票验证结果, 运行 [6.3](#audit). 这些计算不会写出委托文件.

<a id="dependencies"></a>

### 1.3 导入时加载什么, 调用时才需要什么

先区分两件事: `import quanta` 让哪些方法出现在 pandas 上, 以及执行某个方法时它还需要哪些数据. 例如, 已有 `score` 和 `ret` 时, 分组计算本身不用读行情. 但进程启动时仍会根据配置选择数据库引擎.

```text
import quanta
  1. 加载 libs 和 _pandas            选择存储引擎, 注册 .gen, .stats 等访问器
  2. 尝试加载 flow 和 mins           准备日频, 财报和分钟读取入口
  3. 继续加载 account 和 strategies  准备账户和策略入口
  4. 继续导入 config, libs, data 和 faclib
```

[包入口](../src/quanta/__init__.py#L1-L15) 将第 2 至 4 步写在同一个 `try` 中. 某个导入抛错时, Python 会直接跳到 `except`, 剩余导入语句不再执行. 例如空数据库中缺少交易日历表时, `score.gen` 可能已经可用, 而 `flow` 还没有绑定. [2.2 的检查代码](#registration) 可以确认当前进程的实际状态.

**再看一次方法调用.** 假设 `.f` 已注册, 下面两种暴露估计的区别发生在 [expose()](../src/quanta/libs/_flow/_extra_pandas/core.py#L1469-L1487) 内部:

| 用户调用 | 回归前从哪里取解释变量 | 共同的下一步 |
| --- | --- | --- |
| `score.f.expose(size=size)` | 使用你传入的市值面板, 不在方法内查找默认因子. | 默认按日标准化, 再调用 `stats.neutral()`. |
| `score.f.expose()` | 没有传入解释变量, 从 `faclib.barra` 计算规模, 动量等默认因子. | 默认按日标准化, 再调用 `stats.neutral()`. |

显式传入 `size` 只跳过本次方法内的因子查找, 不改变之前的导入顺序. [完整依赖图](images/module_dependencies.png) 供定位跨模块引用时查阅.

<a id="source"></a>

### 1.4 公共入口与核心源码

以下路径从 [src/quanta](../src/quanta/) 开始. `flow` 等名称是对外别名, 并非源码根目录下的同名文件夹.

| 源码 | 职责与入口 |
| --- | --- |
| [包初始化](../src/quanta/__init__.py) / [config](../src/quanta/config/_internal.py) | 注册访问器, 导出公共别名, 定位项目配置与登录信息. |
| [data](../src/quanta/data/__init__.py) / [聚宽适配](../src/quanta/data/joinquant/__init__.py) | `daily()`, `minute()` 和 `check()`; 同步数据并检查缺失记录. |
| [libs/db](../src/quanta/libs/db/main.py) / [libs/utils](../src/quanta/libs/utils/) | 数据库选择, 公共存储方法, 交易日历, 缓存与装饰器. |
| [libs/_flow](../src/quanta/libs/_flow/) / [libs/_mins](../src/quanta/libs/_mins/) | `flow` 提供日频字段, 财报窗口与 [`.f`](../src/quanta/libs/_flow/_extra_pandas/main.py); `mins` 读取日内分区. |
| [libs/_pandas](../src/quanta/libs/_pandas/__init__.py) | [tools](../src/quanta/libs/_pandas/tools/main.py) 移位与填充; [rollings](../src/quanta/libs/_pandas/rollings/main.py) 滚动窗口; [stats](../src/quanta/libs/_pandas/stats/main.py) 回归与数值变换. |
| [其他 pandas 访问器](../src/quanta/libs/_pandas/) | [gen](../src/quanta/libs/_pandas/gen/main.py) 分组, 权重与组合收益; [analysis](../src/quanta/libs/_pandas/analysis/main.py) 绩效诊断; [db](../src/quanta/libs/_pandas/db/main.py) 写入. |
| [faclib](../src/quanta/faclib/) | [公共描述因子](../src/quanta/faclib/barra/_base.py), [CN6](../src/quanta/faclib/barra/cn6.py) 与 [US4](../src/quanta/faclib/barra/us4.py) 模型定义. |
| [strategies](../src/quanta/strategies/meta/main.py) / [trade](../src/quanta/trade/) | 股票池排序, 目标与持仓核对, 结算读取和委托导出. |

<a id="api-map"></a>

### 1.5 跟读一次调用: 从因子得分到分组收益

先跟着 1.2 的 `score.gen.group_return(...)` 走一遍. 每行左侧是实际调用的函数, 右侧是它交给下一步的数据. 缩进表示谁调用谁. 同级步骤按执行顺序排列.

```text
score.gen.group_return(ret, ...)          输入: 两张日期 x 证券的表
  portfolio.group_return()               接收得分, 收益和分组规则
    1. group_codes()                     每个日期, 每只股票对应一个内部组号
    2. _calculate()                      以 ret 的日期和证券为准
       2a. _align()                      把上一期组号放到本期收益所在行
       2b. aggregate()                   按当天组号累计收益, 权重和人数
       2c. frame()                       把结果数组还原为日期 x 组号的表
  返回 PortfolioResult                   读取 result.returns 和 result.coverage
```

**用一只股票跟踪日期.** 假设周一 A 属于第 10 组, 周二收益为 2%. `group_codes()` 只确定周一归属. `_align()` 在 `shift=1` 时把这个归属移到周二. `aggregate()` 才把 2% 计入周二第 10 组的加权平均. 改变 `shift` 不会改变周一的排名.

| 从哪一行开始 | 进入共同计算前做什么 | 哪一步可以跳过 |
| --- | --- | --- |
| [`score.f.port()`](../src/quanta/libs/_flow/_extra_pandas/core.py#L780-L815) | 未传 `ret` 时读取本地收益并应用股票池过滤, 再调用 `gen.group_return()`. | 自带 `ret` 时不会自动应用这里的股票池过滤. |
| [`score.gen.group_return(ret)`](../src/quanta/libs/_pandas/gen/portfolio/__init__.py) | 用 [group_codes()](../src/quanta/libs/_pandas/gen/group/__init__.py#L148) 生成内部组号. | 不必先生成可见的组号表. |
| [`labels.gen.portfolio(ret)`](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L270) | 直接接收现有组号表, 例如 `score.gen.group(rule=10)` 的结果. | 不再按得分排名. |

三条路径最后都调用 [_calculate()](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L206-L267). 日期错位先查 [_align()](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L115-L120). 成员正确但收益不符, 再查 [aggregate()](../src/quanta/libs/_pandas/gen/portfolio/_aggregate.py#L83-L111). 不传 `return_stats=True` 时直接返回收益表.

**其他入口的源码速查**

| 公开入口 | 实现位置 | 这里负责什么 |
| --- | --- | --- |
| `config.settings()` | [config/_internal.py](../src/quanta/config/_internal.py) | 合并包内和项目配置 |
| `data.daily() / minute() / check()` | [data/joinquant/__init__.py](../src/quanta/data/joinquant/__init__.py) | 分别调用日频任务, 分钟任务或本地检查 |
| `flow.astock.help() / astock()` | [_flow/_main/_base.py](../src/quanta/libs/_flow/_main/_base.py) | 查字段或按表分发给读取器 |
| `flow.astock.finance()` | [_flow/_main/_finance.py](../src/quanta/libs/_flow/_main/_finance.py#L418-L424) | 按公告生成事件窗口, 详见 [4.2](#pit) |
| `events.lag() / to_frame()` | [_pandas/gen/event/_event.py](../src/quanta/libs/_pandas/gen/event/_event.py) | 取单个位置或展开整个窗口 |
| `mins.astock() / shift()` | [_mins/_base.py](../src/quanta/libs/_mins/_base.py) | 确定要读取的交易日, 交给分区缓存 |
| `df.tools / pd.tools` | [_pandas/tools/core.py](../src/quanta/libs/_pandas/tools/core.py) | 日期对齐, 数组窗口与衰减权重 |
| `df.rollings(w)` | [_pandas/rollings/core.py](../src/quanta/libs/_pandas/rollings/core.py#L608) | 创建窗口对象, 再选极值或计算排名 |
| `df.f.filtered() / index_members()` | [_flow/_extra_pandas/main.py](../src/quanta/libs/_flow/_extra_pandas/main.py) | 把历史资格条件对齐到输入面板 |
| `df.f.event()` | [_flow/_extra_pandas/main.py](../src/quanta/libs/_flow/_extra_pandas/main.py#L124) | 按每只股票的事件位置构造窗口 |
| `df.f.ic() / port()` | [_flow/_extra_pandas/core.py](../src/quanta/libs/_flow/_extra_pandas/core.py) | 计算相关性或准备分组收益输入 |
| `df.f.expose()` | [_flow/_extra_pandas/core.py](../src/quanta/libs/_flow/_extra_pandas/core.py#L1469-L1487) | 选择解释变量后估计暴露 |
| `df.stats.standard() / z() / const() / OLS()` | [_pandas/stats/core.py](../src/quanta/libs/_pandas/stats/core.py) | 标准化, 编码分类变量或拟合回归 |
| `df.stats.expose()` | [_pandas/stats/core.py](../src/quanta/libs/_pandas/stats/core.py#L463) | 调整得分以逼近目标相关性, 不同于 `f.expose()` |
| `df.stats.neutral()` | [_pandas/stats/_neutral.py](../src/quanta/libs/_pandas/stats/_neutral.py#L93) | 选择回归算法, 详见 [5.1](#arrays) |
| `df.gen.cut() / d_cut() / roll_weight()` | [_pandas/gen/core.py](../src/quanta/libs/_pandas/gen/core.py) | 选股和滚动加权 |
| `df.analysis.sharpe() / maxdown()` | [_pandas/analysis/core.py](../src/quanta/libs/_pandas/analysis/core.py) | 根据收益或净值计算绩效 |
| `df.db.write() / write_parquet()` | [_pandas/db/main.py](../src/quanta/libs/_pandas/db/main.py) | 显式写入数据库或文件 |
| `strategy.signal() / write()` | [strategies/meta/main.py](../src/quanta/strategies/meta/main.py#L294-L307) | 前者提取股数差, 后者额外调用账户管道导出文件 |
| `account.settle()` | [trade/account/main.py](../src/quanta/trade/account/main.py) | 调用适配器读取结算持仓 |

<a id="startup"></a>

## 2. 配置与初始化

<a id="engine"></a>

### 2.1 配置优先级与引擎绑定

```text
project/
└── src/
    └── quanta/
        ├── __init__.py              # 导出公共入口
        ├── config/
        │   └── _internal.py         # 项目配置与账户信息
        └── libs/
            └── db/
                ├── main.py          # 绑定存储引擎
                └── _engines/
                    ├── DuckDB.py    # DuckDB 实现
                    └── MySQL.py     # MySQL 实现
```

1. [配置系统](../src/quanta/config/_internal.py#L21) 从工作目录逐级向上寻找 `.env` **目录**, 未找到则以工作目录为根. `settings()` 先读包内 YAML, 再合并项目覆盖项. dotenv 文件是另一套机制. 登录凭据应留在本地, 不写入包内默认配置.
2. 导入 [libs](../src/quanta/libs/__init__.py) 时, `db` 绑定为[数据库门面类](../src/quanta/libs/db/main.py#L12), 其基类由 `settings('libs').db.recommend_settings` 决定. 引擎在导入时通过继承确定, 并非每次查询重新选择. 更换引擎或表结构后, 建议从目标工作目录启动新进程.

<a id="registration"></a>

### 2.2 访问器注册与可选模块

1. [访问器发现机制](../src/quanta/libs/_pandas/__init__.py#L15) 逐个导入子目录的 `main` 模块, 装饰器把访问器注册到 pandas 类上. 某个子模块失败时会打印诊断并继续尝试其他模块. 初始化还会改变进程级警告过滤和 Matplotlib 设置.
2. [顶层别名](../src/quanta/__init__.py#L4) 共用**一个** `try` 块. 首次失败会跳过后续别名, 因此 `import quanta` 成功不代表 `flow`, `strategies` 或 `faclib` 均已可用. 排查时先看第一条报错, 再在新进程中验证具体入口.

**当前工作树说明:** [faclib 初始化代码](../src/quanta/faclib/__init__.py) 在 `barra` 之后仍导入 `tech`, 但当前工作树没有 `tech` 包. 这可能中断策略和因子模块的导入. 上表说明模型源码的职责, 不代表这些入口在当前环境中均可直接运行.

在新解释器中逐项检查实际入口. 以下代码只检查属性, 不触发 `daily()` 或 `write()`; 导入本身仍可能访问配置的数据库和交易日历.

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `quanta.config` | `settings(yaml_file, env_file=None)` | 合并包内设置与项目覆盖项. |
| `pandas.DataFrame` | `gen`, `stats`, `rollings` | 导入时注册通用计算访问器. |
| `pandas.DataFrame` | `f` | 行情扩展加载成功后提供金融访问器. |

**示例: 检查当前进程已注册的入口 (模拟)**

```python
import pandas as pd
import quanta

print({key: hasattr(pd.DataFrame, key) for key in ('gen', 'stats', 'rollings', 'f')})
print({key: key in vars(quanta) for key in ('flow', 'mins', 'strategies', 'faclib')})
```

[环境配置与最小启动条件](guide.zh-CN.md#zh-config)

<a id="storage"></a>

## 3. 数据更新与持久化

<a id="sync"></a>

### 3.1 更新任务与存储分工

```text
project/
└── src/
    └── quanta/
        └── data/
            ├── __init__.py        # 数据更新入口
            └── joinquant/
                ├── __init__.py    # 聚宽认证, 更新与缺失检查
                ├── id_table/
                │   └── main.py    # 按证券更新
                ├── dt_table/
                │   └── main.py    # 按交易日更新
                └── mt_table/
                    └── main.py    # 分钟数据分区
```

[日频同步](../src/quanta/data/joinquant/__init__.py#L15) 认证后依次运行 `id_table` 和 `dt_table`, 分钟同步需要单独调用. [存储公共基类](../src/quanta/libs/db/_engines/meta.py#L164) 也提供 Parquet 读写.

数据更新发生在显式调用时. 研究脚本读取的是本地状态, 不会因为查询某个字段而自动补齐缺失交易日. 建议把更新和研究拆成两个进程, 更新完成后重新建立读取器.

| 入口 | 实现位置 | 验收条件 |
| --- | --- | --- |
| `data.daily()` | 按证券的 [id_table](../src/quanta/data/joinquant/id_table/main.py) 与按日期的 [dt_table](../src/quanta/data/joinquant/dt_table/main.py) | 分别核对最新交易日, 证券数及重复业务键. |
| `data.minute()` | [mt_table](../src/quanta/data/joinquant/mt_table/main.py) 写入日期分区 | 核对交易时段, 分区日期和首尾记录. |
| `data.check()` | [缺失记录检查](../src/quanta/data/joinquant/__init__.py#L30) | 仅报告满足筛选条件且数据字段全空的记录, 不能替代字段级质量检查. |

**示例: 更新后检查缺失记录 (本地, 不启动同步)**

```python
import quanta.data

missing = quanta.data.check()
print(missing)
```

<a id="writes"></a>

### 3.2 显式写入与只读研究

[`df.db.write()`](../src/quanta/libs/_pandas/db/main.py#L35) 向当前引擎转交表名, 索引和冲突策略. 默认 `append` 不等于按业务键去重. 重复执行研究时, 需先定义结果表的日期, 证券和版本键; 验证脚本应使用独立数据库或临时目录.

[更新与检查示例](guide.zh-CN.md#zh-store)

<a id="readers"></a>

## 4. 数据读取: EOD, PIT 与 Minute

<a id="eod"></a>

### 4.1 EOD: 字段分发与标签恢复

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _flow/
                └── _main/
                    ├── __init__.py    # 注册资产类型入口
                    ├── _base.py       # 字段查询与跨表分发
                    └── _connect.py    # 表读取与缓存
```

以 `flow.astock('close_adj')` 为例:

1. [Flow 初始化](../src/quanta/libs/_flow/_main/__init__.py) 根据 [data.yaml](../src/quanta/config/data.yaml) 的 `portfolio_types` 创建资产类型入口; [mins](../src/quanta/libs/_mins/__init__.py) 使用相同列表. [flow.yaml](../src/quanta/config/flow.yaml) 和 [factors.yaml](../src/quanta/config/factors.yaml) 提供字段映射.
2. [表发现逻辑](../src/quanta/libs/_flow/_main/_base.py#L17) 根据缓存的数据库表结构生成 `TABLE_DIC`, 按资产类型组织读取器, 再绑定到对应实例. 只在 YAML 添加名称不会生成数据库中的物理列.
3. [字段分发](../src/quanta/libs/_flow/_main/_base.py#L216) 将请求按所属表分组, 调用[表读取器](../src/quanta/libs/_flow/_main/_connect.py#L218), 多表结果沿列拼接. 多字段查询可能返回多层列索引, 传给要求每只证券一列的算法前应先检查坐标轴并选定字段.

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `flow.astock` | `help(col)` | 查询字段与来源表. |
| `flow` | `astock(columns, end=...)` | 按来源表读取数据, 合并并恢复日期与证券标签. |

**示例: 检查复权价格面板的坐标轴 (本地)**

```python
from quanta import flow

print(flow.astock.help('close'))
prices = flow.astock('close_adj')
assert prices.index.is_monotonic_increasing and prices.index.is_unique
assert prices.columns.is_unique
print(prices.shape)
```

<a id="pit"></a>

### 4.2 PIT: 事件规划, 快照与延迟展开

```text
project/
└── src/
    └── quanta/
        └── libs/
            ├── _flow/
            │   └── _main/
            │       ├── _base.py               # finance() 字段定位
            │       └── _finance.py            # 公告生效日与季度快照
            └── _pandas/
                └── gen/
                    └── event/
                        ├── _event.py          # 事件窗口与历史位置
                        └── _event_stats.py    # 窗口统计
```

**先看研究者的两次调用 (本地财报库).** PIT 指按当时已公开的信息还原历史. 第一次调用准备可复用的财报窗口. 第二次调用才把某个季度的值铺到每个交易日上.

```python
from quanta import flow

events = flow.astock.finance(
    'income-net_profit',
    quarter_adj=3,
    periods=4,
    missing_policy='strict',
)
latest = events.lag(0)
print(latest.tail())
```

**第一次调用: `events = flow.astock.finance(...)`**

输入是一列累计净利润. 一条原始记录同时有两个日期: `period` 是这笔利润属于哪个报告期, `ann` 是公司哪天披露它. 同一报告期允许有多条记录, 例如原始公告和更正公告. 如果先按报告期去重, 就会丢失修订之前的数值.

| 执行顺序 | 谁接手 | 处理完得到什么 |
| --- | --- | --- |
| 1. 定位字段 | [_base.finance()](../src/quanta/libs/_flow/_main/_base.py#L317-L325) | `__columns_to_tables__()` 把字段名解析为表对象和列名. 找不到字段时在这里抛出 `KeyError`. |
| 2. 读公告 | [_finance.finance()](../src/quanta/libs/_flow/_main/_finance.py#L413-L419) | 从表对象取得交易日历, 再调用 `table.__read_from_internal__(column)` 取得带证券及两个日期的原始数值列 `raw`. |
| 3. 确定回放顺序 | [_prepare_events()](../src/quanta/libs/_flow/_main/_finance.py#L79-L97) | 得到 `plan` 和按计划排列的 `values`. 没有可复用的计划时, [_plan_events()](../src/quanta/libs/_flow/_main/_finance.py#L30) 用 `searchsorted(..., side='right')` 找公告日之后的首个交易日. 同一证券同日生效的记录归入一批. |
| 4. 保存当时的季度值 | [_build_report_state()](../src/quanta/libs/_flow/_main/_finance.py#L140) | 按批更新对应季度. `quarter_adj=3` 时从累计利润计算单季值. 每批完成后保存一份快照, 即该时点可见的季度序列. 旧快照不会被更正公告覆盖. |
| 5. 返回窗口 | [event_window.from_source() 的调用处](../src/quanta/libs/_flow/_main/_finance.py#L421-L424) | `_finance_source` 保存日历, 计划, 过期边界和快照. `events` 包装这个数据源. 此时还没有生成所有日期和季度的明细表. |

**第二次调用: 你要从窗口里取什么?** 下面是两种可选读法, 不是先后执行的两个步骤.

```text
events                             第一次调用已经返回的窗口
├── latest = events.lag(0)         每天只取最新季度
│   └── _reduce() 调用 source.reduce()   返回: 日期 x 证券
└── history = events.to_frame()    每天保留窗口内全部季度
    └── values 调用 source.expand()     返回: (日期, 相对季度) x 证券
```

只算最近一季的因子, 直接用 [lag(0)](../src/quanta/libs/_pandas/gen/event/_event.py#L419-L447), 不需要先展开再筛选. 排查某次修订改变了哪几个季度, 才用 [to_frame()](../src/quanta/libs/_pandas/gen/event/_event.py#L918-L931). 这两种读取复用同一个 `events`, 都不重新读取公告表.

**用一条更正公告检查第 3 步和第 4 步**

**9 月 2 日发布的一季度修订, 哪一天能用于回测?** 证券 A 的半年累计利润为 200. 9 月 2 日公告将一季度利润从 80 修订为 90. Quanta 从公告日之后的首个交易日, 即 9 月 3 日, 才使用新值.

![9 月 2 日可见 Q1 为 80, Q2 为 120. 9 月 3 日可见 Q1 为 90, Q2 为 110. 两天的半年累计利润均为 200.](images/pit_replay.zh-CN.png)

**读图方法:** 时间轴按事件排列, 间距不代表实际天数. 下方两行分别是同一证券在两个交易日的快照. 蓝色表示 Q1, 绿色表示 Q2. 两条柱子等长, 因为修订只改变了利润在两个季度间的分配.

本例中最新报告期为 Q2, 所以 `lag(0)` 读取绿色部分, `lag(1)` 读取蓝色部分. [财报回放示例](../examples/financial_pit.py#L36-L40) 还会校验截至 9 月 2 日的全部历史数据未被改写.

**窗口参数与缓存**

`periods` 按自然季度计数, 缺季也占位置. `lag(0)` 取最新位置, 不是最近的非空值. 差分基期缺失时, `strict` 返回 NaN, `cumulative` 保留本期累计值, `legacy` 按已披露记录处理. 非旧版模式下, `drop_zero=True` 在差分前把原始零值置空. 此处 **`shift` 按季度移动过期边界**, 不改变公告生效日, 也不是组合信号滞后期.

[计划缓存](../src/quanta/libs/_flow/_main/_finance.py#L84-L92)只复用顺序和日期映射, 不复用字段数值. 允许缓存时还要匹配索引对象, 规划键和交易日历.

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `flow.astock` | `finance(column, quarter_adj, periods)` | 按生效日回放财报, 返回事件窗口. |
| `events` | `lag(n=0)` | 提取相对季度, 不跳过缺季. |
| `events` | `to_frame()` | 展开全部窗口位置, 仅在需要检查历史时调用. |

<a id="minutes"></a>

### 4.3 Minute: 分区读取与有状态窗口

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _mins/
                ├── __init__.py    # 创建分钟读取器
                ├── _base.py       # 窗口初始化与平移
                └── _connect.py    # 分区读取与 LRU 缓存
```

[分钟读取器](../src/quanta/libs/_mins/_connect.py#L121) 按 `date=...` 定位分区, 并维护 LRU 缓存. 合并日内数据与日频信号前, 先确定每日可用数据的截止时间, 再聚合分钟观测.

`mins.astock(end=..., window=...)` 建立窗口; [`.shift(n)`](../src/quanta/libs/_mins/_base.py#L135) 以缓存中的最新日期为基准移动并重新读取, 正数向后续日期移动. 相同的 `shift(-1)` 会因前一次读取而指向不同日期. 需要可复现的独立任务时显式传入 `end`.

[三类读取接口与示例](guide.zh-CN.md#zh-readers)

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `mins` | `astock(end, window)` | 按交易日加载窗口并更新缓存. |
| `mins.astock` | `shift(n)` | 以当前窗口为基准移动, 复用重叠分区. |

**示例: 对比相邻的两日窗口 (本地)**

```python
from quanta import mins

current = mins.astock(end='2024-08-23', window=2)
previous = mins.astock.shift(n=-1)
print(current.shape, previous.shape)
```

<a id="compute"></a>

## 5. 面板计算与风险控制

<a id="arrays"></a>

### 5.1 从访问器到数值内核

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _pandas/
                ├── __init__.py    # 发现并加载访问器
                ├── tools/
                │   ├── main.py    # 面板与序列接口
                │   └── core.py    # 日期对齐与数组变换
                └── rollings/
                    ├── main.py    # 滚动窗口入口
                    └── core.py    # 极值筛选与时序排名
```

`T x N` 的稠密 float64 面板仅数值区就需要 `8TN` 字节. 3,000 个交易日, 5,500 只证券对应**每个数组约 126 MiB**, 还没有计入标签和临时变量. 宽表便于逐日排名和逐证券滚动计算, 但提前展开稀疏事件, 反复复制每个解释变量可能成为主要内存开销.

**跟读 `fit = score.stats.neutral(size=size, resid=True)`**

这里 `score` 是待调整的因子得分, `size` 是同一天同一股票的市值因子. 假设两张表都有 20 个交易日和 50 只股票. 默认做法是每天单独拟合一次, 每次用当天的 50 只股票解释得分与市值的关系.

| 调用顺序 | 代码在这一层做什么 | 数据在这一层是什么样子 |
| --- | --- | --- |
| 1. [stats/main.py](../src/quanta/libs/_pandas/stats/main.py#L64-L96) | 访问器取出调用者 `score`, 连同 `size` 和选项传给 `core.neutral()`. | 两张带日期和股票代码的表. |
| 2. [stats/core.py](../src/quanta/libs/_pandas/stats/core.py#L459-L460) | 将参数转给 `_neutral.neutral()`. 此处没有再做一次回归. | 仍是原始表. |
| 3. [检查输入并选择算法](../src/quanta/libs/_pandas/stats/_neutral.py#L98-L126) | 检查标签顺序, 转成数组. 未传 `periods`, 调用 `_cross()`. | 默认按日期分成 20 组, 每组最多 50 个有效样本. |
| 4. [恢复标签](../src/quanta/libs/_pandas/stats/_neutral.py#L121-L126) | 把系数和残差放回带索引的表, 返回 `fit`. | `fit.params` 是 20 x 2 (截距和市值系数), `fit.resid` 是 20 x 50 的调整后得分. |

**如果改成滚动回归, 从哪一步开始不同?** 前两步不变. 第 3 步传入 `neu_axis=0, periods=10` 后, 每只股票用最近 10 行数据单独拟合, 不再把不同股票放在同一个截面里.

```text
_neutral.neutral()                  先检查 periods 是否指定
├── 未指定: _cross()                在所选样本轴上做一次完整拟合
└── 已指定: 按窗口重复拟合          再检查解释变量的数量
    ├── 单个变量: simple()          例如只有 size
    └── 多个变量: multiple()        例如 size 和 beta
```

滚动路径返回分块的系数表. `resid=True` 时还会准备滚动残差对象. 只需要系数时用 `resid=False`. [5.3](#exposures) 的模拟例子可以直接检验上面第一种调用.

<a id="regression"></a>

### 5.2 回归分发, 精度与内存

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _pandas/
                └── stats/
                    ├── main.py           # 统计访问器
                    ├── core.py           # 标准化与回归入口
                    ├── _neutral.py       # 样本轴检查与计算分发
                    ├── _regression.py    # 滚动回归内核
                    └── _residual.py      # 滚动残差计算
```

[`.stats.neutral()` 的实现](../src/quanta/libs/_pandas/stats/_neutral.py#L93) 检查轴, 数据类型和正则项. DataFrame 解释变量的行列标签与因变量必须**顺序一致**. 非滚动路径返回系数表及可选的带标签残差. 滚动路径选择[单变量或多变量内核](../src/quanta/libs/_pandas/stats/_regression.py), 在滚动轴前端保留 `p - 1` 个空位, 再按系数分块写入带标签的最终结果. 请求[滚动残差](../src/quanta/libs/_pandas/stats/_residual.py) 时会保存输入快照供后续读取, 延迟计算并不等于没有内存成本.

| 研究任务 | 参数与默认精度 | 结果结构 |
| --- | --- | --- |
| 逐日截面中性化 | `neu_axis=1, periods=None`, float64 | 系数为日期 x 参数; 残差沿用原面板坐标. |
| 逐证券滚动回归 | `neu_axis=0, periods=p`, float32 | 系数为日期 x (参数, 证券); 只需系数时设置 `resid=False`. |

`periods` 决定是否滚动, `neu_axis` 决定样本轴. 设 `k` 为参数数目 (含已启用的截距), [封装层](../src/quanta/libs/_pandas/stats/_neutral.py#L119-L123)传入的有效样本门槛为非滚动 `2k+3`, 滚动 `2k+1`. 比较普通最小二乘参考值时显式设置 `l2=0` 和 `dtype="float64"`.

<a id="exposures"></a>

### 5.3 样本选择, 中性化与暴露估计

```text
project/
└── src/
    └── quanta/
        ├── libs/
        │   └── _flow/
        │       └── _extra_pandas/
        │           ├── main.py       # 注册金融访问器
        │           └── core.py       # 股票池过滤与暴露估计
        └── faclib/
            └── barra/
                ├── _base.py          # 公共描述因子
                ├── cn6.py            # CN6 因子定义
                └── us4.py            # US4 因子定义
```

先用[历史指数成分](../src/quanta/libs/_flow/_extra_pandas/main.py#L188-L195)和交易状态确定信号日股票池. 再将市值与行业分类对齐到得分面板. 对比中性化前后的暴露时必须固定样本, 否则系数变化也可能来自样本变化.

| 接口 | 计算目的 | 检查对象 |
| --- | --- | --- |
| `stats.neutral()` | 逐日拟合指定控制变量 | `resid` 是调整后的得分. |
| [`f.expose()`](../src/quanta/libs/_flow/_extra_pandas/core.py#L1427) | 估计风格暴露; 未传控制变量时读取默认 Barra 描述因子 | `params` 是回归系数, 不是组合风险贡献. |
| [`stats.expose()`](../src/quanta/libs/_pandas/stats/core.py#L463) | 向目标平均截面相关性迭代调整 | 检查调整后的得分及实际相关性. |

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `DataFrame.stats` | `neutral(neu_axis, l2, resid, **key_factors)` | 按样本轴拟合控制变量. |
| `fit` | `params` | 每个截面的截距与因子系数. |
| `fit` | `resid` | 保留输入标签的残差面板. |

**示例: 验证截面中性化前后的标签与相关性 (模拟)**

```python
import numpy as np
import pandas as pd
import quanta

rng = np.random.default_rng(42)
dates = pd.bdate_range('2024-01-02', periods=20)
size = pd.DataFrame(rng.normal(size=(20, 50)), index=dates)
score = 0.8 * size + rng.normal(size=size.shape)
fit = score.stats.neutral(neu_axis=1, l2=0.0, resid=True, size=size)
assert fit.resid.index.equals(score.index)
assert fit.resid.columns.equals(score.columns)
rho = fit.resid.corrwith(size, axis=1)
assert rho.notna().all() and rho.abs().max() < 1e-10
```

<a id="windows"></a>

### 5.4 固定窗口与事件窗口

[`rollings(21).max(3).mean()`](../src/quanta/libs/_pandas/rollings/core.py#L658) 在 21 行窗口内选择最大的 3 个观测后聚合. [`f.event(periods=4, mask=...)`](../src/quanta/libs/_flow/_extra_pandas/main.py#L124) 则按证券累计符合条件的事件. 两只股票的第 4 个历史事件可能相隔不同的交易日数.

[访问器表格与研究示例](guide.zh-CN.md#zh-features)

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `DataFrame.rollings(w)` | `max(count) / min(count)` | 先选择极值, 再聚合. |
| `selected` | `mean()` | 计算选中观测的均值. |
| `DataFrame.f` | `event(periods, mask=...)` | 按证券分别维护事件序列, 需要金融访问器. |

**示例: 验证固定窗口的样本选择 (模拟)**

```python
import pandas as pd
import quanta

panel = pd.DataFrame({'A': [1.0, 8.0, 2.0, 4.0]})
selected = panel.rollings(4).max(2)
assert selected.mean().iloc[-1, 0] == 6.0
```

<a id="portfolio"></a>

## 6. 分组, 收益对齐与组合诊断

<a id="labels"></a>

### 6.1 标签生成与两条聚合路径

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _pandas/
                ├── gen/
                │   ├── main.py              # 分组与组合入口
                │   ├── group/
                │   │   ├── __init__.py      # 组号编码与标签恢复
                │   │   └── _rank.py         # 截面排序
                │   └── portfolio/
                │       ├── __init__.py      # 对齐信号, 权重与收益
                │       └── _aggregate.py    # 按组聚合收益
                └── analysis/
                    └── core.py              # 夏普比率与回撤
```

`score.gen.group()` 将组号还原为带标签面板, 适合检查成分股和复用权重方案. `score.gen.group_return()` 把内部 [GroupResult](../src/quanta/libs/_pandas/gen/group/__init__.py#L15) 直接交给[组合计算层](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L214-L235), 仅解码实际出现的组别. 外部组号面板则通过 `pd.factorize` 编码. 两条路径最终都生成按组排序的结果.

<a id="timing"></a>

### 6.2 信号, 权重与收益日历

[分组](../src/quanta/libs/_pandas/gen/group/_rank.py) 先生成可复用的成员标签. [组合封装层](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L270) 负责日历对齐, [Numba 内核](../src/quanta/libs/_pandas/gen/portfolio/_aggregate.py#L6) 按日期并行聚合. 修改实现时要保留以下语义:

- 排序后的收益率索引决定输出日历. `fillna=True` 时先向新增日期延续整行, 再滞后信号, 不填补已有行中的空单元格. `False` 时先移动信号, 再对齐日历.
- `shift` 移动分组信号, `weight_shift` 在对齐后独立移动权重. `roll` 对当期及后续收益取算术平均, **不是复利累乘**. 末尾不足完整窗口的结果为空.
- 入组人数不等于有效贡献人数. 收益或权重缺失时不参与计算, 零权重仍可计入有效人数. `min_count` 只屏蔽收益, 不屏蔽诊断统计. 可用 `return_stats=True` 同时检查两者.

例如只有周一和周三两行信号, 收益日历含周一至周三. `shift=1, fillna=True` 时, 周二, 周三均使用周一信号; `fillna=False` 则先在原信号行上移动, 只有周三匹配到周一信号. 这里的"一期"取决于[对齐顺序](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L115-L120).

<a id="audit"></a>

### 6.3 可执行验证: 成员数与有效样本数

按[最小配置](guide.zh-CN.md#zh-quick)初始化. 以下例子不需要真实行情. A, B 同组, B 的收益缺失; 组合仍保留该日, 但不满足两个有效成员的门槛.

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `DataFrame.gen` | `group(rule, order)` | 生成可复用的分组标签. |
| `DataFrame.gen` | `portfolio(returns, shift, weight_shift, min_count)` | 以收益日历为基准聚合标签对应的收益. |
| `PortfolioResult` | `count`, `valid_count`, `coverage` | 分别记录入组人数, 有效人数与覆盖率. |

**示例: 有标签但有效样本不足的交易日 (模拟)**

```python
import pandas as pd
import quanta

days = pd.bdate_range('2024-01-08', periods=3)
labels = pd.DataFrame(1.0, index=days[[0, 2]], columns=['A', 'B'])
ret = pd.DataFrame({'A': [0.0, 0.02, 0.01], 'B': [0.0, None, 0.03]}, index=days)
result = labels.gen.portfolio(ret, shift=1, min_count=2, return_stats=True)
assert result.count.loc[days[1], 1] == 2
assert result.valid_count.loc[days[1], 1] == 1
assert result.coverage.loc[days[1], 1] == 0.5
assert pd.isna(result.returns.loc[days[1], 1])
assert abs(result.returns.loc[days[2], 1] - 0.02) < 1e-12
sparse = labels.gen.portfolio(ret, shift=1, fillna=False)
assert sparse.index.equals(days[2:])
```

核查顺序为 `count` -> `valid_count` -> `weight_sum` -> `returns`. 即使覆盖率为 100%, 权重合计为零也不能形成有效的加权平均. 参见[聚合内核](../src/quanta/libs/_pandas/gen/portfolio/_aggregate.py#L83-L111).

<a id="trade"></a>

## 7. 策略, 账户与委托文件

```text
project/
└── src/
    └── quanta/
        ├── strategies/
        │   └── meta/
        │       └── main.py        # 股票池, 调仓与信号
        └── trade/
            ├── account/
            │   └── main.py        # 读取结算持仓
            └── pipeline/
                └── tonghua/
                    └── main.py    # 结算与委托文件适配
```

[策略基类](../src/quanta/strategies/meta/main.py#L29) 提供类方法 `factor()`, 股票池与排名, 卖出/持有/买入判断以及 `rebalance()`. [信号计算](../src/quanta/strategies/meta/main.py#L288) 用目标持仓减去结算持仓, 并过滤过小的变动. `write()` 去掉证券代码的交易所后缀, 再调用账户适配器. [账户构造方法](../src/quanta/trade/account/main.py#L32) 会创建目录; 适配器按名称查找并以 `broker` 参数实例化. [文件适配器](../src/quanta/trade/pipeline/tonghua/main.py) 负责读取结算文件和写入委托. 文件写出不代表委托已执行或成交, 研究收益计算也不会调用 `write()`.

在[多因子案例](case-study.zh-CN.md)中, `signal` 输出的是目标权重及相对上一次目标的变化, 不是成交记录, 也不是与账户实际持仓核对后的股数指令.

| 访问入口 | 方法或属性 (主要参数) | 实现职责 |
| --- | --- | --- |
| `strategy` | `rebalance()` | 对比目标与结算持仓. |
| `strategy` | `signal()` | 计算需要调节的股数. |
| `strategy` | `write()` | 调用账户适配器写出文件, 不确认成交. |

**示例: 复核调仓结果 (本地, 需已初始化的 strategy, 不写委托)**

```python
positions = strategy.rebalance()
changes = strategy.signal()
print(positions.head())
print(changes.head())
```

<a id="extensions"></a>

## 8. 扩展点与验收标准

以下是源码层的接入位置, 并非运行时插件注册表. 优先选择能完成任务的最小改动范围.

| 目标 | 接入位置 | 合入前验证 |
| --- | --- | --- |
| 新增日频字段或数据源 | 按现有证券, 日期和表键写入. 新供应商在[聚宽适配](../src/quanta/data/joinquant/)的同级目录封装认证和采集, 并明确增加 [data 入口](../src/quanta/data/__init__.py). 按需更新字段映射. | 重复同步同一天不产生重复记录; 新进程中把字段名传给 `flow.astock.help()`, 核对面板单元格与原始记录. 财报必须分别保留公告日和报告期. |
| 新增数据库引擎 | 对照 [DuckDB](../src/quanta/libs/db/_engines/DuckDB.py) 和 [MySQL](../src/quanta/libs/db/_engines/MySQL.py), 实现调用方所需的读写及表结构查询方法, 复用 Parquet 公共方法, 在 `ENGINES` 和[配置](../src/quanta/config/libs.yaml)中登记同名引擎. | 在隔离数据库中往返读写空值, 时间戳和证券代码, 验证表发现与重复写入. |
| 新增 pandas 算子 | 扩展已有访问器时参照 [`.gen.group()`](../src/quanta/libs/_pandas/gen/main.py#L34) 增加薄封装. 参数校验和标签恢复放在数组内核之外. 新增访问器时创建含 `main.py` 的子包, 用 pandas 装饰器注册唯一名称. | 在新进程导入, 对照小规模 pandas 参考实现比较索引, 列, 缺失位置和数值. 覆盖并列值, 全空行, 列顺序变化和单行窗口. |
| 新增因子或策略 | 先写返回日期 x 证券面板的函数. 只有模型口径一致时才把描述因子放进 Barra 公共层. 策略继承基类并以类方法重写 `factor()`, 无需改动委托序列化. | 截断历史输入并比较截断日前的信号; 确认后续公告不改变早期得分. 先比较目标与持仓, 不调用 `write()`. |
| 新增券商文件格式 | 构造方法接收 `broker`, 实现 `read(path)` 与 `write(df, path)`. 在 [trade.pipeline](../src/quanta/trade/pipeline/__init__.py) 中按名导出类, 并在本地账户配置选择该名称. | 使用临时目录和结算样本, 核对代码, 股数单位, 正负方向, 编码和输出日期. 测试不要指向真实委托目录. |

<a id="verification"></a>

## 9. 验证, 兼容性与性能测量

<a id="smoke"></a>

### 9.1 最小验证路径

在安装依赖的源码环境中从仓库根目录运行. 前三个研究示例均使用临时配置, 不需要下载行情或写出委托.

```bash
python examples/quickstart.py
python examples/financial_pit.py
python examples/multi_factor/main.py --mode synthetic --seed 42
python docs/generate_api.py --check
```

验收点: 快速示例得到 `231 x 10` 的组合收益, 财务示例验证修订前后两组单季值, 多因子案例核对最高分组的次日收益. 最后一条命令仅检查 [API 索引](api.md) 是否与源码一致.

<a id="compat"></a>

### 9.2 当前实现的兼容性检查

以下是 `30c2829` 的实现差异, 不能把旧测试的接口错误解释为财报数值回归.

| 位置 | 当前行为 | 验证方式 |
| --- | --- | --- |
| [旧财报测试](../tests/test_finance.py#L20-L21) | 引用现有表读取器已移除的私有方法, 可能在收集阶段失败. | 先核对测试夹具, 再验证财务计算. |
| [PIT 测试](../tests/test_finance_pit.py#L20-L24) | 测试直接对事件窗口使用 `.loc` 或 `.shape`. | 需要 DataFrame 时先 `.to_frame()`; 参考[独立示例](../examples/financial_pit.py). |
| [`f.ir()`](../src/quanta/libs/_flow/_extra_pandas/main.py#L241-L249) | 按位置转发参数时将上市时长传入信号滞后期. | 显式计算 `ic(shift=1)`, 再滚动计算 ICIR. |
| [`stats.z()`](../src/quanta/libs/_pandas/stats/core.py#L67-L71) | 显式 `min_periods` 当前按完整窗口处理. | 用 pandas 核对首个有效观测日期. |

<a id="performance"></a>

### 9.3 正确性与性能基准

修改数值实现时参考[面板基准](../tests/benchmark_panels.py), [本地 PIT 基准](../tests/benchmark_pit_local.py)和[组合性能剖析](../tests/profile_portfolio.py). 先验证结果, 再计时. 记录输入规模, 缺失比例, 数据类型和线程数, 区分首次编译和预热后中位数. 进程峰值 RSS 包括运行时与输入数据. 合成 PIT 样本和本地公告历史的事件密度不同, 不能直接相互外推. 详见[测量方法](benchmarks.zh-CN.md).
