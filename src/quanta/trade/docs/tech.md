# Tech: Trading & Execution (trade)

## Architecture

`trade` contains an account manager and one broker pipeline adapter:

```
trade/
├── __init__.py
├── account/
│   ├── __init__.py
│   └── main.py       # paths, portfolio type, settlement reading
└── pipeline/
    ├── __init__.py   # exports tonghua main as tonghua
    └── tonghua/
        ├── __init__.py
        └── main.py   # Tonghua read/write adapter
```

The public aliases are:

```python
# trade/__init__.py
from .account.main import main as account

# trade/pipeline/__init__.py
from .tonghua.main import main as tonghua
```

The implementation uses pandas, flow/funds accessors and project trade
configuration. It contains no Numba kernels.

The call graph is:

```
Account(**kwargs)
  -> store _key attributes
  -> __env_init__()
      -> __order_path__.mkdir(...)
      -> __settle_path__.mkdir(...)

Account.pipeline
  -> getattr(quanta.trade.pipeline, _pipeline)(broker=_broker)

Account.settle(file_name_by_date)
  -> __get_files_name__/max(...)
  -> self.pipeline.read(...)
  -> flow.<portfolio_type>.code_standard(...)
  -> flow Series
```

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Account constructor | `account.main.__init__` | Store kwargs and create directories | Account |
| Adapter factory | `account.main.pipeline` | Build a new broker adapter each access | Tonghua adapter |
| Path management | `__order_path__`, `__settle_path__`, `__env_init__` | Resolve and create order/settle directories | Path |
| Portfolio type | `portfolio_type` | Select explicit type or configured astock prefix | String |
| Settlement loader | `settle` | Select file, read, standardize and wrap | flow Series |
| Broker adapter | `tonghua.main.__init__` | Load broker-specific dtype/column config | Adapter |
| File reader | `tonghua.main.read` | Read xls/xlsx/csv settlement columns | DataFrame |
| File writer | `tonghua.main.write` | Rename and write order frame conditionally | None |

## Account initialization and paths

`account.main` stores the trade `system` section at class definition:

```python
system = settings('trade').system
```

The constructor turns keyword arguments into private attributes with a leading
underscore:

```python
[setattr(self, f"_{i}", j) for i, j in kwargs.items()]
self.__env_init__()
```

The path properties use `system.path`, `_strategy`, `_name`, and the configured
order or settle directory name:

```python
x = Path(self.system.path) / self._strategy / self._name / self.system.order
```

`__env_init__` creates both paths with `parents=True, exist_ok=True`.
`portfolio_type` returns `_portfolio_type` when supplied, otherwise the part
before `_` in the configured `astock_code` field:

```python
x = getattr(self, '_portfolio_type', config.key.astock_code.split('_')[0])
return x
```

The `pipeline` property resolves the configured adapter name and constructs it
fresh on every access:

```python
name = getattr(self, '_pipeline', None)
x = getattr(pipeline, name)
x = x(broker=self._broker)
return x
```

## Settlement selection and reading

`__get_files_name__` returns only file names immediately inside the settle
directory. `settle` has a notable selection rule:

```python
if file_name_by_date is None:
    file_name_by_date = self.__get_files_name__(self.__settle_path__)
else:
    file_name_by_date = [file_name_by_date]
if len(file_name_by_date):
    file_name_by_date = max(
        self.__get_files_name__(self.__settle_path__)
    ).split('.')[0]
    x = self.pipeline.read(str(self.__settle_path__ / file_name_by_date))
```

When the directory has files, the code takes the lexicographically largest
**directory filename** and strips everything from the first dot; the supplied
argument does not select a file. If the directory is empty and an argument was
provided, `len([argument])` is nonzero and `max([])` raises ValueError.

After reading, the first column becomes the index and the next column is the
position Series. Codes pass through the portfolio-type code standardizer, the
Series name is the file-date base plus `config.key.time_bias`, and the flow Series
wrapper adds `unit='share'`, `state='settle'` and `is_adj=False`. Null index
entries are removed and values are cast to float64:

```python
x = x.set_index(x.columns[0])
x = x.iloc[:, 0]
x.index = getattr(flow, self.portfolio_type).code_standard(x.index)
x.name = pd.to_datetime(file_name_by_date) + pd.Timedelta(config.key.time_bias)
x = pd.f.Series(x, unit='share', state='settle', is_adj=False)
x = x[x.index.notnull()].astype('float64')
```

If the directory is empty and `file_name_by_date` is None, the fallback chooses
the latest `flow.trade_days` before today:

```python
name = flow.trade_days[flow.trade_days < pd.Timestamp.today()][-1]
x = pd.f.Series(
    unit='share', state='settle', is_adj=False,
    name=name, cash=self._init_assets,
)
x.index.name = self.portfolio_type + '_code'
```

The fallback requires `_init_assets` in the account kwargs and a usable flow day
calendar.

## Tonghua configuration and file formats

`TonghuaPipeline.__init__` copies the configured broker mapping onto the adapter
and records the broker name:

```python
[setattr(self, i, j) for i, j in getattr(config, broker).items()]
self.broker = broker
```

A configured broker must contain `settle` and `order` structures, each with
`dtype` and `columns`. The module-level `config` is
`settings('trade').pipeline.tonghua`.

`read` maps file types as follows:

```python
data_mapping = {
    'xls': [pd.read_csv, {'encoding': 'gbk', 'sep': '\t'}],
    'xlsx': [pd.read_excel, {}],
    'csv': [pd.read_csv, {}],
}
```

`xls` is intentionally read as a GBK tab-separated CSV, not with an Excel engine.
The configured settle dtype is appended when the last dotted segment differs:

```python
if path.split('.')[-1] != self.settle.dtype:
    path = '.'.join([path, self.settle.dtype])
x = func[0](path, **func[1])[list(self.settle.columns.values())]
```

The returned columns follow the configured `settle.columns` order. Unsupported
dtypes raise ValueError.

`write` only executes inside the suffix-difference branch:

```python
if path.split('.')[-1] != self.order.dtype:
    path = '.'.join([path, self.order.dtype])
    df.columns = list(self.order.columns.values())
    getattr(df, func[0])(path, **func[1])
```

The writer uses `to_excel` for xls/xlsx and `to_csv` with GBK for csv. If the path
already ends with the order dtype, it returns without writing and without
renaming columns. Column renaming mutates the passed DataFrame in place. An
unsupported dtype raises ValueError.

## Invariants

- `account.main` requires config `system` keys (`path`, `order`, `settle`) and
  account kwargs for `_strategy`, `_name`, `_pipeline`, `_broker` and
  `_init_assets` depending on the methods used.
- `pipeline` constructs a new adapter per access; it does not cache one.
- `settle` selects the lexicographically largest settle file when any exists and
  ignores `file_name_by_date` for selection. The empty-directory plus provided
  argument path raises ValueError.
- Settlement output is a flow Series with standardized code index and a date name
  shifted by the configured time bias; fallback uses `_init_assets`.
- Tonghua read/write suffix checks compare only the final dotted segment.
  `read` appends settle dtype when needed; `write` appends order dtype, renames
  columns and writes only when the suffix differs.
- `xls` is read as GBK tab-separated CSV. `write` mutates the input DataFrame's
  columns. No Numba kernels exist.

## Source map

| Component | Source |
|---|---|
| Package alias | [__init__.py](../__init__.py#L1) |
| Account manager | [account/main.py](../account/main.py#L21-L145) |
| Path and pipeline properties | [account/main.py](../account/main.py#L32-L71) |
| Settlement | [account/main.py](../account/main.py#L73-L145) |
| Pipeline alias | [pipeline/__init__.py](../pipeline/__init__.py#L1) |
| Tonghua adapter | [pipeline/tonghua/main.py](../pipeline/tonghua/main.py#L13-L132) |
| Read/write methods | [pipeline/tonghua/main.py](../pipeline/tonghua/main.py#L28-L132) |

---

# 技术说明: 交易与执行 (trade)

## 架构

`trade` 包含账户管理器和一种券商流水线适配器:

```
trade/
├── __init__.py
├── account/
│   ├── __init__.py
│   └── main.py       # 路径, 组合类型与结算读取
└── pipeline/
    ├── __init__.py   # 将 tonghua main 导出为 tonghua
    └── tonghua/
        ├── __init__.py
        └── main.py   # 同花顺读写适配器
```

公共别名:

```python
# trade/__init__.py
from .account.main import main as account

# trade/pipeline/__init__.py
from .tonghua.main import main as tonghua
```

实现使用 pandas, flow/资金访问器和项目 trade 配置, 不包含 Numba 内核.

调用路径:

```
Account(**kwargs)
  -> 保存 _key 属性
  -> __env_init__()
      -> __order_path__.mkdir(...)
      -> __settle_path__.mkdir(...)

Account.pipeline
  -> getattr(quanta.trade.pipeline, _pipeline)(broker=_broker)

Account.settle(file_name_by_date)
  -> __get_files_name__/max(...)
  -> self.pipeline.read(...)
  -> flow.<portfolio_type>.code_standard(...)
  -> flow Series
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 账户构造器 | `account.main.__init__` | 保存 kwargs 并创建目录 | 账户实例 |
| 适配器工厂 | `account.main.pipeline` | 每次访问构建新券商适配器 | 同花顺适配器 |
| 路径管理 | `__order_path__`, `__settle_path__`, `__env_init__` | 解析并创建订单/结算目录 | Path |
| 组合类型 | `portfolio_type` | 选择显式类型或配置的 astock 前缀 | 字符串 |
| 结算加载 | `settle` | 选择文件, 读取, 标准化并包装 | flow Series |
| 券商适配器 | `tonghua.main.__init__` | 加载券商 dtype/列配置 | 适配器 |
| 文件读取 | `tonghua.main.read` | 读取 xls/xlsx/csv 结算列 | DataFrame |
| 文件写入 | `tonghua.main.write` | 有条件地重命名并写入订单 | None |

## 账户初始化与路径

`account.main` 在类定义时读取 trade 的 `system` 段:

```python
system = settings('trade').system
```

构造器将关键字参数转为带前导下划线的私有属性:

```python
[setattr(self, f"_{i}", j) for i, j in kwargs.items()]
self.__env_init__()
```

路径属性使用 `system.path`, `_strategy`, `_name` 及配置的订单/结算目录名:

```python
x = Path(self.system.path) / self._strategy / self._name / self.system.order
```

`__env_init__` 用 `parents=True, exist_ok=True` 创建两个路径. `portfolio_type`
在存在 `_portfolio_type` 时返回它, 否则取配置 `astock_code` 第一个 `_` 前的前缀:

```python
x = getattr(self, '_portfolio_type', config.key.astock_code.split('_')[0])
return x
```

`pipeline` 属性解析配置的适配器名称并每次新建实例:

```python
name = getattr(self, '_pipeline', None)
x = getattr(pipeline, name)
x = x(broker=self._broker)
return x
```

## 结算文件选择与读取

`__get_files_name__` 只返回结算目录第一层的文件名. `settle` 的选择规则:

```python
if file_name_by_date is None:
    file_name_by_date = self.__get_files_name__(self.__settle_path__)
else:
    file_name_by_date = [file_name_by_date]
if len(file_name_by_date):
    file_name_by_date = max(
        self.__get_files_name__(self.__settle_path__)
    ).split('.')[0]
    x = self.pipeline.read(str(self.__settle_path__ / file_name_by_date))
```

目录有文件时, 代码使用**目录文件名**的字典序最大值, 并去掉第一个点后的所有内容;
传入参数不用于选择. 如果目录为空且传入了参数, `len([argument])` 为非零, 会对空
列表调用 `max([])` 抛出 ValueError.

读取后第一列成为索引, 下一列作为持仓 Series. 代码通过组合类型访问器标准化,
Series 名称为文件名日期基名加 `config.key.time_bias`, flow Series 包装添加
`unit='share'`, `state='settle'`, `is_adj=False`. 空索引删除, 值转为 float64:

```python
x = x.set_index(x.columns[0])
x = x.iloc[:, 0]
x.index = getattr(flow, self.portfolio_type).code_standard(x.index)
x.name = pd.to_datetime(file_name_by_date) + pd.Timedelta(config.key.time_bias)
x = pd.f.Series(x, unit='share', state='settle', is_adj=False)
x = x[x.index.notnull()].astype('float64')
```

目录为空且 `file_name_by_date` 为 None 时, 回退取今日之前最近的 `flow.trade_days`:

```python
name = flow.trade_days[flow.trade_days < pd.Timestamp.today()][-1]
x = pd.f.Series(
    unit='share', state='settle', is_adj=False,
    name=name, cash=self._init_assets,
)
x.index.name = self.portfolio_type + '_code'
```

回退需要账户 kwargs 中的 `_init_assets` 和可用的 flow 交易日序列.

## 同花顺配置与文件格式

`TonghuaPipeline.__init__` 把配置的券商映射复制到适配器并记录券商名:

```python
[setattr(self, i, j) for i, j in getattr(config, broker).items()]
self.broker = broker
```

券商配置必须包含 `settle` 和 `order` 结构, 各有 `dtype` 与 `columns`. 模块级
`config` 为 `settings('trade').pipeline.tonghua`.

`read` 的文件类型映射:

```python
data_mapping = {
    'xls': [pd.read_csv, {'encoding': 'gbk', 'sep': '\t'}],
    'xlsx': [pd.read_excel, {}],
    'csv': [pd.read_csv, {}],
}
```

`xls` 有意按 GBK 制表符 CSV 读取, 不使用 Excel 引擎. 配置的 settle dtype 在路径
最后一段不同时追加:

```python
if path.split('.')[-1] != self.settle.dtype:
    path = '.'.join([path, self.settle.dtype])
x = func[0](path, **func[1])[list(self.settle.columns.values())]
```

返回列按配置的 `settle.columns` 顺序. 不支持的 dtype 抛出 ValueError.

`write` 只在后缀不同分支内执行:

```python
if path.split('.')[-1] != self.order.dtype:
    path = '.'.join([path, self.order.dtype])
    df.columns = list(self.order.columns.values())
    getattr(df, func[0])(path, **func[1])
```

xls/xlsx 使用 `to_excel`, csv 使用 GBK 的 `to_csv`. 路径后缀已等于订单 dtype 时
直接返回, 不写入也不重命名. 列名修改会原地改变传入 DataFrame. 不支持的 dtype
抛出 ValueError.

## 不变量

- `account.main` 需要配置 `system` 的 `path`, `order`, `settle`, 以及按所用方法
  提供 `_strategy`, `_name`, `_pipeline`, `_broker`, `_init_assets`.
- `pipeline` 每次访问都新建适配器, 不缓存实例.
- `settle` 只要目录存在文件就选择字典序最大的文件, 选择时忽略
  `file_name_by_date`. 空目录且传入参数时抛出 ValueError.
- 结算结果是带标准化代码索引的 flow Series, 日期名加配置时间偏移; 回退使用
  `_init_assets`.
- 同花顺读写只比较路径最后一段. `read` 需要时补 settle dtype; `write` 仅在后缀
  不同时补 order dtype, 重命名并写入.
- `xls` 读取为 GBK 制表符 CSV; `write` 会原地修改 DataFrame 列名. 模块不包含
  Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 包别名 | [__init__.py](../__init__.py#L1) |
| 账户管理器 | [account/main.py](../account/main.py#L21-L145) |
| 路径与流水线属性 | [account/main.py](../account/main.py#L32-L71) |
| 结算 | [account/main.py](../account/main.py#L73-L145) |
| 流水线别名 | [pipeline/__init__.py](../pipeline/__init__.py#L1) |
| 同花顺适配器 | [pipeline/tonghua/main.py](../pipeline/tonghua/main.py#L13-L132) |
| 读写方法 | [pipeline/tonghua/main.py](../pipeline/tonghua/main.py#L28-L132) |
