# Tech: Minute Data Access (_mins)

## Architecture

`_mins` discovers minute Parquet tables at import, creates one table reader per
directory and exposes one portfolio reader per configured portfolio type:

```
_mins/
├── __init__.py       # build portfolio readers and export calendar Series
├── _base.py          # portfolio-level registry, window and shift
└── _connect.py       # table-level Parquet access and LRU cache
```

The module uses pandas, `cachetools.LRUCache`, the database Parquet helpers and
the shared `utils.calendar` helper. It contains no Numba kernels.

The import and call graph is:

```
_mins/__init__.py
  -> settings('data').public_keys.recommend_settings.portfolio_types
  -> _meta(_portfolio_type) for each type
  -> exports calendar_days, trade_days from _connect.main.calendar

_base.py at import
  -> scan settings('libs').db.DuckDB.recommend_settings.path/parquet
  -> create _connect.main(table=directory_name) per table
  -> group readers by reader.portfolio_type

_mins.astock(end, window=1, start=None, table='eodprices')
  -> _base.main.__call__
  -> table reader __call__(start, end, window)
  -> calendar.units(...)
  -> __read_from_internal__ -> missing partitions through __read_from_db__
```

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Package assembly | `__init__.py` | Create portfolio readers, export shared day Series | Module namespace |
| Table discovery | `_base.py` module block | Scan configured Parquet directories and group readers | `TABLE_DIC` |
| Portfolio reader | `_base.main` | Expose table readers, share window, read and shift | DataFrame |
| Table reader | `_connect.main` | Read Parquet partitions and maintain per-table cache | DataFrame |
| Calendar | `_connect.main.calendar` | Select date slices by start/end/window | Day Series |
| Database facade | inherited from `db.main` | Supply Parquet helpers | DataFrame |

## Import-time discovery

`_base.py` reads the configured portfolio types and DuckDB Parquet location:

```python
TABLE_DIC = {
    i: {}
    for i in settings('data').public_keys.minfreq_settings.portfolio_types
}
table_info = settings('libs').db.DuckDB.recommend_settings
TABLES = [
    i.name
    for i in (Path(table_info.path) / table_info.parquet).iterdir()
    if i.is_dir()
]

for table in TABLES:
    x = meta_table(table=table)
    TABLE_DIC[x.portfolio_type].update({table: x})
```

Each table directory is instantiated once. The configured Parquet directory must
exist for import to succeed. `_base.main.__init__` then attaches the entries for
the requested portfolio type as attributes:

```python
self.portfolio_type = portfolio_type
[setattr(self, i, j) for i, j in TABLE_DIC.get(portfolio_type).items()]
```

Ten reader instances for a type therefore share the same table reader objects as
the module-level registry; changing a table reader's window or cache changes that
shared object.

## Portfolio calls and shared window

The portfolio reader stores a lazy `window`, defaulting to 1:

```python
@property
def window(self) -> int:
    if not hasattr(self, '_window'):
        self._window = 1
    return self._window
```

The setter propagates a new value to every table reader attached to the type:

```python
if self.window != v:
    for i in TABLE_DIC.get(self.portfolio_type).keys():
        table_instance = getattr(self, i)
        table_instance.window = v
        setattr(self, i, table_instance)
    self._window = v
```

`__call__` sets the shared window, resolves the table name and delegates:

```python
self.window = window
table = getattr(self, f"{self.portfolio_type}{table}")
return table(start, end, window)
```

The default table suffix is `eodprices`, so `_mins.astock(end=...)` resolves
`astockeodprices`. Extra kwargs are reserved and not passed through.

## Table reader and calendar

`_connect.main` combines the minfreq configuration key attributes with the
database facade:

```python
class main(type('recommend_settings', (), config.minfreq_settings.key), db):
    date_start = pd.to_datetime(config.minfreq_settings.key.date_start)
    calendar = cal(
        start=config.minfreq_settings.key.date_start,
        daily_bias=None,
        name=columns_info.trade_dt,
        baktable='aindexeodprices',
    )
```

`portfolio_type` searches configured types as table-name substrings and falls
back to `'other'`; `code` returns `portfolio_type + '_code'`. The class-level
calendar is shared by the table readers. `calendar.units(start, end, window)`
selects the dates; the intended contract is one omitted selector, but the current
`units` implementation accepts a window with both start and end omitted and then
returns the whole date series. Portfolio calls normally supply `end`, so this
edge is a direct-reader concern.

`__read_from_db__` reads one Parquet partition and transposes it:

```python
path = Path(self.path) / self.parquet / self.table / f"date={date}"
df = self.__read_parquet__(path)
df = df.T
return df
```

The printed orientation becomes rows of minute timestamps and `(field, code)`
columns. `__read_from_db__` uses the database facade's Parquet helper rather than
SQL.

## Cache behavior

Each table reader owns a `cachetools.LRUCache`. The `window` property is the cache
capacity, initialized lazily to 1:

```python
@property
def window(self) -> int:
    if not hasattr(self, '_internal_data'):
        self._internal_data = LRUCache(1)
        return 1
    return self._internal_data.maxsize

@window.setter
def window(self, v: int) -> None:
    if (v is not None) & (v != self.window):
        x = self.internal_data
        self._internal_data = LRUCache(v)
        self._internal_data.update(x)
```

Unlike the custom FIFO utility cache, `cachetools.LRUCache` is recency-based.
`start` and `end` inspect the initialized cache keys; `internal_data` and `window`
create a one-entry cache if it does not yet exist. Accessing `start` or `end`
before cache initialization can therefore raise AttributeError; initialize the
cache through `window` or a read call first.

`__read_from_internal__` loops requested dates, uses cached frames on hits and
reads misses from Parquet:

```python
dic = {}
for i in dates:
    j = self.internal_data.get(i)
    if j is None:
        j = self.__read_from_db__(pd.to_datetime(i).date())
    dic[i] = j
if not hasattr(self, '_internal_data'):
    self._internal_data = LRUCache(max([len(dic.keys()), 1]))
elif self._internal_data.maxsize < len(dic):
    self._internal_data = LRUCache(len(dic))
self._internal_data.update(dic)
return dic
```

When a request batch exceeds the current capacity, the existing cache is
replaced by a batch-sized cache and only that batch is stored. This is a
capacity-driven reset, not an eviction of individual requested frames.

## Table call and concatenation

A table reader call selects dates and reads them through the cache:

```python
dates = self.calendar.units(start, end, window)
x = self.__read_from_internal__(dates)
x = list(x.values())
x = x[0] if len(x) == 1 else pd.concat(x)
self.window = window
return x
```

## Shift

`_base.main.shift` starts from the latest cached date of the selected table:

```python
last_day = max(
    getattr(self, f"{self.portfolio_type}{table}").internal_data.keys()
)
```

It then selects the calendar property named by `calendar` and moves by n:

```python
day_list = calendar.loc[last_day:]
if len(day_list) > n:
    end = day_list.iloc[n]
else:
    raise ValueError(...)
```

For n >= 0 it takes the n-th row at or after the latest cached date; for n < 0
it slices through the latest date, drops that last row and chooses the n-th row
from that list. It calls the portfolio reader with the shifted end and the
current shared window. An empty cache makes `max()` fail; insufficient calendar
positions raise ValueError. The default calendar is `trade_days`.

## Invariants

- Import-time table discovery requires the configured
  `DuckDB.recommend_settings.path/parquet` directory and its table directories.
- Portfolio types and table readers are created from configuration; table
  readers are shared in `TABLE_DIC`.
- Portfolio `window` propagates to every table reader of the type; table `window`
  is cache capacity and None means no resize.
- A table reader returns a single frame for one selected date and concatenates
  frames for multiple dates. Results are minute-indexed with `(field, code)`.
- The cache is a recency-based `cachetools.LRUCache`; batches larger than capacity
  replace the cache with a batch-sized one. Missing partitions are read from
  `path/parquet/table/date=<date>`.
- `shift` requires a nonempty cache and enough calendar positions in the
  requested direction. No Numba kernels exist.

## Source map

| Component | Source |
|---|---|
| Package assembly | [__init__.py](../__init__.py#L1-L17) |
| Table discovery | [_base.py](../_base.py#L15-L22) |
| Portfolio reader | [_base.py](../_base.py#L24-L197) |
| Window property | [_base.py](../_base.py#L57-L73) |
| Portfolio call | [_base.py](../_base.py#L75-L133) |
| Shift | [_base.py](../_base.py#L135-L197) |
| Table reader class | [_connect.py](../_connect.py#L21-L40) |
| Parquet partition read | [_connect.py](../_connect.py#L88-L124) |
| Cache properties | [_connect.py](../_connect.py#L126-L158) |
| Cache reads | [_connect.py](../_connect.py#L160-L209) |
| Table call | [_connect.py](../_connect.py#L211-L261) |
| Data/libs mappings | [config/data.yaml](../../../config/data.yaml), [config/libs.yaml](../../../config/libs.yaml) |

---

# 技术说明: 分钟数据访问 (_mins)

## 架构

`_mins` 在导入时发现分钟 Parquet 表, 为每个目录创建一个表读取器, 并为每个
配置的资产类型暴露一个组合读取器:

```
_mins/
├── __init__.py       # 构建组合读取器并导出日历 Series
├── _base.py          # 资产级注册表, 窗口和 shift
└── _connect.py       # 表级 Parquet 访问与 LRU 缓存
```

模块使用 pandas, `cachetools.LRUCache`, 数据库 Parquet 辅助方法和共享的
`utils.calendar` 对象, 不包含 Numba 内核.

导入与调用路径:

```
_mins/__init__.py
  -> settings('data').public_keys.recommend_settings.portfolio_types
  -> 为每个类型创建 _meta(_portfolio_type)
  -> 从 _connect.main.calendar 导出 calendar_days, trade_days

_base.py 导入时
  -> 扫描 settings('libs').db.DuckDB.recommend_settings.path/parquet
  -> 每个表目录创建一个 _connect.main(table=directory_name)
  -> 按 reader.portfolio_type 分组

_mins.astock(end, window=1, start=None, table='eodprices')
  -> _base.main.__call__
  -> 表读取器 __call__(start, end, window)
  -> calendar.units(...)
  -> __read_from_internal__ -> 缺失分区经 __read_from_db__
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 包组装 | `__init__.py` | 创建组合读取器, 导出共享日期 Series | 模块命名空间 |
| 表发现 | `_base.py` 模块代码 | 扫描配置的 Parquet 目录并按类型分组 | `TABLE_DIC` |
| 组合读取器 | `_base.main` | 暴露表读取器, 共享窗口, 读取和 shift | DataFrame |
| 表读取器 | `_connect.main` | 读取 Parquet 分区并维护每表缓存 | DataFrame |
| 日历 | `_connect.main.calendar` | 按 start/end/window 选择日期 | 日期 Series |
| 数据库门面 | 继承 `db.main` | 提供 Parquet 辅助方法 | DataFrame |

## 导入时表发现

`_base.py` 读取配置的资产类型和 DuckDB Parquet 位置:

```python
TABLE_DIC = {
    i: {}
    for i in settings('data').public_keys.minfreq_settings.portfolio_types
}
table_info = settings('libs').db.DuckDB.recommend_settings
TABLES = [
    i.name
    for i in (Path(table_info.path) / table_info.parquet).iterdir()
    if i.is_dir()
]

for table in TABLES:
    x = meta_table(table=table)
    TABLE_DIC[x.portfolio_type].update({table: x})
```

每个表目录实例化一次. 配置的 Parquet 目录必须存在, 否则导入失败.
`_base.main.__init__` 把对应资产类型的条目挂成属性:

```python
self.portfolio_type = portfolio_type
[setattr(self, i, j) for i, j in TABLE_DIC.get(portfolio_type).items()]
```

同一类型的读取器实例与模块级注册表共享相同的表读取器对象; 修改某表窗口或缓存
会影响共享对象.

## 资产调用与共享窗口

组合读取器保存惰性 `window`, 默认 1:

```python
@property
def window(self) -> int:
    if not hasattr(self, '_window'):
        self._window = 1
    return self._window
```

设置器把新值传播到该类型的所有表读取器:

```python
if self.window != v:
    for i in TABLE_DIC.get(self.portfolio_type).keys():
        table_instance = getattr(self, i)
        table_instance.window = v
        setattr(self, i, table_instance)
    self._window = v
```

`__call__` 设置共享窗口, 解析表名并转发:

```python
self.window = window
table = getattr(self, f"{self.portfolio_type}{table}")
return table(start, end, window)
```

默认表后缀是 `eodprices`, 因此 `_mins.astock(end=...)` 解析到
`astockeodprices`. 额外 kwargs 保留但不转发.

## 表读取器与日历

`_connect.main` 组合 minfreq 配置键属性与数据库门面:

```python
class main(type('recommend_settings', (), config.minfreq_settings.key), db):
    date_start = pd.to_datetime(config.minfreq_settings.key.date_start)
    calendar = cal(
        start=config.minfreq_settings.key.date_start,
        daily_bias=None,
        name=columns_info.trade_dt,
        baktable='aindexeodprices',
    )
```

`portfolio_type` 在配置类型中按表名子串匹配, 缺省为 `'other'`; `code` 返回
`portfolio_type + '_code'`. 类级 calendar 被表读取器共享.
`calendar.units(start, end, window)` 选择日期; 预期契约是恰好一个省略, 但当前
`units` 接受设置 window 且 start/end 都省略的情况并返回完整日期序列. 组合读取器
通常传入 end, 这是直接调用表读取器时的边界.

`__read_from_db__` 读取单个 Parquet 分区并转置:

```python
path = Path(self.path) / self.parquet / self.table / f"date={date}"
df = self.__read_parquet__(path)
df = df.T
return df
```

结果以分钟时间戳为行, `(field, code)` 为列. `__read_from_db__` 使用数据库门面的
Parquet 辅助方法, 不经过 SQL.

## 缓存行为

每个表读取器拥有一个 `cachetools.LRUCache`. `window` 属性是缓存容量, 惰性创建时
为 1:

```python
@property
def window(self) -> int:
    if not hasattr(self, '_internal_data'):
        self._internal_data = LRUCache(1)
        return 1
    return self._internal_data.maxsize

@window.setter
def window(self, v: int) -> None:
    if (v is not None) & (v != self.window):
        x = self.internal_data
        self._internal_data = LRUCache(v)
        self._internal_data.update(x)
```

与工具层的自定义 FIFO 缓存不同, `cachetools.LRUCache` 按最近访问淘汰.
`start`/`end` 检查已初始化缓存键; `internal_data`/`window` 在缓存不存在时创建
容量为 1 的缓存. 在初始化前访问 `start`/`end` 可能抛出 AttributeError; 先通过
`window` 或读取调用初始化.

`__read_from_internal__` 遍历请求日期, 命中用缓存帧, 未命中从 Parquet 读取:

```python
dic = {}
for i in dates:
    j = self.internal_data.get(i)
    if j is None:
        j = self.__read_from_db__(pd.to_datetime(i).date())
    dic[i] = j
if not hasattr(self, '_internal_data'):
    self._internal_data = LRUCache(max([len(dic.keys()), 1]))
elif self._internal_data.maxsize < len(dic):
    self._internal_data = LRUCache(len(dic))
self._internal_data.update(dic)
return dic
```

当请求批次大于当前容量时, 原缓存会被批次大小的缓存替换, 只保存本批次. 这是
容量驱动的重置, 不是逐个请求帧的淘汰.

## 表调用与拼接

表读取器先选日期, 再经缓存读取:

```python
dates = self.calendar.units(start, end, window)
x = self.__read_from_internal__(dates)
x = list(x.values())
x = x[0] if len(x) == 1 else pd.concat(x)
self.window = window
return x
```

## Shift

`_base.main.shift` 从所选表的最新缓存日期开始:

```python
last_day = max(
    getattr(self, f"{self.portfolio_type}{table}").internal_data.keys()
)
```

再按 `calendar` 属性名选择日历并移动 n:

```python
day_list = calendar.loc[last_day:]
if len(day_list) > n:
    end = day_list.iloc[n]
else:
    raise ValueError(...)
```

n >= 0 时取最新缓存日期之后第 n 行; n < 0 时截取到最新日期, 去掉最后一行, 再从
该列表选择第 n 行. 随后以移动后的 end 和当前共享窗口调用组合读取器. 空缓存会使
`max()` 失败; 日历位置不足时抛出 ValueError. 默认日历为 `trade_days`.

## 不变量

- 导入时表发现要求配置的 `DuckDB.recommend_settings.path/parquet` 目录及其表
  目录存在.
- 资产类型和表读取器由配置创建; 表读取器保存在 `TABLE_DIC` 中共享.
- 组合 `window` 传播到该类型的全部表读取器; 表 `window` 是缓存容量, None 表示
  不改容量.
- 表读取器选择一个日期时返回单帧, 选择多个日期时沿行索引拼接. 结果以分钟时间
  戳为索引, 列为 `(field, code)`.
- 缓存是按最近访问淘汰的 `cachetools.LRUCache`; 批次大于容量时以批次大小替换
  缓存. 缺失分区读取 `path/parquet/table/date=<date>`.
- `shift` 需要非空缓存和请求方向上足够的日历位置. 模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 包组装 | [__init__.py](../__init__.py#L1-L17) |
| 表发现 | [_base.py](../_base.py#L15-L22) |
| 组合读取器 | [_base.py](../_base.py#L24-L197) |
| 窗口属性 | [_base.py](../_base.py#L57-L73) |
| 组合调用 | [_base.py](../_base.py#L75-L133) |
| shift | [_base.py](../_base.py#L135-L197) |
| 表读取器类 | [_connect.py](../_connect.py#L21-L40) |
| Parquet 分区读取 | [_connect.py](../_connect.py#L88-L124) |
| 缓存属性 | [_connect.py](../_connect.py#L126-L158) |
| 缓存读取 | [_connect.py](../_connect.py#L160-L209) |
| 表调用 | [_connect.py](../_connect.py#L211-L261) |
| 数据/库映射 | [config/data.yaml](../../../config/data.yaml), [config/libs.yaml](../../../config/libs.yaml) |
