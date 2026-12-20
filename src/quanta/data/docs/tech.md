# Tech: Data Acquisition & Preprocessing (data)

## Architecture

`data` organizes remote extraction, field standardization and local persistence
around JoinQuant table families:

```
data/
├── __init__.py                 # daily, minute and check wrappers
└── joinquant/
    ├── __init__.py             # authentication and update order
    ├── id_table/               # record-ID updates
    ├── dt_table/               # trade-date updates
    ├── mt_table/               # minute Parquet partitions
    └── meta/
        ├── _common.py          # metadata, remote fetch and standardizer hooks
        ├── main.py             # daily metadata and table management
        └── mins.py             # minute metadata and calendar
```

The implementation uses pandas, `jqdatasdk` and the configured database facade.
It contains no Numba kernels.

The main call paths are:

```
quanta.data.daily()
  -> joinquant.daily()
  -> jq.auth(**login_info('account').joinquant)
  -> id_table.daily() -> dt_table.daily()

quanta.data.minute()
  -> joinquant.minute()
  -> jq.auth(...)
  -> mt_table.daily()

quanta.data.check()
  -> flow.astock.listing(limit)
  -> pd.db.__read__(table=...)
  -> dict_to_dataclass(dict)
```

Each table package reads its table registry once at import:

```python
_config = settings('data').tables.id_table
for i in _config.values():
    instance_obj = _class_obj(**i)
    instance_obj.daily()
```

The same loop pattern is used for `dt_table` and `minute_table`.

## Composition and responsibilities

| Layer | Code | Responsibility | Output |
|---|---|---|---|
| Top-level wrappers | `data/__init__.py` | Export daily, minute and check | Delegates to JoinQuant helpers |
| JoinQuant orchestration | `joinquant/__init__.py` | Authenticate and choose update order | Calls table package updates |
| Table registries | `id_table`, `dt_table`, `mt_table` packages | Instantiate configured table handlers and call their daily method | None |
| Common metadata | `meta._common.common` | Infer asset type, resolve code/columns, fetch remote data, choose standardizer | DataFrame |
| Daily metadata | `meta.main.main` | Supply daily security universe, time bias and DB schema operations | DataFrame or None |
| Minute metadata | `meta.mins.main` | Supply minute calendar and minute standardization | DataFrame |
| ID handler | `id_table.main.main` | Continue from max ID and loop batches | Writes rows |
| Trade-date handler | `dt_table.main.main` | Continue from last trade date or fully refresh selected tables | Writes rows |
| Minute handler | `mt_table.main.main` | Reshape minute frames and write date partitions | Parquet partitions |
| Database facade | `libs.db.main.main` | Choose DuckDB or MySQL at import and expose read/write/table methods | DataFrame or None |
| Config | `config/data.yaml` | Provide table commands, columns, keys and time bias | Box settings |

The daily and minute metadata classes combine three sources:

```python
# meta/main.py
class main(common, db, type('recommend_settings', (), config.tables.recommend_settings.key)):
    ...

# meta/mins.py
class main(common, type('recommend_settings', (), config.public_keys.minfreq_settings.key), db):
    ...
```

`common` supplies metadata and standardization hooks; `db` supplies engine
methods; the generated settings base injects configured key attributes such as
`trade_dt`, `ann_dt` and `astock_code`. `meta.main.__init__` and
`meta.mins.main.__init__` call `super().__init__(**kwargs)`, run `__env_init__`
and fetch the security universe from JoinQuant.

## Common metadata and remote extraction

`common.portfolio_type` checks configured portfolio type substrings, with
`'other'` as the fallback:

```python
for i in config.public_keys.recommend_settings.portfolio_types:
    if i in self.table:
        return i
return 'other'
```

`code` appends `_code` to that type:

```python
attr = f"{self.portfolio_type}_code"
return getattr(self, attr)
```

`columns` has two metadata sources. Dictionary metadata is merged; string
metadata is read from JoinQuant and converted to a dict:

```python
if isinstance(self.columns_information, dict):
    x = merge_dicts(*list(self.columns_information.values()))
else:
    x = eval(f"jq.get_table_info({self.columns_information})")
    x.iloc[:, 0] = x.iloc[:, 0].replace(
        config.tables.transform | {'code': self.code}
    )
    x.iloc[:, 2] = x.iloc[:, 2].replace({'date': 'datetime', 'DATE': 'datetime'})
    x = x.set_index(x.columns[0]).iloc[:, [1, 0]].T.to_dict('list')
return x
```

A local metadata example works without a remote call:

```python
class DemoTable(common):
    table = "astockeodprices"
    astock_code = "astock_code"
    columns_information = {
        "time": {"trade_dt": ["datetime", "交易日"]},
        "code": {"astock_code": ["VARCHAR(16)", "股票代码"]},
        "close": {"close": ["double(12, 2)", "收盘价"]},
    }

demo = DemoTable()
assert demo.portfolio_type == "astock"
assert demo.code == "astock_code"
assert set(demo.columns) == {"trade_dt", "astock_code", "close"}
```

`__columns_rename__` converts a dict mapping or the configured transform to a
rename dictionary, resets the source index and keeps only known columns:

```python
if isinstance(self.columns_information, dict):
    rename_dic = {
        i: list(j.keys())[0]
        for i, j in self.columns_information.items()
    }
else:
    rename_dic = config.tables.transform | {'code': self.code}
df = df.reset_index().rename(rename_dic, axis=1)
df = df.loc[:, df.columns.isin(list(self.columns.keys()))]
return df
```

`__get_data_from_jq_remote__` evaluates the configured command formatted with
the supplied kwargs:

```python
df = eval(self.commands.format(**kwargs))
return df
```

`pipeline` then selects a table-specific hook when one exists:

```python
df = self.__get_data_from_jq_remote__(**kwargs)
func = getattr(
    self,
    f"__data_standard_{self.table}__",
    self.__data_standard__,
)
df = func(df, **kwargs)
if df.empty:
    print(f"[quanta] warning: pipeline returned empty data for table <{self.table}>")
return df
```

Table-specific examples in the code include `__data_standard_aindexweights__`,
`__data_standard_astockindustrys__`, `__data_standard_astockconcept__`,
`__data_standard_afundshare__`, `__data_standard_astockhkhold__` and
`__data_standard_astockhktrade__`.

## Daily metadata and standardizer

`meta.main.__init__` fetches the stock universe, ETF fund list and index list,
and builds a trade-day series with the configured time bias. It also trims
observed trade days against the current time:

```python
self._stock = jq.get_all_securities('stock', date=None).index.tolist()
_fund = jq.get_all_securities('fund', date=None)
self._fund = _fund[_fund.iloc[:, -1] == 'etf'].index.tolist()
self._index = jq.get_all_securities('index', date=None).index.tolist()
_trade_days = pd.to_datetime(jq.get_trade_days('2005-01-01')) + pd.Timedelta(
    config.tables.recommend_settings.time_bias
)
self._trade_days = _trade_days[_trade_days <= pd.Timestamp.today() - pd.Timedelta(4, 'h')]
```

`__data_standard__` is the default daily standardizer:

```python
df = self.__columns_rename__(df)
for i in [self.ann_dt, self.trade_dt]:
    if i in df.columns:
        df[i] = pd.to_datetime(df[i]) + pd.Timedelta(
            config.tables.recommend_settings.time_bias
        )
    if (i not in df.columns) and i in self.columns.keys():
        try:
            df[i] = pd.to_datetime(kwargs['start_date']) + pd.Timedelta(
                config.tables.recommend_settings.time_bias
            )
        except KeyError:
            pass
df = df.replace({np.inf: np.nan, -np.inf: np.nan})
if self.portfolio_type == 'astock':
    df = df[df[self.code].str.contains(r'^\d', na=False)]
elif self.portfolio_type == 'afund':
    df = df[df[self.code].isin(self._fund)]
if (df[self.code].apply(lambda x: len(x)) != 6 + 1 + 4).any():
    df[self.code] = jq.normalize_code(df[self.code].to_list())
```

The date columns get the configured offset, infinities become NaN, stock/ETF
universe filters are applied, and a code column with any non-11-character value
is normalized as a whole.

`__find_max_of_exist_table__` supports incremental updates. It reads
`MAX(column)` when the table exists; when the result is null or the table is
absent, it uses the configured `date_start` for date columns and 0 otherwise.

`create_table` and `drop_table` delegate to the database facade. The MySQL branch
sets a partition rule from the configured `trade_dt` range; other engines receive
the standard parameter dictionary.

## ID-table updates

`id_table.main` extends the daily metadata class. Its `daily` method drops the
table on `if_exists='replace'`, creates it when absent, finds the largest stored
ID and then loops:

```python
if if_exists == 'replace':
    self.drop_table()
if not self.table_exist():
    getattr(self, f"create_table_{self.table}", self.create_table)()
id_key = self.__find_max_of_exist_table__(self.id_key)
df = self.pipeline(id_key=id_key)
self.__write__(df, log=True)
while len(df):
    id_key = df[self.id_key].max()
    df = self.pipeline(id_key=id_key)
    self.__write__(df, log=True)
```

A specialized create hook maps `report_period` to `trade_dt` for
`afundshare`. Its standardizers adjust dates and Stock Connect code/link rules.

## Trade-date updates

`dt_table.main.pipeline` downloads the configured table and then adds returns
when the configured metadata contains a `returns` field. The return helper tries
adjusted prices first and falls back to raw prices on an exception:

```python
try:
    return df[keys.close_adj] / df[keys.preclose_adj] - 1
except Exception:
    return df[keys.close] / df[keys.preclose] - 1
```

The pipeline then drops rows that have no non-null value outside the date and
code columns:

```python
df = df[df.drop([self.trade_dt, self.code], axis=1, errors='ignore').notnull().any(axis=1)]
```

`dt_table.main.daily` has two paths. `astocklisting` and `astockunlockshares` are
dropped, recreated and fully refreshed. Other tables resume from the latest stored
trade date, split remaining trade days into chunks of configured `periods`, and
continue while `jq.get_query_count()['spare'] > 100000`:

```python
days = self._trade_days[self._trade_days > id_key]
while i < total and jq.get_query_count()['spare'] > 100000:
    start_date = days[i]
    end_idx = min(i + periods - 1, total - 1)
    end_date = days[end_idx]
    df = self.pipeline(
        start_date=str(start_date.date()),
        end_date=str(end_date.date()),
    )
    self.__write__(df, log=True)
```

## Minute metadata and updates

`meta.mins.main` uses the same common metadata layer and a minute calendar:

```python
self.calendar = calendar(
    self.date_start,
    daily_bias=self.time_bias,
    name=self.trade_dt,
)
```

Its `__data_standard__` renames columns, parses minute timestamps without adding
a daily bias, replaces infinities, filters the universe and normalizes codes.
`mt_table.main.pipeline` adds returns and reshapes the frame:

```python
df.columns.name = 'values'
df.columns = pd.CategoricalIndex(df.columns)
df[self.code] = pd.CategoricalIndex(df[self.code])
df = df.set_index([self.trade_dt, self.code]).unstack(self.code).T.sort_index()
return df
```

The result has fields and codes as rows and minute timestamps as columns.

`mt_table.main.daily` writes one Parquet partition per day. `if_exists='replace'`
removes the table directory first; otherwise it starts after the latest
`date=...` partition, or after `date_start` when no partition exists:

```python
table_path = Path(self.path) / self.parquet / self.table
if if_exists == 'replace':
    if os.path.exists(table_path):
        shutil.rmtree(table_path)
table_path.mkdir(parents=True, exist_ok=True)

id_key = [p for p in table_path.iterdir() if p.is_dir()]
id_key = self.date_start if not len(id_key) else max(id_key).__str__().split('date=')[-1]
days = self.trade_days[self.trade_days > id_key]

for i in days:
    if jq.get_query_count()['spare'] > 10000000:
        df = self.pipeline(start_date=str(i.date()), end_date=str(i.date()))
        df.db.write_parquet(path=table_path / f"date={i.date()}", log=True)
    else:
        break
```

Minute updates do not fill earlier gaps; they continue from the latest available
partition and stop when the remaining query quota is at most 10,000,000.

## Local check

`joinquant.check` gets a boolean listing table, stacks it into an eligible-row
index, reads each local table, filters rows where every data column is null and
returns a dynamic dataclass bundle:

```python
df = flow.astock.listing(limit=limit).loc[start_date:].stack()
dic = {}
for i in tables:
    t = pd.db.__read__(table=i).set_index(df.index.names).reindex(df.index)[df]
    t = t[t.isnull().all(axis=1)]
    dic[i] = t
x = dict_to_dataclass(dic)
return x
```

The check is local: it needs the configured database and `flow` listing data,
not a JoinQuant login. The top-level `quanta.data.check` is the same function.

## Invariants

- `daily()` authenticates and runs ID updates before trade-date updates;
  `minute()` authenticates and runs the minute family. Both depend on
  `jqdatasdk`.
- Table package loops instantiate configured handlers and call `daily()`.
  ID updates resume by maximum ID; trade-date updates resume by last date;
  minute updates resume by latest partition date.
- `common.pipeline` prefers a table-specific standardizer; an empty result warning
  is printed but the empty frame is returned.
- Date offsets are applied in daily and minute standardizers; minute frames are
  not given the daily time bias. Code normalization is all-or-nothing per frame.
- Returns use adjusted close/preclose first, with a raw-price fallback on an
  exception. `meta.main` and `meta.mins` rely on classes assembled from common,
  database and configured-key bases.
- Full refresh applies to `astocklisting` and `astockunlockshares`; quota stops
  are above 100,000 for daily trade-date updates and above 10,000,000 for minute
  updates.
- No Numba kernels exist in this module.

## Source map

| Component | Source |
|---|---|
| Top-level wrappers | [__init__.py](../__init__.py#L1-L13) |
| JoinQuant authentication and check | [joinquant/__init__.py](../joinquant/__init__.py#L15-L76) |
| Common metadata and pipeline | [joinquant/meta/_common.py](../joinquant/meta/_common.py#L13-L225) |
| Daily metadata | [joinquant/meta/main.py](../joinquant/meta/main.py#L19-L241) |
| Minute metadata | [joinquant/meta/mins.py](../joinquant/meta/mins.py#L19-L110) |
| ID-table handler | [joinquant/id_table/main.py](../joinquant/id_table/main.py#L18-L233) |
| Trade-date handler | [joinquant/dt_table/main.py](../joinquant/dt_table/main.py#L18-L268) |
| Minute handler | [joinquant/mt_table/main.py](../joinquant/mt_table/main.py#L18-L128) |
| Database facade | [libs/db/main.py](../../libs/db/main.py#L19-L33) |
| Table defaults | [config/data.yaml](../../config/data.yaml) |

---

# 技术说明: 数据获取与预处理 (data)

## 架构

`data` 围绕聚宽表族组织远程提取, 字段标准化和本地持久化:

```
data/
├── __init__.py                 # daily, minute 与 check 包装
└── joinquant/
    ├── __init__.py             # 认证与更新顺序
    ├── id_table/               # 按记录 ID 更新
    ├── dt_table/               # 按交易日期更新
    ├── mt_table/               # 分钟 Parquet 分区
    └── meta/
        ├── _common.py          # 元数据, 远程获取与标准化钩子
        ├── main.py             # 日频元数据与表管理
        └── mins.py             # 分钟元数据与日历
```

实现使用 pandas, `jqdatasdk` 与配置的数据库门面, 不包含 Numba 内核.

主要调用路径:

```
quanta.data.daily()
  -> joinquant.daily()
  -> jq.auth(**login_info('account').joinquant)
  -> id_table.daily() -> dt_table.daily()

quanta.data.minute()
  -> joinquant.minute()
  -> jq.auth(...)
  -> mt_table.daily()

quanta.data.check()
  -> flow.astock.listing(limit)
  -> pd.db.__read__(table=...)
  -> dict_to_dataclass(dict)
```

每个表包在导入时读取表注册表:

```python
_config = settings('data').tables.id_table
for i in _config.values():
    instance_obj = _class_obj(**i)
    instance_obj.daily()
```

`dt_table` 和 `minute_table` 使用同样模式.

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 顶层包装 | `data/__init__.py` | 导出 daily, minute, check | 委托给聚宽辅助函数 |
| 聚宽编排 | `joinquant/__init__.py` | 认证并决定更新顺序 | 调用表包更新 |
| 表注册表 | `id_table`, `dt_table`, `mt_table` 包 | 实例化配置表处理器并调用其 daily | None |
| 公共元数据 | `meta._common.common` | 推断资产类型, 解析代码/列, 远程获取, 选择标准化方法 | DataFrame |
| 日频元数据 | `meta.main.main` | 提供股票池, 时间偏移和数据库表操作 | DataFrame 或 None |
| 分钟元数据 | `meta.mins.main` | 提供分钟日历和分钟标准化 | DataFrame |
| ID 处理器 | `id_table.main.main` | 从最大 ID 之后循环分批 | 写入行 |
| 交易日期处理器 | `dt_table.main.main` | 从最后交易日续更或全量刷新指定表 | 写入行 |
| 分钟处理器 | `mt_table.main.main` | 重排分钟帧并写日期分区 | Parquet 分区 |
| 数据库门面 | `libs.db.main.main` | 导入时选择 DuckDB 或 MySQL, 提供读写/表操作 | DataFrame 或 None |
| 配置 | `config/data.yaml` | 提供表命令, 列, 键与时间偏移 | Box 设置 |

日频和分钟元数据类组合三个来源:

```python
# meta/main.py
class main(common, db, type('recommend_settings', (), config.tables.recommend_settings.key)):
    ...

# meta/mins.py
class main(common, type('recommend_settings', (), config.public_keys.minfreq_settings.key), db):
    ...
```

`common` 提供元数据和标准化钩子; `db` 提供引擎方法; 动态设置基类注入
`trade_dt`, `ann_dt`, `astock_code` 等配置键属性. `meta.main.__init__` 和
`meta.mins.main.__init__` 调用 `super().__init__(**kwargs)`, 执行
`__env_init__` 并从聚宽获取证券池.

## 公共元数据与远程提取

`common.portfolio_type` 检查配置的资产类型子串, 缺省为 `'other'`:

```python
for i in config.public_keys.recommend_settings.portfolio_types:
    if i in self.table:
        return i
return 'other'
```

`code` 在类型后附加 `_code`:

```python
attr = f"{self.portfolio_type}_code"
return getattr(self, attr)
```

`columns` 有两种元数据来源. 字典元数据被合并; 字符串元数据从聚宽读取并转成字典:

```python
if isinstance(self.columns_information, dict):
    x = merge_dicts(*list(self.columns_information.values()))
else:
    x = eval(f"jq.get_table_info({self.columns_information})")
    x.iloc[:, 0] = x.iloc[:, 0].replace(
        config.tables.transform | {'code': self.code}
    )
    x.iloc[:, 2] = x.iloc[:, 2].replace({'date': 'datetime', 'DATE': 'datetime'})
    x = x.set_index(x.columns[0]).iloc[:, [1, 0]].T.to_dict('list')
return x
```

本地元数据示例不发起远程调用:

```python
class DemoTable(common):
    table = "astockeodprices"
    astock_code = "astock_code"
    columns_information = {
        "time": {"trade_dt": ["datetime", "交易日"]},
        "code": {"astock_code": ["VARCHAR(16)", "股票代码"]},
        "close": {"close": ["double(12, 2)", "收盘价"]},
    }

demo = DemoTable()
assert demo.portfolio_type == "astock"
assert demo.code == "astock_code"
assert set(demo.columns) == {"trade_dt", "astock_code", "close"}
```

`__columns_rename__` 把字典映射或配置转换表变成重命名字典, 重置源索引并只保留已知列:

```python
if isinstance(self.columns_information, dict):
    rename_dic = {
        i: list(j.keys())[0]
        for i, j in self.columns_information.items()
    }
else:
    rename_dic = config.tables.transform | {'code': self.code}
df = df.reset_index().rename(rename_dic, axis=1)
df = df.loc[:, df.columns.isin(list(self.columns.keys()))]
return df
```

`__get_data_from_jq_remote__` 用传入 kwargs 格式化配置命令并求值:

```python
df = eval(self.commands.format(**kwargs))
return df
```

`pipeline` 优先选择表专用钩子:

```python
df = self.__get_data_from_jq_remote__(**kwargs)
func = getattr(
    self,
    f"__data_standard_{self.table}__",
    self.__data_standard__,
)
df = func(df, **kwargs)
if df.empty:
    print(f"[quanta] warning: pipeline returned empty data for table <{self.table}>")
return df
```

代码中的专用示例包括 `__data_standard_aindexweights__`,
`__data_standard_astockindustrys__`, `__data_standard_astockconcept__`,
`__data_standard_afundshare__`, `__data_standard_astockhkhold__` 与
`__data_standard_astockhktrade__`.

## 日频元数据与标准化

`meta.main.__init__` 获取股票池, ETF 基金列表和指数列表, 并构造带配置时间偏移的
交易日序列, 再用当前时间裁剪:

```python
self._stock = jq.get_all_securities('stock', date=None).index.tolist()
_fund = jq.get_all_securities('fund', date=None)
self._fund = _fund[_fund.iloc[:, -1] == 'etf'].index.tolist()
self._index = jq.get_all_securities('index', date=None).index.tolist()
_trade_days = pd.to_datetime(jq.get_trade_days('2005-01-01')) + pd.Timedelta(
    config.tables.recommend_settings.time_bias
)
self._trade_days = _trade_days[_trade_days <= pd.Timestamp.today() - pd.Timedelta(4, 'h')]
```

`__data_standard__` 是默认日频标准化器:

```python
df = self.__columns_rename__(df)
for i in [self.ann_dt, self.trade_dt]:
    if i in df.columns:
        df[i] = pd.to_datetime(df[i]) + pd.Timedelta(
            config.tables.recommend_settings.time_bias
        )
    if (i not in df.columns) and i in self.columns.keys():
        try:
            df[i] = pd.to_datetime(kwargs['start_date']) + pd.Timedelta(
                config.tables.recommend_settings.time_bias
            )
        except KeyError:
            pass
df = df.replace({np.inf: np.nan, -np.inf: np.nan})
if self.portfolio_type == 'astock':
    df = df[df[self.code].str.contains(r'^\d', na=False)]
elif self.portfolio_type == 'afund':
    df = df[df[self.code].isin(self._fund)]
if (df[self.code].apply(lambda x: len(x)) != 6 + 1 + 4).any():
    df[self.code] = jq.normalize_code(df[self.code].to_list())
```

日期列加配置偏移, 无穷值变 NaN, 过滤股票/ETF 证券池, 只要代码列有长度不是 11 的
值就整列标准化.

`__find_max_of_exist_table__` 支持增量更新. 表存在时读取 `MAX(column)`;
结果为空或表不存在时, 日期列取配置的 `date_start`, 其他列取 0.

`create_table` 和 `drop_table` 委托给数据库门面. MySQL 分支使用配置的
`trade_dt` 范围设置分区; 其他引擎接收标准参数字典.

## ID 表更新

`id_table.main` 继承日频元数据类. `daily` 在 `if_exists='replace'` 时删表, 表不
存在时建表, 找到最大已存 ID 后循环:

```python
if if_exists == 'replace':
    self.drop_table()
if not self.table_exist():
    getattr(self, f"create_table_{self.table}", self.create_table)()
id_key = self.__find_max_of_exist_table__(self.id_key)
df = self.pipeline(id_key=id_key)
self.__write__(df, log=True)
while len(df):
    id_key = df[self.id_key].max()
    df = self.pipeline(id_key=id_key)
    self.__write__(df, log=True)
```

`afundshare` 有专用建表钩子, 把 `report_period` 映射为 `trade_dt`. 其标准化器
调整日期并应用沪深港通代码/链接规则.

## 交易日期表更新

`dt_table.main.pipeline` 下载配置表, 在配置元数据含 `returns` 字段时追加收益率.
收益辅助函数优先使用复权价, 异常时回退到原价:

```python
try:
    return df[keys.close_adj] / df[keys.preclose_adj] - 1
except Exception:
    return df[keys.close] / df[keys.preclose] - 1
```

随后删除日期与代码列之外全为空的记录:

```python
df = df[df.drop([self.trade_dt, self.code], axis=1, errors='ignore').notnull().any(axis=1)]
```

`dt_table.main.daily` 有两条路径. `astocklisting` 与 `astockunlockshares` 每次
删表, 重建并全量刷新. 其他表从最后已存交易日之后开始, 按配置的 `periods` 分块,
并在 `jq.get_query_count()['spare'] > 100000` 时继续:

```python
days = self._trade_days[self._trade_days > id_key]
while i < total and jq.get_query_count()['spare'] > 100000:
    start_date = days[i]
    end_idx = min(i + periods - 1, total - 1)
    end_date = days[end_idx]
    df = self.pipeline(
        start_date=str(start_date.date()),
        end_date=str(end_date.date()),
    )
    self.__write__(df, log=True)
```

## 分钟元数据与更新

`meta.mins.main` 使用相同的公共元数据层和分钟日历:

```python
self.calendar = calendar(
    self.date_start,
    daily_bias=self.time_bias,
    name=self.trade_dt,
)
```

其 `__data_standard__` 重命名列, 解析分钟时间戳但不加日频偏移, 替换无穷值, 过滤
证券池并标准化代码. `mt_table.main.pipeline` 追加收益率并重排:

```python
df.columns.name = 'values'
df.columns = pd.CategoricalIndex(df.columns)
df[self.code] = pd.CategoricalIndex(df[self.code])
df = df.set_index([self.trade_dt, self.code]).unstack(self.code).T.sort_index()
return df
```

结果是字段和代码为行, 分钟时间戳为列.

`mt_table.main.daily` 每天写一个 Parquet 分区. `if_exists='replace'` 先删除表目录;
否则从最新 `date=...` 分区之后开始, 没有分区时从 `date_start` 之后开始:

```python
table_path = Path(self.path) / self.parquet / self.table
if if_exists == 'replace':
    if os.path.exists(table_path):
        shutil.rmtree(table_path)
table_path.mkdir(parents=True, exist_ok=True)

id_key = [p for p in table_path.iterdir() if p.is_dir()]
id_key = self.date_start if not len(id_key) else max(id_key).__str__().split('date=')[-1]
days = self.trade_days[self.trade_days > id_key]

for i in days:
    if jq.get_query_count()['spare'] > 10000000:
        df = self.pipeline(start_date=str(i.date()), end_date=str(i.date()))
        df.db.write_parquet(path=table_path / f"date={i.date()}", log=True)
    else:
        break
```

分钟更新不补更早的缺口; 它从最新可用分区之后继续, 剩余查询额度不大于
10,000,000 时停止.

## 本地检查

`joinquant.check` 获取上市状态布尔表, 堆叠成合格行索引, 读取各本地表, 筛选全部
数据列均为空的行, 最后返回动态 dataclass 包:

```python
df = flow.astock.listing(limit=limit).loc[start_date:].stack()
dic = {}
for i in tables:
    t = pd.db.__read__(table=i).set_index(df.index.names).reindex(df.index)[df]
    t = t[t.isnull().all(axis=1)]
    dic[i] = t
x = dict_to_dataclass(dic)
return x
```

检查是本地操作: 需要配置的数据库和 `flow` 上市数据, 不需要聚宽登录. 顶层
`quanta.data.check` 是同一个函数.

## 不变量

- `daily()` 认证后先更新 ID 表, 再更新交易日期表; `minute()` 认证后更新分钟表.
  两者都依赖 `jqdatasdk`.
- 表包循环实例化配置处理器并调用 `daily()`. ID 更新按最大 ID 续更; 交易日期更新
  按最后日期续更; 分钟更新按最新分区日期续更.
- `common.pipeline` 优先使用表专用标准化器; 结果为空时打印警告, 但仍返回空帧.
- 日频与分钟标准化器都会应用日期偏移; 分钟帧不加日频时间偏移. 代码标准化针对
  整帧判断.
- 收益率优先使用复权收盘/前收盘, 异常时回退原价. `meta.main` 与 `meta.mins`
  依赖 common, 数据库和配置键基类组合出的类.
- `astocklisting` 与 `astockunlockshares` 每次全量刷新; 日频交易日期更新额度
  门槛为 100,000, 分钟更新为 10,000,000.
- 本模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 顶层包装 | [__init__.py](../__init__.py#L1-L13) |
| 聚宽认证与 check | [joinquant/__init__.py](../joinquant/__init__.py#L15-L76) |
| 公共元数据与 pipeline | [joinquant/meta/_common.py](../joinquant/meta/_common.py#L13-L225) |
| 日频元数据 | [joinquant/meta/main.py](../joinquant/meta/main.py#L19-L241) |
| 分钟元数据 | [joinquant/meta/mins.py](../joinquant/meta/mins.py#L19-L110) |
| ID 表处理器 | [joinquant/id_table/main.py](../joinquant/id_table/main.py#L18-L233) |
| 交易日期处理器 | [joinquant/dt_table/main.py](../joinquant/dt_table/main.py#L18-L268) |
| 分钟处理器 | [joinquant/mt_table/main.py](../joinquant/mt_table/main.py#L18-L128) |
| 数据库门面 | [libs/db/main.py](../../libs/db/main.py#L19-L33) |
| 表默认配置 | [config/data.yaml](../../config/data.yaml) |
