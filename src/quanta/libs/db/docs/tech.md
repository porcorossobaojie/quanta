# Tech: Database Engine (db)

## Architecture

`db` selects one engine implementation at import time and exposes it through a
common facade:

```
db/
├── main.py                      # engine selection and facade
├── _data_type_standard/
│   ├── __init__.py              # exports data_trans
│   └── main.py                  # SQL type translation
└── _engines/
    ├── meta.py                  # parameter merging, timing, Parquet helpers
    ├── DuckDB.py                # DuckDB implementation
    └── MySQL.py                 # MySQL implementation
```

The implementation uses pandas, DuckDB, SQLAlchemy, pymysql and the project's
configuration layer. It contains no Numba kernels.

The selected facade is:

```python
config = settings('libs').db
ENGINES = {'DuckDB': DuckDB, 'MySQL': MySQL}
meta = ENGINES.get(config.recommend_settings)

class main(meta):
    engine_type = config.recommend_settings

    def __init__(self, **kwargs):
        [setattr(self, i, j) for i, j in kwargs.items()]
```

Because the base class is chosen at import, later changes to
`settings('libs').db.recommend_settings` do not replace `meta` or
`engine_type`.

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Facade selection | `db/main.py` | Choose DuckDB or MySQL as the base class | `db.main` |
| Shared engine base | `_engines/meta.py` | Merge MRO/instance/call parameters, time calls, handle Parquet | Attributes or DataFrame |
| Type translation | `_data_type_standard/main.py` | Map base type names and optionally preserve sizes | SQL type string |
| DuckDB engine | `_engines/DuckDB.py` | Connection, SQL, metadata, table DDL and DataFrame writes | DataFrame or None |
| MySQL engine | `_engines/MySQL.py` | Connection, pymysql SQL, metadata, table DDL and `to_sql` writes | DataFrame or None |

The facade instance carries per-call attributes; the selected engine's methods
look them up through the shared parameter merger.

## Shared parameter and helper layer

`__get_all_parents_dict__` returns the MRO from base to derived, excluding
`object`:

```python
[parent for parent in cls.mro() if parent is not object][::-1]
```

`__parameters__` gathers direct class attributes along that MRO, then the
instance dictionary, then each supplied mapping:

```python
all_sources = [
    *[filter_class_attrs(i) for i in self.__get_all_parents_dict__()],
    filter_class_attrs(self),
    *args
]
res = merge_dicts(*all_sources)
final_params = {}
for k, v in res.items():
    final_params[k] = getattr(self, k) if isinstance(v, property) else v
```

`merge_dicts` is the one-level merge used by the utility layer: a later non-None
value wins. Property descriptors are resolved on the instance before the result
is returned.

`__call__` applies merged parameters in place or returns a new instance:

```python
parameters = self.__parameters__(kwargs)
if replace:
    return self.__class__(**parameters)
[setattr(self, i, j) for i, j in parameters.items()]
```

The Parquet helpers do not use SQL engines:

```python
@classmethod
def __read_parquet__(cls, path, file_name=None):
    if file_name is not None:
        if file_name.split('.')[-1] != 'parquet':
            file_name = f"{file_name}.parquet"
        return pd.read_parquet(f"{path}/{file_name}")
    return pd.read_parquet(f"{path}")
```

`__write_parquet__` creates the destination directory, defaults the file name to
`data_0`, adds a missing `.parquet` suffix and calls `DataFrame.to_parquet`.
`__timing_decorator__` returns the utility timing decorator configured with
schema/table labels.

## SQL type translation

The mapping module loads the engine section of `libs.yaml`:

```python
parts = data_type.split('(')
base_type = parts[0].upper()
recommend_settings = (
    config.recommend_settings
    if recommend_settings is None
    else recommend_settings
)
dic = config[recommend_settings].data_type.to_dict()
translated_type = dic.get(base_type, dic['UNDIFINED'])
if len(parts) > 1 and translated_type in dic['MPS']:
    return f"{translated_type}({parts[1]}"
return translated_type
```

A size suffix is kept only when the translated type is listed in that engine's
`MPS`. DuckDB keeps DECIMAL sizes; MySQL keeps sizes for INTEGER, FLOAT, REAL,
DOUBLE, DECIMAL and VARCHAR. Unknown base types use `UNDIFINED`, which maps to
VARCHAR for DuckDB and VARCHAR(255) for MySQL.

```python
assert data_trans("VARCHAR(16)", "DuckDB") == "VARCHAR"
assert data_trans("DECIMAL(10,2)", "DuckDB") == "DECIMAL(10,2)"
assert data_trans("VARCHAR(16)", "MySQL") == "VARCHAR(16)"
assert data_trans("FOO", "MySQL") == "VARCHAR(255)"
```

## DuckDB engine

### Connection and metadata

`__engine__` resolves the file path from `path` and `database` and opens it with
`duckdb.connect`:

```python
path = kwargs.get('path', cls.path)
database = kwargs.get('database', cls.database)
database = f"{path}/{database}.duckdb"
x = duckdb.connect(
    database=database,
    read_only=kwargs.get('read_only', False),
)
x.execute("SET wal_autocheckpoint='2GB';")
```

`__env_init__` creates the schema and Parquet directory. `__schema_info__`
queries `INFORMATION_SCHEMA.COLUMNS` and keeps selected metadata columns.
`__find__` searches the string representation of every metadata column with a
case-insensitive `contains`.

`__columns_connect__` accepts `None`, a string, a list or a column dictionary.
Dictionary values supply type and optional comment; the method translates the
type via `data_trans('...', 'DuckDB')` and returns either SQL text or a tuple of
`(columns SQL, comments dict)`.

`__read__` merges arguments, builds:

```python
command = 'SELECT {columns} FROM {schema}.{table}'.format(**parameters)
if parameters.get('where', None) is not None:
    where_clause = parameters['where'].replace('"', "'")
    command = f"{command} WHERE {where_clause}"
```

It optionally prints the command, executes with `read_only=True`, and returns the
query result as a DataFrame. `__table_exist__` searches metadata; an omitted
schema matches all schemas, and comparison is case-sensitive.

### Table creation and writes

`__create_table__` builds `CREATE TABLE IF NOT EXISTS`; dictionary columns may
also produce a transaction containing `COMMENT ON COLUMN` statements.
`__drop_table__` uses `DROP TABLE IF EXISTS`.

`__write__` uses `register('df_obj', df_obj)` and the statements:

```python
insert_stmt = "INSERT INTO {database}.{schema}.{table} BY NAME SELECT * FROM df_obj"
create_stmt = "CREATE OR REPLACE TABLE {database}.{schema}.{table} AS SELECT * FROM df_obj"
```

If the table exists, `replace` drops and recreates before insert; `append` uses
the insert statement; `fail` raises. If the table is new, the method first tries
the configured schema creation and insert, then falls back to
`CREATE OR REPLACE TABLE` using the DataFrame shape. The DataFrame index can be
reset into columns with `index=True`.

## MySQL engine

### Connection, reads and metadata

`__URL__` constructs the SQLAlchemy URL from configured connection fields.
`__engine__` creates the SQLAlchemy engine; extra kwargs are ignored in that
method. `__command__` uses pymysql, commits and returns `fetchall()` rows.

`__read__` builds the same SELECT skeleton but uses `pd.read_sql`. With
`chunksize`, it runs successive queries:

```python
order = ('{sql_command} LIMIT {chunksize} OFFSET {offset}').format_map(order_params)
obj = pd.read_sql(order, con=engine)
```

There is no automatic ORDER BY; callers must make paging deterministic.
`__schema_info__` selects four metadata columns, and `__find__` is a
case-insensitive substring search. `__table_exist__` lowercases schema/table
names; an omitted schema matches all schemas.

### Table DDL and writes

`__create_table__` can add an AUTO_INCREMENT primary key, indexes and a
`RANGE COLUMNS` partition. When partitioning is used, the primary key becomes a
composite unique key with the first partition column; the boundary list gets a
trailing MAXVALUE.

```python
if primary_key:
    if partition is None:
        primary_command = f'`{primary_key}` INT NOT NULL AUTO_INCREMENT PRIMARY KEY, '
    else:
        partition_key = list(partition.keys())[0]
        primary_command = (
            f'`{primary_key}` INT NOT NULL AUTO_INCREMENT, '
            f'UNIQUE KEY (`{primary_key}`, `{partition_key}`), '
        )
```

`__write__` delegates to `DataFrame.to_sql` with a `chunksize` of 320000. It does
not call `__create_table__` and does not use the custom type mapper in this path.
`if_exists` is passed to pandas; `index` controls index writing.

## Invariants

- Engine selection is an import-time class decision; the facade and its
  `engine_type` stay fixed until the module is reloaded.
- `__parameters__` merges reverse-MRO class attributes, instance attributes and
  call arguments; later non-None values win. Property values resolve on the
  instance. `__call__` updates in place or returns a new instance.
- Type fallback is `UNDIFINED`; size suffixes survive only for mapped `MPS`
  types. `__data_trans__` on each engine passes its own engine name.
- DuckDB uses DataFrame-returning SQL commands, BY NAME inserts and a
  DataFrame-schema fallback for table creation. MySQL uses pymysql/SQLAlchemy,
  `pd.read_sql`, custom DDL when called directly and `to_sql` for writes.
- Parquet helpers are pandas-only and suffix-aware; they do not use the selected
  database engine.
- No Numba kernels exist in this module.

## Source map

| Component | Source |
|---|---|
| Facade and engine selection | [main.py](../main.py#L19-L33) |
| SQL type mapping | [_data_type_standard/main.py](../_data_type_standard/main.py#L14-L60) |
| Shared engine base | [_engines/meta.py](../_engines/meta.py#L16-L262) |
| DuckDB engine | [_engines/DuckDB.py](../_engines/DuckDB.py#L21-L403) |
| MySQL engine | [_engines/MySQL.py](../_engines/MySQL.py#L22-L461) |
| Engine defaults | [config/libs.yaml](../../../config/libs.yaml) |

---

# 技术说明: 数据库引擎 (db)

## 架构

`db` 在导入时选择一个引擎实现, 通过统一门面暴露:

```
db/
├── main.py                      # 引擎选择与门面
├── _data_type_standard/
│   ├── __init__.py              # 导出 data_trans
│   └── main.py                  # SQL 类型转换
└── _engines/
    ├── meta.py                  # 参数合并, 计时, Parquet 辅助
    ├── DuckDB.py                # DuckDB 实现
    └── MySQL.py                 # MySQL 实现
```

实现使用 pandas, DuckDB, SQLAlchemy, pymysql 和项目配置层, 不包含 Numba 内核.

选择后的门面:

```python
config = settings('libs').db
ENGINES = {'DuckDB': DuckDB, 'MySQL': MySQL}
meta = ENGINES.get(config.recommend_settings)

class main(meta):
    engine_type = config.recommend_settings

    def __init__(self, **kwargs):
        [setattr(self, i, j) for i, j in kwargs.items()]
```

基类在导入时选定, 后续修改 `settings('libs').db.recommend_settings` 不会替换
`meta` 或 `engine_type`.

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 门面选择 | `db/main.py` | 选择 DuckDB 或 MySQL 作为基类 | `db.main` |
| 公共引擎基类 | `_engines/meta.py` | 合并 MRO/实例/调用参数, 计时, Parquet | 属性或 DataFrame |
| 类型转换 | `_data_type_standard/main.py` | 映射基础类型, 按需保留大小 | SQL 类型字符串 |
| DuckDB 引擎 | `_engines/DuckDB.py` | 连接, SQL, 元数据, DDL 与 DataFrame 写入 | DataFrame 或 None |
| MySQL 引擎 | `_engines/MySQL.py` | 连接, pymysql SQL, 元数据, DDL 与 `to_sql` 写入 | DataFrame 或 None |

门面实例保存单次调用属性; 选定引擎的方法通过共享参数合并器读取它们.

## 公共参数与辅助层

`__get_all_parents_dict__` 从基类到派生类返回 MRO, 不含 `object`:

```python
[parent for parent in cls.mro() if parent is not object][::-1]
```

`__parameters__` 收集沿 MRO 的直接类属性, 再收集实例字典和每个传入映射:

```python
all_sources = [
    *[filter_class_attrs(i) for i in self.__get_all_parents_dict__()],
    filter_class_attrs(self),
    *args
]
res = merge_dicts(*all_sources)
final_params = {}
for k, v in res.items():
    final_params[k] = getattr(self, k) if isinstance(v, property) else v
```

`merge_dicts` 做单层合并: 后出现的非 None 值优先. 属性描述符在实例上解析后再返回
结果.

`__call__` 就地应用合并参数或返回新实例:

```python
parameters = self.__parameters__(kwargs)
if replace:
    return self.__class__(**parameters)
[setattr(self, i, j) for i, j in parameters.items()]
```

Parquet 辅助方法不经过 SQL 引擎:

```python
@classmethod
def __read_parquet__(cls, path, file_name=None):
    if file_name is not None:
        if file_name.split('.')[-1] != 'parquet':
            file_name = f"{file_name}.parquet"
        return pd.read_parquet(f"{path}/{file_name}")
    return pd.read_parquet(f"{path}")
```

`__write_parquet__` 创建目标目录, 文件名默认 `data_0`, 补缺失的 `.parquet`
后缀并调用 `DataFrame.to_parquet`. `__timing_decorator__` 返回带 schema/table
标签的计时装饰器.

## SQL 类型转换

映射模块读取 `libs.yaml` 的引擎段:

```python
parts = data_type.split('(')
base_type = parts[0].upper()
recommend_settings = (
    config.recommend_settings
    if recommend_settings is None
    else recommend_settings
)
dic = config[recommend_settings].data_type.to_dict()
translated_type = dic.get(base_type, dic['UNDIFINED'])
if len(parts) > 1 and translated_type in dic['MPS']:
    return f"{translated_type}({parts[1]}"
return translated_type
```

只有目标引擎 `MPS` 中列出的转换后类型保留大小后缀. DuckDB 保留 DECIMAL 大小;
MySQL 保留 INTEGER, FLOAT, REAL, DOUBLE, DECIMAL 和 VARCHAR. 未知基础类型使用
`UNDIFINED`, 在 DuckDB 映射为 VARCHAR, 在 MySQL 映射为 VARCHAR(255).

```python
assert data_trans("VARCHAR(16)", "DuckDB") == "VARCHAR"
assert data_trans("DECIMAL(10,2)", "DuckDB") == "DECIMAL(10,2)"
assert data_trans("VARCHAR(16)", "MySQL") == "VARCHAR(16)"
assert data_trans("FOO", "MySQL") == "VARCHAR(255)"
```

## DuckDB 引擎

### 连接与元数据

`__engine__` 从 `path` 和 `database` 解析文件路径并调用 `duckdb.connect`:

```python
path = kwargs.get('path', cls.path)
database = kwargs.get('database', cls.database)
database = f"{path}/{database}.duckdb"
x = duckdb.connect(
    database=database,
    read_only=kwargs.get('read_only', False),
)
x.execute("SET wal_autocheckpoint='2GB';")
```

`__env_init__` 创建模式和 Parquet 目录. `__schema_info__` 查询
`INFORMATION_SCHEMA.COLUMNS` 并保留选定元数据列. `__find__` 对每个元数据列
做不区分大小写的子串搜索.

`__columns_connect__` 接受 `None`, 字符串, 列表或列字典. 字典值提供类型和可选
注释; 方法通过 `data_trans('...', 'DuckDB')` 转换类型, 返回 SQL 文本或
`(列 SQL, 注释字典)` 元组.

`__read__` 合并参数并构造:

```python
command = 'SELECT {columns} FROM {schema}.{table}'.format(**parameters)
if parameters.get('where', None) is not None:
    where_clause = parameters['where'].replace('"', "'")
    command = f"{command} WHERE {where_clause}"
```

可选打印命令, 以 `read_only=True` 执行并返回 DataFrame. `__table_exist__` 搜索
元数据; 省略 schema 时匹配所有模式, 比较区分大小写.

### 建表与写入

`__create_table__` 构造 `CREATE TABLE IF NOT EXISTS`; 字典列定义还可生成包含
`COMMENT ON COLUMN` 的事务. `__drop_table__` 使用 `DROP TABLE IF EXISTS`.

`__write__` 使用 `register('df_obj', df_obj)` 和:

```python
insert_stmt = "INSERT INTO {database}.{schema}.{table} BY NAME SELECT * FROM df_obj"
create_stmt = "CREATE OR REPLACE TABLE {database}.{schema}.{table} AS SELECT * FROM df_obj"
```

表存在时, `replace` 先删后建再插入; `append` 使用插入语句; `fail` 抛错. 表不存在
时先尝试配置的列定义建表并插入, 失败后用 `CREATE OR REPLACE TABLE` 按 DataFrame
结构建表. `index=True` 可把索引重置为列.

## MySQL 引擎

### 连接, 读取与元数据

`__URL__` 从配置字段构造 SQLAlchemy URL. `__engine__` 创建 SQLAlchemy 引擎;
该方法的额外 kwargs 被忽略. `__command__` 用 pymysql 执行, 提交事务并返回
`fetchall()` 行.

`__read__` 构造相同 SELECT 骨架但使用 `pd.read_sql`. 指定 `chunksize` 时连续
查询:

```python
order = ('{sql_command} LIMIT {chunksize} OFFSET {offset}').format_map(order_params)
obj = pd.read_sql(order, con=engine)
```

不会自动加 ORDER BY; 分页的确定性由调用者保证. `__schema_info__` 选择四个
元数据列, `__find__` 做不区分大小写搜索. `__table_exist__` 将 schema/table 转成
小写比较; 省略 schema 时匹配所有模式.

### 建表与写入

`__create_table__` 可添加 AUTO_INCREMENT 主键, 索引和 `RANGE COLUMNS` 分区.
使用分区时主键变成与首个分区列的组合唯一键; 边界列表自动追加 MAXVALUE.

```python
if primary_key:
    if partition is None:
        primary_command = f'`{primary_key}` INT NOT NULL AUTO_INCREMENT PRIMARY KEY, '
    else:
        partition_key = list(partition.keys())[0]
        primary_command = (
            f'`{primary_key}` INT NOT NULL AUTO_INCREMENT, '
            f'UNIQUE KEY (`{primary_key}`, `{partition_key}`), '
        )
```

`__write__` 委托给 `DataFrame.to_sql`, `chunksize` 为 320000. 该路径不调用
`__create_table__`, 也不使用自定义类型映射. `if_exists` 传给 pandas, `index`
控制索引写入.

## 不变量

- 引擎选择是导入时的类级决定; 门面与 `engine_type` 保持固定, 直到模块重载.
- `__parameters__` 合并反向 MRO 类属性, 实例属性和调用参数, 后出现的非 None
  值优先. 属性值从实例解析. `__call__` 就地更新或返回新实例.
- 类型回退为 `UNDIFINED`; 大小后缀只对映射的 `MPS` 类型保留. 每个引擎的
  `__data_trans__` 传递自己的引擎名.
- DuckDB 使用返回 DataFrame 的 SQL 命令, BY NAME 插入和 DataFrame 结构回退建表.
  MySQL 使用 pymysql/SQLAlchemy, `pd.read_sql`, 直接调用时使用自定义 DDL,
  写入使用 `to_sql`.
- Parquet 辅助方法只用 pandas 并处理后缀, 不经过选定数据库引擎.
- 本模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 门面与引擎选择 | [main.py](../main.py#L19-L33) |
| SQL 类型映射 | [_data_type_standard/main.py](../_data_type_standard/main.py#L14-L60) |
| 公共引擎基类 | [_engines/meta.py](../_engines/meta.py#L16-L262) |
| DuckDB 引擎 | [_engines/DuckDB.py](../_engines/DuckDB.py#L21-L403) |
| MySQL 引擎 | [_engines/MySQL.py](../_engines/MySQL.py#L22-L461) |
| 引擎默认配置 | [config/libs.yaml](../../../config/libs.yaml) |
