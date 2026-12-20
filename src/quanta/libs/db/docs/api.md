# API: Database Engine (db)

## Facade and type mapping

| Owner | Signature or property | Description |
|---|---|---|
| db.main | main(**kwargs) | Create a facade instance and store keyword attributes |
|  | engine_type | Engine name selected at import time |
| _data_type_standard | data_trans(data_type, recommend_settings) | Translate a SQL type for the selected or supplied engine |

## Shared engine helpers

| Owner | Signature or property | Description |
|---|---|---|
| db.meta | __timing_decorator__(schema, table, show_time) | Return a timing decorator for a data source |
|  | __get_all_parents_dict__() | List MRO classes from base to derived, excluding object |
|  | __parameters__(*args) | Merge class, instance and supplied parameters |
|  | __call__(replace, **kwargs) | Update in place or return a new instance |
|  | __read_parquet__(path, file_name) | Read Parquet with pandas; add missing suffix |
|  | __write_parquet__(df, path, file_name, log) | Write Parquet with pandas; create directory |

## DuckDB engine

| Owner | Signature or property | Description |
|---|---|---|
| DuckDB.main | __setting__(**kwargs) | Update class settings from keyword arguments |
|  | __reset__() | Restore configured class settings |
|  | __engine__(**kwargs) | Open the configured DuckDB file connection |
|  | __env_init__() | Create the schema and Parquet directory |
|  | __command__(command, **kwargs) | Execute SQL and return a DataFrame |
|  | __schema_info__() | Read DuckDB column metadata |
|  | __find__(col, df) | Case-insensitive search in metadata columns |
|  | __data_trans__(str_obj) | Translate a type with the DuckDB mapping |
|  | __columns_connect__(columns_obj, type_position, comment_position) | Build column SQL; dict adds comments |
|  | __read__(log, show_time, **kwargs) | Read columns and optional WHERE rows |
|  | __table_exist__(schema, table, detail, **kwargs) | Check metadata; omitted schema matches all schemas |
|  | __create_table__(log, **kwargs) | Create if absent and apply column comments |
|  | __drop_table__(log, **kwargs) | Drop the table if it exists |
|  | __write__(df_obj, if_exists, index, log, **kwargs) | Append by name or replace through DDL fallback |

## MySQL engine

| Owner | Signature or property | Description |
|---|---|---|
| MySQL.main | __URL__() | Build the configured SQLAlchemy URL |
|  | __engine__(**kwargs) | Create a SQLAlchemy engine; kwargs are ignored |
|  | __env_init__() | Create the schema if missing |
|  | __command__(command, **kwargs) | Execute SQL with pymysql and commit |
|  | __schema_info__() | Read MySQL column metadata |
|  | __find__(col, df) | Case-insensitive search in metadata columns |
|  | __data_trans__(str_obj) | Translate a type with the MySQL mapping |
|  | __columns_connect__(columns_obj, type_position, comment_position) | Build MySQL column SQL and comments |
|  | __read__(chunksize, log, show_time, **kwargs) | Read rows; chunksize uses LIMIT/OFFSET |
|  | __table_exist__(schema, table, detail, **kwargs) | Case-insensitive metadata check; omitted schema matches all |
|  | __create_table__(primary_key, keys, partition, log, **kwargs) | Create with keys, indexes and RANGE partitions |
|  | __drop_table__(log, **kwargs) | Drop the table if it exists |
|  | __write__(df_obj, if_exists, index, log, **kwargs) | Write via DataFrame.to_sql |

## Behavior

- The engine base class is selected when `db.main` is imported, using
  `settings('libs').db.recommend_settings`. The selected name is exposed as
  `engine_type`; later configuration changes do not reselect it.
- `db.meta.__parameters__` merges direct class dictionaries along the MRO, then
  the instance dictionary, then each supplied mapping. Property descriptors are
  resolved on the instance. `__call__(replace=True, **kwargs)` returns a new
  instance with merged parameters; otherwise it updates attributes in place.
- `data_trans` uppercases the base type, looks up the target engine mapping and
  uses the configured `UNDIFINED` fallback for unknown names. A size suffix is
  preserved only when the translated type is listed in that engine's `MPS`.
- DuckDB reads return DataFrames through `__command__`; MySQL reads use
  `pd.read_sql`. MySQL `chunksize` issues successive LIMIT/OFFSET queries without
  adding ORDER BY. DuckDB honors `schema=None` as an all-schema metadata search;
  DuckDB metadata comparisons are case-sensitive. MySQL comparisons are
  case-insensitive.
- DuckDB writes append with `INSERT ... BY NAME`; when a table does not exist or
  replace creation fails, it falls back to `CREATE OR REPLACE TABLE ... AS
  SELECT`. MySQL writes use `DataFrame.to_sql` in 320000-row chunks and do not use
  the custom DDL/type mapper. `if_exists` accepts `fail`, `replace` and `append`.
- MySQL table creation supports optional auto-increment primary keys, indexes and
  RANGE COLUMNS partitions with a MAXVALUE bound. DuckDB creates tables from the
  column mapping and applies dictionary comments with `COMMENT ON COLUMN`.
- The Parquet helpers are pandas-only: `__write_parquet__` creates the destination
  directory and adds a missing `.parquet` suffix; `__read_parquet__` also adds the
  suffix when a file name is supplied. Their defaults and file-name behavior are
  independent of the selected SQL engine.
- The module contains no Numba kernels.

---

# API: 数据库引擎 (db)

## 门面与类型转换

| Owner | Signature or property | Description |
|---|---|---|
| db.main | main(**kwargs) | 创建门面实例并把关键字参数存为属性 |
|  | engine_type | 导入时选定的引擎名称 |
| _data_type_standard | data_trans(data_type, recommend_settings) | 为目标或配置引擎转换 SQL 类型 |

## 公共引擎辅助方法

| Owner | Signature or property | Description |
|---|---|---|
| db.meta | __timing_decorator__(schema, table, show_time) | 返回数据源计时装饰器 |
|  | __get_all_parents_dict__() | 从基类到派生类列出 MRO 类, 不含 object |
|  | __parameters__(*args) | 合并类, 实例和传入参数 |
|  | __call__(replace, **kwargs) | 就地更新或返回新实例 |
|  | __read_parquet__(path, file_name) | 用 pandas 读 Parquet; 自动补后缀 |
|  | __write_parquet__(df, path, file_name, log) | 用 pandas 写 Parquet; 自动创建目录 |

## DuckDB 引擎

| Owner | Signature or property | Description |
|---|---|---|
| DuckDB.main | __setting__(**kwargs) | 用关键字参数更新类设置 |
|  | __reset__() | 恢复配置的类设置 |
|  | __engine__(**kwargs) | 打开配置的 DuckDB 文件连接 |
|  | __env_init__() | 创建模式和 Parquet 目录 |
|  | __command__(command, **kwargs) | 执行 SQL 并返回 DataFrame |
|  | __schema_info__() | 读取 DuckDB 列元数据 |
|  | __find__(col, df) | 在元数据列中不区分大小写搜索 |
|  | __data_trans__(str_obj) | 按 DuckDB 映射转换类型 |
|  | __columns_connect__(columns_obj, type_position, comment_position) | 生成列 SQL; 字典定义附带注释 |
|  | __read__(log, show_time, **kwargs) | 读取列及可选 WHERE 行 |
|  | __table_exist__(schema, table, detail, **kwargs) | 检查元数据; 省略 schema 时匹配所有模式 |
|  | __create_table__(log, **kwargs) | 不存在时建表并应用列注释 |
|  | __drop_table__(log, **kwargs) | 表存在时删除 |
|  | __write__(df_obj, if_exists, index, log, **kwargs) | 按列名追加或通过 DDL 回退替换表 |

## MySQL 引擎

| Owner | Signature or property | Description |
|---|---|---|
| MySQL.main | __URL__() | 构建配置的 SQLAlchemy URL |
|  | __engine__(**kwargs) | 创建 SQLAlchemy 引擎; 忽略 kwargs |
|  | __env_init__() | 不存在时创建模式 |
|  | __command__(command, **kwargs) | 用 pymysql 执行 SQL 并提交 |
|  | __schema_info__() | 读取 MySQL 列元数据 |
|  | __find__(col, df) | 在元数据列中不区分大小写搜索 |
|  | __data_trans__(str_obj) | 按 MySQL 映射转换类型 |
|  | __columns_connect__(columns_obj, type_position, comment_position) | 生成 MySQL 列 SQL 和注释 |
|  | __read__(chunksize, log, show_time, **kwargs) | 读取行; chunksize 使用 LIMIT/OFFSET |
|  | __table_exist__(schema, table, detail, **kwargs) | 不区分大小写检查元数据; 省略 schema 时匹配所有模式 |
|  | __create_table__(primary_key, keys, partition, log, **kwargs) | 建表, 可配置键, 索引和 RANGE 分区 |
|  | __drop_table__(log, **kwargs) | 表存在时删除 |
|  | __write__(df_obj, if_exists, index, log, **kwargs) | 通过 DataFrame.to_sql 写入 |

## 行为说明

- `db.main` 导入时根据 `settings('libs').db.recommend_settings` 选择基类, 选定
  名称由 `engine_type` 暴露; 后续配置修改不会重新选引擎.
- `db.meta.__parameters__` 依次合并沿 MRO 的类直接字典, 实例字典和每个传入
  映射, 属性描述符在实例上解析. `__call__(replace=True, **kwargs)` 返回合并参数
  后的新实例, 否则就地更新属性.
- `data_trans` 将基础类型转大写, 查目标引擎映射; 未知名称使用配置的
  `UNDIFINED` 回退. 只有翻译后的类型位于该引擎 `MPS` 中时才保留大小后缀.
- DuckDB 通过 `__command__` 返回 DataFrame; MySQL 读取使用 `pd.read_sql`.
  MySQL 的 `chunksize` 连续执行 LIMIT/OFFSET 查询, 不额外加 ORDER BY.
  DuckDB 的 `schema=None` 表示搜索所有模式; DuckDB 元数据比较区分大小写.
  MySQL 比较不区分大小写.
- DuckDB 写入使用 `INSERT ... BY NAME`; 表不存在或替换建表失败时回退到
  `CREATE OR REPLACE TABLE ... AS SELECT`. MySQL 写入使用 `DataFrame.to_sql`,
  每批 320000 行, 不使用自定义 DDL/类型映射. `if_exists` 接受 `fail`,
  `replace`, `append`.
- MySQL 建表支持可选自增主键, 索引以及带 MAXVALUE 的 RANGE COLUMNS 分区.
  DuckDB 按列定义建表, 字典定义中的注释通过 `COMMENT ON COLUMN` 应用.
- Parquet 辅助方法只用 pandas: `__write_parquet__` 创建目标目录并补缺失的
  `.parquet` 后缀; `__read_parquet__` 传入文件名时同样补后缀. 默认值及文件名
  行为与 SQL 引擎无关.
- 模块不包含 Numba 内核.
