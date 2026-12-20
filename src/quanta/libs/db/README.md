# Database Engine (db)

Summary
-------
    `quanta.libs.db` (class `main`) reads and writes tables, runs SQL and
    manages tables on DuckDB or MySQL. The engine is selected as the base
    class at import time; later setting changes do not reselect it. Common
    entry points are `__read__`, `__write__`, `__command__` and
    `__table_exist__`. Parquet helpers use pandas, not the SQL engine.

Module Structure
----------------

```text
db/
├── __init__.py              # Package marker
├── main.py                  # Select the engine and expose the facade
├── _data_type_standard/     # SQL type mapping
│   ├── __init__.py          # Export data_trans
│   └── main.py              # Type lookup, fallback and size suffix
└── _engines/                # Engine implementations
    ├── __init__.py          # Package marker
    ├── meta.py              # Parameters, timing and Parquet helpers
    ├── DuckDB.py            # DuckDB connection, SQL and table writes
    └── MySQL.py             # MySQL connection, SQL and table writes
```

Public API
----------

```text
# main.py
db.main              engine_type                                   Engine selected at import time
                     main(**kwargs)                                Set keyword attributes on the facade

# _data_type_standard/main.py
_data_type_standard  data_trans(data_type, recommend_settings)     Translate a SQL type name for an engine

# _engines/meta.py
db.main              __timing_decorator__(schema, table,           Build a timing decorator for a data source
                         show_time)
                     __get_all_parents_dict__()                    List MRO classes from base to derived
                     __parameters__(*args)                         Merge class, instance and supplied parameters
                     __call__(replace, **kwargs)                   Update in place or return a new instance
                     __read_parquet__(path, file_name)             Read Parquet with pandas; add missing suffix
                     __write_parquet__(df, path, file_name, log)   Write Parquet with pandas; create directory

# _engines/DuckDB.py
DuckDB.main          __setting__(**kwargs)                         Update class settings with keyword arguments
                     __reset__()                                   Restore the configured class settings
                     __engine__(**kwargs)                          Open the configured DuckDB file connection
                     __env_init__()                                Create the schema and Parquet directory
                     __command__(command, **kwargs)                Execute SQL and return a DataFrame
                     __schema_info__()                             Read DuckDB column metadata
                     __find__(col, df)                             Search metadata columns, case-insensitive
                     __data_trans__(str_obj)                       Translate a type using the DuckDB mapping
                     __columns_connect__(columns_obj,              Build column SQL; dict adds comments
                         type_position, comment_position)
                     __read__(log, show_time, **kwargs)            Read columns and optional WHERE rows
                     __table_exist__(schema, table, detail,        Check metadata; omit schema to match all schemas
                         **kwargs)
                     __create_table__(log, **kwargs)               Create if absent and add column comments
                     __drop_table__(log, **kwargs)                 Drop the table if it exists
                     __write__(df_obj, if_exists, index, log,      Append by name or replace the table
                         **kwargs)

# _engines/MySQL.py
MySQL.main           __URL__()                                     Build the configured SQLAlchemy URL
                     __engine__(**kwargs)                          Create SQLAlchemy engine; kwargs are ignored
                     __env_init__()                                Create the schema if missing
                     __command__(command, **kwargs)                Execute SQL with pymysql and commit
                     __schema_info__()                             Read MySQL column metadata
                     __find__(col, df)                             Search metadata columns, case-insensitive
                     __data_trans__(str_obj)                       Translate a type using the MySQL mapping
                     __columns_connect__(columns_obj,              Build MySQL column SQL and comments
                         type_position, comment_position)
                     __read__(chunksize, log, show_time,           Read rows; chunksize uses LIMIT/OFFSET
                         **kwargs)
                     __table_exist__(schema, table, detail,        Case-insensitive; omitted schema matches all
                         **kwargs)
                     __create_table__(primary_key, keys,           Create with keys, indexes and RANGE partitions
                         partition, log, **kwargs)
                     __drop_table__(log, **kwargs)                 Drop the table if it exists
                     __write__(df_obj, if_exists, index, log,      Write via to_sql; custom DDL is not used
                         **kwargs)
```

---

# 数据库引擎 (db)

概要
----
    `quanta.libs.db` (类 `main`) 提供表读写, SQL 执行和 DuckDB/MySQL 表管理.
    引擎在导入时选为基类, 后续修改设置不会重新选择. 常用入口为
    `__read__`, `__write__`, `__command__` 和 `__table_exist__`.
    Parquet 辅助方法使用 pandas, 不经过 SQL 引擎.

模块结构
--------

```text
db/
├── __init__.py              # 包初始化文件
├── main.py                  # 选择引擎并提供门面
├── _data_type_standard/     # SQL 类型映射
│   ├── __init__.py          # 导出 data_trans
│   └── main.py              # 类型查找, 回退及大小后缀
└── _engines/                # 引擎实现
    ├── __init__.py          # 包初始化文件
    ├── meta.py              # 参数合并, 计时及 Parquet 辅助方法
    ├── DuckDB.py            # DuckDB 连接, SQL 及表写入
    └── MySQL.py             # MySQL 连接, SQL 及表写入
```

公开接口
--------

```text
# main.py
db.main              engine_type                                   导入时选定的引擎
                     main(**kwargs)                                将关键字参数设为实例属性

# _data_type_standard/main.py
_data_type_standard  data_trans(data_type, recommend_settings)     为指定引擎转换 SQL 类型名

# _engines/meta.py
db.main              __timing_decorator__(schema, table,           为数据源构建计时装饰器
                         show_time)
                     __get_all_parents_dict__()                    从基类到派生类列出 MRO 类
                     __parameters__(*args)                         合并类, 实例及传入参数
                     __call__(replace, **kwargs)                   就地更新设置或返回新实例
                     __read_parquet__(path, file_name)             用 pandas 读取 Parquet, 自动补后缀
                     __write_parquet__(df, path, file_name, log)   用 pandas 写入 Parquet, 自动创建目录

# _engines/DuckDB.py
DuckDB.main          __setting__(**kwargs)                         用关键字参数更新类设置
                     __reset__()                                   恢复配置的类设置
                     __engine__(**kwargs)                          打开配置的 DuckDB 文件连接
                     __env_init__()                                创建模式及 Parquet 目录
                     __command__(command, **kwargs)                执行 SQL 并返回 DataFrame
                     __schema_info__()                             读取 DuckDB 列元数据
                     __find__(col, df)                             不区分大小写搜索元数据列
                     __data_trans__(str_obj)                       按 DuckDB 映射转换类型
                     __columns_connect__(columns_obj,              生成列 SQL, 字典定义附带注释
                         type_position, comment_position)
                     __read__(log, show_time, **kwargs)            读取指定列及可选 WHERE 条件行
                     __table_exist__(schema, table, detail,        检查表元数据, 省略 schema 时匹配所有模式
                         **kwargs)
                     __create_table__(log, **kwargs)               不存在时建表并写入列注释
                     __drop_table__(log, **kwargs)                 表存在时删除
                     __write__(df_obj, if_exists, index, log,      按列名追加行或替换表
                         **kwargs)

# _engines/MySQL.py
MySQL.main           __URL__()                                     构建配置的 SQLAlchemy 连接 URL
                     __engine__(**kwargs)                          创建 SQLAlchemy 引擎, 不应用 kwargs
                     __env_init__()                                不存在时创建模式
                     __command__(command, **kwargs)                用 pymysql 执行 SQL 并提交
                     __schema_info__()                             读取 MySQL 列元数据
                     __find__(col, df)                             不区分大小写搜索元数据列
                     __data_trans__(str_obj)                       按 MySQL 映射转换类型
                     __columns_connect__(columns_obj,              生成 MySQL 列 SQL 及注释
                         type_position, comment_position)
                     __read__(chunksize, log, show_time,           读取行, chunksize 使用 LIMIT/OFFSET
                         **kwargs)
                     __table_exist__(schema, table, detail,        不区分大小写检查元数据, 省略 schema 时匹配所有模式
                         **kwargs)
                     __create_table__(primary_key, keys,           建表, 可配置键, 索引和范围分区
                         partition, log, **kwargs)
                     __drop_table__(log, **kwargs)                 表存在时删除
                     __write__(df_obj, if_exists, index, log,      用 to_sql 写入, 不调用自定义建表
                         **kwargs)
```
