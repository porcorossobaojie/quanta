# Database Connectivity (db)

Summary
-------
    `db` exposes persistence through the `.db` DataFrame accessor. write()
    forwards to the configured quanta.libs.db engine; table creation and type
    handling depend on that engine. write_parquet() uses pandas.to_parquet and
    does not open a SQL connection. Importing this module binds the configured
    database facade instance to pd.db and initializes the engine environment.

Module Structure
----------------

```text
db/
├── __init__.py             # Package marker
├── main.py                 # Register pd.db and DataFrame.db; write helpers
└── dev.py                  # Development placeholder
```

Public API
----------

    `write()` forwards `**kwargs` to the engine's write method. `pd.db` is a
    `quanta.libs.db` facade instance; that module documents its methods.

```text
# main.py
DataFrame.db    write(table, if_exists, index, log, **kwargs)  Write via engine; defaults append, index=False, log=True
                write_parquet(path, file_name, log)            Write via pandas; default log=True
pd.db           database facade instance                       Configured db facade instance for direct engine use
```

---

# 数据库连接 (db)

概要
----
    `db` 通过 `.db` DataFrame 访问器提供持久化接口. write() 转发给配置的
    quanta.libs.db 引擎; 建表及类型处理取决于该引擎. write_parquet() 使用
    pandas.to_parquet, 不打开 SQL 连接. 导入本模块还会将配置的数据库门面实例
    绑定为 pd.db, 并初始化引擎环境.

模块结构
--------

```text
db/
├── __init__.py             # 包初始化文件
├── main.py                 # 注册 pd.db 和 DataFrame.db; 写入辅助方法
└── dev.py                  # 开发占位文件
```

公开接口
--------

    `write()` 将 `**kwargs` 转交给引擎写入方法. `pd.db` 是 `quanta.libs.db`
    门面实例, 其方法见 libs/db 说明.

```text
# main.py
DataFrame.db    write(table, if_exists, index, log, **kwargs)  通过引擎写入; 默认 append, index=False, log=True
                write_parquet(path, file_name, log)            用 pandas 写入; 默认 log=True
pd.db           database facade instance                       配置的数据库门面实例, 可直接使用引擎方法
```
