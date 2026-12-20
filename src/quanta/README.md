# Quanta Package (quanta)

Summary
-------
    `quanta` is the top-level research framework package. Importing it first
    registers pandas and Series accessors through libs._pandas, then exposes optional
    aliases for flow, mins, account, strategies, config, libs, data and faclib.
    duckui.launch_ui launches the local DuckDB UI from the database settings. See
    the linked subpackage READMEs for module-level APIs and file trees.

Module Structure
----------------

```text
quanta/
├── __init__.py         # Register accessors and export package aliases
├── duckui.py           # Launch the configured local DuckDB UI
├── config/             # Configuration loading and settings
├── data/               # Data synchronization and storage
├── faclib/             # Factor model library
├── libs/               # Shared libraries and pandas extensions
├── strategies/         # Base strategy class and workflow
└── trade/              # Account manager and broker pipelines
```

    Subpackage references:
    [config](config/README.md), [data](data/README.md), [faclib](faclib/README.md),
    [strategies](strategies/README.md), [trade](trade/README.md),
    [libs](libs/README.md), [libs/_pandas](libs/_pandas/README.md), [libs/db](libs/db/README.md),
    [libs/_flow](libs/_flow/README.md), [libs/_mins](libs/_mins/README.md),
    [libs/utils](libs/utils/README.md).

Public API
----------

    libs._pandas is imported first, outside the optional try block; its failure
    aborts the package import. The optional block imports flow, mins, account,
    strategies, config, libs, data and faclib in that order. One failure prints
    [quanta] optional imports partially failed: ... and skips the remaining
    statements in that block, so later aliases may be absent.

    flow aliases libs._flow; mins aliases libs._mins; account aliases the class
    trade.account.main.main; strategies aliases the class strategies.meta. The config,
    libs, data and faclib packages are bound as attributes; __version__ is the
    version string.

    duckui is not bound by __init__.py; import quanta.duckui or run
    `python -m quanta.duckui`. launch_ui uses path and database from
    quanta.libs.db.main.main (database defaults to Locals), requires duckdb.exe and
    <database>.duckdb under path, and runs `duckdb.exe <database>.duckdb -ui` with a
    copied environment. Missing path/files print a message and return. The call
    blocks until the UI exits, ignores the exit code, and has the -readonly switch
    commented out.

```text
# __init__.py
quanta          flow                                        Alias to libs._flow
                mins                                        Alias to libs._mins
                account                                     Class alias from trade.account.main
                strategies                                  Class alias from strategies.meta
                config, libs, data, faclib                  Imported subpackages
                __version__                                 Version string (0.9.0)

# duckui.py
quanta.duckui   launch_ui()                                 Launch configured local DuckDB UI
```

---

# quanta 包 (quanta)

概要
----
    `quanta` 是顶层研究框架包. 导入时首先通过 libs._pandas 注册 pandas 与
    Series 访问器, 然后暴露 flow, mins, account, strategies, config, libs, data 和
    faclib 可选别名. duckui.launch_ui 根据数据库配置启动本地 DuckDB UI.
    模块级接口与文件树见链接的子包 README.

模块结构
--------

```text
quanta/
├── __init__.py         # 注册访问器并导出包别名
├── duckui.py           # 启动配置的本地 DuckDB UI
├── config/             # 配置加载与设置
├── data/               # 数据同步与存储
├── faclib/             # 因子模型库
├── libs/               # 共享库与 pandas 扩展
├── strategies/         # 基础策略类与流程
└── trade/              # 账户管理与券商流水线
```

    子包说明:
    [config](config/README.md), [data](data/README.md), [faclib](faclib/README.md),
    [strategies](strategies/README.md), [trade](trade/README.md),
    [libs](libs/README.md), [libs/_pandas](libs/_pandas/README.md), [libs/db](libs/db/README.md),
    [libs/_flow](libs/_flow/README.md), [libs/_mins](libs/_mins/README.md),
    [libs/utils](libs/utils/README.md).

公开接口
--------

    libs._pandas 首先导入且位于可选 try 块之外; 它失败会中止整个包导入. 可选块按
    顺序导入 flow, mins, account, strategies, config, libs, data 和 faclib. 任一
    失败都会打印 [quanta] optional imports partially failed: ... 并跳过该块中的
    后续语句, 因此后续别名可能缺失.

    flow 是 libs._flow 的别名; mins 是 libs._mins 的别名; account 是
    trade.account.main.main 类的别名; strategies 是 strategies.meta 类的别名.
    config, libs, data 和 faclib 作为属性绑定; __version__ 为版本字符串.

    duckui 不在 __init__.py 中绑定; 可导入 quanta.duckui 或运行
    `python -m quanta.duckui`. launch_ui 使用 quanta.libs.db.main.main 的 path
    与 database (database 默认 Locals), 要求 path 下存在 duckdb.exe 与
    <database>.duckdb, 并使用环境变量副本运行 `duckdb.exe <database>.duckdb -ui`.
    path 或文件缺失时打印消息并返回. 调用阻塞直到 UI 退出, 忽略退出码; 命令中的
    -readonly 开关被注释掉.

```text
# __init__.py
quanta          flow                                        libs._flow 的别名
                mins                                        libs._mins 的别名
                account                                     trade.account.main 的类别名
                strategies                                  strategies.meta 的类别名
                config, libs, data, faclib                  导入的子包
                __version__                                 版本字符串 (0.9.0)

# duckui.py
quanta.duckui   launch_ui()                                 启动配置的本地 DuckDB UI
```
