# Shared Libraries (libs)

Summary
-------
    `libs` groups the shared libraries used by quanta: pandas analysis
    extensions, flow and minute helpers, the database facade and utility functions.
    The package __init__ binds utils and db; db is the selected database engine
    facade class, not the db subpackage. The other subpackages are imported by the
    top-level quanta package or directly.

Module Structure
----------------

```text
libs/
├── __init__.py         # Expose utils and the selected database facade
├── _flow/              # Flow, event and portfolio extensions
├── _mins/              # Minute data readers and windows
├── _pandas/            # Pandas accessors and analysis extensions
├── db/                 # Database facade, engines and data types
└── utils/              # Utility functions, decorators and calendars
```

    Subpackage references:
    [_flow](_flow/README.md), [_mins](_mins/README.md), [_pandas](_pandas/README.md),
    [db](db/README.md), [utils](utils/README.md).

Public API
----------

    `from quanta.libs import utils` yields the utils module. `from quanta.libs import db`
    yields the selected database facade class (the main class from quanta.libs.db.main),
    not the db subpackage. Use `from quanta.libs.db.main import main as DB` for the
    class in module form; `from quanta.libs.db import main` yields the main submodule.
    The facade is selected at import time by settings('libs').db.recommend_settings
    (DuckDB or MySQL). See the db README for engine methods and persistence.

    _flow, _mins and _pandas are not bound by libs/__init__.py. The top-level quanta
    package imports _pandas first, then imports _flow and _mins in its optional try
    block; import them directly when using libs alone.

```text
# __init__.py
quanta.libs     utils                                             Utility functions, decorators and calendars
                db                                                Selected database engine facade class
```

---

# 共享库 (libs)

概要
----
    `libs` 汇集 quanta 使用的共享库: pandas 分析扩展, 流程与分钟数据辅助,
    数据库门面及工具函数. 包初始化只绑定 utils 和 db; db 是所选数据库引擎门面类,
    不是 db 子包. 其余子包由顶层 quanta 包或直接导入.

模块结构
--------

```text
libs/
├── __init__.py         # 导出 utils 与所选数据库门面
├── _flow/              # 流程, 事件与组合扩展
├── _mins/              # 分钟数据读取与窗口
├── _pandas/            # pandas 访问器与分析扩展
├── db/                 # 数据库门面, 引擎与数据类型
└── utils/              # 工具函数, 装饰器与日历
```

    子包说明:
    [_flow](_flow/README.md), [_mins](_mins/README.md), [_pandas](_pandas/README.md),
    [db](db/README.md), [utils](utils/README.md).

公开接口
--------

    `from quanta.libs import utils` 得到 utils 模块.
    `from quanta.libs import db` 得到所选数据库门面类 (quanta.libs.db.main 中的
    main 类), 不是 db 子包. 若需以模块形式取得该类, 使用
    `from quanta.libs.db.main import main as DB`; `from quanta.libs.db import main`
    得到的是 main 子模块. 门面在导入时由
    settings('libs').db.recommend_settings 在 DuckDB 或 MySQL 之间选择.
    引擎方法与持久化见 db README.

    _flow, _mins 和 _pandas 不由 libs/__init__.py 绑定. 顶层 quanta 包先导入
    _pandas, 再在可选 try 块中导入 _flow 与 _mins; 单独使用 libs 时直接导入这些
    子包.

```text
# __init__.py
quanta.libs     utils                                             工具函数, 装饰器与日历
                db                                                所选数据库引擎门面类
```
