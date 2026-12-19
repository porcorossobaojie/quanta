# Configuration Definitions

Summary
-------
    This directory contains the central configuration layer for the `quanta`
    framework. These YAML files define the "attribute-driven" logic of the
    system, mapping remote data structures to local standards.

    `settings()` loads the package defaults first, then merges overrides
    from the project's `.env/` directory. At least one file must exist.
    `login_info()` reads only the requested file in `.env/`.

Package Files
-------------

```text
config/
├── __init__.py             # Exports settings and login_info
├── _internal.py            # Project root lookup and YAML loading
├── data.yaml               # Data sources and field mappings
│   ├── public_keys         # Daily and minute field names and time offsets
│   └── tables              # transform, id_table, dt_table, minute_table
├── flow.yaml               # Universe filters, trading fields and index codes
├── factors.yaml            # finance_keys for financial statement fields
├── libs.yaml               # Database engine and type mappings
│   └── db                  # recommend_settings selects DuckDB or MySQL
└── trade.yaml              # Broker file formats and column mappings
```

Local Settings
--------------

```text
Your project/
└── .env/                   # Nearest .env directory at or above the working directory
    ├── account.yaml        # JoinQuant credentials (optional)
    ├── libs.yaml           # Database and storage engine (required)
    └── trade.yaml          # Broker and strategy accounts (optional)
```

Public API
----------

```text
# _internal.py -> __init__.py
quanta.config           settings(yaml_file, env_file=None)   Merge package and project settings into a Box
                        login_info(env_file)                 Read credentials from .env/ only

quanta.config           settings('data')                     Use data.yaml and any .env/data.yaml override
                        settings('data', 'local.yaml')       Use the override name exactly as supplied
                        login_info('account')                Read .env/account.yaml
```

---

# 配置定义 (中文版)

概要
----
    本目录包含 `quanta` 框架的核心配置层. 这些 YAML 文件定义了系统的
    "属性驱动" 逻辑, 将远程数据结构映射为本地标准.

    `settings()` 先读取包内默认配置, 再合并项目 `.env/` 目录下的覆盖配置.
    两个文件至少须存在一个. `login_info()` 仅读取 `.env/` 下的指定文件.

包内文件
--------

```text
config/
├── __init__.py             # 导出 settings 和 login_info
├── _internal.py            # 定位项目根目录, 加载并合并 YAML
├── data.yaml               # 数据源及字段映射
│   ├── public_keys         # 日频及分钟字段名和时间偏移
│   └── tables              # 字段转换, ID 表, 交易日期表和分钟表
├── flow.yaml               # 股票池过滤, 交易字段和指数映射
├── factors.yaml            # finance_keys 财务报表字段映射
├── libs.yaml               # 数据库引擎及类型映射
│   └── db                  # 通过 recommend_settings 选择 DuckDB 或 MySQL
└── trade.yaml              # 券商文件格式和列名映射
```

本地配置
--------

```text
你的项目/
└── .env/                   # 从当前工作目录向上查找最近的 .env 目录
    ├── account.yaml        # 聚宽账户凭据 (可选)
    ├── libs.yaml           # 数据库与存储引擎 (必填)
    └── trade.yaml          # 券商 / 策略账户 (可选)
```

公开接口
--------

```text
# _internal.py -> __init__.py
quanta.config           settings(yaml_file, env_file=None)   合并包内和项目配置, 返回 Box
                        login_info(env_file)                 仅读取项目 .env/ 下的登录凭据

quanta.config           settings('data')                     读取 data.yaml, 再合并 .env/data.yaml
                        settings('data', 'local.yaml')       按原名读取 .env/local.yaml, 不补扩展名
                        login_info('account')                读取 .env/account.yaml
```
