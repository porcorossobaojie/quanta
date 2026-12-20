# Summary: Configuration Definitions

`quanta.config` is the central YAML configuration layer. Package defaults define
the attribute-driven data mappings and runtime settings; project files under the
nearest `.env` directory override them.

Public entry points:
- `settings(yaml_file, env_file=None)` loads package defaults and project
  overrides into a Box.
- `login_info(env_file)` loads a credential YAML file only from the project
  `.env` directory.

Default YAML families:
- `data.yaml`: public key settings, table transforms, ID tables and date/minute
  table mappings.
- `flow.yaml`: start date, listing/status filters, trade field mappings, cap
  mappings and index aliases.
- `factors.yaml`: financial statement and factor field mappings.
- `libs.yaml`: database engine recommendations and dtype mappings for DuckDB and
  MySQL.
- `trade.yaml`: broker and strategy file layouts.

Design points:
- At least one of the package default and project override files must exist.
- Later YAML documents and later files override earlier values.
- `settings()` returns a Box with dot-style key access. `login_info()` does not
  consult package defaults.
- The module is pure Python/YAML loading and contains no Numba kernels.

---

# 概要: 配置定义

`quanta.config` 是核心 YAML 配置层. 包内默认文件定义属性驱动的数据映射与
运行设置; 项目最近 `.env` 目录中的文件覆盖它们.

公共入口:
- `settings(yaml_file, env_file=None)` 把包内默认配置和项目覆盖配置合并为 Box.
- `login_info(env_file)` 只从项目 `.env` 目录读取凭据 YAML.

默认 YAML 配置族:
- `data.yaml`: 公共键设置, 表转换, ID 表及日期/分钟表映射.
- `flow.yaml`: 起始日期, 上市/状态过滤, 交易字段映射, cap 映射和指数别名.
- `factors.yaml`: 财务报表与因子字段映射.
- `libs.yaml`: DuckDB 与 MySQL 的数据库引擎推荐设置及 dtype 映射.
- `trade.yaml`: 券商和策略文件格式.

设计要点:
- 包内默认文件和项目覆盖文件至少存在一个.
- 同一文件内后出现的 YAML 文档以及后加载的文件会覆盖先前值.
- `settings()` 返回支持点号访问的 Box. `login_info()` 不读取包内默认配置.
- 模块只做 Python/YAML 加载, 不包含 Numba 内核.
