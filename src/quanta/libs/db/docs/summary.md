# Summary: Database Engine (db)

`quanta.libs.db` exposes a database facade backed by either DuckDB or MySQL. The
engine is selected as the base class at import time from `config/libs.yaml`;
changing settings later does not reselect it.

Capabilities:
- Read columns with optional WHERE filtering and timing.
- Execute SQL commands and inspect schema metadata.
- Check, create and drop tables.
- Write DataFrames with append/replace/fail policies.
- Translate SQL type names to engine-specific standards.
- Explore parent/instance parameters and maintain keyed settings.
- Read and write Parquet files through pandas helpers.

Design points:
- `db.main` is a facade whose base class is the selected engine. Its own
  `__init__` only stores keyword arguments as attributes.
- `_engines/meta` supplies shared parameter merging, timing, instance update and
  Parquet helpers.
- DuckDB and MySQL differ in SQL generation, table creation, write paths, type
  mappings and metadata case handling.
- The module contains no Numba kernels.

---

# 概要: 数据库引擎 (db)

`quanta.libs.db` 提供由 DuckDB 或 MySQL 支撑的数据库门面. 引擎在导入时根据
`config/libs.yaml` 选为基类; 后续修改配置不会重新选择.

能力:
- 读取指定列并支持可选 WHERE 条件及计时;
- 执行 SQL 命令并查看模式元数据;
- 检查, 创建和删除表;
- 以 append/replace/fail 策略写入 DataFrame;
- 将 SQL 类型名转换为目标引擎标准;
- 合并父类/实例参数并维护类级设置;
- 通过 pandas 辅助函数读写 Parquet.

设计要点:
- `db.main` 是门面, 其基类为选定引擎; 自身的 `__init__` 只把关键字参数存为属性.
- `_engines/meta` 提供参数合并, 计时, 实例更新和 Parquet 辅助方法.
- DuckDB 与 MySQL 在 SQL 生成, 建表, 写入路径, 类型映射和元数据大小写处理上不同.
- 模块不包含 Numba 内核.
