# Summary: Data Acquisition & Preprocessing (data)

`data` retrieves market data, financial statements and reference data from
JoinQuant (JQData), standardizes fields, writes daily tables to the configured
database and writes minute data to Parquet partitions.

Public entry points:
- `quanta.data.daily()`: authenticate, update ID tables, then trade-date tables.
- `quanta.data.minute()`: authenticate and update minute tables.
- `quanta.data.check(tables, start_date, limit)`: local missing-row check.

Table families configured in `data.yaml`:
- `id_table`: tables updated incrementally by a record ID.
- `dt_table`: tables updated by trading date.
- `minute_table`: minute data written as `date=YYYY-MM-DD` Parquet partitions.

Design points:
- `meta.common` provides metadata, pricing returns and table-specific
  standardization hooks. Daily and minute metadata classes combine it with the
  configured database facade and injected key attributes.
- `common.pipeline` fetches the remote frame and dispatches to a table-specific
  `__data_standard_{table}__` hook when one exists.
- Incremental updates resume from the largest stored ID or date; two configured
  daily tables refresh in full. Minute updates stop based on remaining query
  quota.
- The module contains no Numba kernels.

---

# 概要: 数据获取与预处理 (data)

`data` 从聚宽 (JQData) 获取行情, 财务报表和基础资料, 标准化字段后把日频表写入
配置的数据库, 把分钟数据写入 Parquet 分区.

公共入口:
- `quanta.data.daily()`: 认证后先更新 ID 表, 再更新交易日期表.
- `quanta.data.minute()`: 认证后更新分钟表.
- `quanta.data.check(tables, start_date, limit)`: 本地缺失行检查.

`data.yaml` 中配置的表族:
- `id_table`: 按记录 ID 增量更新的表.
- `dt_table`: 按交易日更新的表.
- `minute_table`: 按 `date=YYYY-MM-DD` Parquet 分区写入的分钟数据.

设计要点:
- `meta.common` 提供元数据, 收益计算和表专用标准化钩子. 日频与分钟元数据类把它与
  配置的数据库门面及注入的键属性组合在一起.
- `common.pipeline` 获取远程数据, 存在表专用 `__data_standard_{table}__` 钩子时
  优先调用它.
- 增量更新的起点是已存最大 ID 或日期; 两张配置的日频表每次全量刷新. 分钟更新
  按剩余查询额度停止.
- 模块不包含 Numba 内核.
