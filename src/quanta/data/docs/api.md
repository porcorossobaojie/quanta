# API: Data Acquisition & Preprocessing (data)

## Top-level and JoinQuant entry points

| Owner | Signature or property | Description |
|---|---|---|
| quanta.data | daily() | Authenticate and update ID tables, then trade-date tables |
|  | minute() | Authenticate and update minute tables |
|  | check(tables, start_date, limit) | Check local tables for eligible all-null rows |
| quanta.data.joinquant | daily() | JoinQuant wrapper for the two daily update families |
|  | minute() | JoinQuant wrapper for minute tables |
|  | check(tables, start_date, limit) | Local missing-row check; defaults start_date='2014', limit=10 |

## Table package update entry points

| Owner | Signature or property | Description |
|---|---|---|
| joinquant.id_table | daily() | Update every configured `tables.id_table` entry |
| joinquant.dt_table | daily() | Update every configured `tables.dt_table` entry |
| joinquant.mt_table | daily() | Update every configured `tables.minute_table` entry |

## Table handler classes

| Owner | Signature or property | Description |
|---|---|---|
| joinquant.meta.common | portfolio_type | Infer asset type from the table name |
|  | code | Return the configured security-code column name |
|  | columns | Build local column definitions for the current table |
|  | pipeline(**kwargs) | Fetch raw data and run the table-specific or default standardizer |
| joinquant.meta.main | __init__(**kwargs) | Initialize daily metadata, universe and trade-day settings |
|  | table_exist() | Check whether the current database table exists |
|  | drop_table(**kwargs) | Drop the current table through the database facade |
|  | create_table(**kwargs) | Create the table and optional MySQL partition |
| joinquant.meta.mins.main | __init__(**kwargs) | Initialize minute metadata, calendar and universe |
|  | trade_days | Return minute-calendar trading days |
| joinquant.id_table.main | create_table_afundshare(**kwargs) | Create fund-share table with report_period mapped to trade_dt |
|  | daily(if_exists) | Fetch successive batches after the largest stored ID |
| joinquant.dt_table.main | pipeline(**kwargs) | Standardize rows, compute returns and filter metadata-only rows |
|  | daily(if_exists) | Resume after the last trade date, or fully refresh two listing tables |
| joinquant.mt_table.main | pipeline(**kwargs) | Produce fields/codes as rows and minute timestamps as columns |
|  | daily(if_exists) | Write minute Parquet partitions by trading date |

## Behavior

- `daily()` authenticates with `login_info('account').joinquant`, then calls the
  ID-table update followed by the trade-date-table update. `minute()` authenticates
  and calls the minute-table update. Both use `jqdatasdk`; direct table updates
  also require an authenticated JoinQuant session.
- `check()` uses `flow.astock.listing(limit)` and the local database. It selects
  eligible rows whose data columns are all null. The result is a dynamic
  dataclass bundle with one DataFrame per requested table, indexed by trade date
  and stock code.
- `common.portfolio_type` searches the configured portfolio types for a substring
  of the table name and otherwise returns `'other'`. `code` is
  `portfolio_type + '_code'`. `columns` merges dictionary metadata or reads
  JoinQuant table metadata when `columns_information` is a string.
- `common.pipeline` evaluates the configured remote command, then calls
  `__data_standard_{table}__` when present, otherwise the table class's
  `__data_standard__`. An empty result prints a warning.
- Daily metadata standardizes columns, adds the configured time bias to `ann_dt`
  and `trade_dt`, replaces infinities, filters stocks/funds by the configured
  universe and normalizes non-11-character codes. `meta.main.create_table`
  includes a range partition rule for MySQL when the trade-date column is used.
- Incremental ID updates start after the maximum stored ID and repeat until the
  pipeline returns no rows. Trade-date updates start after the last stored trade
  date and fetch batches while the remaining query count is above 100,000;
  `astocklisting` and `astockunlockshares` are dropped and rebuilt each time.
  Minute updates start after the latest date partition (or `date_start`), write
  one `date=YYYY-MM-DD` Parquet partition per day and stop when remaining query
  quota is at most 10,000,000. `if_exists='replace'` removes existing data first.
- The module contains no Numba kernels.

---

# API: 数据获取与预处理 (data)

## 顶层与聚宽入口

| Owner | Signature or property | Description |
|---|---|---|
| quanta.data | daily() | 认证后先更新 ID 表, 再更新交易日期表 |
|  | minute() | 认证后更新分钟表 |
|  | check(tables, start_date, limit) | 检查本地表中满足上市条件且全缺失的行 |
| quanta.data.joinquant | daily() | 两类日频更新的聚宽包装入口 |
|  | minute() | 分钟表的聚宽包装入口 |
|  | check(tables, start_date, limit) | 本地缺失行检查; 默认 start_date='2014', limit=10 |

## 表包更新入口

| Owner | Signature or property | Description |
|---|---|---|
| joinquant.id_table | daily() | 更新全部已配置 `tables.id_table` 条目 |
| joinquant.dt_table | daily() | 更新全部已配置 `tables.dt_table` 条目 |
| joinquant.mt_table | daily() | 更新全部已配置 `tables.minute_table` 条目 |

## 表处理类

| Owner | Signature or property | Description |
|---|---|---|
| joinquant.meta.common | portfolio_type | 按表名推断资产类型 |
|  | code | 返回配置的证券代码列名 |
|  | columns | 生成当前表的本地列定义 |
|  | pipeline(**kwargs) | 获取原始数据并调用表专用或默认标准化方法 |
| joinquant.meta.main | __init__(**kwargs) | 初始化日频元数据, 证券池和交易日设置 |
|  | table_exist() | 检查数据库表是否存在 |
|  | drop_table(**kwargs) | 通过数据库门面删除当前表 |
|  | create_table(**kwargs) | 创建表及可选 MySQL 分区 |
| joinquant.meta.mins.main | __init__(**kwargs) | 初始化分钟元数据, 日历和证券池 |
|  | trade_days | 返回分钟日历的交易日 |
| joinquant.id_table.main | create_table_afundshare(**kwargs) | 将基金份额表的报告期映射为 trade_dt 后建表 |
|  | daily(if_exists) | 从已存最大 ID 之后分批获取数据 |
| joinquant.dt_table.main | pipeline(**kwargs) | 标准化行, 计算收益率并过滤仅含元数据的行 |
|  | daily(if_exists) | 从最后交易日之后更新; 两张上市表每次全量刷新 |
| joinquant.mt_table.main | pipeline(**kwargs) | 行是字段/代码, 列是分钟时间戳 |
|  | daily(if_exists) | 按交易日写入分钟 Parquet 分区 |

## 行为说明

- `daily()` 使用 `login_info('account').joinquant` 认证, 随后执行 ID 表更新和
  交易日期表更新. `minute()` 认证后执行分钟表更新. 两者都依赖 `jqdatasdk`;
  直接使用表类也需要已认证的聚宽会话.
- `check()` 使用 `flow.astock.listing(limit)` 和本地数据库, 筛选满足上市条件且
  数据列全部为空的记录. 返回动态 dataclass 包, 每张表一个 DataFrame, 索引为
  交易日和股票代码.
- `common.portfolio_type` 在配置的资产类型中按表名子串匹配, 否则返回
  `'other'`. `code` 为 `portfolio_type + '_code'`. `columns` 在字典元数据时
  合并字典, 在 `columns_information` 为字符串时读取聚宽表信息.
- `common.pipeline` 执行配置的远程查询命令, 优先调用
  `__data_standard_{table}__`, 否则调用表类的 `__data_standard__`. 结果为空时
  打印警告.
- 日频元数据标准化列名, 给 `ann_dt` 和 `trade_dt` 加配置的时间偏移, 替换无穷
  值, 按配置的证券池过滤股票/基金, 并对长度不是 11 的代码整列标准化.
  `meta.main.create_table` 在 MySQL 且使用交易日列时设置范围分区.
- ID 表更新从已存最大 ID 之后开始, 重复管道直到无行返回. 交易日期表从最后
  已存交易日之后开始, 在剩余查询额度大于 100,000 时分批更新;
  `astocklisting` 与 `astockunlockshares` 每次删除并全量重建. 分钟更新从最新
  日期分区之后 (或 `date_start`) 开始, 每天写入一个 `date=YYYY-MM-DD` Parquet
  分区, 剩余查询额度不大于 10,000,000 时停止. `if_exists='replace'` 先删除已有
  数据.
- 模块不包含 Numba 内核.
