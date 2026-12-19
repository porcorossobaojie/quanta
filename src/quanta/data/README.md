# Data Acquisition & Preprocessing (data)

Summary
-------
    The `data` module retrieves market data, financial statements and
    reference data from JoinQuant (JQData). It standardizes the fields,
    writes daily tables to the database and stores minute data in Parquet.

Module Structure
----------------

```text
data/
├── __init__.py             # Public data entry points
└── joinquant/              # JoinQuant (JQData)
    ├── __init__.py         # Authentication, update order and local checks
    ├── id_table/           # Tables updated by record ID
    │   ├── __init__.py     # Iterate over tables.id_table
    │   └── main.py         # Financials, fund shares and Stock Connect data
    ├── dt_table/           # Tables updated by trading date
    │   ├── __init__.py     # Iterate over tables.dt_table
    │   └── main.py         # Prices, index weights and industry classifications
    ├── mt_table/           # Minute data by trading date
    │   ├── __init__.py     # Iterate over tables.minute_table
    │   └── main.py         # Write date=YYYY-MM-DD Parquet partitions
    └── meta/               # Shared table handlers
        ├── __init__.py     # Package marker
        ├── _common.py      # Column mappings and data extraction
        ├── main.py         # Daily data cleaning and database tables
        └── mins.py         # Minute timestamps and trading calendar
```

Public API
----------

```text
# __init__.py
quanta.data             daily()                              Update ID tables, then trade-date tables
                        minute()                             Update minute partitions for each table
                        check(tables, start_date, limit)     Find eligible rows missing all data fields

# joinquant/__init__.py
quanta.data.joinquant   daily()                              Authenticate and run the two daily updates
                        minute()                             Authenticate and run the minute update
                        check(tables, start_date, limit)     Local check, start_date='2014', limit=10

# joinquant/id_table/__init__.py
joinquant.id_table      daily()                              Update all configured ID tables
# joinquant/id_table/main.py
class main              create_table_afundshare(**kwargs)    Map the report period to the trading date
                        daily(if_exists='append')            Fetch batches after the largest stored ID

# joinquant/dt_table/__init__.py
joinquant.dt_table      daily()                              Update all configured trade-date tables
# joinquant/dt_table/main.py
class main              pipeline(**kwargs)                   Standardize rows and compute configured returns
                        daily(if_exists='append')            Resume after the last trading date except for
                                                             astocklisting and astockunlockshares (full refresh)

# joinquant/mt_table/__init__.py
joinquant.mt_table      daily()                              Update all configured minute tables
# joinquant/mt_table/main.py
class main              pipeline(**kwargs)                   Rows: field and code. Columns: minute timestamps
                        daily(if_exists='append')            Resume after the latest partition or date_start
                                                             'replace' removes the table directory first
```

Base Classes
------------

```text
# joinquant/meta/_common.py
class common            portfolio_type                       Asset type inferred from the table name
                        code                                 Security code field name
                        columns                              Local column definitions
                        pipeline(**kwargs)                   Fetch data and apply the table-specific or
                                                             default standardization method

# joinquant/meta/main.py
class main              __init__(**kwargs)                   Initialize daily table settings and the universe
                        table_exist()                        Check whether the table exists
                        create_table(**kwargs)               Create the table from column definitions
                        drop_table(**kwargs)                 Drop the current table

# joinquant/meta/mins.py
class main              __init__(**kwargs)                   Initialize minute table settings and calendar
                        trade_days                           Trading dates from the minute calendar
```

---

# 数据获取与预处理 (data)

概要
----
    `data` 模块从聚宽 (JQData) 获取行情, 财务报表和基础资料. 字段标准化后,
    日频表写入数据库, 分钟数据以 Parquet 格式存储.

模块结构
--------

```text
data/
├── __init__.py             # 数据模块统一入口
└── joinquant/              # 聚宽数据源 (JQData)
    ├── __init__.py         # 登录认证, 更新顺序及本地检查
    ├── id_table/           # 按记录 ID 更新的表
    │   ├── __init__.py     # 遍历 tables.id_table
    │   └── main.py         # 财务报表, 基金份额及沪深港通数据
    ├── dt_table/           # 按交易日更新的表
    │   ├── __init__.py     # 遍历 tables.dt_table
    │   └── main.py         # 行情, 指数权重及行业分类
    ├── mt_table/           # 按交易日分区的分钟数据
    │   ├── __init__.py     # 遍历 tables.minute_table
    │   └── main.py         # 写入 date=YYYY-MM-DD 格式的 Parquet 分区
    └── meta/               # 数据表公共处理逻辑
        ├── __init__.py     # 包初始化文件
        ├── _common.py      # 字段映射与数据提取
        ├── main.py         # 日频数据清洗与数据库表管理
        └── mins.py         # 分钟时间戳与交易日历
```

公开接口
--------

```text
# __init__.py
quanta.data             daily()                              先更新 ID 表, 再更新交易日期表
                        minute()                             逐表更新分钟数据分区
                        check(tables, start_date, limit)     按上市时长筛选, 逐表返回所有字段均缺失的行

# joinquant/__init__.py
quanta.data.joinquant   daily()                              登录聚宽并依次执行两类日频更新
                        minute()                             登录聚宽并执行分钟更新
                        check(tables, start_date, limit)     本地检查, 默认 start_date='2014', limit=10

# joinquant/id_table/__init__.py
joinquant.id_table      daily()                              更新全部已配置的 ID 表
# joinquant/id_table/main.py
class main              create_table_afundshare(**kwargs)    基金份额表建表时将报告期映射为交易日
                        daily(if_exists='append')            从已存最大记录 ID 之后分批更新

# joinquant/dt_table/__init__.py
joinquant.dt_table      daily()                              更新全部已配置的交易日期表
# joinquant/dt_table/main.py
class main              pipeline(**kwargs)                   标准化数据, 按配置计算收益率
                        daily(if_exists='append')            从已存最后一个交易日之后更新, 以下两表除外:
                                                             astocklisting 和 astockunlockshares 每次全量刷新

# joinquant/mt_table/__init__.py
joinquant.mt_table      daily()                              更新全部已配置的分钟表
# joinquant/mt_table/main.py
class main              pipeline(**kwargs)                   行索引为字段和证券代码, 列为分钟时间戳
                        daily(if_exists='append')            从最新分区或 date_start 之后更新, 不补历史缺口
                                                             'replace' 先删除该表的分区目录
```

基础类接口
----------

```text
# joinquant/meta/_common.py
class common            portfolio_type                       按表名识别资产类型
                        code                                 证券代码字段名
                        columns                              本地表字段定义
                        pipeline(**kwargs)                   提取数据并优先调用表专用标准化方法,
                                                             未定义时使用通用方法

# joinquant/meta/main.py
class main              __init__(**kwargs)                   初始化日频表配置和证券池
                        table_exist()                        检查当前表是否存在
                        create_table(**kwargs)               根据字段定义建表
                        drop_table(**kwargs)                 删除当前表

# joinquant/meta/mins.py
class main              __init__(**kwargs)                   初始化分钟表配置和交易日历
                        trade_days                           获取分钟数据使用的交易日历
```
