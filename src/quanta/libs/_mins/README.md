# Minute Data Access (_mins)

Summary
-------
    `_mins` creates callable minute-data readers for the configured portfolio
    types such as astock, afund and aindex. At import it scans directories in
    the configured DuckDB Parquet location and attaches each table reader to
    its portfolio type. The package also exports calendar_days and trade_days.

    Reader calls select dates through the shared calendar; exactly one of
    start, end and window is None. Missing dates load their Parquet partition
    into a per-table LRU cache. Results are indexed by minute timestamp with
    (field, code) columns.

Module Structure
----------------

```text
_mins/
├── __init__.py         # Build portfolio readers and export date Series
├── _base.py            # Group table readers, calls, window and shift
└── _connect.py         # Single-table Parquet access and LRU cache
```

Public API
----------

    Each discovered table is attached under its full name, for example
    `_mins.astock.astockeodprices`.

```text
# __init__.py
_mins           astock, afund, aindex                         Minute readers by portfolio type
                calendar_days                                 Calendar date Series
                trade_days                                    Trade date Series

# _base.py
_mins.astock    __call__(end, window, start, table, **kwargs) Read an end-anchored window; window updates all tables
                portfolio_type                                Portfolio type assigned to this reader
                window                                        Rolling window shared by this portfolio's tables
                shift(n, calendar, table)                     Shift from the latest cached date, then read the window

# _connect.py
reader          __call__(start, end, window)                  Read selected dates; exactly one selector is None
                portfolio_type                                Asset type inferred from the table name
                code                                          Security code column name
                window                                        LRU cache capacity; None keeps the current size
                start                                         Earliest cached date, None if initialized cache is empty
                end                                           Latest cached date; None if initialized cache is empty
                internal_data                                 Internal LRU cache; created on first access
                calendar                                      Shared utils.calendar helper for date selection
                __read_from_db__(date)                        Read and transpose one date partition
                __read_from_internal__(dates)                 Read dates through cache; load missing partitions
```

---

# 分钟数据访问 (_mins)

概要
----
    `_mins` 为配置的资产类型 (如 astock, afund 和 aindex) 创建可调用的分钟数据读取器.
    模块导入时扫描配置的 DuckDB Parquet 目录, 将每个表读取器挂接到对应资产类型.
    包还导出 calendar_days 和 trade_days.

    读取调用通过共享日历选择日期; start, end 和 window 中必须恰好一个为 None.
    缺失日期会将其 Parquet 分区加载到单表 LRU 缓存.
    结果以分钟时间戳为索引, 列为 (字段, 证券代码).

模块结构
--------

```text
_mins/
├── __init__.py         # 构建资产读取器并导出日期序列
├── _base.py            # 归集表读取器, 调用, 窗口和位移
└── _connect.py         # 单表 Parquet 访问及 LRU 缓存
```

公开接口
--------

    每个已发现的数据表按完整表名挂接, 例如
    `_mins.astock.astockeodprices`.

```text
# __init__.py
_mins           astock, afund, aindex                         配置资产类型的分钟读取器
                calendar_days                                 每日日历日期序列
                trade_days                                    交易日日期序列

# _base.py
_mins.astock    __call__(end, window, start, table, **kwargs) 读取以 end 结束的窗口; window 同步到全部表
                portfolio_type                                该读取器绑定的资产类型
                window                                        当前资产类型各表共享的滚动窗口
                shift(n, calendar, table)                     以最新缓存日期为基准平移, 再读取窗口

# _connect.py
reader          __call__(start, end, window)                  读取选定日期; 三个选择参数恰好一个为 None
                portfolio_type                                从表名识别的资产类型
                code                                          证券代码列名
                window                                        LRU 缓存容量; None 保持当前容量
                start                                         缓存中的最早日期; 已初始化缓存为空时返回 None
                end                                           缓存中的最晚日期; 已初始化缓存为空时返回 None
                internal_data                                 内部 LRU 缓存; 首次访问时创建
                calendar                                      用于日期选择的共享 utils.calendar 对象
                __read_from_db__(date)                        读取并转置单个日期分区
                __read_from_internal__(dates)                 经缓存读取日期; 缺失时加载分区
```

