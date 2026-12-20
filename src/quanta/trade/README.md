# Trading & Execution (trade)

Summary
-------
    `trade` provides the trading account manager and broker pipeline adapters.
    The account constructor creates strategy-specific order and settlement
    directories; settle() reads broker settlement files into standardized flow
    Series and the pipeline property builds a broker adapter for reading and
    writing trade files. trade/__init__.py exports the account main class as
    account; trade/pipeline/__init__.py exports the Tonghua adapter as tonghua.

Module Structure
----------------

```text
trade/
├── __init__.py            # Export the account main class as account
├── account/
│   ├── __init__.py        # Package marker
│   └── main.py            # Account paths, portfolio type and settlement reading
└── pipeline/
    ├── __init__.py        # Export tonghua main class as tonghua
    └── tonghua/
        ├── __init__.py    # Package marker
        └── main.py        # Tonghua broker adapter read/write
```

Public API
----------

    Import the account as `from quanta.trade import account as Account` or
    `from quanta.trade.account.main import main as Account`; import the Tonghua
    adapter as `from quanta.trade.pipeline import tonghua as TonghuaPipeline` or
    `from quanta.trade.pipeline.tonghua.main import main as TonghuaPipeline`.
    `from quanta.trade.account import main` yields the main submodule, not the class.

    Constructor keyword arguments become private attributes with a leading
    underscore (strategy -> _strategy, name -> _name). strategy and name are needed
    immediately to create directories; pipeline and broker are needed by the
    pipeline property, and init_assets by the empty-settlement fallback. Paths are
    settings('trade').system.path / _strategy / _name / order or settle.
    portfolio_type returns _portfolio_type when present, otherwise the prefix of
    settings('data').public_keys.recommend_settings.key.astock_code before '_'.
    The pipeline property calls
    `getattr(quanta.trade.pipeline, _pipeline)(broker=_broker)` on every access
    and returns a new adapter instance.

    settle(file_name_by_date) ignores the argument for file selection. When the
    settle directory contains any file, it chooses the lexicographically largest
    filename and strips the extension to build the path. With an empty directory,
    None returns an empty fallback Series for the latest trade day before today with
    cash _init_assets; a provided value calls max() on an empty list and raises.
    The file's first column becomes the standardized code index and the next column
    supplies positions; name is the filename date plus time_bias; null codes are
    dropped, and the file is read through self.pipeline.

    TonghuaPipeline.__init__(broker) loads settings('trade').pipeline.tonghua.<broker>
    items as attributes; settle and order configs must provide dtype and columns.
    read supports dtype xls, xlsx and csv: xls is parsed as a GBK tab-separated CSV,
    xlsx with read_excel and csv with read_csv, returning self.settle columns in
    config order. The dtype is appended when the path's last dotted part differs.

    write(df, path) writes only when the path's last dotted part differs from
    self.order.dtype. It then appends the suffix, replaces df.columns in place with
    the configured order columns and writes via to_excel (xls/xlsx) or to_csv (GBK
    for csv). If the path already matches the configured suffix, it returns without
    writing. Unsupported dtypes raise ValueError.

```text
# account/main.py
account.main   __init__(**kwargs)                                Store kwargs as _key; create order/settle dirs
               pipeline                                          New adapter each access from _pipeline and _broker
               portfolio_type                                    _portfolio_type or data-settings astock prefix
               __order_path__                                    Order directory Path
               __settle_path__                                   Settlement directory Path
               settle(file_name_by_date)                         Newest file; argument ignored; empty fallback

# pipeline/tonghua/main.py
tonghua.main   __init__(broker)                                  Load broker-specific pipeline settings
               read(path)                                        Read configured settle columns from xls/xlsx/csv
               write(df, path)                                   Write only when the order suffix differs
```

---

# 交易与执行 (trade)

概要
----
    `trade` 提供交易账户管理器和券商流水线适配器. 账户构造函数创建策略专用的
    订单与结算目录; settle() 将券商结算文件读成标准化流程 Series, pipeline 属性
    构建用于读写交易文件的券商适配器. trade/__init__.py 将 account.main 导出为
    account; trade/pipeline/__init__.py 将同花顺适配器导出为 tonghua.

模块结构
--------

```text
trade/
├── __init__.py            # 将 account.main 导出为 account
├── account/
│   ├── __init__.py        # 包初始化文件
│   └── main.py            # 账户路径, 组合类型与结算读取
└── pipeline/
    ├── __init__.py        # 将 tonghua.main 导出为 tonghua
    └── tonghua/
        ├── __init__.py    # 包初始化文件
        └── main.py        # 同花顺券商适配器读写
```

公开接口
--------

    账户导入方式为 `from quanta.trade import account as Account` 或
    `from quanta.trade.account.main import main as Account`; 同花顺适配器导入方式为
    `from quanta.trade.pipeline import tonghua as TonghuaPipeline` 或
    `from quanta.trade.pipeline.tonghua.main import main as TonghuaPipeline`.
    `from quanta.trade.account import main` 得到的是 main 子模块, 不是类.

    构造函数的关键字参数会变成带前导下划线的私有属性 (strategy -> _strategy,
    name -> _name). strategy 和 name 立即用于创建目录; pipeline 与 broker 供
    pipeline 属性使用, init_assets 供空结算回退使用. 路径为
    settings('trade').system.path / _strategy / _name / order 或 settle.
    portfolio_type 优先返回 _portfolio_type, 否则返回
    settings('data').public_keys.recommend_settings.key.astock_code 在 '_' 前的前缀.
    pipeline 属性每次访问都会调用
    getattr(quanta.trade.pipeline, _pipeline)(broker=_broker), 因此每次返回新的
    适配器实例.

    settle(file_name_by_date) 选择文件时忽略该参数. 只要结算目录中存在文件,
    就选择字典序最大的文件名并去掉扩展名构建路径. 空目录且参数为 None 时,
    返回今日之前最近交易日, cash 为 _init_assets 的空回退 Series; 传入参数则会
    对空列表调用 max() 并抛出异常. 文件的第一个列成为标准化代码索引, 下一个列
    作为持仓; name 为文件名日期加 time_bias; 空代码被删除; 文件通过 self.pipeline
    读取.

    TonghuaPipeline.__init__(broker) 将
    settings('trade').pipeline.tonghua.<broker> 的条目加载为属性; settle 和 order
    配置须提供 dtype 与 columns. read 支持 xls, xlsx 和 csv: xls 按 GBK 制表符
    分隔 CSV 解析, xlsx 使用 read_excel, csv 使用 read_csv, 返回配置顺序的
    self.settle 列. 路径最后一段点号后的内容不匹配时追加配置的 dtype.

    write(df, path) 仅在路径最后一段点号后的内容不等于 self.order.dtype 时写入.
    此时追加后缀, 用配置的订单列原地替换 df.columns, 再通过 to_excel (xls/xlsx)
    或 to_csv (csv 使用 GBK) 写入. 如果路径已经匹配配置后缀, 方法直接返回而不写入.
    不支持的 dtype 抛出 ValueError.

```text
# account/main.py
account.main   __init__(**kwargs)                                将关键字参数存为 _key; 创建订单/结算目录
               pipeline                                          每次访问根据 _pipeline 和 _broker 新建适配器
               portfolio_type                                    _portfolio_type 或数据配置 astock 前缀
               __order_path__                                    订单目录 Path
               __settle_path__                                   结算目录 Path
               settle(file_name_by_date)                         最新文件; 参数未使用; 空目录回退

# pipeline/tonghua/main.py
tonghua.main   __init__(broker)                                  加载券商特定流水线配置
               read(path)                                        读取 xls/xlsx/csv 的配置结算列
               write(df, path)                                   仅当订单后缀不匹配时写入
```
