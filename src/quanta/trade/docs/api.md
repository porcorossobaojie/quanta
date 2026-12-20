# API: Trading & Execution (trade)

## Account

| Owner | Signature or property | Description |
|---|---|---|
| trade.account | main(**kwargs) | Store keyword arguments as private `_key` attributes and create directories |
|  | pipeline | Build a new broker adapter from `_pipeline` and `_broker` |
|  | portfolio_type | Return `_portfolio_type` or the data-config astock-code prefix |
|  | __order_path__ | Order directory Path |
|  | __settle_path__ | Settlement directory Path |
|  | settle(file_name_by_date) | Read the newest settlement file or return an empty fallback |

## Tonghua pipeline

| Owner | Signature or property | Description |
|---|---|---|
| trade.pipeline.tonghua | main(broker) | Load broker-specific pipeline settings and store the broker name |
|  | read(path) | Read configured settlement columns from xls, xlsx or csv |
|  | write(df, path) | Write an order frame when the path lacks the configured suffix |

## Behavior

- `trade.account` is the account class alias; importing `main` from
  `quanta.trade.account` resolves the main submodule instead. The Tonghua alias
  is `quanta.trade.pipeline.tonghua`.
- Constructor keyword arguments become `_strategy`, `_name`, `_pipeline`,
  `_broker`, `_init_assets` and so on. `_strategy` and `_name` are required
  immediately for directory creation. The project configuration must provide
  `settings('trade').system.path`, `.order` and `.settle`; a configured broker
  is required by the pipeline property.
- `pipeline` looks up `quanta.trade.pipeline._pipeline`, calls it with
  `broker=_broker`, and returns a new adapter on every access. It does not cache
  the adapter.
- `portfolio_type` uses `_portfolio_type` when present; otherwise it takes the
  part before `_` from the configured `astock_code` field. Directory paths are
  `system.path / _strategy / _name / system.order` and the analogous settle path.
  The constructor creates both directories.
- `settle(file_name_by_date)` ignores the argument when selecting a file. If the
  settle directory contains files, it takes the lexicographically largest file
  name, removes the extension and reads the result through `self.pipeline`. The
  first file column becomes the index and the next column supplies positions.
  Codes pass through `flow.<portfolio_type>.code_standard`, the Series name is
  the file-date base plus the configured time bias, null codes are dropped and
  values are converted to float64.
- With an empty settle directory and `file_name_by_date=None`, `settle()` returns
  an empty fallback Series named by the latest trade day before today, with cash
  `_init_assets`. Passing a value in that empty-directory case reaches `max()` on
  an empty list and raises ValueError.
- `TonghuaPipeline.__init__(broker)` loads
  `settings('trade').pipeline.tonghua.<broker>` entries as attributes. Both
  `settle` and `order` configurations must provide `dtype` and `columns`.
- `read(path)` supports `xls` as GBK tab-separated CSV, `xlsx` through
  `read_excel`, and `csv` through `read_csv`. The configured settle dtype is
  appended when the path's final dotted segment differs from it. It returns the
  configured `settle.columns` in configuration order. Unsupported dtypes raise
  ValueError.
- `write(df, path)` writes only when the path's final dotted segment differs from
  `self.order.dtype`. It appends the dtype, assigns configured order column names
  to `df` in place and writes via `to_excel` or GBK `to_csv`. If the path already
  ends with the order dtype, the method returns without writing or renaming.
  Unsupported dtypes raise ValueError.

---

# API: 交易与执行 (trade)

## 账户

| Owner | Signature or property | Description |
|---|---|---|
| trade.account | main(**kwargs) | 将关键字参数存为 `_key` 私有属性并创建目录 |
|  | pipeline | 根据 `_pipeline` 和 `_broker` 构建新券商适配器 |
|  | portfolio_type | 返回 `_portfolio_type` 或数据配置中 astock 代码前缀 |
|  | __order_path__ | 订单目录 Path |
|  | __settle_path__ | 结算目录 Path |
|  | settle(file_name_by_date) | 读取最新结算文件或返回空回退 Series |

## 同花顺流水线

| Owner | Signature or property | Description |
|---|---|---|
| trade.pipeline.tonghua | main(broker) | 加载券商特定流水线设置并保存券商名 |
|  | read(path) | 从 xls, xlsx 或 csv 读取配置的结算列 |
|  | write(df, path) | 路径缺少配置后缀时写入订单框架 |

## 行为说明

- `trade.account` 是账户类别名; 从 `quanta.trade.account` 导入 `main` 会得到
  main 子模块. 同花顺别名为 `quanta.trade.pipeline.tonghua`.
- 构造关键字参数变成 `_strategy`, `_name`, `_pipeline`, `_broker`,
  `_init_assets` 等. `_strategy` 与 `_name` 立即用于创建目录. 项目配置必须提供
  `settings('trade').system.path`, `.order`, `.settle`; pipeline 属性还需要已
  配置的券商.
- `pipeline` 查找 `quanta.trade.pipeline._pipeline`, 以 `broker=_broker` 调用,
  每次访问返回新的适配器, 不缓存实例.
- `portfolio_type` 优先使用 `_portfolio_type`, 否则取配置的 `astock_code` 字段
  第一个 `_` 之前的部分. 目录为
  `system.path / _strategy / _name / system.order` 及类似结算路径. 构造器创建
  两个目录.
- `settle(file_name_by_date)` 选择文件时忽略该参数. 结算目录有文件时取字典序最大
  文件名, 去掉扩展名后通过 `self.pipeline` 读取. 第一列成为索引, 下一列作为
  持仓. 代码经 `flow.<portfolio_type>.code_standard` 标准化, Series 名称为文件名
  日期基名加配置时间偏移; 空代码删除, 数值转为 float64.
- 结算目录为空且 `file_name_by_date=None` 时, 返回以今日之前最近交易日命名的空
  回退 Series, cash 为 `_init_assets`. 空目录传入值时会对空列表调用 `max()` 并
  抛出 ValueError.
- `TonghuaPipeline.__init__(broker)` 将
  `settings('trade').pipeline.tonghua.<broker>` 条目加载为属性. `settle` 和
  `order` 配置都必须提供 `dtype` 与 `columns`.
- `read(path)` 支持 `xls` (GBK 制表符 CSV), `xlsx` (read_excel), `csv`
  (read_csv). 路径最后一段与配置 settle dtype 不同时追加后缀. 返回按配置顺序的
  `settle.columns`. 不支持的 dtype 抛出 ValueError.
- `write(df, path)` 仅在路径最后一段与 `order.dtype` 不同时写入. 它追加后缀,
  原地赋予配置的订单列名, 再通过 `to_excel` 或 GBK `to_csv` 写入. 路径后缀已匹配
  时直接返回, 不写入也不重命名. 不支持的 dtype 抛出 ValueError.
