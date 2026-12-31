# API: Minute Data Access (_mins)

## Package readers

| Owner | Signature or property | Description |
|---|---|---|
| _mins | astock, afund, aindex, ... | Callable portfolio readers created from configured portfolio types |
|  | calendar_days | Daily calendar date Series |
|  | trade_days | Trade-day date Series |

## Portfolio reader

| Owner | Signature or property | Description |
|---|---|---|
| portfolio reader | __call__(end, window, start, table, **kwargs) | Read a table ending at `end`; default table suffix is `eodprices` |
|  | portfolio_type | Portfolio type assigned to this reader |
|  | window | Rolling window shared by this portfolio's table readers |
|  | shift(n, calendar, table) | Shift from the latest cached date and read a window |

## Table reader

| Owner | Signature or property | Description |
|---|---|---|
| table reader | __call__(start, end, window) | Read selected dates, concatenate minute frames |
|  | portfolio_type | Asset type inferred from the table name |
|  | code | Security code column name |
|  | window | Cache capacity; None leaves the current capacity unchanged |
|  | start | Earliest date in the initialized cache, or None |
|  | end | Latest date in the initialized cache, or None |
|  | internal_data | Per-table `cachetools.LRUCache` |
|  | calendar | Shared calendar helper used for date selection |
|  | __read_from_db__(date) | Read and transpose one date partition |
|  | __read_from_internal__(dates) | Read dates through the cache, loading misses |

## Behavior

- At import, `_mins` reads `settings('data').public_keys.minfreq_settings`
  portfolio types, scans `settings('libs').db.DuckDB.recommend_settings.path` plus
  its `parquet` directory, creates one reader per table directory and attaches it
  under the matching portfolio type. The configured Parquet directory must exist.
- `_mins.<portfolio_type>(end=..., window=..., start=..., table=...)` sets the
  portfolio window on every table reader, resolves
  `portfolio_type + table` and calls that table reader. The `table` default is
  `eodprices`; `**kwargs` are accepted but not forwarded.
- `mins.window`, `mins.table`, `mins.n` and `mins.calendar` override omitted arguments.
- The portfolio `window` defaults to 1 and propagates to all attached table
  readers when changed. The table reader's `window` is its cache capacity; setting
  None leaves the current capacity unchanged.
- A table reader call uses `calendar.units(start, end, window)` and then reads the
  selected dates. One date returns that frame; multiple dates are concatenated
  along the timestamp index. The resulting frame is indexed by minute timestamp
  with `(field, code)` columns. The intended contract is one omitted selector
  among start, end and window; the current `calendar.units` implementation rejects
  all-omitted and all-provided selectors but allows both start and end to be
  omitted when window is set.
- `__read_from_db__(date)` reads
  `path/parquet/table/date=<date>` through the database Parquet helper and
  transposes it. Cache misses are loaded this way.
- `__read_from_internal__(dates)` returns a dict keyed by requested dates. It
  loads misses from disk and updates the LRU cache. If a batch is larger than the
  current capacity, a new batch-sized cache is created and populated with that
  batch only.
- `start` and `end` return the min/max keys of the initialized cache; they require
  the cache to have been initialized. `internal_data` and `window` access lazily
  create a cache sized by `mins.window` when absent.
- `shift(n, calendar, table)` finds the latest cached date for the selected table,
  selects a calendar position n steps later/earlier (or zero), and reads a window
  ending there. It raises ValueError when the requested direction lacks enough
  calendar positions or the cache is empty. `calendar` names a property on the
  table reader's shared calendar (`trade_days` or `calendar_days`).
- `calendar_days` and `trade_days` are the shared calendar Series re-exported by
  the package.
- The module contains no Numba kernels.

---

# API: 分钟数据访问 (_mins)

## 包读取器

| Owner | Signature or property | Description |
|---|---|---|
| _mins | astock, afund, aindex, ... | 按配置的资产类型创建的可调用组合读取器 |
|  | calendar_days | 每日日历日期 Series |
|  | trade_days | 交易日日期 Series |

## 组合读取器

| Owner | Signature or property | Description |
|---|---|---|
| portfolio reader | __call__(end, window, start, table, **kwargs) | 读取以 `end` 结束的表; 默认表后缀 `eodprices` |
|  | portfolio_type | 该读取器绑定的资产类型 |
|  | window | 当前资产类型各表读取器共享的滚动窗口 |
|  | shift(n, calendar, table) | 从最新缓存日期平移后读取窗口 |

## 表读取器

| Owner | Signature or property | Description |
|---|---|---|
| table reader | __call__(start, end, window) | 读取选定日期并拼接分钟帧 |
|  | portfolio_type | 从表名推断的资产类型 |
|  | code | 证券代码列名 |
|  | window | 缓存容量; None 保持当前容量 |
|  | start | 已初始化缓存中的最早日期, 或 None |
|  | end | 已初始化缓存中的最晚日期, 或 None |
|  | internal_data | 每表专用的 `cachetools.LRUCache` |
|  | calendar | 用于日期选择的共享日历对象 |
|  | __read_from_db__(date) | 读取并转置单个日期分区 |
|  | __read_from_internal__(dates) | 经缓存读取日期, 缺失时加载分区 |

## 行为说明

- 导入时, `_mins` 读取
  `settings('data').public_keys.minfreq_settings` 的资产类型, 扫描
  `settings('libs').db.DuckDB.recommend_settings.path` 下的 `parquet` 目录,
  为每个表目录创建读取器并按匹配的资产类型挂接. 配置的 Parquet 目录必须存在.
- `_mins.<portfolio_type>(end=..., window=..., start=..., table=...)` 把窗口设置
  同步到该资产类型的所有表读取器, 解析 `portfolio_type + table`, 再调用该表
  读取器. `table` 默认 `eodprices`; `**kwargs` 接受但不转发.
- `mins.window`、`mins.table`、`mins.n` 和 `mins.calendar` 统一控制省略的参数.
- 组合读取器的 `window` 默认 1, 修改时会传播到所有已挂接表读取器. 表读取器的
  `window` 是缓存容量; 设为 None 时保持当前容量.
- 表读取器调用先通过 `calendar.units(start, end, window)` 选日期, 再读取. 只选到
  一个日期时返回该帧, 多个日期沿时间戳索引拼接. 结果以分钟时间戳为索引, 列为
  `(field, code)`. 预期契约是 start, end, window 中恰好一个省略; 当前
  `calendar.units` 拒绝全省略和全提供, 但在设置 window 且 start/end 都省略时会
  返回完整日期集.
- `__read_from_db__(date)` 读取
  `path/parquet/table/date=<date>`, 经数据库 Parquet 辅助方法加载后转置. 缓存
  未命中时采用该路径.
- `__read_from_internal__(dates)` 返回以请求日期为键的字典, 缺失分区从磁盘加载
  后写入 LRU 缓存. 如果批次大于当前容量, 会新建批次大小的缓存, 且只保留本批次.
- `start` 与 `end` 返回已初始化缓存的最小/最大键, 调用前需要先初始化缓存.
  `internal_data` 和 `window` 在缓存不存在时按 `mins.window` 惰性创建缓存.
- `shift(n, calendar, table)` 找到所选表的最新缓存日期, 按指定日历属性向前/向后
  移动 n 个位置, 然后读取以该日期结束的窗口. 缓存为空或请求方向日历位置不足
  时抛出 ValueError. `calendar` 是表读取器共享日历对象的属性名
  (`trade_days` 或 `calendar_days`).
- `calendar_days` 和 `trade_days` 是包重导出的共享日历 Series.
- 模块不包含 Numba 内核.
