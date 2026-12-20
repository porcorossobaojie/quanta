# Summary: Minute Data Access (_mins)

`_mins` creates callable minute-data readers for the configured portfolio types
(such as astock, afund and aindex). At import it scans the configured DuckDB
Parquet location and attaches each discovered table reader under its portfolio
type. The package also exports `calendar_days` and `trade_days`.

Public usage:
- `quanta.libs._mins.astock(end=..., window=...)` selects the default
  `eodprices` table suffix.
- `_mins.<portfolio_type>.<table>` accesses a discovered table reader directly.
- `_mins.<portfolio_type>.window = n` updates the window on every table reader
  for that type.
- `shift(n, calendar, table)` moves from the latest cached date and reads a
  window ending at the shifted date.

Design points:
- Readers select dates through the shared calendar helper and load missing
  Parquet partitions into a per-table `cachetools.LRUCache`.
- Results are indexed by minute timestamps with `(field, code)` columns.
- Import-time discovery requires the configured Parquet directory to exist and
  contain table directories.
- The module uses pandas, cachetools and the database/config helpers; it contains
  no Numba kernels.

---

# 概要: 分钟数据访问 (_mins)

`_mins` 为配置的资产类型 (例如 astock, afund, aindex) 创建可调用的分钟数据
读取器. 导入时扫描配置的 DuckDB Parquet 目录, 将发现的表读取器挂接到对应资产
类型; 包还导出 `calendar_days` 和 `trade_days`.

公共用法:
- `quanta.libs._mins.astock(end=..., window=...)` 默认选择 `eodprices` 表后缀.
- `_mins.<portfolio_type>.<table>` 直接访问发现的表读取器.
- `_mins.<portfolio_type>.window = n` 更新该资产类型全部表读取器的窗口.
- `shift(n, calendar, table)` 从最新缓存日期按日历位置移动, 再读取以移动后日期
  结束的窗口.

设计要点:
- 读取器通过共享日历工具选择日期, 把缺失的 Parquet 分区加载到每表专用的
  `cachetools.LRUCache`.
- 结果以分钟时间戳为索引, 列为 `(field, code)`.
- 导入时目录发现要求配置的 Parquet 目录存在且包含表目录.
- 模块使用 pandas, cachetools 以及数据库/配置辅助层, 不包含 Numba 内核.
