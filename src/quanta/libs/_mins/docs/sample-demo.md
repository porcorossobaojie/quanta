# Sample/Demo: Minute Data Access (_mins)

The operational examples require minute Parquet partitions produced by the data
layer and the configured DuckDB Parquet path. The readers discover tables at
import time, so the directory must exist before importing `_mins`.

## 1. Read a portfolio window

```python
from quanta.libs import _mins

data = _mins.astock(end="2024-01-05", window=3)
assert data is not None
```

`_mins.astock` resolves the default `eodprices` table suffix and reads three
dates ending at the requested date. The result is indexed by minute timestamps
with `(field, code)` columns.

## 2. Read a discovered table directly

```python
manual = _mins.astock.astockeodprices(
    start="2024-01-03",
    end="2024-01-05",
    window=None,
)
```

A direct table reader uses the shared calendar to select dates. The intended
contract is one omitted selector among `start`, `end` and `window`; here the
window is omitted.

## 3. Change the shared window and shift

```python
_mins.astock.window = 5
shifted = _mins.astock.shift(n=1, calendar="trade_days")
```

The `window` setter updates every table reader attached to `astock`. `shift()`
uses the latest cached date for the selected table, moves one trade-day position
and reads a window ending there.

## 4. Shared date Series

```python
calendar_days = _mins.calendar_days
trade_days = _mins.trade_days
assert calendar_days is not None
assert trade_days is not None
```

These are the shared calendar Series re-exported by the package.

---

# 示例: 分钟数据访问 (_mins)

运行示例需要数据层生成的分钟 Parquet 分区和已配置的 DuckDB Parquet 路径.
读取器在导入时发现表, 因此导入 `_mins` 前目录必须存在.

## 1. 读取一个资产窗口

```python
from quanta.libs import _mins

data = _mins.astock(end="2024-01-05", window=3)
assert data is not None
```

`_mins.astock` 使用默认 `eodprices` 表后缀, 读取截至指定日期的三个日期. 结果以
分钟时间戳为索引, 列为 `(field, code)`.

## 2. 直接读取发现的数据表

```python
manual = _mins.astock.astockeodprices(
    start="2024-01-03",
    end="2024-01-05",
    window=None,
)
```

表读取器通过共享日历选择日期. 预期契约是 start, end, window 中恰好一个省略;
这里省略 window.

## 3. 修改共享窗口并平移

```python
_mins.astock.window = 5
shifted = _mins.astock.shift(n=1, calendar="trade_days")
```

`window` 设置器会更新挂接到 `astock` 的每张表读取器. `shift()` 使用所选表的
最新缓存日期, 移动一个交易日位置, 再读取以该日期结束的窗口.

## 4. 共享日期序列

```python
calendar_days = _mins.calendar_days
trade_days = _mins.trade_days
assert calendar_days is not None
assert trade_days is not None
```

这些是包重导出的共享日历 Series.
