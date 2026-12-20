# Sample/Demo: Data Acquisition & Preprocessing (data)

These examples use the configured table registry and local metadata logic. The
last two sections perform real network and database operations and are marked
with their prerequisites.

## 1. Inspect the configured tables

```python
from quanta.config import settings

data_config = settings("data")
assert "astockbalancesheet" in data_config.tables.id_table
assert "astockeodprices" in data_config.tables.dt_table
assert "astockeodprices" in data_config.tables.minute_table
```

Table handlers are created by iterating these dictionaries; each configuration
dict supplies the table name, column information and remote command.

## 2. Build local metadata without a remote call

```python
from quanta.data.joinquant.meta._common import common

class DemoTable(common):
    table = "astockeodprices"
    astock_code = "astock_code"
    columns_information = {
        "time": {"trade_dt": ["datetime", "交易日"]},
        "code": {"astock_code": ["VARCHAR(16)", "股票代码"]},
        "close": {"close": ["double(12, 2)", "收盘价"]},
    }

demo = DemoTable()
assert demo.portfolio_type == "astock"
assert demo.code == "astock_code"
assert set(demo.columns) == {"trade_dt", "astock_code", "close"}
```

`portfolio_type` is inferred from the table name, `code` follows the
`{portfolio_type}_code` convention, and dictionary-based `columns_information`
is flattened by `merge_dicts`.

## 3. Run daily and minute updates

```python
import quanta

quanta.data.daily()
quanta.data.minute()
```

These calls require a valid JoinQuant account in the project `.env` file and a
configured local database. `daily()` updates ID tables before trade-date tables;
`minute()` writes daily Parquet partitions.

## 4. Check local missing rows

```python
missing = quanta.data.check(
    tables={"astockeodprices"},
    start_date="2024-01-01",
    limit=10,
)
absent = missing.astockeodprices
```

`check()` reads the local database and returns one DataFrame per table, indexed
by trade date and stock code. Only eligible rows with all data columns null are
included.

---

# 示例: 数据获取与预处理 (data)

这些示例使用配置表注册表和本地元数据逻辑. 最后两节执行真实网络和数据库操作,
并标注了前提条件.

## 1. 查看配置的表

```python
from quanta.config import settings

data_config = settings("data")
assert "astockbalancesheet" in data_config.tables.id_table
assert "astockeodprices" in data_config.tables.dt_table
assert "astockeodprices" in data_config.tables.minute_table
```

表处理器通过遍历这些字典创建; 每个配置字典提供表名, 列信息和远程命令.

## 2. 不发起远程调用地构建本地元数据

```python
from quanta.data.joinquant.meta._common import common

class DemoTable(common):
    table = "astockeodprices"
    astock_code = "astock_code"
    columns_information = {
        "time": {"trade_dt": ["datetime", "交易日"]},
        "code": {"astock_code": ["VARCHAR(16)", "股票代码"]},
        "close": {"close": ["double(12, 2)", "收盘价"]},
    }

demo = DemoTable()
assert demo.portfolio_type == "astock"
assert demo.code == "astock_code"
assert set(demo.columns) == {"trade_dt", "astock_code", "close"}
```

`portfolio_type` 从表名推断; `code` 遵循 `{portfolio_type}_code` 约定;
字典形式的 `columns_information` 由 `merge_dicts` 展平.

## 3. 运行日频和分钟更新

```python
import quanta

quanta.data.daily()
quanta.data.minute()
```

这些调用需要项目 `.env` 中有效的聚宽账户和已配置的本地数据库. `daily()` 先
更新 ID 表, 再更新交易日期表; `minute()` 写入每日 Parquet 分区.

## 4. 检查本地缺失行

```python
missing = quanta.data.check(
    tables={"astockeodprices"},
    start_date="2024-01-01",
    limit=10,
)
absent = missing.astockeodprices
```

`check()` 读取本地数据库, 每张表返回一个 DataFrame, 索引为交易日和股票代码.
只包含满足上市条件且所有数据列均为空的记录.
