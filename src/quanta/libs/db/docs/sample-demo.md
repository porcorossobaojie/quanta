# Sample/Demo: Database Engine (db)

## 1. Engine selection and type translation

```python
from quanta.libs.db.main import main as db
from quanta.libs.db._data_type_standard import data_trans

assert db.engine_type in {"DuckDB", "MySQL"}
assert data_trans("VARCHAR(16)", "DuckDB") == "VARCHAR"
assert data_trans("DECIMAL(10,2)", "DuckDB") == "DECIMAL(10,2)"
assert data_trans("VARCHAR(16)", "MySQL") == "VARCHAR(16)"
assert data_trans("FOO", "MySQL") == "VARCHAR(255)"
```

The engine is selected at import. Only translated types listed in the target
engine's `MPS` keep a size suffix; unknown names use its `UNDIFINED` fallback.

## 2. Parquet helpers without a SQL engine

```python
import tempfile
from pathlib import Path
import pandas as pd
from quanta.libs.db.main import main as db

frame = pd.DataFrame({"code": ["A", "B"], "value": [1.0, 2.0]})
with tempfile.TemporaryDirectory() as tmp:
    db.__write_parquet__(frame, tmp, "demo", log=False)
    assert (Path(tmp) / "demo.parquet").exists()
    restored = db.__read_parquet__(tmp, "demo")
    pd.testing.assert_frame_equal(restored, frame)
```

The Parquet helpers use pandas directly. They create the destination directory,
add a missing `.parquet` suffix and do not go through DuckDB or MySQL.

## 3. Read from the configured database

```python
from quanta.libs.db.main import main as db

table = db(schema="jq_data", table="astockeodprices")
rows = table.__read__(
    columns=["trade_dt", "astock_code", "close"],
    where="trade_dt >= '2024-01-01'",
    log=False,
)
```

This example requires a configured DuckDB or MySQL database with the table
present. DuckDB returns through its SQL execution helper; MySQL uses
`pd.read_sql`. The same call shape works for both engines.

---

# 示例: 数据库引擎 (db)

## 1. 引擎选择与类型转换

```python
from quanta.libs.db.main import main as db
from quanta.libs.db._data_type_standard import data_trans

assert db.engine_type in {"DuckDB", "MySQL"}
assert data_trans("VARCHAR(16)", "DuckDB") == "VARCHAR"
assert data_trans("DECIMAL(10,2)", "DuckDB") == "DECIMAL(10,2)"
assert data_trans("VARCHAR(16)", "MySQL") == "VARCHAR(16)"
assert data_trans("FOO", "MySQL") == "VARCHAR(255)"
```

引擎在导入时选定. 只有目标引擎 `MPS` 中列出的转换后类型保留大小后缀; 未知名称
使用其 `UNDIFINED` 回退.

## 2. 不经过 SQL 引擎的 Parquet 辅助方法

```python
import tempfile
from pathlib import Path
import pandas as pd
from quanta.libs.db.main import main as db

frame = pd.DataFrame({"code": ["A", "B"], "value": [1.0, 2.0]})
with tempfile.TemporaryDirectory() as tmp:
    db.__write_parquet__(frame, tmp, "demo", log=False)
    assert (Path(tmp) / "demo.parquet").exists()
    restored = db.__read_parquet__(tmp, "demo")
    pd.testing.assert_frame_equal(restored, frame)
```

Parquet 辅助方法直接使用 pandas, 创建目标目录并补缺失的 `.parquet` 后缀,
不经过 DuckDB 或 MySQL.

## 3. 从配置的数据库读取

```python
from quanta.libs.db.main import main as db

table = db(schema="jq_data", table="astockeodprices")
rows = table.__read__(
    columns=["trade_dt", "astock_code", "close"],
    where="trade_dt >= '2024-01-01'",
    log=False,
)
```

该示例需要已配置的 DuckDB 或 MySQL 数据库且表存在. DuckDB 通过 SQL 执行辅助
函数返回; MySQL 使用 `pd.read_sql`. 两个引擎的调用形状相同.
