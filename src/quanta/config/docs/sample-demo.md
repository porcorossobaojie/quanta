# Sample/Demo: Configuration Definitions

These examples read YAML configuration into a Box. Values below are package
defaults; a project `.env` override can replace them.

## 1. Read the flow configuration

```python
from box import Box
from quanta import config

flow = config.settings("flow")
assert isinstance(flow, Box)
assert flow.start_date == "2014-01-01"
assert flow.extra_pandas_attrname == "f"
assert flow.trade_keys.returns == "ret"
```

The result supports both dot access (`flow.trade_keys.returns`) and item access.

## 2. Read data mappings and database settings

```python
data = config.settings("data")
assert data.tables.transform.pub_date == "ann_dt"
assert data.tables.recommend_settings.key.primary_key == "unique_key"

libs = config.settings("libs")
assert libs.db.DuckDB.recommend_settings.database == "Locals"
assert libs.db.MySQL.recommend_settings.schema == "jq_data"
```

These settings expose the field-name mappings and engine defaults used by the
data and database layers.

## 3. Project override names

```python
# With <project>/.env/local_flow.yaml present:
flow = config.settings("flow", "local_flow.yaml")
```

When `env_file` is supplied, the name is used exactly as given; no `.yaml`
extension is appended. When it is omitted, `settings("flow")` looks for
`<project>/.env/flow.yaml`.

## 4. Login credentials

```python
# Requires <project>/.env/account.yaml:
account = config.login_info("account")
```

`login_info()` reads only the project `.env` directory. It does not fall back to
a package default file.

---

# 示例: 配置定义

这些示例把 YAML 配置读取为 Box. 下面的值是包内默认值; 项目 `.env` 覆盖配置可以
替换它们.

## 1. 读取 flow 配置

```python
from box import Box
from quanta import config

flow = config.settings("flow")
assert isinstance(flow, Box)
assert flow.start_date == "2014-01-01"
assert flow.extra_pandas_attrname == "f"
assert flow.trade_keys.returns == "ret"
```

结果同时支持点号访问 (`flow.trade_keys.returns`) 和下标访问.

## 2. 读取数据映射与数据库设置

```python
data = config.settings("data")
assert data.tables.transform.pub_date == "ann_dt"
assert data.tables.recommend_settings.key.primary_key == "unique_key"

libs = config.settings("libs")
assert libs.db.DuckDB.recommend_settings.database == "Locals"
assert libs.db.MySQL.recommend_settings.schema == "jq_data"
```

这些设置暴露数据层和数据库层使用的字段映射与引擎默认值.

## 3. 项目覆盖文件名

```python
# 需要 <project>/.env/local_flow.yaml:
flow = config.settings("flow", "local_flow.yaml")
```

传入 `env_file` 时按原名使用, 不补 `.yaml`; 省略时 `settings("flow")` 查找
`<project>/.env/flow.yaml`.

## 4. 登录凭据

```python
# 需要 <project>/.env/account.yaml:
account = config.login_info("account")
```

`login_info()` 只读取项目 `.env` 目录, 不会回退到包内默认文件.
