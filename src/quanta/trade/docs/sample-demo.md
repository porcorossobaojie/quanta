# Sample/Demo: Trading & Execution (trade)

The operational examples require the project `trade` configuration with a
`system` path and a configured Tonghua broker. Directory creation and order
writing are side effects; use a disposable strategy/account name when trying
them.

## 1. Import the aliases

```python
from quanta.trade import account as Account
from quanta.trade.pipeline import tonghua as TonghuaPipeline
```

The account class is also available as
`from quanta.trade.account.main import main as Account`. Importing `main` from
`quanta.trade.account` gives the submodule, not the class.

## 2. Create an account manager

```python
account = Account(
    strategy="demo",
    name="account_1",
    pipeline="tonghua",
    broker="pingan",
    init_assets=0.0,
)
order_path = account.__order_path__
settle_path = account.__settle_path__
assert order_path.exists()
assert settle_path.exists()
```

The keyword arguments become `_strategy`, `_name`, `_pipeline`, `_broker` and
`_init_assets`. The constructor creates the order and settlement directories
under `settings('trade').system.path`.

## 3. Read a settlement file

```python
adapter = account.pipeline
positions = adapter.read(str(settle_path / "2024-01-05"))
assert positions is not None
```

`account.pipeline` constructs a new adapter on each access. `read()` appends the
configured settlement dtype when needed and returns the configured settlement
columns in configuration order.

## 4. Write an order file

```python
orders = orders_frame.copy()
adapter.write(orders, str(order_path / "2024-01-08"))
```

`write()` appends the configured order dtype when the path lacks it, renames
columns in place to the configured order columns and writes the file. If the path
already ends with the configured dtype, it returns without writing.

## 5. Empty settlement fallback

```python
empty = account.settle()
assert empty is not None
```

If the settlement directory is empty and the argument is None, `settle()` returns
an empty flow Series named by the latest trade day before today with cash
`_init_assets`. If the directory is empty and an argument is supplied, the current
implementation reaches `max()` on an empty filename list.

---

# 示例: 交易与执行 (trade)

运行示例需要项目 `trade` 配置中的 `system` 路径和已配置的同花顺券商. 创建目录和
写订单会产生副作用; 试用时请使用可丢弃的策略/账户名.

## 1. 导入别名

```python
from quanta.trade import account as Account
from quanta.trade.pipeline import tonghua as TonghuaPipeline
```

账户类也可以通过 `from quanta.trade.account.main import main as Account` 导入.
从 `quanta.trade.account` 导入 `main` 得到的是子模块, 不是类.

## 2. 创建账户管理器

```python
account = Account(
    strategy="demo",
    name="account_1",
    pipeline="tonghua",
    broker="pingan",
    init_assets=0.0,
)
order_path = account.__order_path__
settle_path = account.__settle_path__
assert order_path.exists()
assert settle_path.exists()
```

关键字参数变成 `_strategy`, `_name`, `_pipeline`, `_broker`, `_init_assets`.
构造器在 `settings('trade').system.path` 下创建订单和结算目录.

## 3. 读取结算文件

```python
adapter = account.pipeline
positions = adapter.read(str(settle_path / "2024-01-05"))
assert positions is not None
```

每次访问 `account.pipeline` 都会构建新适配器. `read()` 在需要时补配置的结算
dtype, 并按配置顺序返回结算列.

## 4. 写入订单文件

```python
orders = orders_frame.copy()
adapter.write(orders, str(order_path / "2024-01-08"))
```

路径缺少配置订单 dtype 时, `write()` 补后缀, 原地改名为配置的订单列并写入. 如果
路径已经带有该 dtype, 方法直接返回而不写入.

## 5. 空结算回退

```python
empty = account.settle()
assert empty is not None
```

结算目录为空且参数为 None 时, `settle()` 返回以今日之前最近交易日命名的空 flow
Series, cash 为 `_init_assets`. 目录为空且传入参数时, 当前实现会对空文件名列表
调用 `max()`.
