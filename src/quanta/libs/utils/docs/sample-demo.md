# Sample/Demo: Utility Collections (utils)

These examples use only local objects. The calendar example uses natural days;
the trade-day path has network/database prerequisites and is not exercised here.

## 1. Attribute, dictionary and list helpers

```python
import numpy as np
import pandas as pd
import quanta
from quanta.libs.utils import (
    filter_class_attrs, filter_parents_class_attrs,
    flatten_list, merge_dicts,
)

class Base:
    base_attr = 1
    __hidden__ = 99

class Child(Base):
    child_attr = 2

assert filter_class_attrs(Child) == {"child_attr": 2}
assert filter_parents_class_attrs(Child) == {
    "base_attr": 1,
    "child_attr": 2,
}
assert merge_dicts(
    {"a": 1, "b": None},
    {"b": 2, "c": None},
    {"a": None, "c": 3},
) == {"a": 1, "b": 2, "c": 3}
assert flatten_list([1, [2, [3]], 4]) == [1, 2, 3, 4]
```

`filter_class_attrs` reads direct class entries; `filter_parents_class_attrs`
merges the MRO. `merge_dicts` is one level only.

## 2. DictBundle dispatch and nesting

```python
from quanta.libs.utils import DictBundle

bundle = DictBundle.build(
    {"left": pd.Series([1.0, 2.0]), "right": pd.DataFrame({"a": [1.0, 2.0]})},
    "Example",
)
masked = bundle.isna()
assert isinstance(masked, type(bundle))
assert masked.left.tolist() == [False, False]
assert masked.right.to_numpy().tolist() == [[False], [False]]
data = masked.to_dict()
assert data["left"] is masked.left
assert data["right"] is masked.right

nested = DictBundle.build(
    {"inner": {"series": pd.Series([1.0, 2.0])}, "count": 2},
    "Nested",
)
assert nested.inner.series.tolist() == [1.0, 2.0]
assert nested.count == 2
```

Pandas fields are dispatched to a new instance; nested generated objects are
accessed field by field. `to_dict` keeps pandas objects by reference.

## 3. Decorators and FIFO cache

```python
from quanta.libs.utils import doc_inherit, lru_cache, timing_decorator

def source():
    """source documentation"""

@doc_inherit(source)
def target():
    """old documentation"""

assert target.__doc__ == source.__doc__

@timing_decorator(show_time=False)
def add(a, b):
    return a + b

assert add(2, 3) == 5

class Demo:
    calls = 0

    @classmethod
    @lru_cache(maxsize=2)
    def square(cls, value):
        cls.calls += 1
        return value * value

assert Demo.square(1) == 1
assert Demo.square(2) == 4
assert Demo.square(1) == 1
assert Demo.calls == 2
assert Demo.square(3) == 9
assert Demo.square(1) == 1
assert Demo.calls == 4
```

The final call count confirms FIFO eviction: the hit on key 1 did not refresh it,
so key 1 was evicted before key 2.

## 4. Calendar days and units

```python
from quanta.libs.utils import calendar

cal = calendar(
    "2024-01-01", bias="0 hours", daily_bias=None, name="date"
)
days = cal.units(
    start="2024-01-01", end="2024-01-03", day_set="calendar_days"
)
assert len(days) == 3
assert days.iloc[0] == pd.Timestamp("2024-01-01")
assert days.iloc[-1] == pd.Timestamp("2024-01-03")

first_two = cal.units(
    start="2024-01-01", window=2, day_set="calendar_days"
)
assert len(first_two) == 2
```

`units()` uses exactly one omitted selector among `start`, `end` and `window`.
The example slices calendar days; `trade_days` uses JoinQuant or the configured
backup table.

---

# 示例: 工具函数集 (utils)

这些示例只使用本地对象. 日历示例使用自然日; 交易日路径需要网络或数据库前提,
这里不执行.

## 1. 属性, 字典与列表辅助函数

```python
import numpy as np
import pandas as pd
import quanta
from quanta.libs.utils import (
    filter_class_attrs, filter_parents_class_attrs,
    flatten_list, merge_dicts,
)

class Base:
    base_attr = 1
    __hidden__ = 99

class Child(Base):
    child_attr = 2

assert filter_class_attrs(Child) == {"child_attr": 2}
assert filter_parents_class_attrs(Child) == {
    "base_attr": 1,
    "child_attr": 2,
}
assert merge_dicts(
    {"a": 1, "b": None},
    {"b": 2, "c": None},
    {"a": None, "c": 3},
) == {"a": 1, "b": 2, "c": 3}
assert flatten_list([1, [2, [3]], 4]) == [1, 2, 3, 4]
```

`filter_class_attrs` 只读取类直接条目; `filter_parents_class_attrs` 合并 MRO.
`merge_dicts` 只合并一层.

## 2. DictBundle 分发与嵌套

```python
from quanta.libs.utils import DictBundle

bundle = DictBundle.build(
    {"left": pd.Series([1.0, 2.0]), "right": pd.DataFrame({"a": [1.0, 2.0]})},
    "Example",
)
masked = bundle.isna()
assert isinstance(masked, type(bundle))
assert masked.left.tolist() == [False, False]
assert masked.right.to_numpy().tolist() == [[False], [False]]
data = masked.to_dict()
assert data["left"] is masked.left
assert data["right"] is masked.right

nested = DictBundle.build(
    {"inner": {"series": pd.Series([1.0, 2.0])}, "count": 2},
    "Nested",
)
assert nested.inner.series.tolist() == [1.0, 2.0]
assert nested.count == 2
```

pandas 字段分发到新实例; 嵌套生成对象逐字段访问. `to_dict` 按引用保留 pandas
对象.

## 3. 装饰器与 FIFO 缓存

```python
from quanta.libs.utils import doc_inherit, lru_cache, timing_decorator

def source():
    """source documentation"""

@doc_inherit(source)
def target():
    """old documentation"""

assert target.__doc__ == source.__doc__

@timing_decorator(show_time=False)
def add(a, b):
    return a + b

assert add(2, 3) == 5

class Demo:
    calls = 0

    @classmethod
    @lru_cache(maxsize=2)
    def square(cls, value):
        cls.calls += 1
        return value * value

assert Demo.square(1) == 1
assert Demo.square(2) == 4
assert Demo.square(1) == 1
assert Demo.calls == 2
assert Demo.square(3) == 9
assert Demo.square(1) == 1
assert Demo.calls == 4
```

最终调用计数确认 FIFO 淘汰: 对键 1 的命中没有刷新其顺序, 所以键 1 在键 2
之前被淘汰.

## 4. 日历天数与 units

```python
from quanta.libs.utils import calendar

cal = calendar(
    "2024-01-01", bias="0 hours", daily_bias=None, name="date"
)
days = cal.units(
    start="2024-01-01", end="2024-01-03", day_set="calendar_days"
)
assert len(days) == 3
assert days.iloc[0] == pd.Timestamp("2024-01-01")
assert days.iloc[-1] == pd.Timestamp("2024-01-03")

first_two = cal.units(
    start="2024-01-01", window=2, day_set="calendar_days"
)
assert len(first_two) == 2
```

`units()` 要求 `start`, `end`, `window` 中恰好一个省略. 示例切片自然日;
`trade_days` 使用聚宽或配置的备份表.
