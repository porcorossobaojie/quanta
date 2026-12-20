# Tech: Utility Collections (utils)

## Architecture

`utils` exports helpers from three implementation areas:

```
utils/
├── __init__.py       # re-exports base, decorator and calendar symbols
├── _base.py          # attribute filters, dict/list helpers and DictBundle
├── _decorator.py     # doc_inherit, timing_decorator and FIFO lru_cache
└── _calendar/
    ├── __init__.py   # exports main as calendar
    └── main.py       # calendar days, trade days and units
```

The module uses pandas, NumPy and Python standard-library facilities. It does not
contain Numba kernels.

The public call paths are:

```
from quanta.libs.utils import ...
    _base.__all__      -> filter_class_attrs, filter_parents_class_attrs,
                          merge_dicts, flatten_list, DictBundle,
                          dict_to_dataclass
    _decorator.__all__ -> timing_decorator, doc_inherit, lru_cache
    _calendar          -> calendar

DictBundle.build -> recursive build -> make_dataclass/class cache
DictBundle instance.__getattr__ -> _dispatch -> dataclasses.replace

calendar.calendar_days -> _internal_calendar_days -> pd.date_range
calendar.trade_days    -> _internal_trade_days -> JoinQuant or backup table
calendar.units         -> day_set property -> inclusive label slice
```

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Base helpers | `_base.py` | Filter class attributes, merge dictionaries and flatten lists | Plain dict/list |
| Bundle factory | `DictBundle.build` | Validate field names, recursively build nested instances and cache classes | Generated instance |
| Bundle dispatch | `_dispatch` | Forward a pandas API name to eligible direct fields | New instance or mapper |
| Bundle serialization | `_to_dict`, `_repr` | Unwrap generated objects or describe field structure | Dict or string |
| Decorators | `_decorator.py` | Copy docs, optionally time calls and provide a FIFO cache | Wrapped callable |
| Calendar API | `_calendar.main` | Build natural/trade days and slice a bounded range | Series or slice |
| Package export | `__init__.py` | Re-export the above APIs | Public namespace |

`DictBundle` is the only stateful factory: generated classes live in a class-level
cache, while each instance stores its own field values. The calendar also uses
per-method `functools.lru_cache` on the internal day builders.

## Attribute and dictionary helpers

`filter_class_attrs` reads only the direct class dictionary and excludes names
that start and end with two underscores:

```python
def check_double_underscore(s: str) -> bool:
    return s.startswith('__') and s.endswith('__') and len(s) > 4

dic = {
    i: j for i, j in class_object.__dict__.items()
    if not check_double_underscore(i)
}
```

`filter_parents_class_attrs` walks `reversed(class_object.__mro__)`, skips
`object`, merges each class dictionary and lets derived values win:

```python
for cls in reversed(class_object.__mro__):
    if cls is object:
        continue
    current_cls_attrs = {
        name: value for name, value in cls.__dict__.items()
        if not check_double_underscore(name)
    }
    all_attrs.update(current_cls_attrs)
```

```python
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
```

`merge_dicts` takes the union of top-level keys and selects the last non-None
value in reverse dictionary order:

```python
all_keys = set().union(*dicts)

def get_non_none_value(key):
    return next(
        (d[key] for d in reversed(dicts) if key in d and d[key] is not None),
        None,
    )

return {key: get_non_none_value(key) for key in all_keys}
```

It does not recurse into nested dictionaries. All-None values produce None for
that key.

```python
assert merge_dicts(
    {"a": 1, "b": None},
    {"b": 2, "c": None},
    {"a": None, "c": 3},
) == {"a": 1, "b": 2, "c": 3}
```

`flatten_list` recursively flattens `list` instances only:

```python
return sum(
    (flatten_list(i) if isinstance(i, list) else [i] for i in lst), []
)
```

```python
assert flatten_list([1, [2, [3]], 4]) == [1, 2, 3, 4]
```

## DictBundle: build, cache and dispatch

### Build and generated class

`DictBundle.build` requires a dict, validates every key and recursively converts
nested dicts:

```python
if not isinstance(dic, dict):
    raise TypeError(...)
pandas_types = tuple(pandas_types)
name = "Root" if name is None else name
field_values = {}
for key, value in dic.items():
    cls._check_field_name(key)
    if isinstance(value, dict):
        field_values[key] = cls.build(
            value, name=f"{name}.{key}", pandas_types=pandas_types
        )
    else:
        field_values[key] = value
```

Field names must be string identifiers and cannot be Python keywords. Invalid
names raise `ValueError`; non-dict input raises `TypeError`.

The field signature is:

```python
signature = (
    name,
    tuple((key, type(value)) for key, value in field_values.items()),
    pandas_types,
)
```

The signature is used as a class-cache key:

```python
dynamic_cls = cls._cache.get(signature)
if dynamic_cls is None:
    dynamic_cls = make_dataclass(
        name,
        [(key, Any) for key in field_values],
        namespace={
            '__repr__': cls._repr,
            '__getattr__': cls._dispatch,
            'to_dict': cls._to_dict,
            '_to_dict': cls._to_dict,
            cls.flag: True,
            '_pandas_types': pandas_types,
        },
        eq=False,
    )
    cls._cache[signature] = dynamic_cls
return dynamic_cls(**field_values)
```

Repeated builds with the same structure share a generated class. The class has
the marker `__dict_bundle__`, the configured `_pandas_types`, a structure-aware
`__repr__`, a `to_dict` method and `__getattr__` dispatch. The class is created
outside a normal module namespace, so instances cannot be pickled.

### Dispatch

`_is_dispatchable` excludes nested generated objects and includes configured
pandas types or objects whose top-level module is in `dispatch_modules`:

```python
if getattr(type(value), DictBundle.flag, False):
    return False
if isinstance(value, pandas_types):
    return True
module = (type(value).__module__ or '').split('.')[0]
return module in DictBundle.dispatch_modules
```

The default is:

```python
dispatch_modules = ('pandas', __name__.split('.')[0])
```

In the package this means pandas objects and objects from the top-level `quanta`
package. This allows pandas intermediates such as Rolling or GroupBy to remain
dispatchable across chained calls.

`_dispatch` first rejects private names, then collects direct dispatchable fields:

```python
if attr.startswith('_'):
    raise AttributeError(...)
targets = {
    k: v for k, v in self.__dict__.items()
    if DictBundle._is_dispatchable(v, type(self)._pandas_types)
}
unsupported = [k for k, v in targets.items() if not hasattr(v, attr)]
```

A missing target attribute raises `AttributeError`. If all references are
non-callable properties, the method returns a replaced instance. If at least one
reference is callable, it returns a mapper:

```python
references = {k: getattr(v, attr) for k, v in targets.items()}
if not any(callable(reference) for reference in references.values()):
    return replace(self, **references)

def mapped(*args, **kwargs):
    updates = {}
    for key, value in targets.items():
        reference = getattr(value, attr)
        if callable(reference):
            updates[key] = reference(*args, **kwargs)
        else:
            updates[key] = reference
    return replace(self, **updates)
```

The receiver is left unchanged. Fields whose names match the requested attribute
are handled by normal dataclass attribute lookup before `__getattr__`; this is why
field names win. Nested generated objects are not targets at the outer level;
dispatch through them directly, such as `bundle.inner.rank()`.

```python
bundle = DictBundle.build(
    {"left": pd.Series([1.0, 2.0]), "right": pd.DataFrame({"a": [1.0, 2.0]})},
    "Example",
)
masked = bundle.isna()
assert isinstance(masked, type(bundle))
assert masked.left.tolist() == [False, False]
assert masked.right.to_numpy().tolist() == [[False], [False]]
```

A chained call works because the rolling intermediate is still dispatchable:

```python
chain = bundle.rolling(2).mean()
assert chain.left.tolist()[1] == 1.5
assert chain.right["a"].iloc[1] == 1.5
```

### to_dict and repr

`_to_dict` unwraps generated objects recursively but preserves pandas values by
reference:

```python
pandas_types = type(self)._pandas_types
return {
    k: DictBundle._plain_value(v, pandas_types)
    for k, v in self.__dict__.items()
}
```

`_plain_value` handles generated objects, dictionaries, lists and tuples; other
values pass through. The result of `bundle.to_dict()` is therefore a plain nested
dict whose pandas fields are the same objects.

`_repr` builds a structural summary. Pandas fields show their type and shape,
nested generated objects show their fields, and list/tuple values show length:

```
Example:
{'left': '<Series shape=(2,)>',
 'right': '<DataFrame shape=(2, 1)>'}
```

`build_legacy` calls `build` with default pandas types; `dict_to_dataclass` is a
module-level alias of that method.

## Decorators

`doc_inherit` copies the source docstring over the target and returns the target:

```python
def decorator(target_func):
    target_func.__doc__ = source_func.__doc__
    return target_func
```

`timing_decorator` uses `time.time()` only when `show_time` is true. Calls below
0.01 ms print nothing; below 0.1 s use milliseconds, otherwise seconds:

```python
@decorator
def wrapper(*args, **kwargs):
    if show_time:
        start_time = time.time()
        result = func(*args, **kwargs)
        execution_time = time.time() - start_time
        if execution_time >= 0.1:
            print(f"Data Source <{schema}.{table}> executed in {execution_time:.3f}s")
        elif execution_time * 1e3 >= 0.01:
            print(f"Data Source <{schema}.{table}> executed in {execution_time * 1e3:.3f}ms")
        return result
    return func(*args, **kwargs)
```

The schema/table names are only used in the printed label.

`lru_cache` is a custom FIFO cache, not a recency-based LRU:

```python
_cache = {}

@wraps(func)
def wrapper(cls, *args, **kwargs):
    key = (cls, args, tuple(sorted(kwargs.items())))
    if key not in _cache:
        if len(_cache) >= maxsize:
            _cache.pop(next(iter(_cache)))
        _cache[key] = func(cls, *args, **kwargs)
    return _cache[key]
```

The first argument is part of the key. For classmethods this is the class; for
instance methods it is the instance. Hits do not reorder entries. One closure
cache is created per decorated function.

```python
class Demo:
    calls = 0

    @classmethod
    @lru_cache(maxsize=2)
    def square(cls, value):
        cls.calls += 1
        return value * value
```

Calling `square(1)`, `square(2)`, `square(1)`, `square(3)`, `square(1)` gives four
computations: the hit on key 1 does not refresh its insertion order, so key 1 is
evicted before key 2.

## Calendar

`calendar` is exported as the class `main` from `_calendar/main.py`. Its
constructor records the start date and offsets:

```python
self.start = pd.to_datetime(start)
self.bias = bias
self.daily_bias = daily_bias
if name is None:
    from quanta import flow
    name = flow.config.trade_dt
self.name = name
self.baktable = baktable
```

`calendar_days` builds a daily date range ending at today minus `bias` and then
adds `daily_bias` when it is not None:

```python
calendar_days = pd.date_range(
    start=start,
    freq='d',
    end=pd.Timestamp.today() - pd.Timedelta(bias),
    name=name,
)
if daily_bias is not None:
    calendar_days = calendar_days + pd.Timedelta(daily_bias)
calendar_days = pd.Series(calendar_days, index=calendar_days)
```

`trade_days` first imports `jqdatasdk`, authenticates with
`login_info('account').joinquant` and calls `get_trade_days(start, today - bias)`.
The fallback is broad:

```python
except Exception:
    trade_days = db().__read__(
        table=self.baktable,
        columns=name,
    ).iloc[:, 0] - pd.Timedelta(
        settings('data').public_keys.recommend_settings.time_bias
    )
    trade_days = pd.to_datetime(
        sorted(
            trade_days[trade_days >= pd.to_datetime(start)].unique()
        )
    ).rename(name)
```

Both branches apply `daily_bias` and return a Series indexed by the dates. Any
network, authentication or backend exception reaches the fallback; the backup
starts from the stored values, removes the configured data time bias, filters
from `start`, sorts and deduplicates.

`units` enforces exactly one omitted selector and then slices the selected day
Series:

```python
parameter_bool = [i is None for i in [start, end, window]]
if all(parameter_bool) or not any(parameter_bool):
    raise ValueError(...)
days = getattr(self, day_set)
if start is not None:
    days = days.loc[pd.to_datetime(start):]
    if window is not None:
        days = days.iloc[:window]
if end is not None:
    days = days.loc[:pd.to_datetime(end)]
    if window is not None:
        days = days.iloc[-window:]
```

Bounds are inclusive. With start and window it takes the first window rows; with
end and window it takes the last window rows.

```python
cal = calendar("2024-01-01", bias="0 hours", daily_bias=None, name="date")
days = cal.units(
    start="2024-01-01", end="2024-01-03", day_set="calendar_days"
)
assert len(days) == 3
assert days.iloc[0] == pd.Timestamp("2024-01-01")
assert days.iloc[-1] == pd.Timestamp("2024-01-03")
```

The calendar module imports `lru_cache` from `functools` for the internal day
builders; the custom FIFO cache described above is a separate utility.

## Invariants

- `filter_class_attrs` reads only direct attributes; `filter_parents_class_attrs`
  merges reversed MRO and skips `object`.
- `merge_dicts` is one level deep and chooses the last non-None value. `flatten_list`
  only flattens Python lists.
- `DictBundle.build` requires valid non-keyword field names and caches generated
  classes by name, field signature and pandas types. Dispatch affects direct
  dispatchable fields only; the receiver is untouched. Nested generated objects
  have their own dispatch. Generated instances are not picklable.
- The custom `lru_cache` is FIFO and includes the first argument in the key.
  `timing_decorator` only prints when `show_time` is true.
- Calendar days use today minus `bias`, then add `daily_bias`; `trade_days` falls
  back to the configured database table on any exception. `units` requires exactly
  one of start, end and window to be None and uses inclusive bounds.
- No Numba kernels exist in this module.

## Source map

| Component | Source |
|---|---|
| Attribute filters, dictionary helpers and DictBundle | [_base.py](../_base.py#L19-L514) |
| doc_inherit | [_decorator.py](../_decorator.py#L14-L47) |
| timing_decorator | [_decorator.py](../_decorator.py#L49-L121) |
| custom lru_cache | [_decorator.py](../_decorator.py#L123-L188) |
| Calendar class | [_calendar/main.py](../_calendar/main.py#L14-L232) |
| calendar constructor and day builders | [_calendar/main.py](../_calendar/main.py#L24-L165) |
| units | [_calendar/main.py](../_calendar/main.py#L167-L232) |
| Package exports | [__init__.py](../__init__.py#L1-L3) |

---

# 技术说明: 工具函数集 (utils)

## 架构

`utils` 从三个实现区域导出辅助工具:

```
utils/
├── __init__.py       # 重导出基础函数, 装饰器与日历
├── _base.py          # 属性过滤, 字典/列表辅助与 DictBundle
├── _decorator.py     # doc_inherit, timing_decorator 与 FIFO lru_cache
└── _calendar/
    ├── __init__.py   # 把 main 导出为 calendar
    └── main.py       # 自然日, 交易日与 units
```

模块使用 pandas, NumPy 和 Python 标准库, 不包含 Numba 内核.

公共调用路径:

```
from quanta.libs.utils import ...
    _base.__all__      -> filter_class_attrs, filter_parents_class_attrs,
                          merge_dicts, flatten_list, DictBundle,
                          dict_to_dataclass
    _decorator.__all__ -> timing_decorator, doc_inherit, lru_cache
    _calendar          -> calendar

DictBundle.build -> 递归构建 -> make_dataclass/类缓存
DictBundle 实例.__getattr__ -> _dispatch -> dataclasses.replace

calendar.calendar_days -> _internal_calendar_days -> pd.date_range
calendar.trade_days    -> _internal_trade_days -> 聚宽或备份表
calendar.units         -> day_set 属性 -> 闭区间标签切片
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 基础辅助 | `_base.py` | 过滤类属性, 合并字典, 展平列表 | 普通 dict/list |
| 容器工厂 | `DictBundle.build` | 校验字段名, 递归构建嵌套实例, 缓存类 | 生成实例 |
| 容器分发 | `_dispatch` | 把 pandas API 名称转发到合格直接字段 | 新实例或映射函数 |
| 容器序列化 | `_to_dict`, `_repr` | 展开生成对象或描述字段结构 | 字典或字符串 |
| 装饰器 | `_decorator.py` | 复制文档, 可选计时, 提供 FIFO 缓存 | 包装后的可调用对象 |
| 日历接口 | `_calendar.main` | 生成自然日/交易日并切片 | Series 或切片 |
| 包导出 | `__init__.py` | 重导出上述 API | 公共命名空间 |

`DictBundle` 是唯一的工厂型有状态组件: 生成的类保存在类级缓存, 每个实例保存自己
的字段值. 日历也对内部日期构造器使用每个方法独立的 `functools.lru_cache`.

## 属性与字典辅助函数

`filter_class_attrs` 只读取类直接字典, 排除首尾双下划线名称:

```python
def check_double_underscore(s: str) -> bool:
    return s.startswith('__') and s.endswith('__') and len(s) > 4

dic = {
    i: j for i, j in class_object.__dict__.items()
    if not check_double_underscore(i)
}
```

`filter_parents_class_attrs` 反向遍历 `class_object.__mro__`, 跳过 `object`,
合并每个类字典, 派生类覆盖基类:

```python
for cls in reversed(class_object.__mro__):
    if cls is object:
        continue
    current_cls_attrs = {
        name: value for name, value in cls.__dict__.items()
        if not check_double_underscore(name)
    }
    all_attrs.update(current_cls_attrs)
```

```python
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
```

`merge_dicts` 取顶层键的并集, 按反向字典顺序选择最后一个非 None 值:

```python
all_keys = set().union(*dicts)

def get_non_none_value(key):
    return next(
        (d[key] for d in reversed(dicts) if key in d and d[key] is not None),
        None,
    )

return {key: get_non_none_value(key) for key in all_keys}
```

它不递归嵌套字典. 某键全为 None 时结果为 None.

```python
assert merge_dicts(
    {"a": 1, "b": None},
    {"b": 2, "c": None},
    {"a": None, "c": 3},
) == {"a": 1, "b": 2, "c": 3}
```

`flatten_list` 只递归展平 `list`:

```python
return sum(
    (flatten_list(i) if isinstance(i, list) else [i] for i in lst), []
)
```

```python
assert flatten_list([1, [2, [3]], 4]) == [1, 2, 3, 4]
```

## DictBundle: 构建, 缓存与分发

### 构建与生成类

`DictBundle.build` 要求输入为 dict, 校验每个键并递归转换嵌套字典:

```python
if not isinstance(dic, dict):
    raise TypeError(...)
pandas_types = tuple(pandas_types)
name = "Root" if name is None else name
field_values = {}
for key, value in dic.items():
    cls._check_field_name(key)
    if isinstance(value, dict):
        field_values[key] = cls.build(
            value, name=f"{name}.{key}", pandas_types=pandas_types
        )
    else:
        field_values[key] = value
```

字段名必须是字符串标识符且不能是 Python 关键字. 非法名称抛出 `ValueError`;
非 dict 输入抛出 `TypeError`.

字段签名:

```python
signature = (
    name,
    tuple((key, type(value)) for key, value in field_values.items()),
    pandas_types,
)
```

签名作为类缓存键:

```python
dynamic_cls = cls._cache.get(signature)
if dynamic_cls is None:
    dynamic_cls = make_dataclass(
        name,
        [(key, Any) for key in field_values],
        namespace={
            '__repr__': cls._repr,
            '__getattr__': cls._dispatch,
            'to_dict': cls._to_dict,
            '_to_dict': cls._to_dict,
            cls.flag: True,
            '_pandas_types': pandas_types,
        },
        eq=False,
    )
    cls._cache[signature] = dynamic_cls
return dynamic_cls(**field_values)
```

相同结构的重复构建共享同一个生成类. 类带有标记 `__dict_bundle__`, 配置的
`_pandas_types`, 结构感知的 `__repr__`, `to_dict` 和 `__getattr__` 分发. 类创建
在普通模块命名空间之外, 因此实例不能被 pickle.

### 分发

`_is_dispatchable` 排除嵌套生成对象, 并接受配置的 pandas 类型或顶层模块位于
`dispatch_modules` 的对象:

```python
if getattr(type(value), DictBundle.flag, False):
    return False
if isinstance(value, pandas_types):
    return True
module = (type(value).__module__ or '').split('.')[0]
return module in DictBundle.dispatch_modules
```

默认值为:

```python
dispatch_modules = ('pandas', __name__.split('.')[0])
```

在包内即 pandas 对象与顶层 `quanta` 包对象. 这样 Rolling, GroupBy 等 pandas
中间态可以继续参与链式调用.

`_dispatch` 先拒绝私有名称, 再收集直接的 dispatchable 字段:

```python
if attr.startswith('_'):
    raise AttributeError(...)
targets = {
    k: v for k, v in self.__dict__.items()
    if DictBundle._is_dispatchable(v, type(self)._pandas_types)
}
unsupported = [k for k, v in targets.items() if not hasattr(v, attr)]
```

目标字段缺少属性时抛出 `AttributeError`. 所有引用都不可调用时返回替换后的
实例; 至少一个可调用时返回映射函数:

```python
references = {k: getattr(v, attr) for k, v in targets.items()}
if not any(callable(reference) for reference in references.values()):
    return replace(self, **references)

def mapped(*args, **kwargs):
    updates = {}
    for key, value in targets.items():
        reference = getattr(value, attr)
        if callable(reference):
            updates[key] = reference(*args, **kwargs)
        else:
            updates[key] = reference
    return replace(self, **updates)
```

原实例不变. 名称与请求属性相同的字段由 dataclass 正常属性查找先处理, 因此字段名
优先. 外层不会分发嵌套生成对象; 应直接访问嵌套对象, 例如
`bundle.inner.rank()`.

```python
bundle = DictBundle.build(
    {"left": pd.Series([1.0, 2.0]), "right": pd.DataFrame({"a": [1.0, 2.0]})},
    "Example",
)
masked = bundle.isna()
assert isinstance(masked, type(bundle))
assert masked.left.tolist() == [False, False]
assert masked.right.to_numpy().tolist() == [[False], [False]]
```

链式调用可用, 因为 rolling 中间态仍可分发:

```python
chain = bundle.rolling(2).mean()
assert chain.left.tolist()[1] == 1.5
assert chain.right["a"].iloc[1] == 1.5
```

### to_dict 与 repr

`_to_dict` 递归展开生成对象, 但按引用保留 pandas 值:

```python
pandas_types = type(self)._pandas_types
return {
    k: DictBundle._plain_value(v, pandas_types)
    for k, v in self.__dict__.items()
}
```

`_plain_value` 处理生成对象, 字典, 列表和元组; 其他值原样返回. 因此
`bundle.to_dict()` 是普通嵌套字典, 其 pandas 字段是同一对象.

`_repr` 生成结构摘要. pandas 字段显示类型和形状, 嵌套生成对象显示字段, 列表/
元组显示长度:

```
Example:
{'left': '<Series shape=(2,)>',
 'right': '<DataFrame shape=(2, 1)>'}
```

`build_legacy` 用默认 pandas 类型调用 `build`; `dict_to_dataclass` 是它的模块级
别名.

## 装饰器

`doc_inherit` 复制源文档并返回目标函数:

```python
def decorator(target_func):
    target_func.__doc__ = source_func.__doc__
    return target_func
```

`timing_decorator` 只在 `show_time` 为真时使用 `time.time()`. 低于 0.01 ms 不
打印; 小于 0.1 s 用毫秒, 否则用秒:

```python
@decorator
def wrapper(*args, **kwargs):
    if show_time:
        start_time = time.time()
        result = func(*args, **kwargs)
        execution_time = time.time() - start_time
        if execution_time >= 0.1:
            print(f"Data Source <{schema}.{table}> executed in {execution_time:.3f}s")
        elif execution_time * 1e3 >= 0.01:
            print(f"Data Source <{schema}.{table}> executed in {execution_time * 1e3:.3f}ms")
        return result
    return func(*args, **kwargs)
```

schema/table 只用于打印标签.

`lru_cache` 是自定义 FIFO 缓存, 不是按最近访问淘汰的 LRU:

```python
_cache = {}

@wraps(func)
def wrapper(cls, *args, **kwargs):
    key = (cls, args, tuple(sorted(kwargs.items())))
    if key not in _cache:
        if len(_cache) >= maxsize:
            _cache.pop(next(iter(_cache)))
        _cache[key] = func(cls, *args, **kwargs)
    return _cache[key]
```

第一个参数属于缓存键. 对类方法它是类; 对实例方法是实例. 命中不刷新顺序. 每个
被装饰函数各自拥有一个闭包缓存.

```python
class Demo:
    calls = 0

    @classmethod
    @lru_cache(maxsize=2)
    def square(cls, value):
        cls.calls += 1
        return value * value
```

依次调用 `square(1)`, `square(2)`, `square(1)`, `square(3)`, `square(1)` 共
计算四次: 对键 1 的命中没有刷新插入顺序, 所以键 1 在键 2 之前被淘汰.

## 日历

`calendar` 从 `_calendar/main.py` 导出, 实际类是 `main`. 构造器记录起始日期和
偏移:

```python
self.start = pd.to_datetime(start)
self.bias = bias
self.daily_bias = daily_bias
if name is None:
    from quanta import flow
    name = flow.config.trade_dt
self.name = name
self.baktable = baktable
```

`calendar_days` 构建截至今天减 `bias` 的每日日期范围, 再在非 None 时加
`daily_bias`:

```python
calendar_days = pd.date_range(
    start=start,
    freq='d',
    end=pd.Timestamp.today() - pd.Timedelta(bias),
    name=name,
)
if daily_bias is not None:
    calendar_days = calendar_days + pd.Timedelta(daily_bias)
calendar_days = pd.Series(calendar_days, index=calendar_days)
```

`trade_days` 先导入 `jqdatasdk`, 用 `login_info('account').joinquant` 认证并调用
`get_trade_days(start, today - bias)`. 回退捕获所有异常:

```python
except Exception:
    trade_days = db().__read__(
        table=self.baktable,
        columns=name,
    ).iloc[:, 0] - pd.Timedelta(
        settings('data').public_keys.recommend_settings.time_bias
    )
    trade_days = pd.to_datetime(
        sorted(
            trade_days[trade_days >= pd.to_datetime(start)].unique()
        )
    ).rename(name)
```

两个分支都会应用 `daily_bias`, 返回以日期为索引的 Series. 网络, 认证或后端异常
都会进入回退; 备份分支先扣除配置的数据时间偏移, 再从 start 过滤, 排序并去重.

`units` 校验恰好一个选择器为 None, 再切片区:

```python
parameter_bool = [i is None for i in [start, end, window]]
if all(parameter_bool) or not any(parameter_bool):
    raise ValueError(...)
days = getattr(self, day_set)
if start is not None:
    days = days.loc[pd.to_datetime(start):]
    if window is not None:
        days = days.iloc[:window]
if end is not None:
    days = days.loc[:pd.to_datetime(end)]
    if window is not None:
        days = days.iloc[-window:]
```

边界均包含. start 与 window 取前 window 行; end 与 window 取后 window 行.

```python
cal = calendar("2024-01-01", bias="0 hours", daily_bias=None, name="date")
days = cal.units(
    start="2024-01-01", end="2024-01-03", day_set="calendar_days"
)
assert len(days) == 3
assert days.iloc[0] == pd.Timestamp("2024-01-01")
assert days.iloc[-1] == pd.Timestamp("2024-01-03")
```

日历模块从 `functools` 导入 `lru_cache` 装饰内部日期构造器; 上文的自定义 FIFO
缓存是另一项工具.

## 不变量

- `filter_class_attrs` 只读直接属性; `filter_parents_class_attrs` 反向合并 MRO
  并跳过 `object`.
- `merge_dicts` 只合并一层并取最后一个非 None 值. `flatten_list` 只展平 Python
  列表.
- `DictBundle.build` 要求字段名是合法非关键字标识符, 并按名称, 字段签名和
  pandas 类型缓存生成类. 分发只影响直接可分发字段; 原实例不变. 嵌套生成对象
  有自己的分发. 生成实例不能 pickle.
- 自定义 `lru_cache` 为 FIFO, 第一个参数属于键. `timing_decorator` 仅在
  `show_time` 为真时打印.
- 日历以今天减 `bias` 为截止日期, 再加 `daily_bias`; `trade_days` 在任意异常时
  回退到配置的数据库表. `units` 要求 start, end, window 恰好一个为 None, 且
  使用闭区间.
- 本模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 属性过滤, 字典辅助与 DictBundle | [_base.py](../_base.py#L19-L514) |
| doc_inherit | [_decorator.py](../_decorator.py#L14-L47) |
| timing_decorator | [_decorator.py](../_decorator.py#L49-L121) |
| 自定义 lru_cache | [_decorator.py](../_decorator.py#L123-L188) |
| 日历类 | [_calendar/main.py](../_calendar/main.py#L14-L232) |
| 构造器与日期构造器 | [_calendar/main.py](../_calendar/main.py#L24-L165) |
| units | [_calendar/main.py](../_calendar/main.py#L167-L232) |
| 包导出 | [__init__.py](../__init__.py#L1-L3) |
