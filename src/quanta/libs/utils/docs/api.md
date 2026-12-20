# API: Utility Collections (utils)

## Base helpers

| Owner | Signature or property | Description |
|---|---|---|
| utils | filter_class_attrs(class_object) | Return direct class attributes excluding dunder names |
|  | filter_parents_class_attrs(class_object) | Merge attributes across MRO; derived values win |
|  | merge_dicts(*dicts) | One-level dictionary merge; last non-None value wins |
|  | flatten_list(lst) | Recursively flatten nested lists |
| DictBundle | build(dic, name, pandas_types) | Build a nested generated dataclass instance |
|  | build_legacy(dic, name) | Build using the default DataFrame/Series dispatch types |
|  | dispatch_modules | Top-level module names whose objects join dispatch |
|  | instance.to_dict() | Unwrap generated objects; keep pandas values by reference |
| utils | dict_to_dataclass(dic, name) | Alias of DictBundle.build_legacy |

## Decorators

| Owner | Signature or property | Description |
|---|---|---|
| utils | doc_inherit(source_func) | Copy source_func.__doc__ onto the target |
|  | timing_decorator(schema, table, show_time) | Print execution time when show_time is True |
|  | lru_cache(maxsize) | Bounded FIFO-style cache keyed by receiver, args and kwargs |

## Calendar

| Owner | Signature or property | Description |
|---|---|---|
| calendar | calendar(start, bias, daily_bias, name, baktable) | Build day calendars from a start date and time offsets |
|  | calendar_days | Daily date Series with bias and optional daily_bias applied |
|  | trade_days | JoinQuant trade days, falling back to a backup table |
|  | units(start, end, window, day_set) | Select a bounded day slice |

## Behavior

- `filter_class_attrs()` reads only `class_object.__dict__`; dunder names are
  excluded. `filter_parents_class_attrs()` walks MRO in reverse and skips
  `object`, so derived values override base values.
- `merge_dicts()` works on the union of top-level keys. It does not recurse into
  nested dictionaries; all-None values for a key result in None.
- `flatten_list()` recursively flattens nested `list` objects. Other container
  types are kept as elements.
- `DictBundle.build()` validates every field name as a Python identifier that is
  not a keyword, recursively turns nested dicts into nested generated objects and
  caches generated classes by name, field signature and pandas types. Instances
  support field-wise dispatch for direct pandas/Series fields and types whose
  top-level module is in `dispatch_modules`. Field names win over dispatched
  names. Nested generated objects are not dispatched from the outer object;
  access them directly. A dispatched attribute with a missing name raises
  AttributeError. If no matching attribute is callable, a new instance is
  returned; if at least one is callable, a callable mapper is returned. The
  receiver is unchanged. Generated instances are not picklable.
- `build_legacy()` uses default `(pd.DataFrame, pd.Series)` dispatch types;
  `dict_to_dataclass` is an alias of this method. `to_dict()` unwraps generated
  objects and nested containers but keeps pandas values by reference.
- `doc_inherit()` overwrites the target function's existing docstring with the
  source docstring. `timing_decorator()` prints timings at or above 0.01 ms,
  using milliseconds below 0.1 s and seconds at or above 0.1 s. `lru_cache()` is
  FIFO by insertion: hits do not refresh order, and the oldest inserted entry is
  evicted when full. The receiver (first argument) is part of the key.
  Arguments and keyword values must be hashable; `maxsize` is expected to be
  positive.
- `calendar` uses `bias` to shorten the end date and adds `daily_bias` to the
  resulting dates. `trade_days` first tries JoinQuant using
  `login_info('account').joinquant`; any exception falls back to reading the
  backup table and removing the configured data time bias. `units()` requires
  exactly one of `start`, `end` and `window` to be None and returns an inclusive
  slice of `trade_days` or `calendar_days`.
- The module contains no Numba kernels.

---

# API: 工具函数集 (utils)

## 基础辅助函数

| Owner | Signature or property | Description |
|---|---|---|
| utils | filter_class_attrs(class_object) | 返回排除双下划线名称的类直接属性 |
|  | filter_parents_class_attrs(class_object) | 沿 MRO 合并属性; 派生类值优先 |
|  | merge_dicts(*dicts) | 单层字典合并; 后出现的非 None 值优先 |
|  | flatten_list(lst) | 递归展平嵌套列表 |
| DictBundle | build(dic, name, pandas_types) | 构建嵌套生成 dataclass 实例 |
|  | build_legacy(dic, name) | 用默认 DataFrame/Series 分发类型构建 |
|  | dispatch_modules | 参与分发的顶层模块名 |
|  | instance.to_dict() | 展开生成对象; pandas 值按引用保留 |
| utils | dict_to_dataclass(dic, name) | DictBundle.build_legacy 的别名 |

## 装饰器

| Owner | Signature or property | Description |
|---|---|---|
| utils | doc_inherit(source_func) | 将 source_func.__doc__ 复制到目标函数 |
|  | timing_decorator(schema, table, show_time) | show_time 为 True 时打印耗时 |
|  | lru_cache(maxsize) | 以接收者, 参数和关键字为键的有界 FIFO 缓存 |

## 日历

| Owner | Signature or property | Description |
|---|---|---|
| calendar | calendar(start, bias, daily_bias, name, baktable) | 由起始日期和时间偏移构建日期日历 |
|  | calendar_days | 应用 bias 及可选 daily_bias 的自然日 Series |
|  | trade_days | 聚宽交易日; 异常时回退到备份表 |
|  | units(start, end, window, day_set) | 选出一段有界日期切片 |

## 行为说明

- `filter_class_attrs()` 只读取 `class_object.__dict__`, 排除双下划线名称.
  `filter_parents_class_attrs()` 反向遍历 MRO 并跳过 `object`, 因此派生类值
  覆盖基类值.
- `merge_dicts()` 合并顶层键的并集, 不递归合并嵌套字典; 某键全为 None 时结果
  为 None.
- `flatten_list()` 递归展平嵌套 `list`; 其他容器类型保留为元素.
- `DictBundle.build()` 校验每个字段名是合法 Python 标识符且不是关键字, 递归把
  嵌套字典转换为嵌套生成对象, 并按名称, 字段签名和 pandas 类型缓存生成类.
  实例向直接 pandas/Series 字段或顶层模块位于 `dispatch_modules` 的对象分发.
  字段名优先于分发名称. 外层不会分发嵌套生成对象; 应直接访问嵌套对象. 分发名
  在任一目标字段缺失时抛出 AttributeError. 没有可调用属性时返回新实例; 至少
  一个可调用时返回调用映射函数. 原实例保持不变. 生成实例不能 pickle.
- `build_legacy()` 使用默认 `(pd.DataFrame, pd.Series)` 分发类型;
  `dict_to_dataclass` 是该方法的别名. `to_dict()` 展开生成对象与嵌套容器, 但
  pandas 值按引用保留.
- `doc_inherit()` 用源文档覆盖目标函数已有文档. `timing_decorator()` 在耗时
  至少 0.01 ms 时打印; 小于 0.1 s 使用毫秒, 否则使用秒. `lru_cache()` 按插入
  顺序 FIFO: 命中不刷新顺序, 满时淘汰最早插入项. 接收者 (第一个参数) 属于
  缓存键. 参数和关键字值必须可哈希; `maxsize` 应为正整数.
- `calendar` 用 `bias` 缩短截止日期, 并把 `daily_bias` 加到结果日期.
  `trade_days` 先尝试用 `login_info('account').joinquant` 请求聚宽; 任意异常
  回退到备份表并扣除配置中的数据时间偏移. `units()` 要求 `start`, `end`,
  `window` 中恰好一个为 None, 返回 `trade_days` 或 `calendar_days` 的闭区间
  切片.
- 模块不包含 Numba 内核.
