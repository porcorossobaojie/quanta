# Utility Collections

Summary
-------
    `utils` provides reusable helpers for attribute filtering, dictionary
    merging, list flattening and nested pandas-aware dataclass containers.
    It also supplies docstring, timing and classmethod cache decorators,
    plus a calendar helper for daily and trading date series.

    `DictBundle` dispatches pandas attribute access across selected fields;
    dictionary merging is one level only, and the custom cache evicts the
    oldest inserted entry rather than tracking recent access.

Module Structure
----------------

```text
utils/
├── __init__.py             # Export helpers, decorators and calendar
├── _base.py                # Attribute filters, dict helpers and DictBundle
├── _decorator.py           # Documentation inheritance, timing and bounded cache
└── _calendar/              # Date series
    ├── __init__.py         # Export main as calendar
    └── main.py             # Calendar days, trade days and units
```

Public API
----------

```text
# _base.py
utils         filter_class_attrs(class_object)               Read direct class entries; exclude dunder names
              filter_parents_class_attrs(class_object)       Merge MRO entries; derived values win
              merge_dicts(*dicts)                            Last non-None value wins; all None gives None
              flatten_list(lst)                              Recursively flatten nested lists
DictBundle    build(dic, name, pandas_types)                 Build a nested dynamic dataclass instance
              build_legacy(dic, name)                        Build with default pandas dispatch types
              dispatch_modules                               Top-level packages included in dispatch
              instance.to_dict()                             Unwrap generated objects; keep pandas by reference
utils         dict_to_dataclass(dic, name)                   Temporary alias of build_legacy

# _decorator.py
utils         doc_inherit(source_func)                       Copy source.__doc__ over the target
              timing_decorator(schema, table, show_time)     Print timing when show_time is True
              lru_cache(maxsize)                             Bounded cache; evicts the earliest inserted entry

# _calendar/main.py
calendar      calendar(start, bias, daily_bias, name,        Calendar days, trade days and bounded date slices
                  baktable)
              calendar_days                                  Daily date series with the bias applied
              trade_days                                     JoinQuant trade days; fallback to a backup table
              units(start, end, window, day_set)             Slice days; exactly one selector must be None
```

---

# 工具函数集 (utils)

概要
----
    `utils` 提供属性过滤, 字典合并, 列表展平及可分发 pandas 调用的嵌套
    dataclass 容器. 模块还包含文档继承, 计时和类方法缓存装饰器,
    以及生成自然日和交易日序列的日历工具.

    `DictBundle` 将 pandas 属性访问分发到选定字段; 字典合并仅一层;
    自定义缓存淘汰最早插入的条目, 不按最近访问更新顺序.

模块结构
--------

```text
utils/
├── __init__.py             # 导出辅助函数, 装饰器及日历
├── _base.py                # 属性过滤, 字典辅助函数及 DictBundle
├── _decorator.py           # 文档继承, 计时及有界缓存
└── _calendar/              # 日期序列
    ├── __init__.py         # 将 main 导出为 calendar
    └── main.py             # 自然日, 交易日及区间选择
```

公开接口
--------

```text
# _base.py
utils         filter_class_attrs(class_object)               读取类的直接条目, 排除双下划线名称
              filter_parents_class_attrs(class_object)       合并 MRO 条目, 派生类值优先
              merge_dicts(*dicts)                            后出现的非 None 值优先; 全为 None 时结果为 None
              flatten_list(lst)                              递归展平嵌套列表
DictBundle    build(dic, name, pandas_types)                 构建嵌套动态 dataclass 实例
              build_legacy(dic, name)                        用默认 pandas 分发类型构建
              dispatch_modules                               参与分发的顶层包名
              instance.to_dict()                             展开生成对象; pandas 值按引用保留
utils         dict_to_dataclass(dic, name)                   build_legacy 的临时别名

# _decorator.py
utils         doc_inherit(source_func)                       用源文档覆盖目标文档
              timing_decorator(schema, table, show_time)     show_time 为 True 时打印耗时
              lru_cache(maxsize)                             有界缓存; 淘汰最早插入项, 不按最近访问淘汰

# _calendar/main.py
calendar      calendar(start, bias, daily_bias, name,        自然日, 交易日及有界日期切片
                  baktable)
              calendar_days                                  应用偏置的每日日期序列
              trade_days                                     聚宽交易日; 请求失败时回退至备份表
              units(start, end, window, day_set)             选取日期; start, end, window 恰好一个为 None
```
