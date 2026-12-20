# Summary: Utility Collections (utils)

`utils` collects reusable helpers for class attributes, dictionaries, lists,
dynamic dataclass bundles, decorators and date calendars.

Capability groups:
- Attribute filtering and dictionary/list helpers.
- `DictBundle`: build nested dataclass-like objects whose pandas fields accept
  field-wise pandas API dispatch.
- Decorators for docstring inheritance, timing and bounded class-method caching.
- Calendar helpers for daily and trade dates, with a local backup path.

Design points:
- `DictBundle` generated classes are cached by field signature and dispatch only
  to direct pandas-like fields; nested generated objects are accessed separately.
- The custom `lru_cache` evicts the earliest inserted entry and does not refresh
  order on hits; it is FIFO, not recency-based LRU.
- Calendar uses `functools.lru_cache` for its internal day builders, not the
  custom utility cache.
- The module contains no Numba kernels.

---

# 概要: 工具函数集 (utils)

`utils` 汇集类属性, 字典, 列表, 动态 dataclass 容器, 装饰器和日期日历等可复用
辅助工具.

能力分组:
- 类属性过滤及字典/列表辅助函数.
- `DictBundle`: 构建嵌套 dataclass 风格对象, 其 pandas 字段支持按字段分发的
  pandas API.
- 文档继承, 计时和有界类方法缓存装饰器.
- 自然日和交易日日历辅助工具, 含本地备份路径.

设计要点:
- `DictBundle` 按字段签名缓存生成类, 只向直接 pandas 类字段分发; 嵌套生成对象
  需要单独访问.
- 自定义 `lru_cache` 淘汰最早插入项, 命中不刷新顺序; 它是 FIFO 而非按最近
  访问淘汰的 LRU.
- 日历内部使用 `functools.lru_cache`, 不是自定义工具缓存.
- 模块不包含 Numba 内核.
