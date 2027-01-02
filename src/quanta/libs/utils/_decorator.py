# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 14:01:26 2026

@author: Porco Rosso
"""

from typing import Optional, Any, Callable
from functools import wraps
from inspect import Parameter, signature
import time

from quanta.libs.utils import _options

__all__ = ['timing_decorator', 'doc_inherit', 'lru_cache', 'defaults']


def defaults(*paths: str, **refs: str) -> Callable:
    """
    ===========================================================================
    Bind option keys once and read their values at call time.

    Parameters
    ----------
    *paths : str
        Groups such as 'gen'. Match optional arguments by name.
    **refs : str
        Map argument names to dotted keys. Ambiguous bindings fail.

    Returns
    -------
    Callable
        A decorator that fills only omitted arguments. Explicit positional
        and keyword arguments take precedence, including None.
    ---------------------------------------------------------------------------
    装饰时绑定参数键, 调用时读取当前值.

    参数
    --
    *paths : str
        按形参名匹配可选参数的配置组, 例如 'gen'.
    **refs : str
        将形参名映射到点号键. 同一形参不能绑定多个来源.

    返回
    --
    Callable
        仅填充省略参数的装饰器. 显式位置参数和关键字参数优先, 包括 None.
    ---------------------------------------------------------------------------
    """
    def decorate(func: Callable) -> Callable:
        """Resolve bindings | 解析形参与配置键的对应关系."""
        params = signature(func).parameters
        groups = _options._state.groups
        bindings = []
        for path in paths:
            if path not in groups:
                raise KeyError(f'unknown option group: {path}')
        for name in refs:
            param = params.get(name)
            if param is None or param.default is Parameter.empty or param.kind == Parameter.POSITIONAL_ONLY:
                raise ValueError(f'not an optional keyword parameter: {name}')
        for pos, (name, param) in enumerate(params.items()):
            if param.default is Parameter.empty or param.kind not in (
                Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY
            ):
                continue
            keys = [groups[path][name] for path in paths if name in groups[path]]
            if name in refs:
                key = refs[name]
                if key not in _options._state.rules:
                    raise KeyError(key)
                keys.append(key)
            if len(keys) > 1:
                raise ValueError(f'{func.__qualname__}: ambiguous option {name}: {keys}')
            if keys:
                index = pos if param.kind == Parameter.POSITIONAL_OR_KEYWORD else None
                bindings.append((name, index, keys[0]))

        @wraps(func)
        def call(*args: Any, **kwargs: Any) -> Any:
            """Fill omitted arguments | 填充调用方省略的参数."""
            current = _options._state.current
            for name, index, key in bindings:
                if index is not None and index < len(args):
                    continue
                if name not in kwargs:
                    kwargs[name] = current[key]
            return func(*args, **kwargs)
        return call
    return decorate


def doc_inherit(source_func: Any) -> Callable:
    """
    ===========================================================================
    Copies source_func.__doc__ onto the target function, replacing any
    existing target docstring.

    Parameters
    ----------
    source_func : Any
        The function from which to inherit the docstring.

    Returns
    -------
    Callable
        The decorated method with the inherited docstring.
    ---------------------------------------------------------------------------
    将 source_func.__doc__ 复制到目标函数, 覆盖目标原有文档字符串.

    参数
    ----
    source_func : Any
        从中继承文档字符串的函数.

    返回
    ----
    Callable
        具有继承文档字符串的装饰方法.
    ---------------------------------------------------------------------------
    """
    def decorator(target_func: Callable) -> Callable:
        """Copies the source docstring to the target | 将源文档字符串复制到目标"""
        target_func.__doc__ = source_func.__doc__
        return target_func
    return decorator

def timing_decorator(
    schema: Optional[str] = None,
    table: Optional[str] = None,
    show_time: bool = False,
) -> Callable:
    """
    ===========================================================================
    Creates a decorator that prints elapsed execution time to stdout when
    show_time is True. Runs below 0.01 ms are omitted; runs of at least
    0.1 s use seconds, otherwise milliseconds.

    Parameters
    ----------
    schema : str, optional
        The database schema name, by default None.
    table : str, optional
        The table name, by default None.
    show_time : bool, optional
        Whether to display the execution time, by default False.

    Returns
    -------
    Callable
        The decorated function with timing logic.
    ---------------------------------------------------------------------------
    返回装饰器, 在 show_time 为 True 时向标准输出打印执行时间.
    低于 0.01 ms 不打印; 达到 0.1 s 使用秒, 否则使用毫秒.

    参数
    ----
    schema : str, optional
        数据库模式名称, 默认为 None.
    table : str, optional
        表名, 默认为 None.
    show_time : bool, optional
        是否显示执行时间, 默认为 False.

    返回
    ----
    Callable
        带有计时逻辑的装饰函数.
    ---------------------------------------------------------------------------
    """
    def decorator(func: Callable) -> Callable:
        """Wraps the function with timing logic | 用计时逻辑包装函数"""
        @wraps(func)
        def wrapper(
            *args: Any,
            **kwargs: Any
        ) -> Any:
            """Executes the wrapped function, optionally timing it | 执行包装函数, 可选计时"""
            if show_time:
                start_time = time.time()
                result = func(*args, **kwargs)
                end_time = time.time()
                execution_time = end_time - start_time

                if execution_time >= 0.1:
                    unit = 's'
                    print(
                        f"Data Source <{schema}.{table}> executed in {execution_time:.3f}{unit}"
                    )
                elif execution_time * 1e3 >= 0.01:
                    execution_time = execution_time * 1e3
                    unit = 'ms'
                    print(
                        f"Data Source <{schema}.{table}> executed in {execution_time:.3f}{unit}"
                    )
                return result
            else:
                return func(*args, **kwargs)
        return wrapper
    return decorator

def lru_cache(maxsize: int = 4) -> Callable:
    """
    ===========================================================================
    Caches classmethod results by class, positional and keyword arguments.
    Evicts the oldest inserted entry when full; cache hits do not refresh
    entry order. This is not a recency-based LRU policy.

    Parameters
    ----------
    maxsize : int
        Maximum number of entries per decorated method. Default is 4.

    Returns
    -------
    Callable
        A decorator that wraps a classmethod implementation.

    Notes
    -----
    Keys include cls, positional arguments and sorted keyword items, so
    arguments must be hashable. Use a positive maxsize.

    ---------------------------------------------------------------------------
    按类, 位置参数及关键字参数缓存类方法结果. 缓存满时淘汰最早插入的条目,
    命中不会刷新条目顺序. 此实现并非按最近访问淘汰的 LRU 策略.

    参数
    ----
    maxsize : int
        每个被装饰方法最多保留的条目数. 默认为 4.

    返回
    ----
    Callable
        包装类方法实现的装饰器.

    说明
    ----
    键包含 cls, 位置参数及排序后的关键字项, 因此这些参数必须可哈希.
    maxsize 应为正整数.
    ---------------------------------------------------------------------------
    """
    def decorator(func: Callable) -> Callable:
        """Wraps a function with a bounded cache | 用有界缓存包装函数"""
        # One cache per decorated method; key: (cls, args, kwargs).
        # 每个被装饰方法各有缓存; 键为 (类, 位置参数, 关键字参数).
        _cache = {}
        
        @wraps(func)
        def wrapper(cls: Any, *args: Any, **kwargs: Any) -> Any:
            """Returns the cached result, computing if absent | 返回缓存结果, 缺失时计算"""
            # Include cls so different classes use different keys. | 将 cls 纳入键以区分不同类.
            key = (cls, args, tuple(sorted(kwargs.items())))
            
            if key not in _cache:
                # Evict the oldest inserted entry; hits do not refresh order.
                # 淘汰最早插入的条目, 命中不刷新顺序.
                if len(_cache) >= maxsize:
                    _cache.pop(next(iter(_cache)))
                
                # Compute and store on a miss. | 未命中时计算并保存.
                _cache[key] = func(cls, *args, **kwargs)
                
            return _cache[key]
        return wrapper
    return decorator
