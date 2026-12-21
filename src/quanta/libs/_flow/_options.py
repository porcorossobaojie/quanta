# -*- coding: utf-8 -*-
"""Experiment-scoped defaults for flow backtesting helpers | 回测辅助函数的实验级默认参数"""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from typing import Any, Dict


_recommend_values: Dict[str, Any] = {
    'test.shift': 1,
    'test.cost': 0.00075,
    'test.limit': 0.01,
    'chain.cash': 10000,
    'chain.trade_cost': True,
}
_current_values: Dict[str, Any] = {}


class _Unset:
    """Sentinel for an omitted argument | 未传参数的哨兵值"""

    def __repr__(self) -> str:
        """Return the sentinel representation | 返回哨兵表示"""
        return '<unset>'


unset = _Unset()


def __validate_option__(key: str, value: Any) -> None:
    """Validate one runtime option | 校验单个运行时选项"""
    if key == 'test.shift':
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("option 'test.shift' must be an integer")
        return
    if key == 'chain.trade_cost':
        if not isinstance(value, bool):
            raise TypeError("option 'chain.trade_cost' must be a boolean")
        return
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"option '{key}' must be a real number")
    if not isfinite(float(value)):
        raise ValueError(f"option '{key}' must be finite")
    if key == 'test.limit':
        if not 0 < value <= 1:
            raise ValueError("option 'test.limit' must be in (0, 1]")
    elif value < 0:
        raise ValueError(f"option '{key}' must be nonnegative")


def set_options(values: Mapping[str, Any]) -> None:
    """Replace overrides; omitted keys use defaults | 替换覆盖项, 省略项恢复默认"""
    if not isinstance(values, Mapping):
        raise TypeError('options must be a mapping')
    selected = dict(values)
    unknown = set(selected) - set(_recommend_values)
    if unknown:
        keys = ', '.join(repr(key) for key in unknown)
        raise ValueError(f'unknown option(s): {keys}')
    for key, value in selected.items():
        __validate_option__(key, value)
    global _current_values
    _current_values = selected


def get_options() -> Dict[str, Any]:
    """Return effective options including overrides | 返回含覆盖项的有效参数"""
    return {**_recommend_values, **_current_values}


def get_recommend_options() -> Dict[str, Any]:
    """Return the initialization defaults | 返回初始化默认参数"""
    return dict(_recommend_values)


def get_option(key: str) -> Any:
    """Return one effective option | 返回单个有效选项"""
    return _current_values.get(key, _recommend_values[key])
