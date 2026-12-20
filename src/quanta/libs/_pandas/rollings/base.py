# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 22:19:39 2026

@author: Porco Rosso
"""

import numpy as np
from typing import Optional, Callable, Any

__all__ = ['ts_argsort_unit', 'ts_rank_unit', 'ts_sort_unit']


def ts_rank_unit(
    array_obj: np.ndarray,
    cut: Any,
    pct: bool,
    func: Optional[Callable] = None,
    **kwargs: Any
) -> np.ndarray:
    """
    ===========================================================================
    Calculates the time-series rank of the last row for each column.

    Each column is ranked by counting values less than or equal to its last
    value. Ties and the last value itself are included. NaNs are excluded
    from the count. If the last value is NaN, the rank is 0 when the column
    has valid values; all-NaN columns return NaN.

    Parameters
    ----------
    array_obj : np.ndarray
        Two-dimensional time-series array with one column per series.
    cut : Any
        Unused compatibility parameter.
    pct : bool
        If True, divide the count by the number of non-NaN values; if False,
        return the count.
    func : Optional[Callable]
        Unused compatibility parameter. Default is None.
    **kwargs : Any
        Ignored; accepted for compatibility. Default is empty.

    Returns
    -------
    np.ndarray
        One rank per column.
    ---------------------------------------------------------------------------
    计算每列最后一行的时序排名.

    每列统计小于或等于最后一个值的元素个数, 并列值和当前值均计入.
    NaN 不计入分子或分母. 最后一个值为 NaN 且该列存在有效值时, 排名为 0;
    全 NaN 列返回 NaN.

    参数
    ----
    array_obj : np.ndarray
        二维时间序列数组, 每列对应一个序列.
    cut : Any
        未使用的兼容参数.
    pct : bool
        为 True 时用计数除以非 NaN 值个数; 为 False 时返回计数.
    func : Optional[Callable]
        未使用的兼容参数. 默认为 None.
    **kwargs : Any
        为兼容接口保留, 不使用. 默认为空.

    返回
    ----
    np.ndarray
        每列一个排名值.
    ---------------------------------------------------------------------------
    """
    x = (array_obj <= array_obj[-1]).sum(axis=0)
    nans = (~np.isnan(array_obj)).sum(axis=0)
    x = np.where(nans == 0, np.nan, x)
    if pct:
        x = x / nans
    return x


def ts_sort_unit(
    array_obj: np.ndarray,
    cut: int,
    pct: bool,
    func: Optional[Callable] = None,
    **kwargs: Any
) -> np.ndarray:
    """
    ===========================================================================
    Sorts each column of a time-series array and returns a sliced portion,
    optionally applying an aggregation function.

    Sorting is ascending. With a positive cut, masked values go to the end
    and the first cut values (the smallest values) are returned. With a
    negative cut, masked values go to the beginning and the last abs(cut)
    values (the largest values) are returned. If cut exceeds the number of
    valid values, masked entries may be included.

    Parameters
    ----------
    array_obj : np.ndarray
        The input time-series array.
    cut : int
        Number of values to select. Positive selects the smallest cut values;
        negative selects the largest abs(cut) values.
    pct : bool
        Unused compatibility parameter.
    func : Optional[Callable]
        Optional function applied to the selected values as
        func(x, axis=0, **kwargs).
    **kwargs : Any
        Keyword arguments passed to func.

    Returns
    -------
    np.ndarray
        Sorted and sliced values, or the result of func.
    ---------------------------------------------------------------------------
    对时间序列数组的每列排序并返回切片部分, 可选择应用聚合函数.

    排序为升序. cut 为正时掩码值放在末尾, 返回前 cut 个值 (最小值);
    cut 为负时掩码值放在开头, 返回最后 abs(cut) 个值 (最大值).
    cut 超过有效值个数时, 结果可能包含掩码值.

    参数
    ----
    array_obj : np.ndarray
        输入的时间序列数组.
    cut : int
        要选择的数值个数. 正数选择最小的 cut 个值;
        负数选择最大的 abs(cut) 个值.
    pct : bool
        未使用的兼容参数.
    func : Optional[Callable]
        应用于所选值的可选函数, 调用方式为 func(x, axis=0, **kwargs).
    **kwargs : Any
        传给 func 的关键字参数.

    返回
    ----
    np.ndarray
        排序并切片后的值, 或 func 的返回结果.
    ---------------------------------------------------------------------------
    """
    endwith = True if cut > 0 else False
    x = np.ma.sort(array_obj, axis=0, endwith=endwith)
    x = x[:cut] if endwith else x[cut:]
    x = func(x, axis=0, **kwargs) if func is not None else x
    return x


def ts_argsort_unit(
    array_obj: np.ndarray,
    cut: int,
    pct: bool,
    func: Optional[Callable] = None,
    **kwargs: Any
) -> np.ndarray:
    """
    ===========================================================================
    Returns ascending argsort indices for each column, optionally sliced and
    aggregated. Positive cut selects indices of the smallest cut values;
    negative cut selects indices of the largest abs(cut) values. Indices refer
    to positions along axis 0 of each column. Masked entries may be included
    when cut exceeds the number of valid values.

    Parameters
    ----------
    array_obj : np.ndarray
        The input time-series array.
    cut : int
        Number of indices to select. Positive selects the smallest values;
        negative selects the largest values.
    pct : bool
        Unused compatibility parameter.
    func : Optional[Callable]
        Optional function applied to the selected indices as
        func(x, axis=0, **kwargs).
    **kwargs : Any
        Keyword arguments passed to func.

    Returns
    -------
    np.ndarray
        Selected indices, or the result of func.
    ---------------------------------------------------------------------------
    返回每列的升序 argsort 索引, 可选择切片并应用聚合函数.
    cut 为正时选择最小值的索引; cut 为负时选择最大值的索引.
    索引是各列沿轴 0 的位置. cut 超过有效值个数时, 结果可能包含掩码项.

    参数
    ----
    array_obj : np.ndarray
        输入的时间序列数组.
    cut : int
        要选择的索引数. 正数选择最小值; 负数选择最大值.
    pct : bool
        未使用的兼容参数.
    func : Optional[Callable]
        应用于所选索引的可选函数, 调用方式为 func(x, axis=0, **kwargs).
    **kwargs : Any
        传给 func 的关键字参数.

    返回
    ----
    np.ndarray
        所选索引, 或 func 的返回结果.
    ---------------------------------------------------------------------------
    """
    endwith = True if cut > 0 else False
    x = np.ma.array(
        np.ma.argsort(array_obj, axis=0, endwith=endwith),
        mask=(np.sort(array_obj.mask, axis=0) if endwith else np.sort(array_obj.mask, axis=0)[::-1])
    )
    x = x[:cut] if endwith else x[cut:]
    x = func(x, axis=0, **kwargs) if func is not None else x
    return x
