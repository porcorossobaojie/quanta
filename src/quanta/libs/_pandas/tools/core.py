# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 21:52:37 2026

@author: Porco Rosso
"""

import numpy as np
import pandas as pd
from typing import Union, List, Any
from numpy.lib.stride_tricks import as_strided

from quanta.libs.utils import flatten_list

__all__ = ['fillna', 'shift', 'log', 'halflife', 'array_roll']


def fillna(df_obj: pd.DataFrame, fill_list: List[Any]) -> pd.DataFrame:
    """
    ===========================================================================
    Aligns a DataFrame to target index labels. Each target label receives the
    latest source row whose index is <= that label. The result contains the
    sorted fill_list labels and preserves source NaNs. Labels before the first
    source label receive NaN. An empty fill_list returns an empty frame; if the
    source is empty or every target label is earlier than the first source
    label, all target rows are NaN.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Source DataFrame; its index is sorted before alignment.
    fill_list : List[Any]
        Target index labels. Result labels are sorted.

    Returns
    -------
    pd.DataFrame
        New DataFrame indexed by fill_list, with source columns unchanged.
        Missing values within a source row are not filled.
    ---------------------------------------------------------------------------
    将 DataFrame 对齐到目标索引标签. 每个目标标签取索引不大于它的最新源行.
    结果使用排序后的 fill_list 标签, 并保留源数据的 NaN. 首个源标签之前的目标行
    填入 NaN. fill_list 为空时返回空框架; 源数据为空或所有目标标签都早于首个
    源标签时, 所有目标行均为 NaN.

    参数
    ----
    df_obj : pd.DataFrame
        源 DataFrame; 对齐前会先排序索引.
    fill_list : List[Any]
        目标索引标签. 结果标签会排序.

    返回
    ----
    pd.DataFrame
        以 fill_list 为索引的新 DataFrame, 列与源数据相同.
        源行内部的缺失值不做填充.
    ---------------------------------------------------------------------------
    """
    df_obj = df_obj.sort_index()
    index = sorted(fill_list)
    if index and len(df_obj) and index[-1] >= df_obj.index[0]:
        new_idx = sorted(set(df_obj.index) | set(index))
        pos = {v: i for i, v in enumerate(new_idx)}          # O(1) lookup
        position = [pos[i] for i in df_obj.index] + [len(new_idx)]
        repeats = np.diff(position)                          # rows to repeat per old row
        arr = np.repeat(df_obj.values, repeats, axis=0)
        lst = pd.DataFrame(arr, columns=df_obj.columns,
                           index=new_idx[position[0]:]).reindex(index)
    else:
        lst = pd.DataFrame(np.nan, index=index, columns=df_obj.columns)

    lst.index.name = getattr(fill_list, 'name', df_obj.index.name)
    return lst


def shift(
    df_obj: pd.DataFrame,
    n: int
) -> pd.DataFrame:
    """
    ===========================================================================
    Iteratively shifts down columns whose last row is NaN, one row per step,
    up to n shifts. After each step only columns still ending in NaN continue.
    The input DataFrame is modified in place and returned.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The DataFrame to modify.
    n : int
        Maximum number of one-row downward shifts per column. Non-positive
        values perform no shifts.

    Returns
    -------
    pd.DataFrame
        The same DataFrame object, modified in place.

    Notes
    -----
    Core shift() requires n; DataFrame.tools.shift() defaults n to 1.
    ---------------------------------------------------------------------------
    迭代地将末行为 NaN 的列向下移动, 每次移动一行, 最多移动 n 次.
    每步之后仅末行仍为 NaN 的列继续移动. 输入 DataFrame 会被原地修改并返回.

    参数
    ----
    df_obj : pd.DataFrame
        要修改的 DataFrame.
    n : int
        每列最多执行的一行向下移动次数. 非正值不执行移动.

    返回
    ----
    pd.DataFrame
        原地修改后的同一 DataFrame 对象.

    说明
    ----
    核心函数 shift() 必须传入 n; DataFrame.tools.shift() 的 n 默认为 1.
    ---------------------------------------------------------------------------
    """
    bools = df_obj.iloc[-1].isnull()

    while n > 0 and bools.any():
        n -= 1
        df_obj.loc[:, bools] = df_obj.loc[:, bools].shift()
        bools = df_obj.iloc[-1].isnull()

    return df_obj


def log(
    df_obj: pd.DataFrame,
    bias_adj: Union[int, float] = 1,
    abs_adj: bool = True
) -> pd.DataFrame:
    """
    ===========================================================================
    Applies a sign-preserved or standard logarithmic transformation.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input DataFrame; the Series accessor passes a Series to this function.
    bias_adj : Union[int, float]
        Bias for the logarithm. With abs_adj=True it is applied as
        sign(x) * bias_adj inside the absolute value; with False it is added
        directly. Default is 1.
    abs_adj : bool
        If True, computes sign(x) * log(abs(x + sign(x) * bias_adj)), with zero
        sign treated as +1. If False, computes log(bias_adj + x). Default is True.

    Returns
    -------
    pd.DataFrame
        Transformed values preserving the input shape. A Series input returns
        a Series.

    Notes
    -----
    With abs_adj=True, zero maps to log(abs(bias_adj)); bias_adj=1 maps it to 0.
    ---------------------------------------------------------------------------
    应用符号保留或标准的对数变换.

    参数
    ----
    df_obj : pd.DataFrame
        输入 DataFrame; Series 访问器会将 Series 传给本函数.
    bias_adj : Union[int, float]
        对数偏置. abs_adj=True 时按 sign(x) * bias_adj 加入绝对值内部;
        为 False 时直接相加. 默认为 1.
    abs_adj : bool
        为 True 时计算 sign(x) * log(abs(x + sign(x) * bias_adj)), 零值的符号
        按 +1 处理. 为 False 时计算 log(bias_adj + x). 默认为 True.

    返回
    ----
    pd.DataFrame
        保持输入形状的变换结果. 输入为 Series 时返回 Series.

    说明
    ----
    abs_adj=True 时零值映射为 log(abs(bias_adj)); bias_adj=1 时映射为 0.
    ---------------------------------------------------------------------------
    """
    if abs_adj:
        sign = np.sign(df_obj).replace(0, 1)
        x = sign * np.log((df_obj + sign * bias_adj).abs())
    else:
        x = np.log(bias_adj + df_obj)

    return x


def halflife(
    window: int,
    halflife: Union[int]
) -> np.ndarray:
    """
    ===========================================================================
    Generates normalized exponential decay weights for a rolling window.

    The returned float32 array is ordered from oldest to newest. An element
    with lag k from the newest position has unnormalized weight
    0.5 ** (k / halflife); weights are divided by their sum.

    Parameters
    ----------
    window : int
        Number of weights to generate.
    halflife : Union[int, float]
        Lag at which the unnormalized weight halves. Must be positive.

    Returns
    -------
    np.ndarray
        A 1D float32 array of length window, ordered oldest to newest and
        normalized to sum to 1.
    ---------------------------------------------------------------------------
    生成滚动窗口使用的归一化指数衰减权重.

    返回的 float32 数组从最旧位置排到最新位置. 距离最新位置滞后 k 的元素,
    未归一化权重为 0.5 ** (k / halflife); 所有元素随后除以总和.

    参数
    ----
    window : int
        要生成的权重个数.
    halflife : Union[int, float]
        未归一化权重减半的位置间隔. 必须为正数.

    返回
    ----
    np.ndarray
        长度为 window 的一维 float32 数组, 从最旧到最新排列, 总和归一化为 1.
    ---------------------------------------------------------------------------
    """
    w = 0.5 ** (np.arange(window)[::-1] / halflife).astype('float32')
    w = w / w.sum()
    return w


def array_roll(
    array_2D: np.ndarray,
    periods: int
) -> np.ndarray:
    """
    ===========================================================================
    Creates a sliding-window view along axis 0 using stride tricks.

    Parameters
    ----------
    array_2D : np.ndarray
        Input 2D array.
    periods : int
        Number of rows in each window; requires 1 <= periods <=
        array_2D.shape[0].

    Returns
    -------
    np.ndarray
        A view with shape (n_rows - periods + 1, periods, n_columns). Window t
        contains rows t through t + periods - 1.
    ---------------------------------------------------------------------------
    使用步长技巧沿轴 0 创建滑动窗口视图.

    参数
    ----
    array_2D : np.ndarray
        输入的二维数组.
    periods : int
        每个窗口包含的行数; 要求 1 <= periods <= array_2D.shape[0].

    返回
    ----
    np.ndarray
        形状为 (行数 - periods + 1, periods, 列数) 的视图. 第 t 个窗口包含
        第 t 行至第 t + periods - 1 行.
    ---------------------------------------------------------------------------
    """
    axis = 0

    new_shape = list(array_2D.shape)
    new_shape[axis] = [periods, new_shape[axis] - periods + 1, ]
    new_shape = tuple(flatten_list(new_shape))

    new_strides = list(array_2D.strides)
    new_strides[axis] = [array_2D.strides[axis], array_2D.strides[axis]]
    new_strides = tuple(flatten_list(new_strides))

    window = as_strided(array_2D, shape=new_shape, strides=new_strides)
    window = window.transpose(1, 0, 2)
    return window
