# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 15:58:12 2026

@author: Porco Rosso
"""

import numpy as np
import pandas as pd

from scipy.signal import savgol_filter, find_peaks
from .group import group
from .portfolio import portfolio, group_return
from typing import Optional, List, Union
from ..tools.core import fillna as fillna_func

__all__ = ['group', 'weight', 'portfolio', 'group_return', 'cut', 'roll_weight', 'd_cut', 'peaks']

def weight(df: pd.DataFrame, w_df: Optional[pd.DataFrame] = None,
           fillna: bool = True, pct: bool = True) -> pd.DataFrame:
    """
    ===========================================================================
    Applies weights to a DataFrame, supporting forward-filling and
    normalization.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to be weighted.
    w_df : Optional[pd.DataFrame]
        The DataFrame of weights. Default is None.
    fillna : bool
        Whether to forward-fill weights to match the index of df.
        Default is True.
    pct : bool
        If True, normalizes weights to sum to 1 across columns.
        Default is True.

    Returns
    -------
    pd.DataFrame
        The weighted DataFrame.
    ---------------------------------------------------------------------------
    将权重应用于 DataFrame, 支持前向填充和归一化.

    参数
    ----
    df : pd.DataFrame
        要加权的 DataFrame.
    w_df : Optional[pd.DataFrame]
        权重 DataFrame. 默认为 None.
    fillna : bool
        是否前向填充权重以匹配 df 的索引. 默认为 True.
    pct : bool
        如果为 True, 则将权重归一化为行总和为 1. 默认为 True.

    返回
    ----
    pd.DataFrame
        加权后的 DataFrame.
    ---------------------------------------------------------------------------
    """
    if w_df is not None:
        if fillna:
            w_df = fillna_func(w_df, df.index)
        w_df = w_df.reindex_like(df)
        v = np.where(df.notnull().values, w_df.values, np.nan)   # float64 mask (orig used pd.NA -> object)
        if pct:
            with np.errstate(divide='ignore', invalid='ignore'):
                v = v / np.nansum(v, axis=1, keepdims=True)
        return df * v
    else:
        if pct:
            return df.div(df.notnull().sum(axis=1), axis=0)
        else:
            return df


def cut(
    df_obj: pd.DataFrame,
    left: Union[int, float],
    right: Union[int, float],
    rng_left: Union[int, float],
    rng_right: Union[int, float],
    pct: bool = True,
    ascending: bool = False
) -> pd.DataFrame:
    """
    ===========================================================================
    Selects a slice of a DataFrame based on rank with a hysteresis
    mechanism to reduce turnover.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The input DataFrame (e.g., factor values).
    left : Union[int, float]
        The lower bound of the target rank range.
    right : Union[int, float]
        The upper bound of the target rank range.
    rng_left : Union[int, float]
        The buffer range on the left for hysteresis.
    rng_right : Union[int, float]
        The buffer range on the right for hysteresis.
    pct : bool
        Whether ranks are calculated as percentages. Default is True.
    ascending : bool
        The sort order for ranking. Default is False.

    Returns
    -------
    pd.DataFrame
        A boolean DataFrame indicating selected assets.
    ---------------------------------------------------------------------------
    基于带有迟滞机制的排名选择 DataFrame 的切片, 以减少换手率.

    参数
    ----
    df_obj : pd.DataFrame
        输入 DataFrame (例如因子值).
    left : Union[int, float]
        目标排名范围的下界.
    right : Union[int, float]
        目标排名范围的上界.
    rng_left : Union[int, float]
        左侧迟滞缓冲范围.
    rng_right : Union[int, float]
        右侧迟滞缓冲范围.
    pct : bool
        排名是否以百分比计算. 默认为 True.
    ascending : bool
        排名的排序顺序. 默认为 False.

    返回
    ----
    pd.DataFrame
        指示所选资产的布尔值 DataFrame.
    ---------------------------------------------------------------------------
    """
    role = right - left
    lst = []
    rank = df_obj.rank(axis=1, pct=pct, ascending=ascending)
    j = rank.iloc[0]
    j = (j >= left) & (j <= right)
    lst.append(j.values)
    for i, j in rank.iloc[1:].iterrows():
        hold = (j >= left - rng_left) & (j <= right + rng_right) & lst[-1]
        lens = int(role * j.notnull().sum()) if pct else role
        updates = lens - hold.sum()
        if updates > 0:
            j = j[(~hold) & (j >= left)].sort_values().head(updates)
            hold[j.index] = True
        elif updates < 0:
            hold[~hold.index.isin(j[hold].sort_values().head(lens).index)] = False
        lst.append(hold.values)
    lst = pd.DataFrame(np.vstack(lst), index=df_obj.index, columns=df_obj.columns)
    return lst

def d_cut(
    df_obj: pd.DataFrame,
    count: Union[int, List[int]],
    max_count: Union[int, List[int]],
    delay: int
) -> pd.DataFrame:
    """
    ===========================================================================
    Dynamic top-N selection with a mandatory holding period and buffer zone
    to reduce turnover.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The input factor DataFrame.
    count : Union[int, List[int]]
        The maximum number of picks, either constant or per-period.
    max_count : Union[int, List[int]]
        The buffer count allowed beyond count, either constant or per-period.
    delay : int
        The minimum holding periods for newly selected assets.

    Returns
    -------
    pd.DataFrame
        DataFrame with ranks for selected assets and 0 otherwise.
    ---------------------------------------------------------------------------
    带强制持有期和缓冲区的动态 Top-N 选择, 以降低换手率.

    参数
    ----
    df_obj : pd.DataFrame
        输入的因子 DataFrame.
    count : Union[int, List[int]]
        最大选择数量, 可为常量或按周期变化的列表.
    max_count : Union[int, List[int]]
        count 之上允许的缓冲区数量, 可为常量或按周期变化的列表.
    delay : int
        新入选资产的最小持有周期数.

    返回
    ----
    pd.DataFrame
        选中资产返回排名值, 其余为 0 的 DataFrame.
    ---------------------------------------------------------------------------
    """
    val = df_obj.values.copy()
    result = np.zeros_like(val)
    mask = ~np.isnan(val[0])
    masked_val = val[0][mask]
    ranks = (-masked_val).argsort().argsort() + 1
    result[0, mask] = np.where(ranks <= count if isinstance(count, int) else count[0], ranks, 0)
    for i in range(1, val.shape[0]):
        arr = val[i]
        hold = result[i-1]
        must_hold = (result[:i][-delay:] > 0).sum(axis=0)
        must_hold = (must_hold >=1) & (must_hold < delay)
        mask = ~np.isnan(arr)
        rank = (-arr[mask]).argsort().argsort() + 1        
        result[i, mask] = np.where(
            (
                must_hold[mask] |
                (rank <= (count if isinstance(count, int) else count[i]) + (max_count if isinstance(max_count, int) else max_count[i]))
            ),
            hold[mask],
            0
        )
        change_count = (count if isinstance(count, int) else count[i]) - (result[i] > 0).sum()
        if change_count > 0:
            mask2 = (~np.isnan(arr)) & (result[i] <= 0)
            rank2 = (-arr[mask2]).argsort().argsort() + 1        
            result[i, mask2] = np.where(
                (rank2 <= change_count),
                rank2,
                result[i, mask2]
            )
        result[i, mask] = np.where(result[i, mask] > 0, rank, 0)
    result = pd.DataFrame(result, index=df_obj.index, columns=df_obj.columns)        
    return result    

def roll_weight(
    df_obj: pd.DataFrame,
    weight_array: Union[List, np.ndarray, pd.Series],
    fillna: bool = 0
) -> pd.DataFrame:
    """
    ===========================================================================
    Calculates a rolling weighted average of a DataFrame using a specified
    weight array.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The input DataFrame.
    weight_array : Union[List, np.ndarray, pd.Series]
        The array of weights to be applied to the rolling window.
    fillna : Union[int, float]
        The value used to fill NaN cells before weighting. Default is 0.

    Returns
    -------
    pd.DataFrame
        The rolling weighted average DataFrame.
    ---------------------------------------------------------------------------
    使用指定的权重数组计算 DataFrame 的滚动加权平均值.

    参数
    ----
    df_obj : pd.DataFrame
        输入 DataFrame.
    weight_array : Union[List, np.ndarray, pd.Series]
        要应用于滚动窗口的权重数组.
    fillna : Union[int, float]
        加权前用于填充 NaN 单元格的值. 默认为 0.

    返回
    ----
    pd.DataFrame
        滚动加权平均后的 DataFrame.
    ---------------------------------------------------------------------------
    """
    window = len(weight_array)
    weight_array = np.array(weight_array)
    w_adj = df_obj.notnull().astype(int)
    x = df_obj.fillna(fillna) if fillna is not None else df_obj
    
    up = np.einsum("ijk, j -> ik", pd.tools.array_roll(x.values, window), weight_array)
    down = np.einsum("ijk, j -> ik", pd.tools.array_roll(w_adj.values, window), weight_array)
    x = pd.DataFrame(up / down, index=df_obj.index[window-1:], columns=df_obj.columns)
    x = x.reindex_like(df_obj)
    return x
    

def peaks(
    df_obj: pd.DataFrame,
    periods: int,
    top: Optional[float] = None,
    bottom: Optional[float] = None,
    median: Optional[float] = None,
    standard: bool = True,
    smooth: bool = True,
) -> pd.DataFrame:
    """
    ===========================================================================
    Mark prominent peaks and troughs in each column, optionally marking
    near-zero regions as neutral.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input time series, one series per column.
    periods : int
        Minimum peak separation and smoothing window length.
    top : Optional[float]
        Peak prominence threshold; None disables peak detection.
    bottom : Optional[float]
        Trough prominence threshold; None disables trough detection.
    median : Optional[float]
        Absolute-value threshold for neutral regions; None disables them.
    standard : bool
        Whether to standardize each column before detection. Default is True.
    smooth : bool
        Whether to apply a Savitzky-Golay filter. Default is True.

    Returns
    -------
    pd.DataFrame
        Input-shaped labels: 1 for peak regions, -1 for trough regions,
        0 for neutral regions, and NaN elsewhere.
    ---------------------------------------------------------------------------
    逐列标记显著峰值与谷值, 并可选标记接近零的中性区域.

    参数
    ----
    df_obj : pd.DataFrame
        输入时间序列, 每列为一条序列.
    periods : int
        峰值最小间距及平滑窗口长度.
    top : Optional[float]
        峰值突出度阈值; None 表示不检测峰值.
    bottom : Optional[float]
        谷值突出度阈值; None 表示不检测谷值.
    median : Optional[float]
        中性区域的绝对值阈值; None 表示不标记中性区域.
    standard : bool
        是否先按列标准化. 默认为 True.
    smooth : bool
        是否使用 Savitzky-Golay 滤波. 默认为 True.

    返回
    ----
    pd.DataFrame
        与输入同形状的标记: 峰值区域为 1, 谷值区域为 -1,
        中性区域为 0, 其余为 NaN.
    ---------------------------------------------------------------------------
    """
    if standard:
        df_obj = df_obj.stats.standard(axis=0)
    if smooth:
        x = savgol_filter(df_obj, window_length=periods, polyorder=3)
    else:
        x = df_obj.values
        
    result =np.full(df_obj.shape, np.nan) 
    for i in range(x.shape[-1]):
        if top is not None:
            j, k = find_peaks(x[:, i], distance=periods, prominence = top, width=periods//2)
            diff = np.cumsum(
                np.bincount(k['left_ips'].astype(int), minlength=x.shape[0] + 1)
                - np.bincount(k['right_ips'].astype(int), minlength=x.shape[0] + 1)
            )[:-1]
            result[:, i] = np.where(diff, 1, result[:, i])
        if bottom is not None:
            j, k = find_peaks(-x[:, i], distance=periods, prominence = bottom, width=periods//3)
            diff = np.cumsum(
                np.bincount(k['left_ips'].astype(int), minlength=x.shape[0] + 1)
                - np.bincount(k['right_ips'].astype(int), minlength=x.shape[0] + 1)
            )[:-1]
            result[:, i] = np.where(diff, -1, result[:, i])
    if median is not None:
        std = df_obj.abs().lt(median).rolling(periods, center=True).sum().ge(periods //(3/2))
        std = std.rolling(window=periods, center=True, min_periods=1,).max().astype(bool)
        result = np.where(np.isnan(result) & std, 0, result)
    result = pd.DataFrame(result, index=df_obj.index, columns=df_obj.columns)
    return result
    
