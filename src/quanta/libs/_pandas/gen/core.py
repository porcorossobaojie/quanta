# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 15:58:12 2026

@author: Porco Rosso
"""

import numpy as np
import pandas as pd

from scipy.signal import savgol_filter, find_peaks
from quanta.libs._pandas.gen.group import group
from quanta.libs._pandas.gen.portfolio import portfolio, group_return
from typing import Optional, List, Union
from quanta.libs._pandas.tools.core import fillna as fillna_func

__all__ = ['group', 'weight', 'portfolio', 'group_return', 'cut', 'roll_weight', 'd_cut', 'peaks']

def weight(df: pd.DataFrame, w_df: Optional[pd.DataFrame] = None,
           fillna: bool = True, pct: bool = True) -> pd.DataFrame:
    """
    ===========================================================================
    Weights a DataFrame row by row. With w_df=None, uses equal weights: pct=True
    divides by the non-null cell count, and pct=False returns df unchanged.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to be weighted.
    w_df : pd.DataFrame, optional
        Weight table. None uses equal weights. When provided, it is aligned to df
        by index and columns; NaN cells in df are masked out.
    fillna : bool
        If True, align weight rows to df.index by forward-filling whole rows,
        not cells within existing rows. Default is True.
    pct : bool
        If True, normalize valid weights by their row sum (nansum) before
        multiplication; with w_df=None this is equal weighting by non-null count.
        If False, use the supplied weights and return df unchanged when w_df is
        None. Default is True.

    Returns
    -------
    pd.DataFrame
        Weighted DataFrame with the same index and columns as df.

    Notes
    -----
    Weights are masked where df is NaN. A missing weight on an otherwise non-null
    cell yields NaN in the result. A zero weight sum can produce non-finite values.
    ---------------------------------------------------------------------------
    按行对 DataFrame 加权. w_df=None 时使用等权: pct=True 时除以非空单元格数,
    pct=False 时原样返回 df.

    参数
    ----
    df : pd.DataFrame
        要加权的 DataFrame.
    w_df : pd.DataFrame, 可选
        权重表. None 表示等权. 提供时按 df 的索引和列对齐; df 为 NaN 的位置会被遮蔽.
    fillna : bool
        为 True 时按整行将权重延续到 df.index, 不填补已有行内的缺失值.
        默认为 True.
    pct : bool
        为 True 时先按有效权重的行和 (nansum) 归一化再相乘; w_df=None 时相当于
        按非空个数等权. 为 False 时使用原权重; w_df=None 时原样返回 df.
        默认为 True.

    返回
    ----
    pd.DataFrame
        与 df 同索引和列名的加权 DataFrame.

    说明
    ----
    权重在 df 为 NaN 的位置被遮蔽. 非空位置缺少权重时结果为 NaN.
    权重和为零时可能产生非有限值.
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
    Selects a boolean slice of a DataFrame by cross-sectional rank, using
    hysteresis to reduce turnover.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input values to rank row by row.
    left : int or float
        Lower bound of the inclusive initial rank range.
    right : int or float
        Upper bound of the inclusive initial rank range.
    rng_left : int or float
        Left hysteresis extension for previously selected assets.
    rng_right : int or float
        Right hysteresis extension for previously selected assets.
    pct : bool
        Whether ranks are percentages. Default is True.
    ascending : bool
        Whether lower values receive lower ranks. Default is False (higher values
        receive lower ranks).

    Returns
    -------
    pd.DataFrame
        Boolean selection for each date and asset.

    Notes
    -----
    The first row selects rank in [left, right]. Later rows retain previous picks
    while rank stays in [left - rng_left, right + rng_right]. The target count is
    right - left when pct=False, or int((right - left) * non-null count) when
    pct=True. Shortfalls are filled from rank >= left, best rank first; excess
    held assets keep the best target-count ranks. Missing values are not selected.
    The accessor is cut(right, rng_right, left, rng_left, pct=False,
    ascending=False); the standalone function uses
    cut(df_obj, left, right, rng_left, rng_right, pct=True, ascending=False).
    ---------------------------------------------------------------------------
    按横截面排名选择 DataFrame 的布尔切片, 使用迟滞以减少换手.

    参数
    ----
    df_obj : pd.DataFrame
        待逐行排名的输入值.
    left : int 或 float
        初始排名范围的下界, 包含该边界.
    right : int 或 float
        初始排名范围的上界, 包含该边界.
    rng_left : int 或 float
        已选资产的左侧迟滞扩展量.
    rng_right : int 或 float
        已选资产的右侧迟滞扩展量.
    pct : bool
        排名是否为百分比. 默认为 True.
    ascending : bool
        数值较小时是否获得较小排名. 默认为 False (较大值获得较小排名).

    返回
    ----
    pd.DataFrame
        每个日期和资产对应的布尔选择.

    说明
    ----
    首行选择排名位于 [left, right] 的资产. 后续行在排名仍位于
    [left - rng_left, right + rng_right] 时保留已选资产. 目标数量在
    pct=False 时为 right - left, 在 pct=True 时为
    int((right - left) * 非空数量). 不足时从排名 >= left 的资产中按排名从优补足;
    超出时保留排名最优的目标数量已选资产. 缺失值不会被选中.
    访问器签名为 cut(right, rng_right, left, rng_left, pct=False, ascending=False);
    独立函数签名为 cut(df_obj, left, right, rng_left, rng_right, pct=True, ascending=False).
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
    Dynamically selects top-N assets with a holding period and buffer zone to
    reduce turnover.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Factor values; rows are periods and columns are assets.
    count : int or List[int]
        Target selection count, constant or per-period. Selected count can exceed
        this value through retention and forced holds.
    max_count : int or List[int]
        Retention buffer beyond count, constant or per-period. A previously
        selected asset is retained while rank <= count + max_count.
    delay : int
        Holding window for the forced-hold rule. A previously selected asset is
        forced to remain selected while it appears in at least one but fewer than
        delay of the previous delay result rows.

    Returns
    -------
    pd.DataFrame
        Full cross-sectional ranks for selected assets and 0 otherwise. Rank 1 is
        the largest current factor value.

    Notes
    -----
    If fewer than count assets are currently selected, the shortfall is filled
    from unselected finite assets by their rank among those candidates. Only
    finite current factor values can remain selected. The accessor defaults delay
    to 1; this standalone function requires delay.
    ---------------------------------------------------------------------------
    带持有期和缓冲区动态选择 Top-N 资产, 以减少换手.

    参数
    ----
    df_obj : pd.DataFrame
        因子值; 行是周期, 列是资产.
    count : int 或 List[int]
        目标选择数量, 可为常量或按周期变化. 通过保留和强制持有, 实际选中数可超过该值.
    max_count : int 或 List[int]
        count 之上的保留缓冲区, 可为常量或按周期变化. 已选资产在
        rank <= count + max_count 时保留.
    delay : int
        强制持有规则的持有窗口. 已选资产在前 delay 个结果行中出现至少一次但少于
        delay 次时, 强制保持选中.

    返回
    ----
    pd.DataFrame
        选中资产返回完整横截面排名, 其余为 0. 排名 1 对应当前最大因子值.

    说明
    ----
    当前选中数少于 count 时, 从有限且未选中的候选资产中按候选内排名补足.
    只有当前因子值有限的资产才能保持选中. 访问器默认 delay=1;
    独立函数必须传入 delay.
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
    Calculates a rolling weighted average using weights ordered from oldest to
    newest. The first window-1 output rows are NaN.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input time series.
    weight_array : List, np.ndarray or pd.Series
        Weights for each row of the window, ordered oldest to newest.
    fillna : int, float or None
        Value used to fill NaN cells in the numerator. Default is 0. If None,
        NaNs remain and any window containing one produces a NaN numerator.

    Returns
    -------
    pd.DataFrame
        Rolling weighted averages with the input index and columns. The Series
        accessor returns a Series.

    Notes
    -----
    The denominator sums weights only for originally non-null cells, while the
    numerator uses df.fillna(fillna). A non-zero fillna therefore changes the
    numerator without adding its weight to the denominator.
    ---------------------------------------------------------------------------
    使用从旧到新的权重数组计算滚动加权平均值. 前 window-1 行输出为 NaN.

    参数
    ----
    df_obj : pd.DataFrame
        输入时间序列.
    weight_array : List, np.ndarray 或 pd.Series
        窗口内各行的权重, 从最旧到最新排列.
    fillna : int, float 或 None
        分子中填充 NaN 单元格的值. 默认为 0. 为 None 时保留 NaN,
        包含 NaN 的窗口分子为 NaN.

    返回
    ----
    pd.DataFrame
        与输入同索引和列名的滚动加权平均值. Series 访问器返回 Series.

    说明
    ----
    分母只对原始非空单元格累加权重, 分子使用 df.fillna(fillna). 因此非零
    fillna 会改变分子, 但不会把该权重加入分母.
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
    Marks prominent peaks, troughs and near-zero neutral regions in each column.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input time series, one series per column.
    periods : int
        Minimum peak distance and smoothing window length. With smooth=True,
        Savitzky-Golay uses window_length=periods and polyorder=3, so periods must
        be odd and greater than 3.
    top : float, optional
        Prominence threshold for peaks. None disables peak detection.
    bottom : float, optional
        Prominence threshold for troughs. None disables trough detection.
    median : float, optional
        Absolute-value threshold for neutral regions. None disables them.
    standard : bool
        Whether to standardize each column with df_obj.stats.standard(axis=0)
        before detection. Default is True.
    smooth : bool
        Whether to apply Savitzky-Golay smoothing before peak detection. Default
        is True.

    Returns
    -------
    pd.DataFrame
        Labels with the input shape: 1 for peak regions, -1 for trough regions,
        0 for neutral regions and NaN elsewhere.

    Notes
    -----
    Peaks use distance=periods, prominence=top and width=periods//2; troughs use
    the negated series with width=periods//3. Trough regions overwrite peak
    regions where they overlap. The neutral mask uses a centered window of periods
    where at least periods // (3/2) values of the optionally standardized df_obj
    satisfy abs(df_obj) < median, then a centered rolling max over periods; it
    fills only positions still NaN. The accessor defaults are periods=15, top=0.5,
    bottom=0.5, median=0.3, standard=True and smooth=True; this standalone function
    requires periods and disables top/bottom/median when None.
    ---------------------------------------------------------------------------
    逐列标记显著峰值, 谷值以及接近零的中性区域.

    参数
    ----
    df_obj : pd.DataFrame
        输入时间序列, 每列一条序列.
    periods : int
        峰值最小间距及平滑窗口长度. smooth=True 时 Savitzky-Golay 使用
        window_length=periods 和 polyorder=3, 因此 periods 必须为大于 3 的奇数.
    top : float, 可选
        峰值突出度阈值. None 表示不检测峰值.
    bottom : float, 可选
        谷值突出度阈值. None 表示不检测谷值.
    median : float, 可选
        中性区域的绝对值阈值. None 表示不标记中性区域.
    standard : bool
        是否先用 df_obj.stats.standard(axis=0) 对每列标准化. 默认为 True.
    smooth : bool
        峰值检测前是否应用 Savitzky-Golay 平滑. 默认为 True.

    返回
    ----
    pd.DataFrame
        与输入同形状的标签: 峰值区域为 1, 谷值区域为 -1,
        中性区域为 0, 其余为 NaN.

    说明
    ----
    峰值检测使用 distance=periods, prominence=top 和 width=periods//2;
    谷值使用取负序列并设置 width=periods//3. 谷值区域与峰值区域重叠时会覆盖峰值.
    中性掩码使用居中窗口 periods, 要求至少 periods // (3/2) 个
    可选标准化后的 df_obj 值满足 abs(df_obj) < median, 再对 periods 做居中
    滚动最大值; 只填充仍为 NaN 的位置.
    访问器默认 periods=15, top=0.5, bottom=0.5, median=0.3, standard=True,
    smooth=True; 独立函数要求 periods, 且 top/bottom/median 为 None 时关闭对应检测.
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
    
