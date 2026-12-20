# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 21:22:04 2026

@author: Porco Rosso
"""
import numpy as np
import pandas as pd

__all__ = ['maxdown', 'sharpe', 'effective']

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

if HAS_NUMBA:
    @njit(cache=True)
    def _maxdown_numba(
        vals: np.ndarray,
        start_pos: np.ndarray,
        end_pos: np.ndarray,
        start_val: np.ndarray,
        end_val: np.ndarray,
        pct: np.ndarray
    ) -> None:
        """
        =======================================================================
        Find each column's maximum drawdown and write its peak, trough, and
        drawdown into the supplied output arrays using Numba.

        Parameters
        ----------
        vals : np.ndarray
            Two-dimensional value array; NaNs are skipped.
        start_pos : np.ndarray
            Output positions of the first matching peaks; -1 for empty columns.
        end_pos : np.ndarray
            Output positions of the troughs; -1 for empty columns.
        start_val : np.ndarray
            Output peak values; NaN for empty columns.
        end_val : np.ndarray
            Output trough values; NaN for empty columns.
        pct : np.ndarray
            Output drawdown ratios; NaN for empty columns.

        Returns
        -------
        None
            Results are written in place to the output arrays.
        -----------------------------------------------------------------------
        使用 Numba 逐列查找最大回撤, 并将峰值, 谷值和回撤写入输出数组.

        参数
        ----
        vals : np.ndarray
            二维数值数组; 跳过 NaN.
        start_pos : np.ndarray
            输出首次匹配的峰值位置; 全 NaN 列为 -1.
        end_pos : np.ndarray
            输出谷值位置; 全 NaN 列为 -1.
        start_val : np.ndarray
            输出峰值; 全 NaN 列为 NaN.
        end_val : np.ndarray
            输出谷值; 全 NaN 列为 NaN.
        pct : np.ndarray
            输出回撤比例; 全 NaN 列为 NaN.

        返回
        ----
        None
            结果原位写入输出数组.
        -----------------------------------------------------------------------
        """
        n, k = vals.shape
        for j in range(k):
            peak = -np.inf
            best_dd, best_i, peak_at_best = np.inf, -1, np.nan
            for i in range(n):
                v = vals[i, j]
                if v != v:                       # NaN
                    continue
                if v > peak:
                    peak = v
                dd = v / peak - 1.0
                if dd < best_dd:
                    best_dd, best_i, peak_at_best = dd, i, peak
            if best_i == -1:                     # 全 NaN 列
                start_pos[j] = end_pos[j] = -1
                start_val[j] = end_val[j] = pct[j] = np.nan
                continue
            up_i = -1
            for i in range(best_i + 1):          # running max 首次达到谷底峰值的位置
                if vals[i, j] == peak_at_best:
                    up_i = i
                    break
            start_pos[j], end_pos[j] = up_i, best_i
            start_val[j], end_val[j] = peak_at_best, vals[best_i, j]
            pct[j] = best_dd

def _maxdown_numpy(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    ===========================================================================
    Calculate per-column maximum drawdown with NumPy, returning the first
    peak position, trough position, their values, and drawdown ratio.

    Parameters
    ----------
    vals : np.ndarray
        Two-dimensional value array; NaNs and zeros are ignored.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Peak positions, trough positions, peak values, trough values, and
        drawdown ratios. Columns with no valid values receive -1 positions
        and NaN values.
    ---------------------------------------------------------------------------
    使用 NumPy 逐列计算最大回撤, 返回首次峰值位置, 谷值位置及对应数值与回撤比例.

    参数
    ----
    vals : np.ndarray
        二维数值数组; 忽略 NaN 和零值.

    返回
    ----
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        峰值位置, 谷值位置, 峰值, 谷值和回撤比例. 全无有效值的列返回
        -1 位置及 NaN 数值.
    ---------------------------------------------------------------------------
    """
    n, k = vals.shape
    vals[vals == 0] = np.nan
    nan = np.isnan(vals)
    fill = vals.copy(); fill[nan] = -np.inf
    np.maximum.accumulate(fill, axis=0, out=fill)          # fill = running peak
    with np.errstate(divide='ignore', invalid='ignore'):
        dd = vals / fill - 1.0
    with np.errstate(invalid='ignore'):
        dd_min = np.nanmin(dd, axis=0)
    valid = ~np.isnan(dd_min); vi = np.nonzero(valid)[0]
    start_pos = np.full(k, -1, dtype=np.int64); end_pos = np.full(k, -1, dtype=np.int64)
    start_val = np.full(k, np.nan); end_val = np.full(k, np.nan)
    if vi.size:
        end_pos[vi] = np.argmax(dd[:, valid] == dd_min[valid][None, :], axis=0)
        peak_at_bottom = fill[end_pos[vi], vi]
        start_val[vi], end_val[vi] = peak_at_bottom, vals[end_pos[vi], vi]
        for j in vi:                                        # 峰值单调 -> 二分
            start_pos[j] = np.searchsorted(fill[:, j], peak_at_bottom[j], side='left')
    return start_pos, end_pos, start_val, end_val, dd_min

def maxdown(df_obj: pd.DataFrame, iscumprod: bool = True) -> pd.DataFrame:
    """
    ===========================================================================
    Calculates the maximum drawdown and related statistics for each column
    in a DataFrame. Equal minimum drawdowns keep the first trough and the
    earliest matching peak.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input whose columns are return series. Interpret values as cumulative
        levels when iscumprod is True, otherwise as periodic returns.
    iscumprod : bool
        If True, zero values are treated as missing. If False, periodic
        returns are compounded into a wealth index, zero wealth values are
        treated as missing, and original missing rows stay NA.

    Returns
    -------
    pd.DataFrame
        DataFrame with rows start, start_value, end, end_value and pct for
        each column. start and end are input index labels; pct is the
        fractional return from peak to trough, e.g. -0.25 for a 25% decline.
        Columns with no valid values receive NaN entries.

    Notes
    -----
    Core maxdown() and Series.analysis.maxdown() default iscumprod to
    True; DataFrame.analysis.maxdown() defaults to False.
    ---------------------------------------------------------------------------
    计算 DataFrame 中每一列的最大回撤及相关统计指标.
    相同最小回撤保留首个谷值及对应峰值的最早出现位置.

    参数
    ----
    df_obj : pd.DataFrame
        输入数据的每一列为收益序列. iscumprod 为 True 时按累计净值解释,
        否则按周期收益解释.
    iscumprod : bool
        为 True 时将零值视为缺失. 为 False 时先将周期收益复利为净值,
        净值零值视为缺失, 并保留原始缺失行的 NA.

    返回
    ----
    pd.DataFrame
        DataFrame 的行依次为 start, start_value, end, end_value 和 pct.
        start 与 end 是输入索引标签; pct 为峰值到谷值的分数收益,
        例如下跌 25% 时为 -0.25. 无有效值的列填入 NaN.

    说明
    ----
    核心函数 maxdown() 与 Series.analysis.maxdown() 的 iscumprod
    默认为 True; DataFrame.analysis.maxdown() 默认为 False.
    ---------------------------------------------------------------------------
    """
    if not iscumprod:
        x = df_obj.add(1, fill_value=0).cumprod().replace(0, np.nan)
        x[df_obj.isnull()] = pd.NA
    else:
        x = df_obj.replace(0, np.nan)

    idx, cols = x.index, x.columns
    vals = x.to_numpy(dtype='float64', na_value=np.nan)     # pd.NA -> NaN; float64 时零拷贝
    k = vals.shape[1]

    if HAS_NUMBA:
        start_pos = np.empty(k, dtype=np.int64); end_pos = np.empty(k, dtype=np.int64)
        start_val = np.empty(k); end_val = np.empty(k); pct = np.empty(k)
        _maxdown_numba(vals, start_pos, end_pos, start_val, end_val, pct)
    else:
        start_pos, end_pos, start_val, end_val, pct = _maxdown_numpy(vals)

    start_dates = np.full(k, np.nan, dtype=object)
    end_dates = np.full(k, np.nan, dtype=object)
    ok = start_pos >= 0
    start_dates[ok] = idx[start_pos[ok]]
    end_dates[ok] = idx[end_pos[ok]]

    return pd.DataFrame(
        [start_dates, start_val, end_dates, end_val, pct],
        columns=cols,
        index=['start', 'start_value', 'end', 'end_value', 'pct']
    )


def sharpe(
    df_obj: pd.DataFrame,
    iscumprod: bool = True,
    periods: int = 252
) -> pd.Series:
    """
    ===========================================================================
    Calculates the Sharpe ratio for each column in a DataFrame.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input whose columns are return series. Interpret values as cumulative
        levels when iscumprod is True, otherwise as periodic returns.
    iscumprod : bool
        If True, convert cumulative levels to periodic returns with
        pct_change; if False, use the input as periodic returns.
    periods : int, optional
        Target annualization periods. The effective multiplier uses
        min(len(x), periods). None disables annualization. Default is 252.

    Returns
    -------
    pd.Series
        Sharpe ratio per column: mean divided by sample standard deviation
        (ddof=1), multiplied by sqrt(min(len(x), periods)). The result is
        named sharpe_ratio(periods=<effective periods>). periods=None
        skips annualization.

    Notes
    -----
    Core sharpe() defaults iscumprod to True; Series.analysis.sharpe()
    and DataFrame.analysis.sharpe() default it to False.
    ---------------------------------------------------------------------------
    计算 DataFrame 中每一列的夏普比率.

    参数
    ----
    df_obj : pd.DataFrame
        输入数据的每一列为收益序列. iscumprod 为 True 时按累计净值解释,
        否则按周期收益解释.
    iscumprod : bool
        为 True 时用 pct_change 将累计净值转换为周期收益;
        为 False 时直接按周期收益计算.
    periods : int, optional
        目标年化周期数. 有效乘数使用 min(len(x), periods);
        None 表示不做年化. 默认为 252.

    返回
    ----
    pd.Series
        每列的夏普比率: 均值除以样本标准差 (ddof=1), 再乘以
        sqrt(min(len(x), periods)). 结果名为
        sharpe_ratio(periods=<有效周期数>). periods=None 表示不年化.

    说明
    ----
    核心函数 sharpe() 的 iscumprod 默认为 True;
    Series.analysis.sharpe() 与 DataFrame.analysis.sharpe() 默认为 False.
    ---------------------------------------------------------------------------
    """
    x = df_obj if not iscumprod else df_obj.pct_change(fill_method=None)
    y = x.mean() / x.std()

    if periods is not None:
        periods = min(len(x), periods)
        y = y * (periods ** 0.5)

    y.name = f'sharpe_ratio(periods={periods})'
    return y


def effective(df_obj: pd.DataFrame) -> pd.Series:
    """
    ===========================================================================
    Calculates the 'effective' indicator from adjacent column differences
    of group returns.

    Columns must already be ordered from low to high factor group; the
    function does not sort them. Each row is the sum of sign(diff) * diff**2
    over adjacent columns. A positive score means increases dominate; a
    negative score means decreases dominate. The first column has no
    adjacent predecessor and does not contribute.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Group returns with columns already ordered from low to high factor
        group.

    Returns
    -------
    pd.Series
        Effective score for each row, indexed like df_obj.
    ---------------------------------------------------------------------------
    由分组收益的相邻列差值计算 'effective' 指标.

    列必须已按因子分组从低到高排序, 本函数不会重新排序.
    每行结果为相邻列差值的 sign(diff) * diff**2 之和.
    正分表示递增差异占主导, 负分表示递减差异占主导.
    第一列没有相邻前项, 不参与求和.

    参数
    ----
    df_obj : pd.DataFrame
        分组收益率 DataFrame, 各列须已按因子分组从低到高排序.

    返回
    ----
    pd.Series
        与 df_obj 索引一致, 每行一个 effective 分数.
    ---------------------------------------------------------------------------
    """
    x = df_obj.diff(axis=1)
    x = np.sign(x) * x ** 2
    x = x.sum(axis=1)
    return x
