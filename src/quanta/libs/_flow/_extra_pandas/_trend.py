"""Fit time slopes without repeating the time vector | 复用时间向量拟合趋势斜率"""
import numpy as np
import pandas as pd
from numba import njit, prange

from quanta.libs._pandas.gen.event._window_fit import fit_options, fit_slope


@njit(cache=True, parallel=True)
def _slopes(data, out, periods, step, minimum, options):
    """Fit independent columns into the output buffer | 按列并行拟合并写入输出数组"""
    # Step by a full report window or one row. | 财报按整窗推进, 普通序列逐行推进.
    for col in prange(data.shape[1]):
        for row in range(out.shape[1]):
            start = row * step
            out[col, row] = fit_slope(data[start:start + periods, col], 0, minimum, options)


def slope(frame, periods, normalize, min_periods, l2, dtype):
    """
    ===========================================================================
    Fit a time slope for each column without compressing missing rows.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows in time order or a two-level (date, report position) index.
    periods : int
        Window size, including missing positions.
    normalize : str, optional
        Divide by 'mean' or 'abs_mean'. A zero divisor gives NaN.
    min_periods : int, optional
        Minimum valid observations. Defaults to two for slopes.
    l2 : float
        Ridge penalty on both intercept and slope.
    dtype : dtype, optional
        Precision after normalization and for output. Default is float64.

    Returns
    -------
    pd.DataFrame
        One slope per date and column. Flat indexes start with periods - 1
        empty rows. Report windows produce one row per distinct date.

    Raises
    ------
    ValueError
        Report windows are incomplete or do not share the same ordered
        positions for every date.
    ---------------------------------------------------------------------------
    逐列拟合时间趋势斜率, 保留缺失值的原始位置.

    参数
    ----
    frame : pd.DataFrame
        按时间排序的数据, 或以日期和报告期位置为双层索引的数据.
    periods : int
        窗口长度, 缺失值也占位置.
    normalize : str, optional
        可按均值 'mean' 或均值绝对值 'abs_mean' 归一化. 分母为零时返回 NaN.
    min_periods : int, optional
        最少有效观测数. 斜率模式默认为 2.
    l2 : float
        同时作用于截距和斜率的岭惩罚系数.
    dtype : dtype, optional
        归一化后的计算和输出精度, 默认为 float64.

    返回
    ----
    pd.DataFrame
        每个日期和每列对应一个斜率. 普通索引前 periods - 1 行为空,
        财报窗口每个日期输出一行.

    异常
    ----
    ValueError
        财报窗口不完整, 或各日期的报告期位置及顺序不一致.
    ---------------------------------------------------------------------------
    """
    minimum, options = fit_options(normalize, min_periods, l2, dtype)
    index = frame.index
    if isinstance(index, pd.MultiIndex):
        if index.nlevels != 2 or len(index) % periods:
            raise ValueError('expected complete (date, report_period) windows')
        dates = index.get_level_values(0)
        labels = dates[::periods]
        if not labels.is_unique or not labels.repeat(periods).equals(dates):
            raise ValueError('expected one contiguous window per date')
        if len(index):
            offsets = index.get_level_values(1)
            first = offsets[:periods]
            if (not first.is_unique or not first.is_monotonic_increasing or first.hasnans
                    or not np.all(index.codes[1].reshape(-1, periods) == index.codes[1][:periods])):
                raise ValueError('expected the same ascending report positions for every date')
        step, padding = periods, 0
    else:
        labels, step, padding = index, 1, periods - 1
    result = np.full((len(frame.columns), len(labels)), np.nan, dtype=dtype)
    if len(labels) > padding and periods >= minimum and result.size:
        data = frame.to_numpy(copy=False)
        if data.dtype not in (np.dtype('float32'), np.dtype('float64')):
            data = frame.to_numpy(dtype=np.float64, na_value=np.nan)
        _slopes(data, result[:, padding:], int(periods), step, minimum, options)
    return pd.DataFrame(result.T, index=labels, columns=frame.columns)
