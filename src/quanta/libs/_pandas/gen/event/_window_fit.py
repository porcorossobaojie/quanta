"""Shared fits for dense and event windows | 连续窗口与事件窗口共用的拟合内核."""
import numpy as np
from numba import njit


def fit_options(normalize, min_periods, l2, dtype):
    """Validate before entering compiled loops | 在进入编译循环前校验拟合参数."""
    modes = {None: 0, 'mean': 1, 'abs_mean': 2}
    if normalize not in modes:
        raise ValueError("normalize must be None, 'mean' or 'abs_mean'")
    minimum = 2 if min_periods is None else min_periods
    if not isinstance(minimum, (int, np.integer)) or minimum < 2:
        raise ValueError('slope requires min_periods >= 2')
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError('l2 must be finite and non-negative')
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('slope dtype must be float32 or float64')
    return int(minimum), (modes[normalize], float(l2), dtype.itemsize == 4)


@njit(cache=True)
def window_mean(values, minimum):
    """Compensated mean in chronological order | 按时间正序补偿求和, 与分组均值一致."""
    total = correction = 0.0
    count = 0
    for value in values:
        if not np.isnan(value):
            delta = np.float64(value) - correction
            updated = total + delta
            correction = (updated - total) - delta
            total = updated
            count += 1
    return total / count if count and count >= minimum else np.nan


@njit(cache=True)
def fit_slope(values, padding, minimum, options):
    """
    ===========================================================================
    Fit a line with a penalized intercept and slope. Preserve empty time slots
    and cast normalized observations before accumulating the normal equations.
    ---------------------------------------------------------------------------
    截距与斜率同时施加岭惩罚. 保留时间空位, 先对归一化后的观测转换精度再累加.
    padding 只补左端空位, 避免短窗口的横坐标提前.
    ---------------------------------------------------------------------------
    """
    scale_mode, ridge, single = options
    periods = len(values)
    scale = 1.0
    if scale_mode:
        scale = window_mean(values, minimum)
        if scale == 0 or not np.isfinite(scale):
            return np.nan
        if scale_mode == 2:
            scale = abs(scale)
    count = 0
    sx = sy = sxx = sxy = 0.0
    for j in range(periods):
        v = np.float64(values[j]) / scale
        if single:
            v = np.float64(np.float32(v))
        if np.isfinite(v):
            # Preserve gaps: j is the report position, not the number of valid reports.
            count += 1
            j_pos = j + padding
            sx += j_pos
            sy += v
            sxx += j_pos * j_pos
            sxy += j_pos * v
    if count >= minimum:
        # Same intercept and slope penalties as stats.neutral, with no residuals.
        mean = sx / count
        penalty = ridge * mean / (count + ridge)
        return (sxy - mean * sy + penalty * sy) / (sxx - mean * sx + ridge + penalty * sx)
    return np.nan
