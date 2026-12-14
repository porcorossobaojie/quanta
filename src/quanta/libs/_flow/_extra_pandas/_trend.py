"""Time slopes without a repeated regressor or a padded coefficient panel."""
import numpy as np
import pandas as pd
from numba import njit, prange


@njit(cache=True, parallel=True)
def _slopes(data, out, periods, step, minimum, scale_mode, ridge):
    # Columns are independent. PIT windows do not overlap; ordinary windows advance by one.
    # 按股票并行，财报每个交易日拟合一次；普通时间序列每行滑动一次。
    single = out.itemsize == 4
    for col in prange(data.shape[1]):
        for row in range(out.shape[1]):
            start = row * step
            scale = 1.0
            if scale_mode:
                # Match the compensated summation in pandas groupby.mean.
                total = correction = 0.0
                count = 0
                for j in range(periods):
                    value = np.float64(data[start + j, col])
                    if not np.isnan(value):
                        delta = value - correction
                        updated = total + delta
                        correction = (updated - total) - delta
                        total = updated
                        count += 1
                if count < minimum or total == 0.0 or not np.isfinite(total):
                    continue
                scale = total / count
                if scale_mode == 2:
                    scale = abs(scale)
                if scale == 0.0:
                    continue
            count = 0
            sx = sy = sxx = sxy = 0.0
            for j in range(periods):
                v = np.float64(data[start + j, col]) / scale
                if single:
                    v = np.float64(np.float32(v))
                if np.isfinite(v):
                    # Preserve gaps: j is the report position, not the number of valid reports.
                    count += 1
                    sx += j
                    sy += v
                    sxx += j * j
                    sxy += j * v
            if count >= minimum:
                # Same intercept and slope penalties as stats.neutral, with no residuals.
                mean = sx / count
                penalty = ridge * mean / (count + ridge)
                out[col, row] = (sxy - mean * sy + penalty * sy) / (sxx - mean * sx + ridge + penalty * sx)


def slope(frame, periods, normalize, min_periods, l2, dtype):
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
        _slopes(data, result[:, padding:], int(periods), step, int(minimum), modes[normalize], float(l2))
    return pd.DataFrame(result.T, index=labels, columns=frame.columns)
