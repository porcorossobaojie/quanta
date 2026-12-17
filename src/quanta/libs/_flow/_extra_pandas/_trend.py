"""Time slopes without a repeated regressor or a padded coefficient panel."""
import numpy as np
import pandas as pd
from numba import njit, prange

from ..._pandas.gen.event._window_fit import fit_options, fit_slope


@njit(cache=True, parallel=True)
def _slopes(data, out, periods, step, minimum, options):
    # Columns are independent. PIT windows do not overlap; ordinary windows advance by one.
    # 按股票并行，财报每个交易日拟合一次；普通时间序列每行滑动一次。
    for col in prange(data.shape[1]):
        for row in range(out.shape[1]):
            start = row * step
            out[col, row] = fit_slope(data[start:start + periods, col], 0, minimum, options)


def slope(frame, periods, normalize, min_periods, l2, dtype):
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
