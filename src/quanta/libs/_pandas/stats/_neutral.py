"""Fast OLS/WLS dispatch | 自动选择截面,时间序列与滚动回归路径."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quanta.libs._pandas.stats._regression import simple, multiple
from quanta.libs._pandas.stats._residual import rolling_residual, cross_residual


def _numeric(value, dtype):
    raw = value.to_numpy(copy=False)
    return value.to_numpy(dtype=dtype, na_value=np.nan) if raw.dtype == object else raw


def _array(value, df, axis, p, dtype, rolling):
    """Align inputs without forcing a full copy. | 先对齐标签,保留共享向量."""
    labels = df.axes[axis]
    if isinstance(value, pd.DataFrame):
        if not value.index.equals(df.index) or not value.columns.equals(df.columns):
            value = value.reindex(index=df.index, columns=df.columns)
        # Even to_numpy(copy=False) can consolidate a fragmented frame into a full copy.
        # 截面先切片再转数组,避免 pandas 整表合并多个数据块.
        if not rolling:
            return value
    elif isinstance(value, pd.Series) and not value.index.equals(labels):
        value = value.reindex(labels)
    if isinstance(value, (pd.Series, pd.DataFrame)):
        value = _numeric(value, dtype)
    else:
        value = np.asarray(value)
    if value.ndim == 1 and len(value) in (p, len(labels)):
        value = value[None, :]
    elif value.shape == df.shape:
        value = value if axis == 1 else value.T
    else:
        raise ValueError('expected a panel matching the DataFrame or a sample/window vector')
    return value


def _buffer(value, dtype, snapshot=False):
    if snapshot:  # Deferred reads must survive input changes. | 延迟残差需要独立快照.
        return np.array(value, dtype=dtype, order='C', copy=True)
    # Never change the caller's write flag. | 仅标记内部视图只读,避免修改原表.
    result = np.ascontiguousarray(value, dtype=dtype).view()
    result.flags.writeable = False
    return result


def _decay(w, n):
    """Only geometric window weights can slide by a single multiplier.
    样本权重跟随日期;窗口权重仅在等比时可用统一衰减系数递推.
    """
    p = w.shape[1]
    if p == 1 or p == n:
        return 1.0
    if np.any(w <= 0) or w[0, 0] > w[0, -1]:
        return 0.0
    ratio = (float(w[0, 0]) / float(w[0, -1])) ** (1 / (p - 1))
    expected = float(w[0, -1]) * ratio ** np.arange(p - 1, -1, -1)
    return ratio if np.allclose(w[0], expected, atol=0, rtol=5 * np.finfo(w.dtype).eps) else 0.0


def _cross_buffer(value, batch, axis, dtype):
    if isinstance(value, pd.DataFrame):
        data = _numeric(value.iloc[batch] if axis else value.iloc[:, batch], dtype)
        return _buffer(data if axis else data.T, dtype)
    return _buffer(value if len(value) == 1 else value[batch], dtype)


def _cross(y, xs, weights, const, ridge, minimum, dtype, resid, axis):
    """Bound temporary buffers to a group block. | 逐块转换布局,避免复制整个面板."""
    groups, n = y.shape[1 - axis], y.shape[axis]
    k = len(xs) + int(const)
    params = np.empty((groups, k), dtype=dtype)
    errors = np.empty((groups, n), dtype=dtype) if resid else None
    block_size = max(1, 1_048_576 // n)
    for start in range(0, groups, block_size):
        batch = slice(start, start + block_size)
        response = _cross_buffer(y, batch, axis, dtype)
        predictors = tuple(_cross_buffer(x, batch, axis, dtype) for x in xs)
        w = _cross_buffer(weights, batch, axis, dtype)
        if len(xs) == 1:
            coef = simple(response, predictors[0], w, n, const, ridge, minimum, 1.0)
        else:
            coef = multiple(response, predictors, w, n, const, ridge, minimum, True)
        params[batch] = coef[:, 0]
        if resid:
            cross_residual(response, predictors, coef, const, errors[batch])
    return params, errors


def neutral(df, /, const=True, neu_axis=1, periods=None, w=None, l2=1e-7,
            resid=True, dtype=None, **key_factors):
    """Fit with groups on the first axis; restore original labels on return.
    内部统一为 (组, 样本),输出恢复用户传入的行列标签.
    """
    if neu_axis not in (0, 1):
        raise ValueError('neu_axis must be 0 or 1')
    rolling = periods is not None
    n = df.shape[neu_axis]
    p = periods if rolling else n
    if not isinstance(p, (int, np.integer)) or not 1 <= p <= n:
        raise ValueError('periods must be between 1 and the sample axis length')
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError('l2 must be finite and non-negative')
    dtype = np.dtype(dtype if dtype is not None else ('float32' if rolling else 'float64'))
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('dtype must be float32 or float64')
    names = (['const'] if const else []) + list(key_factors)
    if not names:
        raise ValueError('at least one predictor or intercept is required')
    y = _array(df, df, neu_axis, p, dtype, rolling)
    xs = tuple(_array(x, df, neu_axis, p, dtype, rolling) for x in key_factors.values())
    if not xs:  # Intercept-only fit | 仅截距时共享一条常数序列
        xs = (np.ones((1, n), dtype=dtype),)
        const = False
    weights = np.ones((1, 1), dtype=dtype) if w is None else _array(w, df, neu_axis, p, dtype, rolling)
    # Nonrolling thresholds include the response. | 非滚动有效样本门槛包含因变量.
    minimum = 2 * (len(names) + int(not rolling)) + 1
    if not rolling:
        coef, errors = _cross(y, xs, weights, bool(const), float(l2), minimum, dtype, resid, neu_axis)
        params = pd.DataFrame(coef, index=df.axes[1 - neu_axis], columns=names)
        if resid:
            errors = pd.DataFrame(errors.T if neu_axis == 0 else errors, index=df.index, columns=df.columns)
        return SimpleNamespace(params=params, resid=errors)

    y = _buffer(y, dtype, resid)
    xs = tuple(_buffer(x, dtype, resid) for x in xs)
    weights = _buffer(weights, dtype)
    # Only the small, window-relative weight template needs cleaning before decay detection.
    if weights.shape[1] not in (1, n):
        weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0)
    decay = _decay(weights, n) if all(x.shape[1] == n for x in xs) else 0.0
    if len(xs) == 1:
        coef = simple(y, xs[0], weights, int(p), bool(const), float(l2), minimum, decay)
    else:
        coef = multiple(y, xs, weights, int(p), bool(const), float(l2), minimum, decay == 1.0)
    # Concatenate only labels; avoid copying each full panel a second time.
    # 只拼列标签;参数面板直接写入最终内存,保留前 p-1 期空位.
    columns = pd.concat({name: df.iloc[:0] for name in names}, axis=1).columns
    values = np.full((len(df), len(columns)), np.nan, dtype=dtype)
    for i in range(len(names)):
        block = values[:, i * df.shape[1]:(i + 1) * df.shape[1]]
        if neu_axis == 0:
            block[p - 1:] = coef[:, :, i].T
        else:
            block[:, p - 1:] = coef[:, :, i]
    params = pd.DataFrame(values, index=df.index, columns=columns)
    errors = rolling_residual(y, xs, coef, const, p, neu_axis, df.index, df.columns) if resid else None
    return SimpleNamespace(params=params, resid=errors)
