"""Lazy rolling residuals | 延迟生成窗口残差,保留原始行列方向."""
import numpy as np
from numba import njit, prange
from numpy.lib.stride_tricks import sliding_window_view

from quanta.libs._pandas.stats._regression import _at
from quanta.libs._pandas.stats.core import fast_std


@njit(cache=True, parallel=True)
def cross_residual(y, xs, coef, const, out):
    """Write residuals once, without per-factor panel temporaries. | 截面残差单次写入."""
    for g in prange(y.shape[0]):
        for t in range(y.shape[1]):
            value = y[g, t]
            if const:
                value -= coef[g, 0, 0]
            for j in range(len(xs)):
                value -= _at(xs[j], g, t, 0, y.shape[1]) * coef[g, 0, j + int(const)]
            out[g, t] = value


@njit(cache=True)
def _direct_std(y, x, start, p, alpha, beta):
    """Stable fallback for cancellation | 近乎完美拟合时直接累加残差平方."""
    total = 0.0
    count = 0
    for t in range(start, start + p):
        value = y[t] - (alpha + beta * x[t])
        if not np.isnan(value):
            total += value * value
            count += 1
    return np.sqrt(total / count) if count > 1 else np.nan


@njit(cache=True, parallel=True)
def _rolling_std(y, x, coef, const, p):
    """Slide raw, unweighted moments; the fitted coefficients may be weighted.
    回归可以加权,残差仍按原版等权统计.每隔 p 个窗口重建一次以限制误差.
    """
    out = np.empty(coef.shape[:2], dtype=y.dtype)
    for g in prange(y.shape[0]):
        predictor = x[0 if x.shape[0] == 1 else np.int64(g)]
        response = y[g]
        count = nonfinite = 0
        sx = sy = sxx = sxy = syy = 0.0
        scale_x = scale_y = 0.0
        for start in range(coef.shape[1]):
            rebuild = start % p == 0
            if rebuild:
                count = nonfinite = 0
                sx = sy = sxx = sxy = syy = 0.0
                scale_x = scale_y = 0.0
            for j in range(p if rebuild else 2):
                remove = not rebuild and j == 0
                t = start + j if rebuild else (start - 1 if remove else start + p - 1)
                u = np.float64(predictor[t])
                v = np.float64(response[t])
                if np.isnan(u) or np.isnan(v):
                    continue
                sign = -1 if remove else 1
                if not np.isfinite(u) or not np.isfinite(v):
                    nonfinite += sign
                    continue
                count += sign
                sx += sign * u
                sy += sign * v
                sxx += sign * u * u
                sxy += sign * u * v
                syy += sign * v * v
                if not remove:
                    scale_x += u * u
                    scale_y += v * v
            alpha = np.float64(coef[g, start, 0]) if const else 0.0
            beta = np.float64(coef[g, start, int(const)])
            if np.isnan(alpha) or np.isnan(beta) or count + nonfinite < 2:
                out[g, start] = np.nan
                continue
            total = syy + alpha * (count * alpha - 2 * sy) + beta * (beta * sxx + 2 * (alpha * sx - sxy))
            # Include expired observations in the roundoff bound, not in the result.
            # 极端值移出窗口后也可能留下舍入误差;退回逐项计算而非硬截为零.
            scale = scale_y + count * alpha * alpha + beta * beta * scale_x
            if nonfinite or not np.isfinite(total) or total <= 1e-7 * scale:
                out[g, start] = _direct_std(response, predictor, start, p, alpha, beta)
            else:
                out[g, start] = np.sqrt(total / count)
    return out


@njit(cache=True, parallel=True)
def _window_std(y, xs, coef, const, p):
    """Unweighted RMS of raw residuals, including in WLS | 与原版相同,使用未加权残差."""
    out = np.empty(coef.shape[:2], dtype=y.dtype)
    for g in prange(y.shape[0]):
        for start in range(coef.shape[1]):
            total = 0.0
            count = 0
            for t in range(start, start + p):
                fitted = coef[g, start, 0] if const else 0.0
                for j in range(len(xs)):
                    fitted += _at(xs[j], g, t, start, y.shape[1]) * coef[g, start, j + int(const)]
                value = y[g, t] - fitted
                if not np.isnan(value):
                    total += value * value
                    count += 1
            out[g, start] = np.sqrt(total / count) if count > 1 else np.nan
    return out


class rolling_residual:
    """Lazy rolling residuals with window dimension last. .std() returns the uncentered RMS;
    .centered_std() returns centered deviation. | 延迟计算的滚动残差, 窗口维度在末尾.
    .std() 返回未去均值均方根; .centered_std() 返回去均值标准差."""

    def __init__(self, y, xs, coef, const, p, axis, index, columns):
        self._y, self._xs, self._coef = y, xs, coef
        self._const, self._p, self._axis = const, p, axis
        self.index = index[p - 1:] if axis == 0 else index
        self.columns = columns[p - 1:] if axis == 1 else columns

    def _orient(self, values):
        return values.swapaxes(0, 1) if self._axis == 0 else values

    def _blocks(self, block_size):
        if block_size is None:
            # Bound working memory even when the panel has millions of groups.
            # 默认每块最多约一百万个窗口元素,至少处理一组.
            block_size = max(1, 1_000_000 // (self._p * self._coef.shape[1]))
        if not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError('block_size must be a positive integer')
        for start in range(0, len(self._y), block_size):
            group = slice(start, start + block_size)
            coef = self._coef[group]
            fitted = np.zeros((*coef.shape[:2], self._p), dtype=self._y.dtype)
            if self._const:
                fitted[:] = coef[:, :, :1]
            for i, x in enumerate(self._xs):
                data = x if len(x) == 1 else x[group]
                fitted += sliding_window_view(data, self._p, axis=1) * coef[:, :, i + int(self._const), None]
            np.subtract(sliding_window_view(self._y[group], self._p, axis=1), fitted, out=fitted)
            yield group, fitted

    def iter_blocks(self, block_size=None):
        """Concatenate on axis 1 - neu_axis | 按非回归轴分块,依次拼接即为 values."""
        for _, block in self._blocks(block_size):
            yield self._orient(block)

    @property
    def values(self):
        """Materialize on request, without caching a potentially huge array. | 按需展开,不缓存."""
        result = np.empty((*self._coef.shape[:2], self._p), dtype=self._y.dtype)
        for group, block in self._blocks(None):
            result[group] = block
        return self._orient(result)

    def std(self, values=None):
        """Uncentered, unweighted residual RMS along the last axis. values uses fast_std | 沿末尾轴返回未去均值,未加权的残差均方根; 传入 values 时使用 fast_std"""
        if values is not None:
            return fast_std(values)
        # Window-relative predictors move with each window and cannot reuse moments.
        # 趋势模板随窗口移动,多因子和窗口模板继续逐窗计算.
        if len(self._xs) == 1 and self._xs[0].shape[1] == self._y.shape[1]:
            return self._orient(_rolling_std(self._y, self._xs[0], self._coef, self._const, self._p))
        return self._orient(_window_std(self._y, self._xs, self._coef, self._const, self._p))

    def _reduce(self, func, **kwargs):
        result = np.empty(self._coef.shape[:2], dtype=np.float64)
        for group, block in self._blocks(None):
            result[group] = func(block, axis=-1, **kwargs)
        return self._orient(result)

    def mean(self):
        """Mean residual per window, ignoring NaNs | 每个窗口内忽略 NaN 的残差均值"""
        return self._reduce(np.nanmean)

    def centered_std(self, ddof=0):
        """Centered residual standard deviation with configurable ddof | 可配置 ddof 的去均值残差标准差"""
        return self._reduce(np.nanstd, ddof=ddof)

    def skew(self):
        """Residual skewness per window, ignoring NaNs | 每个窗口内忽略 NaN 的残差偏度"""
        from scipy.stats import skew
        return self._reduce(skew, nan_policy='omit')

    def kurt(self):
        """Residual kurtosis per window, ignoring NaNs | 每个窗口内忽略 NaN 的残差峰度"""
        from scipy.stats import kurtosis
        return self._reduce(kurtosis, nan_policy='omit')

    def apply(self, func):
        """Apply a scalar-returning function to each 1-D residual window. | 自定义逐窗口标量统计."""
        return self._reduce(lambda block, axis: np.apply_along_axis(func, axis, block))
