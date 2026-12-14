"""Regression kernels on (groups, samples) arrays | 截面和滚动回归共用的数值内核。"""
import numpy as np
from numba import njit, prange


@njit(inline='always')
def _at(a, group, t, start, n):
    # A single row is shared. A shorter row is a window-relative template.
    # 单行表示各组共享；短向量按窗口内位置取值。
    return a[0 if a.shape[0] == 1 else np.int64(group), t if a.shape[1] == n else t - start]


@njit(inline='always')
def _weight(w, group, t, start, n):
    a = w[0, 0] if w.shape[1] == 1 else _at(w, group, t, start, n)
    return a if np.isfinite(a) and a > 0 else 0.0


@njit(cache=True, parallel=True)
def simple(y, x, w, p, const, ridge, minimum, decay):
    """Single predictor. decay=0 rescans; decay=1 slides; otherwise use EWM.
    一元回归：任意窗口权重完整计算，等权或指数权重增量更新。
    """
    groups, n = y.shape
    width = n - p + 1
    out = np.empty((groups, width, 1 + int(const)), dtype=y.dtype)
    for g in prange(groups):
        sw = sx = sy = sxx = sxy = 0.0
        count = 0
        for start in range(width):
            # Rebase every window length to bound drift. | 定期全量重算，限制递推误差。
            rebuild = decay == 0.0 or start % p == 0
            if rebuild:
                sw = sx = sy = sxx = sxy = 0.0
                count = 0
            else:
                old = start - 1
                u = np.float64(_at(x, g, old, old, n))
                v = np.float64(y[g, old])
                a = np.float64(_weight(w, g, old, old, n))
                if a > 0 and np.isfinite(u) and np.isfinite(v):
                    count -= 1
                    sw -= a
                    sx -= a * u
                    sy -= a * v
                    sxx -= a * u * u
                    sxy -= a * u * v
                sw *= decay
                sx *= decay
                sy *= decay
                sxx *= decay
                sxy *= decay
            end = start + p
            for t in range(start if rebuild else end - 1, end):
                u = np.float64(_at(x, g, t, start, n))
                v = np.float64(y[g, t])
                a = np.float64(_weight(w, g, t, start, n))
                if a > 0 and np.isfinite(u) and np.isfinite(v):
                    count += 1
                    sw += a
                    sx += a * u
                    sy += a * v
                    sxx += a * u * u
                    sxy += a * u * v
            if count < minimum or sw <= 0:
                out[g, start, :] = np.nan
                continue
            if not const:
                out[g, start, 0] = sxy / (sxx + ridge) if sxx + ridge > 0 else np.nan
                continue
            # Fit around the weighted mean. Recompute centered sums for nearly constant x.
            # 近常数列用中心化重算，避免两个大数相减丢失精度；截距也参与正则化。
            mean = sx / sw
            variance = sxx - mean * sx
            covariance = sxy - mean * sy
            if variance <= 1e-8 * sxx:
                variance = covariance = 0.0
                low, high = np.inf, -np.inf
                for t in range(start, end):
                    u = np.float64(_at(x, g, t, start, n))
                    v = np.float64(y[g, t])
                    a = np.float64(_weight(w, g, t, start, n))
                    if a > 0 and np.isfinite(u) and np.isfinite(v):
                        low, high = min(low, u), max(high, u)
                        variance += a * (u - mean) ** 2
                        covariance += a * (u - mean) * (v - sy / sw)
                if low == high and ridge == 0:
                    out[g, start, :] = np.nan
                    continue
            penalty = ridge * mean / (sw + ridge)
            denominator = variance + ridge + penalty * sx
            if denominator <= 0:
                out[g, start, :] = np.nan
                continue
            slope = (covariance + penalty * sy) / denominator
            out[g, start, 0] = (sy - slope * sx) / (sw + ridge)
            out[g, start, 1] = slope
    return out


@njit(cache=True, parallel=True)
def multiple(y, xs, w, p, const, ridge, minimum, slide):
    """Accumulate the upper triangle without allocating a panel of ones.
    多因子回归按组并行；固定样本权重的滑窗复用上三角和右端项。
    """
    groups, n = y.shape
    k = len(xs) + int(const)
    out = np.empty((groups, n - p + 1, k), dtype=y.dtype)
    for g in prange(groups):
        gram = np.zeros((k, k), dtype=np.float64)
        rhs = np.zeros(k, dtype=np.float64)
        row = np.ones(k, dtype=np.float64)
        count = 0
        for start in range(n - p + 1):
            rebuild = not slide or start % p == 0
            if rebuild:
                gram[:] = 0.0
                rhs[:] = 0.0
                count = 0
            for j in range(p if rebuild else 2):
                remove = not rebuild and j == 0
                t = start + j if rebuild else (start - 1 if remove else start + p - 1)
                a = np.float64(_weight(w, g, t, start, n))
                v = np.float64(y[g, t])
                if a <= 0 or not np.isfinite(v):
                    continue
                valid = True
                for i in range(len(xs)):
                    u = _at(xs[i], g, t, start, n)
                    row[i + int(const)] = u
                    if not np.isfinite(u):
                        valid = False
                        break
                if not valid:
                    continue
                count += -1 if remove else 1
                if remove:
                    a = -a
                for i in range(k):
                    z = a * row[i]
                    rhs[i] += z * v
                    for h in range(i, k):
                        gram[i, h] += z * row[h]
            if count < minimum:
                out[g, start, :] = np.nan
                continue
            system = gram.copy()
            for i in range(k):
                system[i, i] += ridge
                for h in range(i):
                    system[i, h] = gram[h, i]
            # Singular unregularized windows must not abort the rest of a panel.
            # 无正则时用秩判断隔离奇异窗口。
            if ridge == 0 and np.linalg.matrix_rank(system) < k:
                out[g, start, :] = np.nan
            else:
                out[g, start, :] = np.linalg.solve(system, rhs)
    return out
