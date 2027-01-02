"""
===============================================================================
Compute once per event and carry each result up to, but not including, the
next event in the same column.
-------------------------------------------------------------------------------
每个事件只计算一次, 结果沿用至同列下一事件发生前, 不含下一事件当日.
-------------------------------------------------------------------------------
"""
import numpy as np
from numba import njit, prange

from quanta.libs._pandas.gen.event._window_fit import fit_slope, window_mean


LAG, DIFF, PCT, COUNT, SUM, MEAN, STD, MIN, MAX, SLOPE, CORR, FIT, VARIATION = range(13)
NO_FIT = (0, 0.0, False)


def group_bounds(counts):
    """
    ===========================================================================
    Convert event counts to column boundaries in a packed event stream.

    Parameters
    ----------
    counts : array_like
        One non-negative event count per column.

    Returns
    -------
    np.ndarray
        Cumulative int64 offsets starting at zero. Column i occupies
        [bounds[i], bounds[i + 1]); equal offsets denote an empty column.
    ---------------------------------------------------------------------------
    将各列事件数转换为紧凑事件流中的分列边界.

    参数
    ----
    counts : array_like
        每列的非负事件数.

    返回
    ----
    np.ndarray
        从零开始的 int64 累计偏移量. 第 i 列占据区间
        [bounds[i], bounds[i + 1]), 相邻边界相等表示该列没有事件.
    ---------------------------------------------------------------------------
    """
    bounds = np.empty(len(counts) + 1, dtype=np.int64)
    bounds[0] = 0
    np.cumsum(counts, out=bounds[1:])
    return bounds


@njit(cache=True, inline='always')
def interval_stop(rows, k, end, days):
    """
    ===========================================================================
    Find the exclusive calendar boundary of the current event.

    Parameters
    ----------
    rows : np.ndarray
        Calendar row positions grouped by column and ordered by time.
    k : int
        Current event position in the packed stream.
    end : int
        Exclusive event boundary of the current column.
    days : int
        Total number of calendar rows.

    Returns
    -------
    int
        Next event's row in this column, or days for its last event.
    ---------------------------------------------------------------------------
    查找当前事件生效区间的日历右边界, 不含该边界.

    参数
    ----
    rows : np.ndarray
        按列分组,组内按时间排序的日历行号.
    k : int
        当前事件在紧凑事件流中的位置.
    end : int
        当前列在事件流中的右边界, 不含该位置.
    days : int
        日历总行数.

    返回
    ----
    int
        同列下一事件的行号, 当前事件为该列最后一个事件时返回 days.
    ---------------------------------------------------------------------------
    """
    return rows[k + 1] if k + 1 < end else days


@njit(cache=True)
def _stat(values, left, right, op, ddof, minimum, fit, padding):
    """
    ===========================================================================
    Evaluate one chronological event slice. Endpoint operations use the specified
    positions directly; aggregates skip NaNs without renumbering positions.

    Parameters
    ----------
    values : np.ndarray
        One-dimensional event values ordered from oldest to newest.
    left : int
        Inclusive start of the window.
    right : int
        Exclusive end of the window.
    op : int
        Operation code selecting the statistic or endpoint calculation.
    ddof : int
        Degrees of freedom deducted from the standard deviation divisor.
    fit : tuple
        Normalization mode, ridge penalty and single-precision flag.
    padding : int
        Missing slots at the oldest end of the requested window.
    minimum : int
        Required valid observations for aggregates other than COUNT.

    Returns
    -------
    float
        Scalar result, or NaN for insufficient data or an undefined statistic.
    ---------------------------------------------------------------------------
    计算按时间升序排列的单个事件区间. 端点运算直接取指定位置, 聚合运算
    跳过 NaN 但保留原始位置编号.

    参数
    ----
    values : np.ndarray
        从早到晚排列的一维事件值数组.
    left : int
        窗口起始位置, 含该位置.
    right : int
        窗口结束位置, 不含该位置.
    op : int
        选择统计量或端点运算的操作代码.
    ddof : int
        计算标准差时从除数中扣除的自由度.
    fit : tuple
        归一化方式,岭惩罚与单精度标记.
    padding : int
        请求窗口最早端缺少的位置数.
    minimum : int
        除 COUNT 外的聚合运算所需的最少有效观测数.

    返回
    ----
    float
        计算得到的标量, 数据不足或统计量无定义时返回 NaN.
    ---------------------------------------------------------------------------
    """
    if op == FIT:
        return fit_slope(values[left:right], padding, minimum, fit)
    if op == VARIATION:
        # Normalize before Welford to match groupby.std on the original ratios.
        # 先归一化再求样本标准差, 保留原版分组运算次序.
        scale = window_mean(values[left:right], minimum)
        if scale == 0 or not np.isfinite(scale):
            return np.nan
        n = 0
        mean = m2 = 0.0
        for j in range(left, right):
            value = values[j] / scale
            if not np.isnan(value):
                n += 1
                delta = value - mean
                mean += delta / n
                m2 += delta * (value - mean)
        return np.sqrt(m2 / (n - 1)) if n > 1 else np.nan
    if op == LAG:
        return values[right - 1]
    if op == DIFF:
        return values[right - 1] - values[left]
    if op == PCT:
        base = values[left]
        return values[right - 1] / base - 1.0 if base != 0 else np.nan
    n = 0
    total = correction = 0.0
    mean = m2 = time_mean = time_m2 = cross = 0.0
    extreme = np.inf if op == MIN else -np.inf
    for j in range(left, right):
        value = values[j]
        if np.isnan(value):
            continue
        n += 1
        if op == MIN:
            extreme = min(extreme, value)
        elif op == MAX:
            extreme = max(extreme, value)
        elif op == SUM or op == MEAN:
            # Kahan summation compensates for rounding in the previous addition.
            # 使用 Kahan 补偿求和, 抵消上一次加法产生的舍入误差.
            delta = value - correction
            updated = total + delta
            correction = (updated - total) - delta
            total = updated
        elif op != COUNT:
            # Welford's update uses both the old and new means to accumulate M2.
            # Welford 算法利用更新前后的均值在线累积离差平方和.
            delta = value - mean
            mean += delta / n
            m2 += delta * (value - mean)
            if op != STD:
                # Use the original slot, not n - 1, so gaps retain their spacing.
                # 使用原位置而非 n - 1, 避免缺失值压缩趋势计算中的时间间隔.
                t = j - left
                dt = t - time_mean
                time_mean += dt / n
                time_m2 += dt * (t - time_mean)
                cross += dt * (value - mean)
    if op == COUNT:
        return float(n)
    if n < minimum or n == 0:
        return np.nan
    if op == MIN or op == MAX:
        return extreme
    if op == SUM or op == MEAN:
        return total if op == SUM else total / n
    if op == STD:
        return np.sqrt(max(m2, 0.0) / (n - ddof)) if n > ddof else np.nan
    if n < 2:
        return np.nan
    # Constant values have zero slope but undefined correlation.
    # 常数序列的斜率为零, 但相关系数无定义.
    if op == SLOPE:
        return cross / time_m2
    if m2 <= 0:
        return np.nan
    return max(-1.0, min(1.0, cross / np.sqrt(time_m2 * m2)))


@njit(cache=True, parallel=True)
def reduce_events(bounds, rows, values, days, offset, count, minimum, op, ddof, fit=NO_FIT):
    """
    ===========================================================================
    Evaluate one window per event and fill daily results in parallel by column.

    Parameters
    ----------
    bounds : np.ndarray
        Cumulative offsets delimiting the events of each column.
    rows : np.ndarray
        Calendar row positions increasing within each column.
    values : np.ndarray
        Finite event values aligned with rows.
    days : int
        Number of rows in the output calendar.
    offset : int
        Number of newest events to skip.
    count : int
        Maximum number of preceding events to include after skipping.
    minimum : int
        Required window size, ignored for COUNT.
    op : int
        Operation code for the requested statistic.
    ddof : int
        Degrees of freedom deducted for STD.
    fit : tuple
        Normalization mode, ridge penalty and single-precision flag.

    Returns
    -------
    np.ndarray
        Float64 array of shape (columns, days). Before the first event, COUNT
        yields zero and all other operations yield NaN.
    ---------------------------------------------------------------------------
    每个事件计算一次窗口统计量, 按列并行填充每日结果.

    参数
    ----
    bounds : np.ndarray
        划分各列事件区间的累计偏移量.
    rows : np.ndarray
        各列内按升序排列的日历行号.
    values : np.ndarray
        与 rows 一一对应的有限事件值.
    days : int
        输出日历的行数.
    offset : int
        从最新事件起跳过的事件数.
    count : int
        跳过后向前最多选取的事件数.
    minimum : int
        所需的最小窗口长度, COUNT 忽略此限制.
    op : int
        指定统计量的运算代码.
    ddof : int
        STD 运算扣除的自由度.
    fit : tuple
        归一化方式,岭惩罚与单精度标记.

    返回
    ----
    np.ndarray
        形状为 (列数, 日历行数) 的 float64 数组. 首个事件之前, COUNT
        返回零, 其他运算返回 NaN.
    ---------------------------------------------------------------------------
    """
    out = np.empty((len(bounds) - 1, days), dtype=np.float64)
    for column in prange(len(bounds) - 1):
        begin, end = bounds[column], bounds[column + 1]
        first = rows[begin] if begin < end else days
        out[column, :first] = 0.0 if op == COUNT else np.nan
        for k in range(begin, end):
            # Convert newest-first offsets to [left, right) within this column.
            # 将从最新事件起算的偏移量转换为本列内按时间升序的 [left, right) 区间.
            right = k + 1 - offset
            left = max(begin, right - count)
            available = max(0, right - left)
            if op == COUNT:
                value = float(available)
            elif available < minimum:
                value = np.nan
            else:
                value = _stat(values, left, right, op, ddof, minimum, fit, count - available)
            stop = interval_stop(rows, k, end, days)
            out[column, rows[k]:stop] = value
    return out


@njit(cache=True, parallel=True)
def expand_events(bounds, rows, values, days, periods):
    """
    ===========================================================================
    Materialize daily event histories only for explicit values or to_frame calls.

    Parameters
    ----------
    bounds : np.ndarray
        Cumulative event offsets for each column.
    rows : np.ndarray
        Calendar row positions increasing within each column.
    values : np.ndarray
        Event values aligned with rows.
    days : int
        Total number of calendar rows.
    periods : int
        Number of event positions to retain per day.

    Returns
    -------
    np.ndarray
        Array of shape (columns, days, periods), ordered oldest to newest with
        leading NaNs where history is incomplete.
    ---------------------------------------------------------------------------
    仅在显式请求 values 或 to_frame 时展开每日事件历史.

    参数
    ----
    bounds : np.ndarray
        各列事件的累计偏移量.
    rows : np.ndarray
        各列内按升序排列的日历行号.
    values : np.ndarray
        与 rows 一一对应的事件值.
    days : int
        日历总行数.
    periods : int
        每日保留的事件位置数.

    返回
    ----
    np.ndarray
        形状为 (列数, 日历行数, 事件数) 的数组, 事件由早到晚排列,
        历史不足时在前端填充 NaN.
    ---------------------------------------------------------------------------
    """
    out = np.full((len(bounds) - 1, days, periods), np.nan)
    for column in prange(len(bounds) - 1):
        begin, end = bounds[column], bounds[column + 1]
        for k in range(begin, end):
            stop = interval_stop(rows, k, end, days)
            # Right-align this column's history so the last slot is always current.
            # 仅截取本列已有历史并右对齐, 确保末位始终对应当前事件.
            width = min(periods, k - begin + 1)
            for day in range(rows[k], stop):
                out[column, day, periods - width:] = values[k + 1 - width:k + 1]
    return out


EXPAND = -1


@njit(cache=True)
def _aggregate(snapshot, expiry, offset, count, op, ddof, minimum, fit):
    """
    ===========================================================================
    Map the requested lags to a newest-first snapshot. Expiry leaves empty
    slots at the recent end. Pass the overlap to the statistic oldest first.
    ---------------------------------------------------------------------------
    将请求的滞后区间映射到由新到旧的快照. 过期在最新端留下空位,
    仅将重叠区间按由旧到新的顺序交给统计函数.
    ---------------------------------------------------------------------------
    """
    # Positional queries cannot skip a missing endpoint. | 按位置取值时不得跳过缺失端点.
    if op in (LAG, DIFF, PCT) and offset < expiry:
        return np.nan
    start = max(0, offset - expiry)
    stop = offset + count - expiry
    if stop <= start:
        return 0.0 if op == COUNT else np.nan
    return _stat(snapshot[start:stop][::-1], 0, stop - start, op, ddof, minimum, fit, 0)


@njit(cache=True, parallel=True)
def write_snapshots(output, bounds, starts, due, time_bins, snapshots, minimum,
                   op, requested, width, ddof, required, fit):
    """
    ===========================================================================
    Write daily results in place, assigning each column to one worker.
    Reuse the same result until a new snapshot or expiry changes the window.
    time_bins maps calendar rows to ordered time units. due is the final unit
    with no expiry. minimum gates the snapshot, required gates the selected slice.
    ---------------------------------------------------------------------------
    按列并行写入日频结果, 每列由单个线程负责. 新快照生效或过期偏移改变前,
    同一区间内的交易日共用计算结果. time_bins 为单调递增的时间分组编号 (可重复),
    due 是最后一个无需偏移的编号. minimum 约束完整快照, required 约束所选区间.
    ---------------------------------------------------------------------------
    """
    days, periods = output.shape[1], snapshots.shape[1]
    empty = 0.0 if op == COUNT else np.nan
    for column in prange(output.shape[0]):
        begin, end = bounds[column], bounds[column + 1]
        first = starts[begin] if begin < end else days
        output[column, :first, :] = empty
        for i in range(begin, end):
            day = starts[i]
            limit = interval_stop(starts, i, end, days)
            while day < limit:
                offset = max(0, time_bins[day] - due[i])
                size = periods - offset
                if size < max(1, minimum):
                    break
                if minimum:
                    count = 0
                    for lag in range(size):
                        count += not np.isnan(snapshots[i, lag])
                    if count < minimum:
                        break  # Expiry only shrinks the window. | 继续过期只会缩短窗口.
                # Split at the next change in time offset. | 在时间偏移下次变化处切分区间.
                stop = limit
                if time_bins[limit - 1] > due[i] + offset:
                    stop = np.searchsorted(time_bins, due[i] + offset, side='right')
                if op != EXPAND:
                    value = _aggregate(snapshots[i], offset, requested, width, op, ddof, required, fit)
                    output[column, day:stop, 0] = value
                elif periods == 1:
                    output[column, day:stop, 0] = snapshots[i, 0]
                else:
                    for d in range(day, stop):
                        for lag in range(size):
                            output[column, d, size - 1 - lag] = snapshots[i, lag]
                        for lag in range(size, periods):
                            output[column, d, lag] = np.nan
                day = stop
            if day < limit:
                output[column, day:limit, :] = empty
