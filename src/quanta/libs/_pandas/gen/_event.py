"""
===========================================================================
Build event-time windows from daily DataFrames without a financial data source.
---------------------------------------------------------------------------
直接使用日频 DataFrame 构建事件窗口, 无需金融数据源.
---------------------------------------------------------------------------
"""
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from . import _event_stats as stats
from ._window_fit import fit_options


def _integer(name, value, lower=0):
    """Validate an integer lower bound and reject booleans.
    校验整数下限, 排除布尔值.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lower:
        raise ValueError(f'{name} must be an integer >= {lower}')
    return int(value)


def _events(frame, mask, threshold):
    """
    ===========================================================================
    Select finite events and pack them in chronological order within each column.

    Parameters
    ----------
    frame : pd.DataFrame
        Numeric data with unique columns and a strictly increasing time index.
    mask : pd.DataFrame or None
        Boolean event flags aligned by label. Missing flags are false.
    threshold : float
        Strict lower bound on absolute change. Must be zero with a mask.

    Returns
    -------
    tuple of np.ndarray
        Column boundaries, calendar row positions and corresponding event values.
    ---------------------------------------------------------------------------
    筛选有限事件值, 在各列内按时间顺序紧凑存储.

    参数
    ----
    frame : pd.DataFrame
        列名唯一、时间索引严格递增的数值表.
    mask : pd.DataFrame 或 None
        按标签对齐的布尔事件标记, 缺失标记视为 False.
    threshold : float
        绝对变化量须严格大于此阈值. 指定掩码时须为零.

    返回
    ----
    tuple of np.ndarray
        各列在事件流中的边界、事件所在的日历行号及对应事件值.
    ---------------------------------------------------------------------------
    """
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('event index must be unique and increasing')
    if not frame.columns.is_unique:
        raise ValueError('event columns must be unique')
    if isinstance(frame.index, pd.MultiIndex):
        raise ValueError('expected a single time axis, not an expanded panel')
    if (not isinstance(threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(threshold) or threshold < 0):
        raise ValueError('threshold must be finite and non-negative')
    raw = frame.to_numpy(dtype=np.float64, na_value=np.nan, copy=False).T
    if mask is None:
        # Use the current value when the first row or a gap leaves no difference.
        # 首行或缺失间隔导致差分为空时, 用当前值代替差分.
        delta = np.empty_like(raw)
        delta[:, :1] = raw[:, :1]
        with np.errstate(invalid='ignore'):
            np.subtract(raw[:, 1:], raw[:, :-1], out=delta[:, 1:])
        np.copyto(delta, raw, where=np.isnan(delta))
        flags = np.abs(delta, out=delta) > threshold
    else:
        if threshold != 0:
            raise ValueError('specify either mask or threshold, not both')
        if not isinstance(mask, pd.DataFrame) or not all(is_bool_dtype(d) for d in mask.dtypes):
            raise TypeError('mask must be a boolean DataFrame')
        mask = mask.reindex(index=frame.index, columns=frame.columns, fill_value=False)
        flags = mask.to_numpy(dtype=bool, na_value=False, copy=True).T
    flags &= np.isfinite(raw)
    # On transposed flags, nonzero groups dates by column without a daily lag cube.
    # 标记转置后, nonzero 按原列依次提取事件日期, 无需展开每日滞后值.
    bounds = stats.group_bounds(flags.sum(axis=1))
    columns, rows = np.nonzero(flags)
    return bounds, rows, raw[columns, rows]


class _change_source:
    """
    ===========================================================================
    Store detected events alongside the original calendar and column labels.

    Parameters
    ----------
    frame : pd.DataFrame
        Daily observations in ascending time order.
    mask : pd.DataFrame or None
        Explicit event flags, or None for change detection.
    threshold : float
        Non-negative absolute change threshold, zero with an explicit mask.

    Returns
    -------
    _change_source
        Compact event source for reductions and explicit expansion.
    ---------------------------------------------------------------------------
    保存检测到的事件及原始日历和列标签.

    参数
    ----
    frame : pd.DataFrame
        按时间升序排列的日频观测值.
    mask : pd.DataFrame 或 None
        显式事件标记, 为 None 时按变化量检测事件.
    threshold : float
        非负的绝对变化量阈值, 指定掩码时为零.

    返回
    ----
    _change_source
        用于窗口统计和显式展开的紧凑事件源.
    ---------------------------------------------------------------------------
    """
    dropna = True
    single_index = False

    def __init__(self, frame, mask, threshold):
        """
        ===========================================================================
        Keep the original axes and detect events once.

        Parameters
        ----------
        frame : pd.DataFrame
            Daily observations supplying both axes.
        mask : pd.DataFrame or None
            Boolean event flags, or None to detect changes.
        threshold : float
            Absolute change threshold, zero with an explicit mask.

        Returns
        -------
        None
            Stores the labels and packed events on this source.
        ---------------------------------------------------------------------------
        保留原表坐标轴并一次性提取事件.

        参数
        ----
        frame : pd.DataFrame
            提供行列标签的日频观测表.
        mask : pd.DataFrame 或 None
            布尔事件标记, 为 None 时按变化量检测事件.
        threshold : float
            绝对变化量阈值, 指定掩码时为零.

        返回
        ----
        None
            将标签和紧凑存储的事件保存到当前事件源.
        ---------------------------------------------------------------------------
        """
        # Resolve after flow initialization. | 避免加载财务引擎时循环导入 flow.
        from quanta import flow
        self.level_name = flow.config.report_period
        self.index, self.columns = frame.index, frame.columns
        self.events = _events(frame, mask, threshold)

    def reduce(self, offset, count, minimum, op, ddof, fit=stats.NO_FIT):
        """
        ===========================================================================
        Compute a statistic at each event and carry it forward on the calendar.

        Parameters
        ----------
        offset : int
            Number of newest events to skip.
        count : int
            Maximum number of events to include.
        minimum : int
            Required observations for operations other than counting.
        op : int
            Operation code from _event_stats.
        ddof : int
            Degrees of freedom deducted for standard deviation.
        fit : tuple
            Normalization mode, ridge penalty and single-precision flag.

        Returns
        -------
        np.ndarray
            Daily results with shape (columns, dates).
        ---------------------------------------------------------------------------
        在每个事件发生时计算统计量, 并在日历上向后沿用该结果.

        参数
        ----
        offset : int
            从最新事件起跳过的事件数.
        count : int
            最多纳入的事件数.
        minimum : int
            除计数外各项运算所需的最少观测数.
        op : int
            _event_stats 中定义的运算代码.
        ddof : int
            计算标准差时扣除的自由度.
        fit : tuple
            归一化方式、岭惩罚与单精度标记.

        返回
        ----
        np.ndarray
            形状为 (列数, 日期数) 的每日统计结果.
        ---------------------------------------------------------------------------
        """
        return stats.reduce_events(*self.events, len(self.index), offset, count, minimum, op, ddof, fit)

    def expand(self, periods):
        """
        ===========================================================================
        Expand the most recent events for each calendar row.

        Parameters
        ----------
        periods : int
            Number of event slots per row.

        Returns
        -------
        np.ndarray
            Array of shape (columns, dates, periods), newest event last.
        ---------------------------------------------------------------------------
        为日历中的每一行展开最近的事件.

        参数
        ----
        periods : int
            每行保留的事件位置数.

        返回
        ----
        np.ndarray
            形状为 (列数, 日期数, 事件数) 的数组, 最新事件在末位.
        ---------------------------------------------------------------------------
        """
        return stats.expand_events(*self.events, len(self.index), periods)


class event_window:
    """
    ===========================================================================
    Build a separate event window for each column. Position zero denotes the
    latest event. Statistics select positions in [offset, offset + count).

    Parameters
    ----------
    frame : pd.DataFrame
        Daily values with unique columns and a strictly increasing time index.
    periods : int
        Maximum window width in events, at least one.
    mask : pd.DataFrame, optional
        Boolean flags aligned by label. Only finite values can be events.
    threshold : float, default 0.0
        Without a mask, select absolute changes strictly above this threshold.
        Use the value itself on the first row and after a missing value.
    min_periods : int, default 1
        Minimum valid observations for aggregate statistics, from 1 to periods.

    Returns
    -------
    event_window
        Window supporting daily statistics and explicit event histories.
    ---------------------------------------------------------------------------
    按列分别构建事件窗口. 位置 0 表示最新事件, 统计范围为左闭右开区间
    [offset, offset + count).

    参数
    ----
    frame : pd.DataFrame
        列名唯一、时间索引严格递增的日频数值表.
    periods : int
        窗口最多容纳的事件数, 至少为 1.
    mask : pd.DataFrame, 可选
        按标签对齐的布尔标记. 仅有限值可作为事件.
    threshold : float, 默认 0.0
        未指定掩码时, 仅选取绝对变化量严格大于阈值的观测.
        首行及前一行缺失时用当前值本身代替变化量.
    min_periods : int, 默认 1
        聚合统计所需的最少有效观测数, 取值为 1 至 periods.

    返回
    ----
    event_window
        支持逐日统计和显式展开事件历史的窗口对象.
    ---------------------------------------------------------------------------
    """

    def __init__(self, frame, periods, *, mask=None, threshold=0.0, min_periods=1):
        """
        ===========================================================================
        Validate the window sizes and bind a change-event source.

        Parameters
        ----------
        frame : pd.DataFrame
            Time-ordered daily observations.
        periods : int
            Positive number of event positions.
        mask : pd.DataFrame or None
            Boolean flags replacing change detection.
        threshold : float
            Non-negative change threshold, zero when mask is supplied.
        min_periods : int
            Required observations, between one and periods inclusive.

        Returns
        -------
        None
            Initializes the window in place.
        ---------------------------------------------------------------------------
        校验窗口大小并绑定变化事件源.

        参数
        ----
        frame : pd.DataFrame
            按时间升序排列的日频观测值.
        periods : int
            事件位置数, 须为正整数.
        mask : pd.DataFrame 或 None
            用于替代变化检测的布尔标记.
        threshold : float
            非负变化阈值, 指定 mask 时须为零.
        min_periods : int
            最少观测数, 介于 1 和 periods 之间, 含两端.

        返回
        ----
        None
            就地初始化窗口.
        ---------------------------------------------------------------------------
        """
        self.periods = _integer('periods', periods, 1)
        self.min_periods = _integer('min_periods', min_periods, 1)
        if self.min_periods > self.periods:
            raise ValueError('min_periods must not exceed periods')
        self._bind(_change_source(frame, mask, threshold))

    def _bind(self, source):
        """Adopt the event source and its output labels.
        绑定事件源并沿用其输出标签.
        """
        self._source = source
        self.index, self.columns = source.index, source.columns

    @classmethod
    def from_source(cls, source, periods, min_periods=1):
        """
        ===========================================================================
        Bind a prevalidated source without repeating validation or detection.

        Parameters
        ----------
        source : object
            Event source providing axes, reduction and expansion methods.
        periods : int
            Validated number of event positions.
        min_periods : int, default 1
            Validated minimum observation count.

        Returns
        -------
        event_window
            New window sharing the supplied source.
        ---------------------------------------------------------------------------
        绑定已校验的事件源, 跳过重复校验和事件检测.

        参数
        ----
        source : object
            提供坐标轴、统计和展开方法的事件源.
        periods : int
            已校验的事件位置数.
        min_periods : int, 默认 1
            已校验的最少观测数.

        返回
        ----
        event_window
            共享指定事件源的新窗口.
        ---------------------------------------------------------------------------
        """
        obj = cls.__new__(cls)
        obj.periods, obj.min_periods = periods, min_periods
        obj._bind(source)
        return obj

    def _reduce(self, op, count, offset, *, ddof=0, minimum=None, fit=stats.NO_FIT):
        """Validate the event slice and restore date-by-column labels after reduction.
        校验事件区间, 将统计结果转回日期为行、原列为列的表格.
        """
        # A missing count means the full width, not the remainder after offset.
        # 未指定 count 时使用完整窗口宽度, 而非扣除 offset 后的剩余宽度.
        offset = _integer('offset', offset)
        count = self.periods if count is None else _integer('count', count, 1)
        if offset + count > self.periods:
            raise ValueError('offset + count must not exceed periods')
        minimum = self.min_periods if minimum is None else minimum
        data = self._source.reduce(offset, count, minimum, op, ddof, fit)
        return pd.DataFrame(data.T, index=self.index, columns=self.columns)

    def lag(self, n=0):
        """
        ===========================================================================
        Look up a single event independently of min_periods.

        Parameters
        ----------
        n : int, default 0
            Event position from 0 (latest) to periods - 1 (oldest).

        Returns
        -------
        pd.DataFrame
            Event value at each date, or NaN if that position is unavailable.
        ---------------------------------------------------------------------------
        查询单个事件, 不受 min_periods 限制.

        参数
        ----
        n : int, 默认 0
            事件位置, 从 0 (最新) 到 periods - 1 (最早).

        返回
        ----
        pd.DataFrame
            各日期对应位置的事件值, 位置不存在时为 NaN.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.LAG, 1, n, minimum=1)

    def diff(self, n=1):
        """
        ===========================================================================
        Subtract lag(n) from the latest value, counting events rather than days.

        Parameters
        ----------
        n : int, default 1
            Event distance, from 0 to periods - 1.

        Returns
        -------
        pd.DataFrame
            Daily differences, NaN where either endpoint is missing.
        ---------------------------------------------------------------------------
        用最新事件值减去 lag(n), 间隔按事件而非交易日计算.

        参数
        ----
        n : int, 默认 1
            事件间隔, 取值为 0 至 periods - 1.

        返回
        ----
        pd.DataFrame
            每日事件差值, 任一端点缺失时为 NaN.
        ---------------------------------------------------------------------------
        """
        width = _integer('n', n) + 1
        return self._reduce(stats.DIFF, width, 0, minimum=width)

    def pct_change(self, n=1):
        """
        ===========================================================================
        Compute the fractional change as latest / lag(n) - 1.

        Parameters
        ----------
        n : int, default 1
            Event distance to the base value, from 0 to periods - 1.

        Returns
        -------
        pd.DataFrame
            Daily fractional changes, NaN for a zero base or missing endpoint.
        ---------------------------------------------------------------------------
        按最新事件值 / lag(n) - 1 计算相对变化率.

        参数
        ----
        n : int, 默认 1
            基期与最新事件的间隔, 取值为 0 至 periods - 1.

        返回
        ----
        pd.DataFrame
            以小数表示的每日变化率, 基数为零或端点缺失时为 NaN.
        ---------------------------------------------------------------------------
        """
        width = _integer('n', n) + 1
        return self._reduce(stats.PCT, width, 0, minimum=width)

    def count(self, count=None, *, offset=0):
        """
        ===========================================================================
        Count available observations without applying min_periods.

        Parameters
        ----------
        count : int, optional
            Positive window width, defaulting to periods.
        offset : int, default 0
            Newest events to skip. offset + count must not exceed periods.

        Returns
        -------
        pd.DataFrame
            Daily counts, zero when no observations are available.
        ---------------------------------------------------------------------------
        统计可用观测数, 不受 min_periods 限制.

        参数
        ----
        count : int, 可选
            窗口宽度, 须为正整数, 默认为 periods.
        offset : int, 默认 0
            从最新事件起跳过的个数, offset + count 须不超过 periods.

        返回
        ----
        pd.DataFrame
            每日观测数, 无可用观测时为零.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.COUNT, count, offset)

    def mean(self, count=None, *, offset=0):
        """
        ===========================================================================
        Average valid event values, giving each observation equal weight.

        Parameters
        ----------
        count : int, optional
            Positive window width, defaulting to periods.
        offset : int, default 0
            Newest events to skip. offset + count must not exceed periods.

        Returns
        -------
        pd.DataFrame
            Daily means, NaN with fewer than min_periods observations.
        ---------------------------------------------------------------------------
        对有效事件值计算等权算术平均数.

        参数
        ----
        count : int, 可选
            窗口宽度, 须为正整数, 默认为 periods.
        offset : int, 默认 0
            从最新事件起跳过的个数, offset + count 须不超过 periods.

        返回
        ----
        pd.DataFrame
            每日均值, 有效观测数少于 min_periods 时为 NaN.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.MEAN, count, offset)

    def sum(self, count=None, *, offset=0):
        """
        ===========================================================================
        Sum valid event values without counting intervening days.

        Parameters
        ----------
        count : int, optional
            Positive window width, defaulting to periods.
        offset : int, default 0
            Newest events to skip. offset + count must not exceed periods.

        Returns
        -------
        pd.DataFrame
            Daily sums, NaN with fewer than min_periods observations.
        ---------------------------------------------------------------------------
        对有效事件值求和, 不重复累计事件之间各日沿用的值.

        参数
        ----
        count : int, 可选
            窗口宽度, 须为正整数, 默认为 periods.
        offset : int, 默认 0
            从最新事件起跳过的个数, offset + count 须不超过 periods.

        返回
        ----
        pd.DataFrame
            每日合计值, 有效观测数少于 min_periods 时为 NaN.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.SUM, count, offset)

    def std(self, count=None, *, offset=0, ddof=1):
        """
        ===========================================================================
        Compute the standard deviation of valid event values.

        Parameters
        ----------
        count : int, optional
            Positive window width, defaulting to periods.
        offset : int, default 0
            Newest events to skip. offset + count must not exceed periods.
        ddof : int, default 1
            Non-negative correction to the divisor n - ddof for n valid values.

        Returns
        -------
        pd.DataFrame
            Daily deviations, NaN if n < min_periods or n <= ddof.
        ---------------------------------------------------------------------------
        计算有效事件值的标准差.

        参数
        ----
        count : int, 可选
            窗口宽度, 须为正整数, 默认为 periods.
        offset : int, 默认 0
            从最新事件起跳过的个数, offset + count 须不超过 periods.
        ddof : int, 默认 1
            非负自由度修正量, 有效观测数为 n 时除数为 n - ddof.

        返回
        ----
        pd.DataFrame
            每日标准差, n < min_periods 或 n <= ddof 时为 NaN.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.STD, count, offset, ddof=_integer('ddof', ddof))

    def min(self, count=None, *, offset=0):
        """
        ===========================================================================
        Find the smallest valid event value in the selected window.

        Parameters
        ----------
        count : int, optional
            Positive window width, defaulting to periods.
        offset : int, default 0
            Newest events to skip. offset + count must not exceed periods.

        Returns
        -------
        pd.DataFrame
            Daily minima, NaN with fewer than min_periods observations.
        ---------------------------------------------------------------------------
        查找所选窗口内最小的有效事件值.

        参数
        ----
        count : int, 可选
            窗口宽度, 须为正整数, 默认为 periods.
        offset : int, 默认 0
            从最新事件起跳过的个数, offset + count 须不超过 periods.

        返回
        ----
        pd.DataFrame
            每日最小值, 有效观测数少于 min_periods 时为 NaN.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.MIN, count, offset)

    def max(self, count=None, *, offset=0):
        """
        ===========================================================================
        Find the largest valid event value in the selected window.

        Parameters
        ----------
        count : int, optional
            Positive window width, defaulting to periods.
        offset : int, default 0
            Newest events to skip. offset + count must not exceed periods.

        Returns
        -------
        pd.DataFrame
            Daily maxima, NaN with fewer than min_periods observations.
        ---------------------------------------------------------------------------
        查找所选窗口内最大的有效事件值.

        参数
        ----
        count : int, 可选
            窗口宽度, 须为正整数, 默认为 periods.
        offset : int, 默认 0
            从最新事件起跳过的个数, offset + count 须不超过 periods.

        返回
        ----
        pd.DataFrame
            每日最大值, 有效观测数少于 min_periods 时为 NaN.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.MAX, count, offset)

    def variation(self, count=None, *, offset=0):
        """
        ===========================================================================
        Return the sample standard deviation after division by the window mean.
        A zero mean or fewer than two observations yields NaN.

        Parameters
        ----------
        count : int, optional
            Number of slots, defaulting to the full width.
        offset : int, default 0
            Number of recent slots to skip.

        Returns
        -------
        pd.DataFrame
            Daily variation for each column.
        ---------------------------------------------------------------------------
        先除以窗口均值再求样本标准差. 均值为零或有效观测不足两个时返回 NaN.

        参数
        ----
        count : int, 可选
            统计的位置数, 默认整个窗口.
        offset : int, 默认 0
            跳过的最近位置数.

        返回
        ----
        pd.DataFrame
            每列的日频变异系数.
        ---------------------------------------------------------------------------
        """
        return self._reduce(stats.VARIATION, count, offset)

    def slope(self, count=None, *, offset=0, normalize=None, min_periods=None, l2=0.0, dtype='float64'):
        """
        ===========================================================================
        Fit a slope on the original slot positions without expanding daily windows.

        Parameters
        ----------
        count, offset : int
            Window width (default: all slots) and number of recent slots to skip.
        normalize : None, 'mean' or 'abs_mean'
            Divide observations by the signed or absolute mean before fitting.
        min_periods : int, optional
            At least two valid observations and the source minimum are required.
        l2 : float
            Nonnegative ridge penalty for both intercept and slope.
        dtype : 'float32' or 'float64'
            Precision of scaled inputs and returned values.

        Returns
        -------
        pd.DataFrame
            Daily fitted slopes, preserving the original axes.
        ---------------------------------------------------------------------------
        按原始位置拟合斜率, 保留缺口, 不展开逐日窗口.

        参数
        ----
        count, offset : int
            窗口宽度 (默认全部位置) 与跳过的最近位置数.
        normalize : None, 'mean' 或 'abs_mean'
            不缩放、除以均值或除以均值绝对值.
        min_periods : int, 可选
            至少两个有效观测, 且须满足事件源的最小样本要求.
        l2 : float
            截距和斜率共用的非负岭惩罚.
        dtype : 'float32' 或 'float64'
            缩放后输入及结果的精度.

        返回
        ----
        pd.DataFrame
            与原表同轴的日频拟合斜率.
        ---------------------------------------------------------------------------
        """
        minimum, fit = fit_options(normalize, min_periods, l2, dtype)
        result = self._reduce(stats.FIT, count, offset, minimum=max(self.min_periods, minimum), fit=fit)
        return result.astype(dtype, copy=False)

    def trend(self, count=None, *, offset=0, method='corr', periods=None):
        """
        ===========================================================================
        Measure trend against event order from oldest to newest, not elapsed days.

        Parameters
        ----------
        count : int, optional
            Positive width, defaulting to the full window if periods is omitted.
        offset : int, default 0
            Newest events to skip. The selected range must fit the window.
        method : {'corr', 'slope'}, default 'corr'
            Pearson correlation or OLS slope per event position.
        periods : int, optional
            Alias for count matching df.f.trend. Specify at most one of the two.

        Returns
        -------
        pd.DataFrame
            Daily trends requiring at least max(2, min_periods) observations.
            Correlation is NaN for constant values.
        ---------------------------------------------------------------------------
        按事件从早到晚的顺序衡量趋势, 不使用实际相隔天数.

        参数
        ----
        count : int, 可选
            正整数宽度, 与 periods 均省略时使用完整窗口.
        offset : int, 默认 0
            从最新事件起跳过的个数, 所选区间须在窗口内.
        method : {'corr', 'slope'}, 默认 'corr'
            计算皮尔逊相关系数或每个事件位置的最小二乘回归斜率.
        periods : int, 可选
            为兼容 df.f.trend 设置的 count 别名, 两者最多指定一个.

        返回
        ----
        pd.DataFrame
            每日趋势, 至少需要 max(2, min_periods) 个有效观测.
            事件值恒定时相关系数为 NaN.
        ---------------------------------------------------------------------------
        """
        if periods is not None:
            if count is not None:
                raise ValueError('specify either count or periods, not both')
            count = periods
        if method not in ('corr', 'slope'):
            raise ValueError("method must be 'corr' or 'slope'")
        op = stats.CORR if method == 'corr' else stats.SLOPE
        return self._reduce(op, count, offset)

    @property
    def values(self):
        """
        ===========================================================================
        Expand event histories on each access without caching the result.

        Parameters
        ----------
        None

        Returns
        -------
        np.ndarray
            Array of shape (dates, columns, periods), with the latest event last
            and NaN in unavailable positions.
        ---------------------------------------------------------------------------
        每次访问时展开事件历史, 不缓存结果.

        参数
        ----
        无

        返回
        ----
        np.ndarray
            形状为 (日期数, 列数, 事件数) 的数组, 最新事件在末位,
            无可用数据的位置填充 NaN.
        ---------------------------------------------------------------------------
        """
        return self._source.expand(self.periods).swapaxes(0, 1)

    def to_frame(self, *, dropna=None):
        """
        ===========================================================================
        Stack event positions under each date, from oldest to newest.

        Parameters
        ----------
        dropna : bool, optional
            Drop rows missing across all columns. By default, change events drop
            empty rows while point-in-time sources retain the calendar.

        Returns
        -------
        pd.DataFrame
            Rows indexed by date and position (1 - periods through 0). Sources
            supporting a single index use dates alone when periods is one.
        ---------------------------------------------------------------------------
        在每个日期下按由早到晚的顺序逐行排列事件位置.

        参数
        ----
        dropna : bool, 可选
            是否删除所有列均缺失的行. 默认情况下, 变化事件源删除空行,
            时点数据源保留完整日历.

        返回
        ----
        pd.DataFrame
            按日期和事件位置 (1 - periods 至 0) 索引的表格. 若事件源支持
            单层索引且 periods 为 1, 则仅以日期为索引.
        ---------------------------------------------------------------------------
        """
        if dropna is None:
            dropna = self._source.dropna
        if self.periods == 1 and self._source.single_index:
            result = self.lag(0)
            return result.dropna(how='all') if dropna else result
        lags = pd.Index(range(1 - self.periods, 1), name=self._source.level_name)
        if self._source.single_index:
            lags = lags.astype(object)
        index = pd.MultiIndex.from_product([self.index, lags])
        # Put positions next to dates before flattening to match the index product.
        # 先将事件轴移到日期轴之后再合并两轴, 使行序与索引笛卡尔积一致.
        data = self.values.transpose(0, 2, 1).reshape(len(index), len(self.columns))
        panel = pd.DataFrame(data, index=index, columns=self.columns)
        return panel.dropna(how='all') if dropna else panel
