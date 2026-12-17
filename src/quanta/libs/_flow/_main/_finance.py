"""Point-in-time financial statements | 按公告事件重建当时可见的财报窗口。"""
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
from numba import njit

from ..._pandas.gen.event import event_window
from ..._pandas.gen.event import _event_stats as stats


class _event_plan(NamedTuple):
    """
    ===========================================================================
    Group disclosures by stock and effective day. The first three arrays
    describe events; ends and starts describe batches.
    ---------------------------------------------------------------------------
    按股票及生效日分批. 前三个数组逐事件记录, ends 和 starts 逐批记录.
    ---------------------------------------------------------------------------
    """
    columns: pd.Index      # Sorted stock labels. | 排序后的股票代码.
    rows: np.ndarray       # Source positions in replay order. | 回放顺序对应的原始行号.
    stocks: np.ndarray     # Output column indices. | 输出列号.
    quarters: np.ndarray   # Calendar quarter ordinals. | 自然季度编号.
    ends: np.ndarray       # Exclusive batch ends. | 各批事件的右开边界.
    starts: np.ndarray     # Effective day indices. | 各批生效交易日下标.
    bounds: np.ndarray     # Batch boundaries by stock. | 各股票的批次边界.


def _plan_events(index, table, days, frequency, keep):
    """
    ===========================================================================
    Filter and sort disclosures once. Convert unique index dates before
    mapping them back to individual events via the MultiIndex codes.
    ---------------------------------------------------------------------------
    一次筛选并排序公告. 先转换索引层中的唯一日期, 再用多级索引编码映射回各事件.
    ---------------------------------------------------------------------------
    """
    stocks = index.get_level_values(table.code)
    ann = index.names.index(table.ann_dt)
    report = index.names.index(table.report_period)
    a, r = index.codes[ann], index.codes[report]
    announced = pd.DatetimeIndex(index.levels[ann])
    reports = pd.DatetimeIndex(index.levels[report])
    # Exclude the announcement date itself. | 严格从公告日之后的首个交易日起生效.
    effective = days.normalize().searchsorted(announced.normalize(), side='right')
    rows = np.flatnonzero(stocks.notna() & (a >= 0) & (r >= 0))
    if keep is not None:
        rows = rows[keep[rows]]
    ai, ri = a[rows], r[rows]
    valid = effective[ai] < len(days)
    valid &= reports.normalize()[ri] <= announced.normalize()[ai]
    if frequency:
        valid &= (reports.quarter.to_numpy() % frequency == 0)[ri]
    rows = rows[valid]
    columns = pd.Index(stocks[rows].unique(), name=table.code).sort_values()
    ids = columns.get_indexer(stocks[rows])
    order = np.lexsort((announced.asi8[a[rows]], ids))
    rows, ids = rows[order], ids[order]
    starts = effective[a[rows]]
    quarters = reports.to_period('Q').asi8[r[rows]]
    # Apply all same-day updates before taking one snapshot. | 同股同日生效的公告合并更新后再取快照.
    boundaries = (ids[1:] != ids[:-1]) | (starts[1:] != starts[:-1])
    ends = np.flatnonzero(np.r_[boundaries, True]) + 1 if len(rows) else np.empty(0, dtype=np.int64)
    bounds = stats.group_bounds(np.bincount(ids[ends - 1], minlength=len(columns)))
    return _event_plan(columns, rows, ids, quarters, ends, starts[ends - 1], bounds)


def _prepare_events(raw, table, days, first_quarter, drop_zero, legacy):
    """
    ===========================================================================
    Return the index plan and field values in replay order. Share only the
    plan across fields with the same index, calendar and quarter filter.
    ---------------------------------------------------------------------------
    返回索引计划及按回放顺序排列的字段值. 索引, 日历和季度筛选规则相同时,
    字段间仅共享索引计划, 不共享数值.
    ---------------------------------------------------------------------------
    """
    values = raw.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    # Dropping zero rows makes the timeline field-specific. | 旧口径删除零值行后, 各字段的事件序列可能不同.
    keep = values != 0 if legacy and drop_zero else None
    frequency = 0 if legacy or first_quarter == 1 else first_quarter
    key = (table.code, table.ann_dt, table.report_period, tuple(raw.index.names), frequency)
    cache = getattr(table, '__dict__', None) if keep is None else None
    cached = cache.get('_pit_index_plan') if cache is not None else None
    if (cached is not None and cached[0] is raw.index and cached[1] == key
            and cached[2].equals(days)):
        plan = cached[3]
    else:
        plan = _plan_events(raw.index, table, days, frequency, keep)
        if cache is not None:
            cache['_pit_index_plan'] = (raw.index, key, days.copy(deep=True), plan)
    # Mask zeros on a copy without dropping events. | 在高级索引生成的副本上置空零值, 保留事件.
    ordered = values[plan.rows]
    if drop_zero and not legacy:
        ordered[ordered == 0] = np.nan
    return plan, ordered


@njit(cache=True)
def _legacy_value(state, seen, pos, quarter, diff):
    """
    ===========================================================================
    Count disclosed quarters within the year, including rows with NaN.
    Keep the current total if the selected base is absent or missing.
    ---------------------------------------------------------------------------
    按年内已披露的季度倒数, 值为 NaN 的记录也占位置. 基期缺行或缺值时保留本期累计值.
    ---------------------------------------------------------------------------
    """
    current = state[pos]
    for distance in range(1, min(pos, quarter - 1) + 1):
        if seen[pos - distance]:
            diff -= 1
            if diff == 0:
                prior = state[pos - distance]
                return current if np.isnan(prior) else current - prior
    return current


@njit(cache=True)
def _period_value(state, pos, base, first_quarter, diff, cumulative):
    """
    ===========================================================================
    Keep the first period's total. For later periods subtract the exact
    calendar quarter in the same year or apply the missing-base policy.
    ---------------------------------------------------------------------------
    年内首期取累计值, 后续各期减去同年指定自然季度的累计值, 缺基期时按策略处理.
    ---------------------------------------------------------------------------
    """
    quarter = (base + pos) % 4 + 1
    current = state[pos]
    if quarter == first_quarter:
        return current
    if pos >= diff and quarter > diff and not np.isnan(state[pos - diff]):
        return current - state[pos - diff]
    return current if cumulative else np.nan


@njit(cache=True)
def _build_report_state(stocks, quarters, values, ends, width, first_quarter, diff, policy):
    """
    ===========================================================================
    Apply all disclosures in each batch before computing differences. Return
    the latest known quarter and a newest-first snapshot for each batch.
    ---------------------------------------------------------------------------
    同股同日生效的公告全部入账后再差分. 返回每批的最新已知报告期及由新到旧的季度快照.
    ---------------------------------------------------------------------------
    """
    snapshots = np.full((len(ends), width), np.nan)
    latest = np.empty(len(ends), dtype=np.int64)
    if not len(ends):
        return latest, snapshots
    base = quarters.min()
    state = np.full(quarters.max() - base + 1, np.nan)
    legacy = first_quarter != 0 and policy == 'legacy'
    cumulative = policy == 'cumulative'
    seen = np.zeros(len(state), dtype=np.bool_)
    # Levels need no second buffer. | 存量直接读取原始状态，流量缓存已差分值。
    adjusted = np.empty_like(state) if first_quarter else state
    begin = 0
    newest = -1
    for batch, end in enumerate(ends):
        if begin == 0 or stocks[begin] != stocks[begin - 1]:
            state[:] = np.nan
            if first_quarter:
                adjusted[:] = np.nan
            if legacy:
                seen[:] = False
            newest = -1
        # Late reports fill old slots without moving the window back. | 迟报只更新历史位置, 不回退窗口.
        for event in range(begin, end):
            pos = quarters[event] - base
            state[pos] = values[event]
            newest = max(newest, pos)
        latest[batch] = newest + base
        size = min(width, newest + 1)
        if legacy:
            # Late rows can change the row order. | 迟报会改变行距，旧口径仍重算整个窗口。
            for event in range(begin, end):
                seen[quarters[event] - base] = True
            for lag in range(size):
                pos = newest - lag
                quarter = (base + pos) % 4 + 1
                adjusted[pos] = _legacy_value(state, seen, pos, quarter, diff)
        elif first_quarter:
            # Only q and q + diff use the changed raw amount. | 修订只影响本期与引用它的后一期。
            for event in range(begin, end):
                pos = quarters[event] - base
                adjusted[pos] = _period_value(state, pos, base, first_quarter, diff, cumulative)
                if diff <= newest - pos:
                    adjusted[pos + diff] = _period_value(state, pos + diff, base, first_quarter, diff, cumulative)
        for lag in range(size):
            snapshots[batch, lag] = adjusted[newest - lag]
        begin = end
    return latest, snapshots


class _finance_source:
    """
    ===========================================================================
    Store quarterly snapshots rather than daily panels. Both reductions and
    full expansion use the same trading calendar and expiry rules.
    ---------------------------------------------------------------------------
    仅保存季度快照, 不缓存日频面板. 聚合与完整展开共用交易日历和过期规则.
    ---------------------------------------------------------------------------
    """
    dropna = False
    single_index = True

    def __init__(self, days, plan, level_name, due, snapshots, minimum):
        """
        =======================================================================
        Bind each batch to its effective day and last unshifted quarter.
        -----------------------------------------------------------------------
        绑定各批快照的生效交易日及最后一个无需过期偏移的季度.
        -----------------------------------------------------------------------
        """
        self.index, self.columns = days, plan.columns.copy()
        self.level_name = level_name
        self.bounds, self.starts = plan.bounds, plan.starts
        self.due, self.snapshots = due, snapshots
        self.trade_quarters = days.to_period('Q').asi8
        self.minimum = minimum

    def _compute(self, op, offset, count, ddof, required, fit=stats.NO_FIT):
        """
        =======================================================================
        Allocate one slot per stock and day for reductions. Only full
        expansion needs the original snapshot width.
        -----------------------------------------------------------------------
        聚合时每只股票每天只分配一个位置, 完整展开时才分配快照的全部宽度.
        -----------------------------------------------------------------------
        """
        width = self.snapshots.shape[1] if op == stats.EXPAND else 1
        data = np.empty((len(self.columns), len(self.index), width), dtype=np.float64)
        stats.write_snapshots(data, self.bounds, self.starts, self.due, self.trade_quarters,
                              self.snapshots, self.minimum, op, offset, count, ddof, required, fit)
        return data

    def reduce(self, offset, count, minimum, op, ddof, fit=stats.NO_FIT):
        """
        =======================================================================
        Reduce a range of quarter positions to one value per stock and day.

        Parameters
        ----------
        offset : int
            Starting lag, with zero at the newest slot.
        count : int
            Number of quarter positions to include.
        minimum : int
            Valid observations required by the selected statistic.
        op : int
            Operation code from the shared event statistics module.
        ddof : int
            Degrees of freedom adjustment for standard deviation.
        fit : tuple
            Normalization mode, ridge penalty and single-precision flag.

        Returns
        -------
        np.ndarray
            Two-dimensional result indexed by stock and trading day.
        -----------------------------------------------------------------------
        将指定季度区间归约为每只股票每个交易日的一个值.

        参数
        ----
        offset : int
            起始滞后期数, 0 表示最新位置.
        count : int
            纳入计算的季度位置数.
        minimum : int
            所选统计量要求的最少有效观测数.
        op : int
            共享事件统计模块中的运算代码.
        ddof : int
            计算标准差时扣除的自由度.
        fit : tuple
            归一化方式、岭惩罚与单精度标记.

        返回
        ----
        np.ndarray
            按股票和交易日排列的二维结果.
        -----------------------------------------------------------------------
        """
        return self._compute(op, offset, count, ddof, minimum, fit)[:, :, 0]

    def expand(self, periods):
        """
        =======================================================================
        Expand all snapshots onto the trading calendar.

        Parameters
        ----------
        periods : int
            Window length supplied by the caller. The stored snapshot width
            determines the actual output width.

        Returns
        -------
        np.ndarray
            Stock by trading day by quarter, ordered from oldest to newest.
        -----------------------------------------------------------------------
        将全部快照展开到交易日历上.

        参数
        ----
        periods : int
            调用方传入的窗口长度. 实际输出宽度由已保存的快照宽度决定.

        返回
        ----
        np.ndarray
            形状为 (股票数, 交易日数, 季度数) 的数组, 季度由旧到新排列.
        -----------------------------------------------------------------------
        """
        return self._compute(stats.EXPAND, 0, periods, 0, 0)


def finance(
    table,
    column: str,
    quarter_adj: int = False,
    quarter_diff: int = 1,
    shift: int = 0,
    periods: int = 1,
    min_periods: Optional[int] = None,
    drop_zero: bool = True,
    missing_policy: str = 'strict',
) -> event_window:
    """
    ===========================================================================
    Replay disclosures for one field, saving a snapshot per stock and effective
    day. A disclosure becomes visible only after its announcement date.

    Parameters
    ----------
    table : object
        Financial table providing indexed observations and a trading calendar.
    column : str
        Field name within the table.
    quarter_adj : bool or int, default False
        False or 0 keeps raw levels. For flows, 3, 6 or 12 sets the month
        ending the first reporting interval of each year. True means 3.
    quarter_diff : int, default 1
        Positive distance to the same-year base in calendar quarters,
        or in disclosed rows under the legacy policy.
    shift : int, default 0
        Add this many quarters to the expiry boundary, not the effective day.
    periods : int, default 1
        Positive snapshot width in calendar quarters, including missing slots.
    min_periods : int, optional
        Minimum valid values after expiry. None or 0 skips the full-window
        check. Statistical reductions require at least one valid value.
    drop_zero : bool, default True
        Mask raw zeros before differencing. In legacy mode remove those rows.
    missing_policy : str, default 'strict'
        If the exact base is missing, 'strict' yields NaN and 'cumulative'
        keeps the current total. 'legacy' uses disclosed rows without filtering
        quarters and keeps the total if the selected base is unavailable.

    Returns
    -------
    event_window
        Snapshot-backed window that allocates daily results only on request.
    ---------------------------------------------------------------------------
    回放单个字段的公告, 每只股票在每个生效日保存一份快照. 公告日当天尚不可见.

    参数
    ----
    table : object
        提供带索引的公告数据及交易日历的财务表.
    column : str
        表内字段名.
    quarter_adj : bool 或 int, 默认 False
        False 或 0 保留存量原值. 流量取 3, 6 或 12 指定年内首个统计期的结束月份.
        True 等同于 3.
    quarter_diff : int, 默认 1
        与同年基期的正整数间距, 按自然季度计, 旧口径按已披露记录数计.
    shift : int, 默认 0
        过期边界增加的季度数, 不改变公告生效日.
    periods : int, 默认 1
        快照保留的自然季度数, 须为正整数, 缺季仍占位置.
    min_periods : int, 可选
        过期偏移后所需的最少有效值数. None 或 0 跳过整窗检查,
        统计聚合仍至少需要一个有效值.
    drop_zero : bool, 默认 True
        差分前将原始零值置空, 旧口径下则删除对应记录.
    missing_policy : str, 默认 'strict'
        指定基期缺失时, 'strict' 返回 NaN, 'cumulative' 保留本期累计值.
        'legacy' 不筛选季度, 按已披露记录差分, 基期不可用时保留累计值.

    返回
    ----
    event_window
        基于公告快照的事件窗口, 查询时才分配日频结果数组.
    ---------------------------------------------------------------------------
    """
    if missing_policy not in ('strict', 'cumulative', 'legacy'):
        raise ValueError('missing_policy must be strict, cumulative or legacy')
    minimum = 0 if min_periods is None else min_periods
    if not all(isinstance(n, (int, np.integer)) for n in (periods, quarter_diff, shift, minimum)):
        raise TypeError('periods, quarter_diff, shift and min_periods must be integers')
    if periods < 1 or quarter_diff < 1 or minimum < 0:
        raise ValueError('periods and quarter_diff must be positive; min_periods must be non-negative')
    if quarter_adj is True:
        quarter_adj = 3
    if quarter_adj not in (0, 3, 6, 12):
        raise ValueError('quarter_adj must be False, 3, 6 or 12')
    first_quarter = int(quarter_adj) // 3
    days = pd.DatetimeIndex(table.calendar.trade_days, name=table.trade_dt).astype('datetime64[ns]')
    if table.start_date is not None:
        days = days[days >= pd.Timestamp(table.start_date)]
    if not days.is_monotonic_increasing or not days.normalize().is_unique:
        raise ValueError('trade_days must be sorted and unique by date')
    raw = table.__read_from_internal__(column)
    plan, values = _prepare_events(raw, table, days, first_quarter, drop_zero, missing_policy == 'legacy')
    # shift moves expiry without widening snapshots. | shift 仅调整过期边界, 不增加快照宽度.
    latest, snapshots = _build_report_state(plan.stocks, plan.quarters, values, plan.ends,
                                            periods, first_quarter, quarter_diff, missing_policy)
    source = _finance_source(days, plan, table.report_period, latest + 1 + shift, snapshots, minimum)
    return event_window.from_source(source, int(periods), max(1, int(minimum)))
