"""Point-in-time financial statements | 按公告事件重建当时可见的财报窗口。"""
from typing import Optional

import numpy as np
import pandas as pd
from numba import njit


def _prepare_events(raw, table, days, first_quarter, drop_zero, legacy):
    """Order events by stock and disclosure time | 先按股票、再按公告时间稳定排序。"""
    stocks = raw.index.get_level_values(table.code)
    announced = pd.DatetimeIndex(raw.index.get_level_values(table.ann_dt))
    reports = pd.DatetimeIndex(raw.index.get_level_values(table.report_period))
    values = raw.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    # Use the next trading DATE, even for announcements timestamped at midnight.
    # 即使公告时间是凌晨，也只能在公告日期之后的首个交易日使用。
    starts = days.normalize().searchsorted(announced.normalize(), side='right')
    valid = stocks.notna() & announced.notna() & reports.notna() & (starts < len(days))
    valid &= reports.normalize() <= announced.normalize()
    if first_quarter and not legacy:
        valid &= reports.quarter % first_quarter == 0
    if drop_zero:
        if legacy:
            valid &= values != 0
        else:
            values[values == 0] = np.nan
    rows = np.flatnonzero(valid)
    columns = pd.Index(stocks[rows].unique(), name=table.code).sort_values()
    ids = columns.get_indexer(stocks[rows])
    order = np.lexsort((announced.asi8[rows], ids))
    rows = rows[order]
    # Zero-based quarters: q % 4 == 0 is Q1. | 自然季度编号从 0 起算。
    quarters = reports[rows].to_period('Q').asi8
    return columns, ids[order], starts[rows], quarters, values[rows]


@njit
def _legacy_value(state, seen, pos, quarter, diff):
    """Difference visible rows within a year | 旧口径只按年内已披露记录数差分。"""
    current = state[pos]
    for distance in range(1, min(pos, quarter - 1) + 1):
        if seen[pos - distance]:
            diff -= 1
            if diff == 0:
                prior = state[pos - distance]
                return current if np.isnan(prior) else current - prior
    return current


@njit
def _period_value(state, pos, base, first_quarter, diff, cumulative):
    """Match a known calendar quarter | 按自然季度查基期，不跨年差分。"""
    quarter = (base + pos) % 4 + 1
    current = state[pos]
    if quarter == first_quarter:
        return current
    if pos >= diff and quarter > diff and not np.isnan(state[pos - diff]):
        return current - state[pos - diff]
    return current if cumulative else np.nan


@njit
def _build_report_state(stocks, quarters, values, ends, width, first_quarter, diff, policy):
    """Snapshot each batch after all updates | 每只股票同一生效日的公告全部入账后再生成快照。"""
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


@njit
def _write_windows(output, stocks, starts, stops, due, trade_quarters, snapshots, minimum):
    """Materialize non-overlapping intervals | 按区间展开，先偏移再截取，最后检查有效期数。"""
    periods = output.shape[2]
    for i in range(len(stocks)):
        day = starts[i]
        while day < stops[i]:
            offset = max(0, trade_quarters[day] - due[i])
            size = periods - offset
            if size <= 0:
                break
            # Split only when the offset changes. | 下次偏移或新公告生效前，窗口完全相同。
            stop = stops[i]
            if trade_quarters[stop - 1] > due[i] + offset:
                stop = np.searchsorted(trade_quarters, due[i] + offset, side='right')
            if minimum > 0:
                count = 0
                for lag in range(size):
                    count += not np.isnan(snapshots[i, lag])
                if count < minimum:
                    break  # Later offsets only shorten this window. | 后续只会丢失更多期。
            stock = stocks[i]
            for d in range(day, stop):
                for lag in range(size):
                    output[stock, d, size - 1 - lag] = snapshots[i, lag]
            day = stop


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
) -> pd.DataFrame:
    """Build daily panels without future announcements | 从原始公告流独立生成日频财报。"""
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
    columns, stocks, starts, quarters, values = _prepare_events(
        raw, table, days, first_quarter, drop_zero, missing_policy == 'legacy')
    # Group by (stock, effective trading day), including announcements before the start date.
    # 将起始日前历史一并纳入首日状态，周末连续公告也只产生一个快照。
    boundaries = (stocks[1:] != stocks[:-1]) | (starts[1:] != starts[:-1])
    ends = np.flatnonzero(np.r_[boundaries, True]) + 1 if len(stocks) else np.empty(0, dtype=np.int64)
    width = periods + max(0, int(shift))
    latest, snapshots = _build_report_state(stocks, quarters, values, ends, width,
                                            first_quarter, quarter_diff, missing_policy)
    stocks, starts = stocks[ends - 1], starts[ends - 1]
    stops = np.full(len(starts), len(days), dtype=np.int64)
    stops[:-1] = np.where(stocks[:-1] == stocks[1:], starts[1:], len(days))
    output = np.full((len(columns), len(days), periods), np.nan)
    _write_windows(output, stocks, starts, stops, latest + 1 + shift,
                   days.to_period('Q').asi8, snapshots, minimum)
    index = days
    if periods > 1:
        lags = pd.Index(range(1 - periods, 1), dtype=object, name=table.report_period)
        index = pd.MultiIndex.from_product([days, lags])
    return pd.DataFrame(output.reshape(len(columns), len(index)).T, index=index, columns=columns)
