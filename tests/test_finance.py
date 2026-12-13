"""Synthetic parity tests | 用小型财报和日历检查公告、生效与过期边界。"""
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from quanta.libs._flow._main._base import main as flow_source
from quanta.libs._flow._main._connect import main as table_source


class sample_table:
    """Use the original accounting code with in-memory rows | 原版报表逻辑，内存数据源。"""
    code = 'stock'
    trade_dt = 'date'
    ann_dt = 'announcement'
    report_period = 'report'
    start_date = '2021-04-01'
    __finance__ = table_source.__finance__
    __finance_periods_merge__ = table_source.__finance_periods_merge__

    def __init__(self, rows):
        days = pd.date_range('2021-01-01 15:00', '2024-05-31 15:00', name=self.trade_dt)
        self.calendar = SimpleNamespace(calendar_days=days, trade_days=days[days.weekday < 5])
        data = pd.DataFrame(rows, columns=['stock', 'announcement', 'report', 'value'])
        data.stock = pd.Categorical(data.stock, categories=['c', 'b', 'a', 'd'])
        data.announcement = pd.to_datetime(data.announcement, format='mixed')
        data.report = pd.to_datetime(data.report)
        self.raw = data.set_index(['announcement', 'report', 'stock']).value.astype(float)

    def __read_from_internal__(self, column):
        return self.raw


def check(table, **options):
    api = SimpleNamespace(source=table, __columns_to_tables__=lambda key: {'source': [key]})
    expected = table.__finance__('value', **options)
    old = flow_source.finance_old(api, 'value', **options)
    pd.testing.assert_frame_equal(expected, old, check_exact=True)
    with patch.object(table, '__finance__', side_effect=AssertionError('unexpected legacy call')):
        actual = flow_source.finance(api, 'value', **options)
    dates = table.calendar.trade_days
    dates = dates[dates >= table.start_date]
    assert actual.index.get_level_values(0).unique().equals(dates)
    assert len(actual) == len(dates) * options['periods']


def test_intervals():
    table = sample_table([
        ('a', '2020-12-20', '2020-09-30', 80),
        ('a', '2021-04-17', '2020-12-31', 100),
        ('a', '2021-04-17', '2021-03-31', 0),
        ('a', '2021-08-20 15:01', '2021-06-30', 160),
        ('a', '2022-04-20', '2021-12-31', 180),
        ('b', '2021-04-18', '2021-03-31', 60),
        ('b', '2021-08-21', '2021-06-30', np.nan),
        ('b', '2022-10-01', '2022-09-30', 30),
        ('c', '2021-05-01', '2021-03-31', 3),
        ('c', '2021-05-02', '2021-06-30', np.nan),
        ('d', '2025-01-01', '2024-12-31', 25),
    ])
    for periods in (1, 2, 4, 20):
        for shift in (-1, 0, 4):
            check(table, periods=periods, shift=shift)
            check(table, periods=periods, shift=shift, quarter_adj=3, drop_zero=False)
            check(table, periods=periods, shift=shift, quarter_adj=6, quarter_diff=2, min_periods=2)


def test_history_before_shift():
    """Fetch 22, shift and return 20 | 验证预取宽度、过期偏移和最终窗口。"""
    dates = pd.date_range(end='2021-03-31', periods=22, freq='QE')
    table = sample_table([('a', day + pd.Timedelta(days=10), day, i)
                          for i, day in enumerate(dates, start=1)])
    api = SimpleNamespace(source=table, __columns_to_tables__=lambda key: {'source': [key]})
    with patch.object(table, '__finance_periods_merge__', wraps=table.__finance_periods_merge__) as merge:
        for build in (partial(flow_source.finance_old, api), partial(flow_source.finance, api)):
            result = build('value', periods=20, shift=2)
            assert merge.call_args.args[1] == 22
            assert list(result.index.levels[1]) == list(range(-19, 1))
            daily = result['a'].unstack()
            before = pd.Timestamp('2021-04-12 15:00')
            after = pd.Timestamp('2022-01-03 15:00')
            np.testing.assert_array_equal(daily.loc[before], np.arange(3, 23))
            np.testing.assert_array_equal(daily.loc[after], np.r_[4:23, np.nan])
            masked = build('value', periods=20, shift=2, min_periods=20)
            assert masked['a'].unstack().loc[after].isna().all()
        assert merge.call_count == 2


if __name__ == '__main__':
    test_history_before_shift()
    test_intervals()
    print('PASS')
