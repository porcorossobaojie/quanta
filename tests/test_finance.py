"""Synthetic finance API tests | 使用小型财报和日历检查当前 PIT 接口."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quanta.libs._flow._main._base import main as flow_source


class sample_table:
    """Use in-memory filing rows with a trading calendar | 使用内存财报行和交易日历."""
    code = 'stock'
    trade_dt = 'date'
    ann_dt = 'announcement'
    report_period = 'report'
    start_date = '2021-04-01'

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
    actual = flow_source.finance(api, 'value', **options).to_frame()
    dates = table.calendar.trade_days
    dates = dates[dates >= table.start_date]
    assert actual.index.get_level_values(0).unique().equals(dates)
    assert len(actual) == len(dates) * options.get('periods', 1)
    assert isinstance(actual.columns, pd.Index)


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
    """Fetch 22 quarters, shift and return 20 | 验证预取宽度、过期偏移和最终窗口."""
    dates = pd.date_range(end='2021-03-31', periods=22, freq='QE')
    table = sample_table([('a', day + pd.Timedelta(days=10), day, i)
                          for i, day in enumerate(dates, start=1)])
    api = SimpleNamespace(source=table, __columns_to_tables__=lambda key: {'source': [key]})
    result = flow_source.finance(api, 'value', periods=20, shift=2).to_frame()
    assert list(result.index.get_level_values(1).unique()) == list(range(-19, 1))
    daily = result['a'].unstack()
    before = pd.Timestamp('2021-04-12 15:00')
    after = pd.Timestamp('2022-01-03 15:00')
    np.testing.assert_array_equal(daily.loc[before], np.arange(3, 23))
    np.testing.assert_array_equal(daily.loc[after], np.r_[4:23, np.nan])
    masked = flow_source.finance(
        api, 'value', periods=20, shift=2, min_periods=20
    ).to_frame()
    assert masked.loc[after, 'a'].isna().all()


if __name__ == '__main__':
    test_history_before_shift()
    test_intervals()
    print('PASS')
