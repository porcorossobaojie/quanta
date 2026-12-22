"""Event-time regression cases | 财报时点回归测试，不依赖旧财报引擎。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quanta.libs._flow._main._finance import finance


def run(rows, **options):
    days = pd.bdate_range('2024-01-01 15:00', '2025-12-31 15:00', name='date', normalize=False)
    data = pd.DataFrame(rows, columns=['stock', 'ann', 'period', 'amount'])
    data['ann'] = pd.to_datetime(data.ann, format='mixed')
    data['period'] = pd.to_datetime(data.period)
    raw = data.set_index(['stock', 'ann', 'period']).amount
    table = SimpleNamespace(code='stock', ann_dt='ann', report_period='period', trade_dt='date',
                            calendar=SimpleNamespace(trade_days=days), start_date=days[0],
                            __read_from_internal__=lambda name: raw)
    return finance(table, 'amount', **options).to_frame()


def at(panel, date, stock='a'):
    return panel.loc[pd.Timestamp(date + ' 15:00'), stock].to_numpy()


def test_late_report_and_weekend():
    rows = [('a', '2024-04-30', '2024-03-31', 100),
            ('a', '2024-05-25', '2023-12-31', 90),
            ('b', '2024-04-30', '2024-03-31', 8)]
    result = run(rows, periods=2, shift=2)
    np.testing.assert_array_equal(at(result, '2024-04-30'), [np.nan, np.nan])
    np.testing.assert_array_equal(at(result, '2024-05-24'), [np.nan, 100])
    np.testing.assert_array_equal(at(result, '2024-05-27'), [90, 100])
    np.testing.assert_array_equal(at(result, '2024-05-27', 'b'), [np.nan, 8])


def test_revisions_do_not_rewrite_history():
    rows = [('a', '2024-08-20 15:00', '2024-06-30', 200),
            ('a', '2024-04-20', '2024-03-31', 80),
            ('a', '2024-09-02', '2024-03-31', 90)]
    panel = run(rows, quarter_adj=3, periods=2)
    old = run(rows[:2], quarter_adj=3, periods=2)
    pd.testing.assert_frame_equal(old.loc[:'2024-09-02'], panel.loc[:'2024-09-02'], check_exact=True)
    np.testing.assert_array_equal(at(panel, '2024-09-02'), [80, 120])
    np.testing.assert_array_equal(at(panel, '2024-09-03'), [90, 110])


def test_missing_base_and_policy():
    rows = [('a', '2024-04-15', '2024-03-31', 10), ('a', '2024-10-15', '2024-09-30', 60),
            ('a', '2024-10-18', '2024-06-30', 35)]
    for policy, value in [('strict', np.nan), ('cumulative', 60), ('legacy', 50)]:
        x = run(rows, periods=3, quarter_adj=3, missing_policy=policy)
        np.testing.assert_array_equal(at(x, '2024-10-16'), [10, np.nan, value])
        np.testing.assert_array_equal(at(x, '2024-10-21'), [10, 25, 25])


def test_semiannual_and_same_day():
    rows = [('a', '2025-03-15', '2024-12-31', 250), ('a', '2025-03-15', '2024-06-30', 100)]
    x = run(rows, periods=3, quarter_adj=6, quarter_diff=2, shift=2)
    np.testing.assert_array_equal(at(x, '2025-03-17'), [100, np.nan, 150])
    x = run(rows, periods=3, quarter_adj=6, quarter_diff=2, min_periods=3)
    assert x.isna().all().all()


def test_expiry_zero_and_pre_start():
    rows = [('a', '2023-10-31', '2023-09-30', 10), ('a', '2024-01-02', '2023-12-31', 0)]
    x = run(rows, periods=2, shift=1)
    np.testing.assert_array_equal(at(x, '2024-01-01'), [np.nan, 10])
    np.testing.assert_array_equal(at(x, '2024-01-03'), [10, np.nan])
    y = run(rows, periods=2, shift=1, drop_zero=False)
    np.testing.assert_array_equal(at(y, '2024-07-01'), [0, np.nan])
    assert np.isnan(at(y, '2024-10-01')).all()
    assert run(rows, drop_zero=False).loc[pd.Timestamp('2024-01-03 15:00'), 'a'] == 0


def test_minimum_at_quarter_boundary_and_recovery():
    rows = [('a', '2024-04-20', '2024-03-31', 10),
            ('a', '2024-08-15', '2024-06-30', 30),
            ('a', '2024-10-15', '2024-09-30', 60)]
    panel = run(rows, periods=2, min_periods=2, quarter_adj=3)
    np.testing.assert_array_equal(at(panel, '2024-09-30'), [10, 20])
    assert np.isnan(at(panel, '2024-10-01')).all()
    assert np.isnan(at(panel, '2024-10-15')).all()
    np.testing.assert_array_equal(at(panel, '2024-10-16'), [20, 30])


@pytest.mark.parametrize('policy,expected', [('strict', np.nan), ('cumulative', 200), ('legacy', 200)])
def test_revised_base_becomes_missing(policy, expected):
    rows = [('a', '2024-04-20', '2024-03-31', 80),
            ('a', '2024-08-20', '2024-06-30', 200),
            ('a', '2024-09-02', '2024-03-31', np.nan)]
    panel = run(rows, periods=2, quarter_adj=3, missing_policy=policy)
    np.testing.assert_array_equal(at(panel, '2024-09-02'), [80, 120])
    np.testing.assert_array_equal(at(panel, '2024-09-03'), [np.nan, expected])


def test_no_visible_events():
    assert run([('a', '2026-01-01', '2025-12-31', 10)]).shape[1] == 0
    with pytest.raises(ValueError):
        run([], missing_policy='unknown')
