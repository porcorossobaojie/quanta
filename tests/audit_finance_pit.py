"""Recheck known leaks and independently reconstruct sampled dates from raw rows.

在已配置数据库的环境运行，复查历史泄漏并从指定日期以前的原始行独立重建截面。
"""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from quanta import flow


def reference(raw, table, date, columns, adjust, periods, shift):
    """Filter before pivoting | 先按可得性过滤，再按股票和报告期透视。"""
    visible = raw[raw.index.get_level_values(table.ann_dt).normalize() < date.normalize()]
    rows = visible.rename('value').reset_index().sort_values(table.ann_dt, kind='stable')
    rows['quarter'] = rows[table.report_period].dt.to_period('Q')
    rows = rows.drop_duplicates([table.code, 'quarter'], keep='last')
    amounts = rows.set_index([table.code, 'quarter']).value.replace(0, np.nan)
    newest = rows.groupby(table.code, observed=True).quarter.max().reindex(columns)
    expected = []
    for lag in range(1-periods, 1):
        target = newest.clip(lower=date.to_period('Q') - 1 - shift) + lag
        current = amounts.reindex(pd.MultiIndex.from_arrays([columns, target])).to_numpy()
        if adjust:
            previous = amounts.reindex(pd.MultiIndex.from_arrays([columns, target - 1])).to_numpy()
            current = np.where(target.dt.quarter == 1, current, current - previous)
        expected.append(current)
    return np.array(expected)


def audit(key, cases):
    source, names = next(iter(flow.astock.__columns_to_tables__(key).items()))
    table = getattr(flow.astock, source)
    raw = table.__read_from_internal__(names[0])
    adjust = not key.startswith('balance-')
    start = perf_counter()
    panel = flow.astock.finance(key, periods=4, shift=2, quarter_adj=3 if adjust else False)
    elapsed = perf_counter() - start
    dates = panel.index.get_level_values(0).unique()
    rows = panel.index.get_indexer(pd.MultiIndex.from_arrays([pd.to_datetime(cases.first_trade), cases.lag]))
    columns = panel.columns.get_indexer(cases.astock_code)
    assert (rows >= 0).all() and (columns >= 0).all()
    leaked = np.count_nonzero(~np.isnan(panel.to_numpy()[rows, columns]))
    assert leaked == 0, (key, leaked)
    checked = 0
    for date in dates[np.linspace(0, len(dates)-1, 12, dtype=int)]:
        expected = reference(raw, table, date, panel.columns, adjust, 4, 2)
        np.testing.assert_array_equal(panel.loc[date].to_numpy(), expected, err_msg=f'{key} {date}')
        checked += expected.size
    print(key, len(cases), 'resolved;', checked, 'cells PASS;', round(elapsed, 3), 's', flush=True)
    return checked


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('early_csv')
    data = pd.read_csv(parser.parse_args().early_csv)
    count = sum(audit(key, cases) for key, cases in data.groupby('field'))
    print('PASS:', len(data), 'historical cases;', count, 'sampled cells')
