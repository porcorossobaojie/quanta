"""Replay a Q1 revision and check that it cannot change the past."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import duckdb
import pandas as pd

from quickstart import ENGINE


def demo():
    # Supply only the calendar required by the import-time data layer.
    days = pd.bdate_range('2024-04-01 15:00', '2024-09-06', normalize=False, name='date')
    with duckdb.connect('Sandbox.duckdb') as db:
        db.execute('create schema jq_data')
        db.register('calendar', pd.DataFrame({'trade_dt': days.normalize()}))
        db.execute('create table jq_data.aindexeodprices as select * from calendar')
    from quanta.libs._flow._main._finance import finance

    rows = pd.DataFrame({
        'stock': ['A', 'A', 'A'],
        'ann': pd.to_datetime(['2024-04-20', '2024-08-20', '2024-09-02']),
        'period': pd.to_datetime(['2024-03-31', '2024-06-30', '2024-03-31']),
        'profit': [80., 200., 90.],
    }).set_index(['stock', 'ann', 'period'])

    def replay(records):
        # An in-memory stand-in for a configured financial table.
        table = SimpleNamespace(code='stock', ann_dt='ann', report_period='period',
                                trade_dt='date', calendar=SimpleNamespace(trade_days=days),
                                start_date=days[0], __read_from_internal__=records.__getitem__)
        return finance(table, 'profit', quarter_adj=3, periods=2).to_frame()

    original, corrected = replay(rows.iloc[:2]), replay(rows)
    pd.testing.assert_frame_equal(original.loc[:'2024-09-02'], corrected.loc[:'2024-09-02'])
    selected = corrected.loc['2024-09-02':'2024-09-03', 'A'].unstack('period')
    assert selected.to_numpy().tolist() == [[80., 120.], [90., 110.]]
    print(selected)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp, chdir(tmp):
        Path('.env').mkdir()
        Path('.env/libs.yaml').write_text(ENGINE, encoding='utf-8')
        demo()
