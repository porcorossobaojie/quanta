"""Position and reader defaults | 持仓及数据读取参数回归测试."""
from types import SimpleNamespace

import pandas as pd
import pytest

import quanta as qt
from quanta.libs._flow._main import _base as daily
from quanta.libs.utils import _options


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    monkeypatch.setattr(_options, '_state', _options._state)
    qt.reset_options()


def test_position_options_and_metadata():
    pd.f.set_options({'flow.cap.cash': 700, 'flow.cap.trade_cost': .002, 'flow.cap.unit': 'assets',
                      'flow.cap.state': 'settle', 'flow.cap.is_adj': False, 'flow.cap.untrade_limit': .03})
    position = pd.f.Series([100., -100.])
    assert position.trade_cost() == pytest.approx(.4)
    assert position.trade_cost(pct=0) == 0
    assert pd.f.Series([1.], state='settle', cash=0).cash == 0
    qt.reset_options()
    for item in (position, position.copy(), position.iloc[:1]):
        assert (item.cash, item.unit, item.state, item.is_adj) == (700, 'assets', 'settle', False)
        assert (item._trade_cost, item._untrade_limit) == (.002, .03)
        assert item._price_mapping['trade'] == 'avgprice'
    assert pd.f.Series([1.]).unit == 'weight'


def test_chain_snapshot_and_fee_switch(monkeypatch):
    frame = pd.DataFrame([[1.]], index=pd.to_datetime(['2024-01-03']),
                         columns=pd.Index(['a'], name='astock_code'))
    qt.set_options({'flow.cap.trade_cost': .002, 'flow.cap.cash': 900, 'flow.chain.cash': 5000,
                    'flow.chain.trade_cost': False, 'flow.test.cost': .003})
    chain = frame.f.chain()
    assert frame.f.test(0).cost == .003
    assert pd.f.unit(target=frame.iloc[0]).settle.cash == 900
    qt.set_options({'flow.cap.trade_cost': .004, 'flow.chain.cash': 5000, 'flow.chain.trade_cost': False})
    other = frame.f.chain()
    assert other is not chain
    assert other is frame.f.chain()
    monkeypatch.setattr(pd.f.Series, 'total_assets', lambda s: s.cash)
    for run, rate in [(chain, .002), (other, .004)]:
        unit = run()[frame.index[0]]
        assert unit.settle.cash == 5000
        assert unit._trade_cost is False
        for item in (unit.settle, unit.signal, unit.target):
            assert item._trade_cost == rate


def test_finance_policies(monkeypatch):
    reader = SimpleNamespace(__columns_to_tables__=lambda name: {'table': [name]}, table=object())
    monkeypatch.setattr(daily._finance, 'finance', lambda *args: args[-2:])
    qt.set_options({'flow.finance.drop_zero': False, 'flow.finance.missing_policy': 'legacy'})
    assert daily.main.finance(reader, 'amount') == (False, 'legacy')
    assert daily.main.finance(reader, 'amount', drop_zero=True, missing_policy='strict') == (True, 'strict')


def test_minute_reader(monkeypatch):
    from quanta.libs._mins import _base, _connect

    days = pd.date_range('2024-01-01', periods=6)
    calls = []
    def units(start, end, window):
        calls.append((start, end, window))
        return [end]

    calendar = SimpleNamespace(units=units, calendar_days=pd.Series(days, index=days))
    monkeypatch.setattr(_connect.main, 'calendar', calendar)
    monkeypatch.setattr(_connect.main, '__read_from_db__', lambda self, day: pd.DataFrame([[day]]))
    table = object.__new__(_connect.main)
    monkeypatch.setitem(_base.TABLE_DIC, 'sample', {'samplebar': table})
    qt.set_options({'mins.window': 3, 'mins.table': 'bar', 'mins.n': 2, 'mins.calendar': 'calendar_days'})
    reader = _base.main('sample')
    reader(days[0])
    assert calls[-1] == (None, days[0], 3)
    assert reader.window == table.window == 3
    reader.shift()
    assert calls[-1] == (None, days[2], 3)
    reader(days[3], window=None, start=days[1])
    assert calls[-1] == (days[1], days[3], None)
    reader(days[4], 2)
    assert reader.window == table.window == 2
    qt.set_options({'mins.window': 4})
    table(end=days[5])
    assert calls[-1] == (None, days[5], 4)
    assert table.window == 4


@pytest.mark.parametrize('key,value', [
    ('flow.cap.unit', 'unknown'), ('flow.cap.state', 'unknown'), ('flow.cap.trade_cost', True),
    ('flow.cap.untrade_limit', -1), ('mins.window', 0), ('mins.calendar', 'bad'),
    ('flow.finance.missing_policy', 'bad'), ('flow.finance.drop_zero', 0),
])
def test_invalid_options(key, value):
    before = qt.get_options()
    with pytest.raises((TypeError, ValueError)):
        qt.set_options({'flow.cap.cash': 77, key: value})
    assert qt.get_options() == before


def test_yaml_reader_groups(monkeypatch):
    from unittest.mock import Mock
    project = Mock()
    project.read_text.return_value = '''
flow:
    cap: {trade_cost: 0.001}
    finance: {missing_policy: cumulative}
mins:
    window: 3
'''
    monkeypatch.setattr(_options, '_project', project)
    qt.reload_options()
    assert qt.get_options('flow.finance.missing_policy') == 'cumulative'
    assert qt.get_options('mins.window') == 3
    assert pd.f.Series([1.])._trade_cost == .001
