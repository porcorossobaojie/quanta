"""Shared pandas accessor defaults | 运行时参数回归测试."""
import numpy as np
import pandas as pd
import pytest

import quanta as qt
from quanta.libs._flow._extra_pandas import core


@pytest.fixture(autouse=True)
def reset_options():
    qt.reset_options()
    yield
    qt.reset_options()


@pytest.fixture
def project_yaml():
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(suffix='.yaml', delete=False) as file:
        path = Path(file.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def test_yaml_reload_and_rollback(monkeypatch, project_yaml):
    from quanta.libs.utils import _options

    project = project_yaml
    monkeypatch.setattr(_options, '_project', project)
    monkeypatch.setattr(_options, '_state', _options._state)
    scores = pd.DataFrame([[1., 2., 3., 4.]])
    accessor = scores.gen
    project.write_text('gen: {rule: 2}\nflow: {not_st: {value: null}}\n', encoding='utf-8')
    pd.f.reload_options()
    assert accessor.group().iloc[0].tolist() == [1, 1, 2, 2]
    assert qt.get_options('flow.not_st.value') is None
    qt.set_options({'gen.rule': 4})
    assert qt.get_options('gen.rule', default=True) == pd.f.default_options['gen.rule'] == 2
    assert accessor.group().iloc[0].tolist() == [1, 2, 3, 4]
    project.write_text('gen: {rule: 1}\nflow: {test: {limit: 0}}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='flow.test.limit'):
        qt.reload_options(project)
    assert qt.get_options('gen.rule') == 4
    pd.f.reset_options()
    assert qt.get_options('gen.rule') == 2
    project.write_text('gen: {rule: 1}\n', encoding='utf-8')
    qt.reload_options(project)
    assert accessor.group().iloc[0].tolist() == [1, 1, 1, 1]
    assert qt.get_options('flow.not_st.value') == 1


def test_nested_yaml(monkeypatch, project_yaml):
    from quanta.libs.utils import _options

    monkeypatch.setattr(_options, '_state', _options._state)
    project_yaml.write_text('''
flow:
    test: {shift: 2}
    not_st: {value: null}
gen: {rule: 5}
returns: {shift: 0}
stats:
    neutral: {l2: 0}
''', encoding='utf-8')
    pd.f.reload_options(project_yaml)
    assert qt.get_options('flow.test.shift') == 2
    assert qt.get_options('flow.not_st.value') is None
    assert pd.f.options['returns.shift'] == 0
    assert pd.f.options['stats.neutral.l2'] == 0
    assert pd.DataFrame([[1, 2, 3, 4, 5]]).gen.group().iloc[0].tolist() == [1, 2, 3, 4, 5]
    project_yaml.write_text('gen: {unknown: 9}', encoding='utf-8')
    with pytest.raises(ValueError, match='gen'):
        qt.reload_options(project_yaml)
    assert qt.get_options('gen.rule') == 5


def test_group_binding_signature_and_precedence():
    from inspect import signature
    from quanta.libs.utils import defaults

    def example(rule, /, order=False, *args, shift=1, **kwargs):
        return rule, order, args, shift, kwargs

    wrapped = defaults('gen', 'returns')(example)
    assert signature(wrapped) == signature(example)
    qt.set_options({'gen.rule': 5, 'gen.order': True, 'returns.shift': 2})
    assert wrapped(3) == (3, True, (), 2, {})
    assert wrapped(3, False, 7, 8, shift=0) == (3, False, (7, 8), 0, {})
    assert wrapped(3, False, 7, 8) == (3, False, (7, 8), 2, {})
    with pytest.raises(TypeError):
        wrapped()
    with pytest.raises(KeyError, match='missing'):
        defaults('missing')(example)
    with pytest.raises(ValueError, match='shift'):
        defaults('flow.test', 'returns')(example)


def test_direct_and_accessor_options():
    data = pd.DataFrame([[1.], [1.]])
    qt.set_options({'flow.chain.cash': 125, 'flow.chain.trade_cost': False, 'flow.test.shift': 0, 'flow.test.cost': 0})
    direct = pd.f.chain(data)
    assert (direct.cash, direct.trade_cost) == (125, False)
    assert data.f.chain().cash == direct.cash
    assert core.test(data).cost == data.f.test().cost == 0
    assert core.test(data)._internal_data.index.equals(data.index)


@pytest.mark.parametrize('default', [False, True])
def test_option_lookup_and_snapshot(default):
    original = qt.get_options('gen.rule')
    qt.set_options({'gen.rule': original + 1})
    snapshot = qt.get_options(default=default)
    assert snapshot['gen.rule'] == (original if default else original + 1)
    assert qt.get_options(None, default=default) == snapshot
    for key, value in snapshot.items():
        assert qt.get_options(key, default=default) == value
    for key in ('', 'unknown'):
        with pytest.raises(KeyError):
            qt.get_options(key, default=default)


def test_shared_options_incremental_update_and_reset():
    defaults = qt.get_options(default=True)
    pd.f.set_options({'flow.test.cost': 0, 'flow.chain.trade_cost': False})
    qt.set_options({'gen.rule': 2})
    qt.set_options({})
    assert pd.f.options['flow.test.cost'] == 0
    assert qt.get_options('flow.chain.trade_cost') is False
    assert pd.f.options['gen.rule'] == 2
    for snapshot in (pd.f.options, pd.f.default_options):
        with pytest.raises(TypeError):
            snapshot['gen.rule'] = 3
    qt.get_options()['gen.rule'] = 3
    qt.get_options(default=True)['gen.rule'] = 3
    assert qt.get_options('gen.rule') == 2
    pd.f.reset_options()
    assert qt.get_options() == pd.f.default_options == defaults


@pytest.mark.parametrize('key, value, error', [
    ('flow.test.shift', True, TypeError), ('flow.chain.cash', -1, ValueError),
    ('flow.chain.trade_cost', 1, TypeError), ('flow.test.limit', 0, ValueError),
    ('flow.test.limit', 1.01, ValueError), ('flow.test.cost', np.nan, ValueError),
    ('stats.neutral.l2', np.inf, ValueError), ('gen.rule', 0, ValueError),
    ('stats.standard.method', 'unknown', ValueError), ('unknown', 1, ValueError),
])
def test_atomic_validation(key, value, error):
    qt.set_options({'flow.test.limit': 1})
    before = qt.get_options()
    with pytest.raises(error):
        qt.set_options({'gen.order': True, key: value})
    assert qt.get_options() == before


def test_shared_signal_and_explicit_arguments(monkeypatch):
    days = pd.bdate_range('2024-01-01', periods=5)
    scores = pd.DataFrame([[1., 2., 3., 4.]] * 5, index=days)
    ret = scores / 100
    monkeypatch.setitem(core.__instance__, 'astock', lambda key: ret)
    def mask(limit, drop_st, tradestatus, portfolio_type):
        assert (limit, drop_st, tradestatus) == (5, None, False)
        return scores.notna()
    monkeypatch.setattr(core, 'filtered', mask)
    qt.set_options({'gen.rule': 2, 'returns.shift': 2, 'flow.listing.limit': 5,
                    'flow.not_st.value': None, 'flow.filtered.tradestatus': False})
    groups = scores.gen.group()
    assert groups.iloc[0].tolist() == [1, 1, 2, 2]
    assert scores.gen.group(4).iloc[0].tolist() == [1, 2, 3, 4]
    port = scores.f.port(portfolio_type='astock')
    pd.testing.assert_frame_equal(port, scores.gen.group_return(ret))
    pd.testing.assert_frame_equal(port, groups.gen.portfolio(ret))
    assert port.index.equals(days[2:])
    assert scores.f.ic(portfolio_type='astock').dropna().index.equals(port.index)
    assert scores.f.ic(0, portfolio_type='astock').dropna().index.equals(days)
    assert scores.f.port(ret, shift=0, rule=4).shape == (5, 4)


def test_flow_schema_and_rejected_legacy_keys(monkeypatch, project_yaml):
    from quanta.libs.utils import _options
    monkeypatch.setattr(_options, '_state', _options._state)
    project_yaml.write_text('''
flow:
    listing: {limit: 21}
    not_st: {value: null}
    tradestatus: {periods: 4, min_periods: 1}
    ir: {periods: 8}
    cap: {trade_cost: 0.005}
    chain: {cash: 55}
    test: {shift: 0}
''', encoding='utf-8')
    qt.reload_options(project_yaml)
    current = qt.get_options()
    assert current['flow.listing.limit'] == 21
    assert current['flow.not_st.value'] is None
    assert not any(k.startswith(('test.', 'cap.', 'chain.', 'filter.')) for k in current)
    assert pd.f.Series([1.])._trade_cost == .005
    assert pd.DataFrame([[1.]]).f.chain().cash == 55
    assert qt.get_options('flow.test.shift') == 0
    with pytest.raises(KeyError):
        qt.get_options('chain.cash')
    with pytest.raises(ValueError, match='chain.cash'):
        qt.set_options({'flow.chain.cash': 2, 'chain.cash': 1})
    for invalid in ('_pandas: {}', '_flow: {}', 'gen.rule: 3', 'flow: {test: {cost: 0, bad: 1}}'):
        project_yaml.write_text(invalid, encoding='utf-8')
        with pytest.raises(ValueError, match='unknown option'):
            qt.reload_options(project_yaml)
    assert qt.get_options() == current


def test_flow_filter_paths_and_cache(monkeypatch, request):
    from quanta.libs._flow._main import _base
    from types import SimpleNamespace
    days = pd.bdate_range('2024-01-02', periods=8)
    scores = pd.DataFrame([[1., 2., 3., 4.]] * 8, index=days,
                          columns=pd.Index(list('abcd'), name='astock_code'))
    status = scores.eq(-1)
    status.iloc[2, 0] = True
    ret = scores / 100
    calls = []

    class Source:
        def listing(self, limit):
            calls.append(('listing', limit))
            return scores.notna()

        def not_st(self, value):
            calls.append(('st', value))
            return scores.ne(4) if value == 2 else scores.notna()

        def __call__(self, key):
            return status if key == core.config.status.tradestatus else ret

    for fn in (core.filtered, core.not_st, core.enstatus, core.listing):
        clear = fn.__wrapped__.cache_clear
        clear()
        request.addfinalizer(clear)
    source = Source()
    monkeypatch.setitem(core.__instance__, 'astock', source)
    opts = {'flow.listing.limit': 7, 'flow.not_st.value': 2, 'flow.ir.periods': 3,
            'flow.tradestatus.periods': None,
            'returns.shift': 0, 'gen.rule': 2}
    qt.set_options(opts)
    reader = SimpleNamespace(portfolio_type='astock', _astock_listing=lambda limit: limit)
    assert _base.main.listing(reader) == 7 and _base.main.listing(reader, 0) == 0
    assert scores.f.listing().equals(scores)
    assert scores.f.not_st()['d'].isna().all()
    assert scores.f.filtered().notna().equals(core.filtered())
    assert ('listing', 7) in calls and ('st', 2) in calls
    assert core.filtered().iloc[0, 0]
    qt.set_options({**opts, 'flow.tradestatus.periods': 3, 'flow.tradestatus.min_periods': 1})
    mask = core.filtered()
    assert not mask.iloc[0, 0] and mask.iloc[1, 0]
    assert scores.f.filtered().notna().equals(mask)
    assert scores.f.filtered(periods=None).notna().iloc[0, 0]
    assert scores.f.tradestatus().notna().equals(core.enstatus())
    assert scores.f.filtered(drop_st=None)['d'].notna().iloc[-1]
    assert pd.isna(scores.f.ic().iloc[0]) and pd.notna(scores.f.ic().iloc[1])
    pd.testing.assert_series_equal(scores.f.ic(), core.ic(scores))
    pd.testing.assert_frame_equal(scores.f.port(), scores.where(mask).gen.group_return(ret))
    qt.set_options({**opts, 'flow.not_st.value': None})
    assert scores.f.filtered()['d'].notna().all()
    assert scores.f.filtered(drop_st=2)['d'].isna().all()
    pd.testing.assert_frame_equal(scores.f.not_st(), scores)
    assert scores.f.not_st(2)['d'].isna().all()
    values = pd.Series(range(8), index=days, dtype=float)
    monkeypatch.setattr(type(scores.f), 'ic', lambda self, **kw: values)
    pd.testing.assert_series_equal(scores.f.ir(), core.ir(values, periods=3))
    pd.testing.assert_series_equal(scores.f.ir(periods=5), core.ir(values, periods=5))


def test_default_trading_window(monkeypatch, request):
    assert qt.get_options('flow.listing.limit') == qt.get_options('flow.tradestatus.periods') == 126
    days = pd.bdate_range('2024-01-01', periods=127)
    halted = pd.DataFrame(False, index=days, columns=pd.Index(['a'], name='astock_code'))
    halted.iloc[1:64] = True
    scores = halted.astype(float) + 1
    clear = core.enstatus.__wrapped__.cache_clear
    clear()
    request.addfinalizer(clear)
    monkeypatch.setitem(core.__instance__, 'astock', lambda key: halted)
    # Day 126 has 63 tradable days; on day 127 the first tradable day drops out.
    assert not scores.f.tradestatus().iloc[-2:, 0].notna().any()
    assert scores.f.tradestatus(periods=None).iloc[-2:, 0].notna().all()
    halted.iloc[1] = False
    clear()
    assert scores.f.tradestatus().iloc[-2:, 0].notna().all()
    halted.iloc[-1] = True
    clear()
    assert pd.isna(scores.f.tradestatus().iloc[-1, 0])


def test_nullable_st_mask(monkeypatch, request):
    from types import SimpleNamespace
    from quanta.libs._flow._main import _base

    days = pd.date_range('2024-01-01', periods=2, name='date')
    key = _base.config.status.not_st
    raw = pd.DataFrame({'date': [days[1]] * 2, 'code': ['a', 'b'], key: [301001, 301002]})
    table = SimpleNamespace(index_keys=['date', 'code'], code='code', __read__=lambda: raw)
    monkeypatch.setattr(_base, 'meta_table', SimpleNamespace(
        calendar=SimpleNamespace(calendar_days=days, trade_days=days), start_date=days[0]))
    reader = object.__new__(_base.main)
    reader.fixture = table
    reader.__columns_to_tables__ = lambda column: {'fixture': [column]}
    request.addfinalizer(reader.not_st.__wrapped__.cache_clear)
    normal = reader.not_st()
    assert normal.iloc[1].tolist() == [True, False]
    assert not reader.not_st(0).any().any()
    qt.set_options({'flow.not_st.value': None})
    expected = pd.DataFrame(True, index=normal.index, columns=normal.columns)
    pd.testing.assert_frame_equal(reader.not_st(), expected)
    pd.testing.assert_frame_equal(reader.not_st(1), normal)
    unnamed = pd.DataFrame([[1., np.nan]])
    pd.testing.assert_frame_equal(unnamed.f.not_st(), unnamed)
    assert 'flow.filtered.not_st' not in qt.get_options()
    with pytest.raises(TypeError):
        qt.set_options({'flow.not_st.value': False})
    qt.reset_options()
    pd.testing.assert_frame_equal(reader.not_st(), normal)
    pd.testing.assert_frame_equal(reader.not_st(None), expected)


def test_standard_method_and_explicit_override():
    data = pd.DataFrame([[1., 2., 3.]])
    original = data.stats.standard()
    qt.set_options({'stats.standard.method': 'uniform'})
    pd.testing.assert_frame_equal(data.stats.standard(), data.rank(axis=1, pct=True) * 10 - 5)
    pd.testing.assert_frame_equal(data.stats.standard('gauss'), original)
    pd.testing.assert_series_equal(data.iloc[0].stats.standard(), data.stats.standard().iloc[0])


def test_backtest_and_chain_defaults():
    days = pd.bdate_range('2024-01-01', periods=4)
    pos = pd.DataFrame([[1., 2.]] * 4, index=days)
    original = pos.f.chain()
    qt.set_options({'flow.test.shift': 2, 'flow.test.cost': .002, 'flow.test.limit': .05,
                    'flow.chain.cash': 25000, 'flow.chain.trade_cost': False})
    engine = pos.f.test()
    assert engine._internal_data.index.equals(days[2:])
    assert (engine.cost, engine.limit) == (.002, .05)
    chain = pos.f.chain()
    assert (chain.cash, chain.trade_cost) == (25000, False)
    assert chain is not original
    assert pos.f.chain(10000, True) is original
    explicit = pos.f.test(0, cost=0, limit=.01)
    assert explicit._internal_data.index.equals(days)
    assert (explicit.cost, explicit.limit) == (0, .01)


def test_conditional_groups():
    panel = pd.DataFrame([[1., 2., 3., 4.]])
    factors = pd.concat({'a': panel, 'b': panel}, axis=1)
    qt.set_options({'gen.rule': 2, 'gen.order': True})
    assert factors.gen.group().iloc[0].tolist() == ['1_1', '1_2', '2_1', '2_2']
    assert factors.gen.group(order=False).iloc[0].tolist() == ['1_1', '1_1', '2_2', '2_2']


def test_portfolio_options():
    days = pd.bdate_range('2024-01-01', periods=4)
    groups = pd.DataFrame([[1, 1]] * 4, index=days)
    ret = pd.DataFrame([[.1, .3], [.2, .4], [.4, .6], [.8, 1.]], index=days)
    weight = pd.DataFrame([[1., 0.], [0., 1.]] * 2, index=days)
    qt.set_options({'returns.fillna': False})
    sparse = groups.iloc[::2]
    assert sparse.gen.portfolio(ret).index.equals(days[[2]])
    assert sparse.gen.portfolio(ret, fillna=True).index.equals(days[1:])
    qt.reset_options()
    qt.set_options({'returns.roll': 2})
    np.testing.assert_allclose(groups.gen.portfolio(ret).iloc[:, 0], [.4, .7, np.nan])
    qt.reset_options()
    qt.set_options({'returns.weight_shift': 1})
    np.testing.assert_allclose(groups.gen.portfolio(ret, weight).iloc[:, 0], [.2, .6, .8])
    qt.reset_options()
    qt.set_options({'returns.min_count': 2})
    ret.iloc[1, 1] = np.nan
    assert pd.isna(groups.gen.portfolio(ret).iloc[0, 0])
    assert groups.gen.portfolio(ret, min_count=1).iloc[0, 0] == .2


def test_neutral_regularization():
    x = pd.DataFrame([[1., 2., 3., 4.]] * 3)
    y = 2 * x + 1
    qt.set_options({'stats.neutral.l2': 10.})
    actual = y.stats.neutral(x=x).params
    pd.testing.assert_frame_equal(actual, y.stats.neutral(x=x, l2=10.).params)
    assert not np.allclose(actual, y.stats.neutral(x=x, l2=0.).params)
