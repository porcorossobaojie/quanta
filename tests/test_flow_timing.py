"""Execution and signal calendars | 成交收益与信号日历回归测试."""
import numpy as np
import pandas as pd
import pytest

from quanta.libs._flow._extra_pandas import core


def test_first_entry_hold_exit_and_reentry(monkeypatch):
    days = pd.bdate_range('2024-01-01', periods=4)
    columns = pd.Index(['A'], name='astock_code')

    def panel(values):
        return pd.DataFrame(values, index=days, columns=columns)

    positions = panel([1., 1., 0., 1.])
    fields = {
        core.test.trade_price: panel([110., 115., 108.9, 100.]),
        core.test.settle_price: panel([110., 121., 110., 105.]),
        core.config.trade_keys.returns: panel([.10, .10, 110 / 121 - 1, 105 / 110 - 1]),
    }
    monkeypatch.setitem(core.__instance__, 'astock', fields.__getitem__)
    engine = core.test(positions, shift=0)
    actual = engine.real_returns(positions)
    np.testing.assert_allclose(actual.iloc[:, 0], [0., .10, -.10, .05], atol=1e-12)


@pytest.mark.parametrize('fillna, expected', [
    (True, [np.nan, 1., 1., -1., -1.]),
    (False, [np.nan, np.nan, 1., np.nan, np.nan]),
])
def test_sparse_ic_matches_portfolio(monkeypatch, fillna, expected):
    days = pd.bdate_range('2024-01-01', periods=5)
    scores = pd.DataFrame([[1., 2.], [2., 1.]], index=days[[0, 2]], columns=['A', 'B'])
    returns = pd.DataFrame([[.01, .02]] * 5, index=days, columns=scores.columns)
    monkeypatch.setitem(core.__instance__, 'astock', lambda key: returns.iloc[::-1])
    monkeypatch.setattr(core, 'filtered', lambda *args: scores.notna())
    options = {} if fillna else {'fillna': False}
    ic = scores.f.ic(portfolio_type='astock', **options)
    port = scores.f.port(ret=returns, rule=2, start_date=None, **options)
    pd.testing.assert_index_equal(ic.index, days)
    np.testing.assert_allclose(ic, expected, equal_nan=True)
    np.testing.assert_allclose(np.sign(port[2] - port[1]), ic.dropna())
    pd.testing.assert_index_equal(port.index, ic.dropna().index)


def test_existing_missing_cell_is_not_carried(monkeypatch):
    days = pd.bdate_range('2024-01-01', periods=4)
    scores = pd.DataFrame([[9., 2., 3.], [np.nan, 1., 2.]], index=days[[0, 2]])
    returns = pd.DataFrame([[.01, .02, .03]] * 4, index=days)
    monkeypatch.setitem(core.__instance__, 'astock', lambda key: returns)
    monkeypatch.setattr(core, 'filtered', lambda *args: scores.notna())
    ic = scores.f.ic(portfolio_type='astock')
    assert ic.iloc[3] == pytest.approx(1.)
