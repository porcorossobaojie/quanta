"""Run the README examples without touching an existing financial database."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


# Import only after selecting the disposable engine. Run as a fresh process.
ENGINE = '''db:
  recommend_settings: DuckDB
  DuckDB:
    recommend_settings:
      path: "."
      database: Sandbox
      schema: jq_data
      parquet: minute_freq
'''


def demo():
    import quanta  # noqa: F401 - registers pandas accessors

    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2025-01-01', periods=252)
    returns = pd.DataFrame(rng.normal(0, 0.02, (252, 100)), index=dates)
    score = (1 + returns).cumprod().pct_change(20, fill_method=None)
    groups = score.gen.group(rule=10)
    result = groups.gen.portfolio(returns, shift=1, return_stats=True)
    print('returns:', result.returns.shape, 'mean coverage:', result.coverage.mean().mean())
    assert result.returns.shape == (231, 10)
    ranks = score.rank(axis=1, method='first')
    reference = np.ceil((ranks * 10).div(score.count(axis=1), axis=0))
    pd.testing.assert_frame_equal(groups, reference, check_dtype=False)
    # Independently verify the first return, including the direction of the lag.
    expected = returns.iloc[21].groupby(groups.iloc[20]).mean()
    np.testing.assert_allclose(result.returns.iloc[0], expected.reindex(result.returns.columns))
    x, y = returns.shift(1).iloc[1:], returns.iloc[1:]
    params = y.stats.neutral(neu_axis=0, periods=60, dtype='float64', l2=0, resid=False, x=x).params
    window = x.rolling(60)
    slope = window.cov(y) / window.var()
    intercept = y.rolling(60).mean() - slope * window.mean()
    pd.testing.assert_frame_equal(params, pd.concat({'const': intercept, 'x': slope}, axis=1),
                                  atol=1e-9, rtol=1e-9)
    print('Deciles, next-day alignment and rolling coefficients verified.')


if __name__ == '__main__':
    with TemporaryDirectory() as tmp, chdir(tmp):
        Path('.env').mkdir()
        Path('.env/libs.yaml').write_text(ENGINE, encoding='utf-8')
        demo()
