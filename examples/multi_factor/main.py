"""Run from the repository root. No account, sync, or order calls."""
import argparse
from contextlib import chdir
from datetime import date
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from panels import synthetic, local

ROOT = Path(__file__).resolve().parents[2]


def research(p):
    ret = p.close.pct_change(fill_method=None)
    raw = {
        'Momentum': p.close.shift(5) / p.close.shift(60) - 1,
        'Reversal': -p.close.pct_change(5, fill_method=None),
        'Low risk': -ret.rolling(20).std(),
        'Quality': p.quality,
        'Intraday': 1 - p.close / p.vwap,
    }
    size = np.log(p.cap)
    universe = p.eligible & size.notna()
    for panel in raw.values():
        universe &= np.isfinite(panel)
    universe = universe.mul(universe.sum(axis=1).ge(30), axis=0)
    factors = {k: v.where(universe).stats.standard(axis=1) for k, v in raw.items()}
    before = (sum(factors.values()) / len(factors)).rolling(10, min_periods=2).mean().where(universe)
    score = before.stats.neutral(size=size, l2=0).resid
    labels = score.gen.group(rule=10)
    stats = labels.gen.portfolio(ret, shift=1, fillna=False, return_stats=True)
    groups = stats.returns.reindex(columns=range(1, 11)).dropna()
    if groups.empty:
        raise ValueError('Need at least 63 sessions and 30 complete securities per day.')
    # Check that D10 really uses yesterday's members and today's observed returns.
    top = labels.eq(10)
    reference = ret.where(top.shift(1, fill_value=False)).mean(axis=1)
    np.testing.assert_allclose(groups[10], reference.loc[groups.index], atol=1e-12)
    ic = pd.DataFrame({k: f.shift(1).corrwith(ret, axis=1)
                       for k, f in {**factors, 'Composite': score}.items()}).loc[groups.index]
    exposure = pd.DataFrame({'Before': before.corrwith(size, axis=1),
                             'After': score.corrwith(size, axis=1)}).dropna()
    target = top.div(top.sum(axis=1).replace(0, np.nan), axis=0).dropna()
    signal = pd.DataFrame({'target': target.iloc[-1], 'delta': target.diff().iloc[-1]})
    signal = signal.loc[signal.ne(0).any(axis=1)].sort_index()
    print(f'{len(groups)} evaluated sessions: {groups.index[0].date()} to {groups.index[-1].date()}')
    print('Mean Pearson IC:\n', ic.mean().round(6).to_string())
    print('Daily decile returns (bp):', (groups.mean() * 10000).round(3).tolist())
    print('Last target date:', target.index[-1].date(), '\n', signal.head().to_string())
    return {'returns': groups, 'ic': ic, 'exposure': exposure,
            'coverage': stats.coverage.reindex_like(groups), 'signal': signal,
            'universe': pd.DataFrame({'Eligible': p.eligible.sum(axis=1), 'Scored': score.count(axis=1)}),
            'correlation': pd.DataFrame({a: {b: x.corrwith(y, axis=1).mean()
                                           for b, y in factors.items()} for a, x in factors.items()})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['synthetic', 'local'], default='synthetic')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--database', type=Path)
    parser.add_argument('--start', type=date.fromisoformat, default=date(2023, 1, 1))
    parser.add_argument('--end', type=date.fromisoformat, default=date(2024, 12, 31))
    parser.add_argument('--output', type=Path, help='Optional directory for research CSVs and PNGs')
    args = parser.parse_args()
    if args.mode == 'local' and not args.database:
        parser.error('--mode local requires --database PATH')
    data = synthetic(args.seed) if args.mode == 'synthetic' else local(args.database, args.start, args.end)
    # Quanta selects a database during import. Keep that separate from the source database.
    sys.path.insert(0, str(ROOT / 'src'))
    with TemporaryDirectory() as tmp, chdir(tmp):
        os.environ['NUMBA_CACHE_DIR'] = tmp
        os.environ['PYTHON_DOTENV_DISABLED'] = '1'
        os.environ.setdefault('NUMBA_NUM_THREADS', '4')
        Path('.env').mkdir()
        Path('.env/libs.yaml').write_text('db:\n  recommend_settings: DuckDB\n  DuckDB:\n    recommend_settings:\n      path: "."\n      database: Sandbox\n', encoding='utf8')
        import quanta  # noqa: F401 - registers pandas accessors
        result = research(data)
    if args.output:
        from plots import render
        args.output.mkdir(parents=True, exist_ok=True)
        for name, frame in result.items():
            frame.to_csv(args.output / f'case_{name}.csv')
        render(result, args.output, args.mode)


if __name__ == '__main__':
    main()
