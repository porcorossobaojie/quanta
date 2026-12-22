"""Measure the equal-weight preassigned-label path. No production monkeypatches.
Run from the checkout: python tests/profile_portfolio.py --output profile.json
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NUMBA_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
import numpy as np
import pandas as pd
from numba import njit, prange


@njit(parallel=True)
def encode_deciles(values):
    # Reject unsupported labels before they can be used as array indices.
    codes = np.empty(values.shape, np.int16)
    seen = np.zeros((values.shape[0], 11), np.uint8)
    for i in prange(values.shape[0]):
        for j in range(values.shape[1]):
            x = values[i, j]
            if np.isnan(x):
                codes[i, j] = -1
            elif 1 <= x <= 10 and x == int(x):
                k = int(x) - 1
                codes[i, j] = k
                seen[i, k] = 1
            else:
                seen[i, 10] = 1
                codes[i, j] = -1
    return codes, seen


def profile(labels, returns, *, skip_align=False, packed=False, shift=0, stages=None):
    """Experimental equivalent only for shift 0/1, roll 1, no weights or stats."""
    def mark(key):
        nonlocal last
        if stages is not None:
            now = perf_counter()
            stages[key] = (now - last) * 1000
            last = now
    last = perf_counter()
    same = (skip_align and returns.index.is_monotonic_increasing and returns.index.is_unique
            and returns.columns.is_unique and labels.index.equals(returns.index)
            and labels.columns.equals(returns.columns))
    ret = returns if same else returns.sort_index()
    mark('calendar')
    if same:
        aligned = labels if not shift else labels.shift(shift, fill_value=np.nan)
    else:
        aligned = _align(labels, ret, shift, True, np.nan)
    mark('align')
    a = aligned.to_numpy()
    if packed and a.dtype == np.float64:
        codes, seen = encode_deciles(a)
        used = seen.any(axis=0)
        if not used[10] and used[:10].any():
            keys = np.flatnonzero(used[:10])
            names = (keys + 1).astype(float)
            remap = np.full(10, -1, dtype=np.int64)
            remap[keys] = np.arange(len(keys))
        else:
            return labels.gen.portfolio(returns, shift=shift)
    else:
        codes, unique = pd.factorize(a.ravel())
        if not len(unique):
            return pd.DataFrame(dtype='float64')
        names = np.sort(unique)
        remap = np.searchsorted(names, unique).astype(np.int64, copy=False)
    mark('encode')
    values = np.ascontiguousarray(ret.values, dtype=np.float64)
    mark('layout')
    result, keep = aggregate(values, codes.reshape(values.shape), None, remap,
                             len(names), None, None, None, 1)
    mark('aggregate')
    out = pd.DataFrame(result[keep], index=ret.index[keep], columns=pd.Index(names, name='portfolio'))
    mark('frame')
    return out


def check_edges():
    y = pd.DataFrame([[np.nan, .2, .4], [.1, np.nan, .2], [np.nan]*3, [.1, .3, .5]])
    a = pd.DataFrame([[np.nan]*3, [2., 5., 5.], [10., 2., np.nan], [1., 5., 5.]])
    cases = [a, a.iloc[::-1], a.iloc[::2], a.iloc[:, ::-1], a.iloc[:, 1:], a * np.nan,
             a.replace(5., 1.5), a.replace(5., np.inf), a.replace(5., -1.), a.replace(5., 11.),
             a.replace(5., 0.), a.astype('float32'), a.replace({2.: 'two', 5.: 'five', 10.: 'ten', 1.: 'one'})]
    for frame in cases:
        for lag in (0, 1):
            expected = frame.gen.portfolio(y, shift=lag)
            for packed in (True, False):
                out = profile(frame, y, skip_align=True, packed=packed, shift=lag)
                pd.testing.assert_frame_equal(expected, out, check_exact=True)
    return len(cases)*2


def run(args):
    global aggregate, _align
    sys.path.insert(0, str(ROOT / 'src'))
    from quanta.libs._pandas.gen.portfolio import aggregate, _align
    import numba
    # stats.core changes the environment at import time. Restore the launch setting.
    os.environ['NUMBA_NUM_THREADS'] = '4'
    numba.set_num_threads(4)
    checked = check_edges()
    assert numba.get_num_threads() == 4
    print('Edge cases:', checked, flush=True)
    rng = np.random.default_rng(20261220)
    shape = (180, 120) if args.small else (3000, 5500)
    y = pd.DataFrame(rng.standard_normal(shape))
    y.values[rng.random(shape) < .05] = np.nan
    labels = pd.DataFrame(rng.integers(1, 11, shape).astype(float))
    report = dict(shape=shape, seed=20261220, checked=checked, threads=numba.get_num_threads(), python=platform.python_version(),
                  pandas=pd.__version__, numpy=np.__version__, scenarios={})
    for lag in (0, 1):
        paths = {'public': lambda: labels.gen.portfolio(y, shift=lag),
                 'replay': lambda: profile(labels, y, shift=lag),
                 'skip_align': lambda: profile(labels, y, shift=lag, skip_align=True),
                 'skip_align_packed': lambda: profile(labels, y, shift=lag, skip_align=True, packed=True)}
        expected = paths['public']()
        for fn in paths.values():
            pd.testing.assert_frame_equal(expected, fn(), check_exact=True)
        samples = {k: [] for k in paths}
        stages = []
        for r in range(args.repeat):
            keys = list(paths)
            offset = r % len(keys)
            for key in keys[offset:] + keys[:offset]:
                start = perf_counter()
                result = paths[key]()
                samples[key].append(round((perf_counter()-start)*1000, 4))
                del result
            times = {}
            result = profile(labels, y, shift=lag, stages=times)
            pd.testing.assert_frame_equal(expected, result, check_exact=True)
            stages.append(times)
        median = {k: statistics.median(v) for k,v in samples.items()}
        phases = {k: round(statistics.median(t[k] for t in stages), 4) for k in stages[0]}
        report['scenarios'][str(lag)] = dict(samples_ms=samples, median_ms=median, phase_median_ms=phases)
        print('shift', lag, median, phases, flush=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('repeat must be positive')
    args.output = args.output.resolve()
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        Path('.env').mkdir()
        Path('.env/libs.yaml').write_text('db:\n  recommend_settings: DuckDB\n  DuckDB:\n    recommend_settings:\n      path: "."\n      database: Sandbox\n      schema: jq_data\n      parquet: minute_freq\n')
        run(args)
