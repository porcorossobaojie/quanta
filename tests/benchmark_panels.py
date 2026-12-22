"""Reproducible panel benchmarks. See docs/benchmarks.md for assumptions."""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CASES = ('standard', 'deciles', 'portfolio', 'neutral', 'rolling', 'drawdown', 'pit')
SEED = 20261220


def disclosure_case(n, rng):
    from quanta.libs._flow._main._finance import finance
    days = pd.bdate_range('2024-08-01', '2024-09-30', name='date')
    code = pd.Index(range(n), name='code')
    # All firms disclose on the same dates. One in ten has no Q1 figure.
    dates = pd.to_datetime(['2024-04-25', '2024-08-20', '2024-08-23'])
    periods = pd.to_datetime(['2024-03-31', '2024-06-30', '2024-06-30'])
    idx = pd.MultiIndex.from_arrays([np.tile(code, 3), dates.repeat(n), periods.repeat(n)],
                                    names=['code', 'ann', 'period'])
    raw = pd.Series(rng.uniform(1, 100, 3*n), index=idx)
    raw.iloc[:n:10] = np.nan

    def actual():
        # Fresh table: include building the event index plan, not just a cache hit.
        table = SimpleNamespace(calendar=SimpleNamespace(trade_days=days), trade_dt='date',
                                start_date=None, code='code', ann_dt='ann', report_period='period',
                                __read_from_internal__=lambda _: raw)
        return finance(table, 'profit', quarter_adj=3, periods=4, missing_policy='strict').lag(0)

    def reference():
        # Specialized oracle for this synchronized calendar, not a general PIT engine.
        values = raw.unstack('code').sort_index()
        q2 = values.iloc[1:].sub(values.iloc[0], axis=1)
        q2.index = days[days.searchsorted(q2.index.get_level_values('ann'), side='right')]
        return q2.reindex(days, method='ffill')
    return actual, reference, f'{3*n} filings / {n} stocks'


def build(case, small):
    rng = np.random.default_rng(SEED)
    rows, cols = (180, 120) if small else (3000, 5500)
    if case == 'pit':
        return disclosure_case(cols, rng)
    if case == 'neutral':
        rows //= 2
    if case == 'rolling':
        cols = min(cols, 1000)
    shape = f'{rows} x {cols}'
    def panel():
        return pd.DataFrame(rng.standard_normal((rows, cols)))
    y = panel()
    if case != 'rolling':
        y.values[rng.random(y.shape) < .05] = np.nan

    if case == 'standard':
        def reference():
            return y.sub(y.mean(axis=1), axis=0).div(y.std(axis=1), axis=0).clip(-5, 5)
        return lambda: y.stats.standard(axis=1), reference, shape
    if case == 'deciles':
        def reference():
            ranks = y.rank(axis=1, method='first')
            return np.ceil((ranks * 10).div(y.count(axis=1), axis=0))
        return lambda: y.gen.group(rule=10), reference, shape
    if case == 'portfolio':
        labels = pd.DataFrame(rng.integers(1, 11, y.shape).astype(float))
        def reference():
            # Equal-weight means on preassigned labels. Offset each day's bins.
            codes = labels.values.astype(np.int64) - 1
            codes += 10 * np.arange(rows)[:, None]
            valid = y.notna().values
            key = codes[valid]
            sums = np.bincount(key, weights=y.values[valid], minlength=10*rows)
            counts = np.bincount(key, minlength=10*rows)
            means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
            return pd.DataFrame(means.reshape(rows, 10), columns=range(1, 11))
        return lambda: labels.gen.portfolio(y, shift=0), reference, shape
    if case == 'neutral':
        xs = {f'x{i}': panel() for i in range(10)}
        def actual():
            fit = y.stats.neutral(l2=0, resid=True, **xs)
            return fit.params, fit.resid
        def reference():
            params = np.empty((rows, 11))
            errors = np.full(y.shape, np.nan)
            for i, row in enumerate(y.values):
                valid = np.isfinite(row)
                design = np.column_stack([np.ones(valid.sum()), *(x.values[i, valid] for x in xs.values())])
                params[i] = np.linalg.lstsq(design, row[valid], rcond=None)[0]
                errors[i, valid] = row[valid] - design @ params[i]
            return pd.DataFrame(params, columns=['const', *xs]), pd.DataFrame(errors)
        return actual, reference, shape + ' x 10'
    if case == 'rolling':
        x = panel()
        def actual():
            return y.stats.neutral(neu_axis=0, periods=60, dtype='float64', l2=0, resid=False, x=x).params
        def reference():
            roll = x.rolling(60)
            slope = roll.cov(y) / roll.var()
            return pd.concat({'const': y.rolling(60).mean() - slope * roll.mean(), 'x': slope}, axis=1)
        return actual, reference, shape + ' / 60'
    if case == 'drawdown':
        levels = (1 + y * .01).cumprod()
        def reference():
            peak = levels.cummax()
            draw = levels / peak - 1
            end = draw.idxmin().to_numpy()
            start = levels.where(np.arange(rows)[:, None] <= end).idxmax().to_numpy()
            j = np.arange(cols)
            return pd.DataFrame([start, levels.values[start, j], end, levels.values[end, j],
                                 draw.values[end, j]], index=['start', 'start_value', 'end', 'end_value', 'pct'])
        return lambda: levels.analysis.maxdown(iscumprod=True), reference, shape
    raise ValueError(case)


def check(actual, expected):
    if isinstance(expected, tuple):
        assert len(actual) == len(expected)
        return max(check(a, b) for a, b in zip(actual, expected))
    assert actual.index.equals(expected.index), (actual.index, expected.index)
    assert actual.columns.equals(expected.columns), (actual.columns, expected.columns)
    a, b = (x.to_numpy(dtype=float, na_value=np.nan) for x in (actual, expected))
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9, equal_nan=True)
    return float(np.nanmax(np.abs(a-b)))


def memory(fn):
    # Separate, untimed run. Sample total resident memory, including inputs/runtime.
    proc = psutil.Process()
    samples = [proc.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.002):
            samples.append(proc.memory_info().rss)
    thread = threading.Thread(target=sample)
    thread.start()
    try:
        result = fn()
        samples.append(proc.memory_info().rss)
        del result
    finally:
        stop.set()
        thread.join()
    return round(max(samples) / 2**20, 1)


def timed(fn):
    gc.collect()
    start = perf_counter()
    result = fn()
    return (perf_counter()-start)*1000, result


def worker(args):
    global np, pd, psutil
    import numpy as np
    import pandas as pd
    import psutil
    import numba
    requested_threads = os.environ['NUMBA_NUM_THREADS']
    import quanta
    # stats.core overwrites the requested pool size on import. Restore it before JIT.
    threads = int(requested_threads)
    os.environ['NUMBA_NUM_THREADS'] = str(threads)
    numba.set_num_threads(threads)
    actual, reference, shape = build(args.case, args.small)
    from numba.core.event import install_timer
    compilation = []
    with install_timer("numba:compile", compilation.append):
        first, result = timed(actual)
    del result
    peak = memory(actual)
    error = check(actual(), reference())
    times = {'quanta': [], 'reference': []}
    pair = [('quanta', actual), ('reference', reference)]
    for i in range(args.repeat):
        for name, fn in (pair if i % 2 == 0 else pair[::-1]):
            ms, result = timed(fn)
            times[name].append(round(ms, 4))
            del result
    med = {k: statistics.median(v) for k, v in times.items()}
    row = dict(case=args.case, shape=shape, first_ms=round(first, 4), compile_ms=round(sum(compilation)*1000, 4), samples_ms=times,
               median_ms=med, ratio=med['reference']/med['quanta'], max_abs_error=error,
               quanta_process_peak_mib=peak)
    env = dict(python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
               logical_cpus=psutil.cpu_count(), ram_gib=round(psutil.virtual_memory().total/2**30, 1),
               numpy=np.__version__, pandas=pd.__version__, numba=numba.__version__, quanta=quanta.__version__)
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            env['cpu'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    env['active_numba_threads'] = numba.get_num_threads()
    env['threading_layer'] = numba.threading_layer()
    if env['active_numba_threads'] != threads:
        raise RuntimeError('Numba thread count changed during measurement')
    args.output.write_text(json.dumps([env, row]), encoding='utf8')
    print(args.case, shape, med, 'ratio', round(row['ratio'], 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeat, args.threads) < 1:
        parser.error('repeat and threads must be positive')
    if args.case:
        worker(args)
        return
    rows = []
    for case in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'.env').mkdir()
            (folder/'.env/libs.yaml').write_text('db:\n  recommend_settings: DuckDB\n  DuckDB:\n    recommend_settings:\n      path: "."\n      database: Sandbox\n      schema: jq_data\n      parquet: minute_freq\n')
            env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), NUMBA_CACHE_DIR=str(folder/'jit'),
                       NUMBA_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
            out = folder/'case.json'
            cmd = [sys.executable, str(Path(__file__).resolve()), '--case', case, '--output', str(out),
                   '--repeat', str(args.repeat)]
            subprocess.run(cmd + (['--small'] if args.small else []), cwd=folder, env=env, check=True)
            info, row = json.loads(out.read_text('utf8'))
            rows.append(row)
    data = dict(environment=info, seed=SEED, numba_threads=args.threads, blas_threads=1,
                small=args.small, repeats=args.repeat, results=rows)
    args.output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
