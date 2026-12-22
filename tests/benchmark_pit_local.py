"""Optional local PIT measurement. Read income once; publish aggregate timings only."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    os.environ.update(NUMBA_NUM_THREADS='4', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', OMP_NUM_THREADS='1')
    import pandas as pd
    import numba
    requested_threads = os.environ['NUMBA_NUM_THREADS']
    from quanta import flow
    # stats.core overwrites the requested pool size on import. Restore it before JIT.
    threads = int(requested_threads)
    os.environ['NUMBA_NUM_THREADS'] = str(threads)
    numba.set_num_threads(threads)
    from quanta.libs._flow._main._finance import finance

    field = 'income-net_profit'
    name, keys = next(iter(flow.astock.__columns_to_tables__(field).items()))
    table = getattr(flow.astock, name)
    raw = table.__read_from_internal__(keys[0])
    attrs = {k: getattr(table, k) for k in ('code', 'ann_dt', 'report_period', 'trade_dt', 'start_date')}
    attrs['calendar'] = SimpleNamespace(trade_days=table.calendar.trade_days)
    attrs['__read_from_internal__'] = lambda _: raw
    options = dict(quarter_adj=3, quarter_diff=1, periods=4, missing_policy='strict')

    def replay():
        # Fresh holder on every call to prevent reuse of the compiled index plan.
        return finance(SimpleNamespace(**attrs), keys[0], **options).lag(0)

    expected = flow.astock.finance(field, **options).lag(0)
    pd.testing.assert_frame_equal(replay(), expected)
    times = []
    for _ in range(5):
        start = perf_counter()
        panel = replay()
        times.append(round((perf_counter() - start) * 1000, 4))
        del panel
    result = dict(field=field, options=options, input_rows=len(raw), shape=list(expected.shape),
                  start=str(expected.index.min().date()), end=str(expected.index.max().date()),
                  samples_ms=times, median_ms=statistics.median(times), numba_threads=4)
    result['numba_threads'] = numba.get_num_threads()
    result['threading_layer'] = numba.threading_layer()
    if result['numba_threads'] != threads:
        raise RuntimeError('Numba thread count changed during measurement')
    print(result)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
