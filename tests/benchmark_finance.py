"""Run on a configured database | 在已配置行情库的环境中直接运行，仅对比速度，旧版与 PIT 的公告口径不同。"""
from time import perf_counter

from quanta import flow


def compare(column, **options):
    """Warm the shared data source, not the result caches | 预热数据源，清空结果缓存。"""
    stock = flow.astock
    table_name, fields = next(iter(stock.__columns_to_tables__(column).items()))
    table = getattr(stock, table_name)
    table.__read_from_internal__(fields[0])
    table.__finance__.cache_clear()
    start = perf_counter()
    expected = stock.finance_old(column, **options)
    old_time = perf_counter() - start
    start = perf_counter()
    actual = stock.finance(column, **options)
    new_time = perf_counter() - start
    print(column, options, expected.shape, actual.shape, f'{old_time:.3f}s -> {new_time:.3f}s',
          f'{old_time / new_time:.2f}x', flush=True)


if __name__ == '__main__':
    compare('income-net_profit', quarter_adj=3, shift=4)
    compare('income-net_profit', quarter_adj=3, shift=4, periods=4)
    compare(flow.finance_keys.total_assets, periods=2, shift=4)
    compare(flow.finance_keys.oper_cash, periods=4, quarter_adj=3, min_periods=3)
