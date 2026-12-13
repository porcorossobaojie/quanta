"""Read-only field audit | 对照全市场 PIT、抽样旧版及旧版严格公告日基准；两种财报口径可能不同。"""
import argparse
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
from quanta import flow

fields = {
    'balance': ['total_assets', 'total_liability', 'account_receivable', 'inventories', 'good_will'],
    'income': ['operating_revenue', 'operating_cost', 'operating_profit', 'np_parent_company_owners', 'rd_expenses'],
    'cashflow': ['net_operate_cash_flow', 'net_invest_cash_flow', 'net_finance_cash_flow',
                 'goods_sale_and_service_render_cash', 'cash_equivalent_increase'],
}


def differences(left, right):
    a, b = left.to_numpy(), right.to_numpy()
    return (a != b) & ~(np.isnan(a) & np.isnan(b))


def check_raw(raw, table, result, adjusted):
    """Check latest values against raw consecutive quarters | 从相邻报告期独立复算最新列。"""
    records = raw[raw != 0].rename('current').reset_index().sort_values([table.code, table.report_period])
    records['reported'] = records.current
    q = records[table.report_period].dt.to_period('Q')
    if adjusted:
        previous = records.groupby(table.code, observed=True).current.shift()
        consecutive = q.shift().eq(q - 1) & records[table.code].eq(records[table.code].shift())
        needs_previous = q.dt.quarter != 1
        gap = needs_previous & (~consecutive | previous.isna()) & records.current.notna()
        records['current'] = records.current.where(~needs_previous, records.current - previous)
    else:
        gap = pd.Series(False, index=records.index)
    records['gap'] = gap
    records = records.drop_duplicates([table.code, table.ann_dt], keep='last')
    records = records.sort_values([table.code, table.ann_dt])
    latest = result.xs(0, level=table.report_period)
    positions = latest.index.searchsorted(records[table.ann_dt], side='right')
    cols = latest.columns.get_indexer(records[table.code])
    # Only check announcements observable on the next trading day, before a newer report.
    next_ann = records.groupby(table.code, observed=True)[table.ann_dt].shift(-1)
    good = (positions < len(latest)) & (cols >= 0) & (records[table.ann_dt] >= latest.index[0])
    observed = latest.index.take(positions.clip(max=len(latest)-1))
    good &= next_ann.isna() | (next_ann >= observed)
    good &= observed.to_period('Q').asi8 - records[table.report_period].dt.to_period('Q').array.asi8 <= 3
    actual = latest.to_numpy()[positions[good], cols[good]]
    expected = records.current[good].to_numpy()
    gaps = records.gap[good].to_numpy()
    mismatch = ~gaps & (actual != expected) & ~(np.isnan(actual) & np.isnan(expected))
    suspect = gaps & np.isfinite(actual)
    example = ''
    if suspect.any():
        i = np.flatnonzero(suspect)[0]
        row = records[good].iloc[i]
        example = f'{row[table.code]} {row[table.report_period].date()} {actual[i]:.2f}'
    prior_max = records.groupby(table.code, observed=True)[table.report_period].cummax()
    rollback = good & (records[table.report_period] < prior_max)
    cases = '; '.join(f'{r[table.code]} {r[table.ann_dt].date()}->{r[table.report_period].date()}'
                      for _, r in records[rollback].head(3).iterrows())
    return dict(raw_checks=int((~gaps).sum()), raw_diff=int(mismatch.sum()),
                missing_previous=int(gaps.sum()), gap_with_value=int(suspect.sum()),
                gap_equals_ytd=int((suspect & (actual == records.reported[good].to_numpy())).sum()),
                example=example, rollback=int(rollback.sum()), rollback_examples=cases)


def early_lags(raw, table, result, key):
    """Find non-null lags before their own announcement | 检查历史列是否早于自身披露。"""
    data = raw[raw != 0].rename('reported').reset_index().sort_values([table.code, table.report_period])
    data = data.drop_duplicates([table.code, table.ann_dt], keep='last').sort_values([table.code, table.ann_dt])
    days = result.xs(0, level=table.report_period).index
    position = days.searchsorted(data[table.ann_dt], side='right')
    following = data.groupby(table.code, observed=True)[table.ann_dt].shift(-1)
    data['first_trade'] = days.take(position.clip(max=len(days)-1))
    data = data[(position < len(days)) & (data[table.ann_dt] >= days[0]) &
                (following.isna() | (data.first_trade <= following))].copy()
    quarters = data[table.report_period].dt.to_period('Q')
    data['offset'] = np.maximum(0, data.first_trade.dt.to_period('Q').array.asi8 - quarters.array.asi8 - 3)
    source = raw.rename('source_value').reset_index()
    source['source_q'] = source[table.report_period].dt.to_period('Q')
    source = source.rename(columns={table.ann_dt: 'source_ann', table.report_period: 'source_report'})
    details = []
    for lag in (1, 2, 3):
        data['source_q'] = quarters - lag + data.offset
        matches = data.merge(source, on=[table.code, 'source_q'])
        matches = matches[(matches.offset < lag) & (matches.first_trade <= matches.source_ann)].copy()
        panel = result.xs(-lag, level=table.report_period)
        stocks = panel.columns.get_indexer(matches[table.code])
        matches['output'] = panel.to_numpy()[days.get_indexer(matches.first_trade), stocks]
        matches['lag'] = -lag
        matches['field'] = key
        details.append(matches[(stocks >= 0) & matches.output.notna()])
    return pd.concat(details, ignore_index=True)[['field', table.code, 'first_trade', table.report_period,
                                               'lag', 'source_report', 'source_ann', 'source_value', 'output']]


def audit(prefix, field, sample_size):
    key = prefix + '-' + field
    name, columns = next(iter(flow.astock.__columns_to_tables__(key).items()))
    table = getattr(flow.astock, name)
    raw = table.__read_from_internal__(columns[0])
    adjusted = prefix != 'balance'
    options = dict(shift=2, periods=4, quarter_adj=3 if adjusted else False)
    stock = raw.index.get_level_values(table.code)
    codes = stock.unique().sort_values()
    chosen = codes[np.linspace(0, len(codes)-1, sample_size, dtype=int)]
    subset = raw[stock.isin(chosen)]
    result = flow.astock.finance(key, **options)
    stats = dict(field=key, dates=result.index.get_level_values(0).nunique(), stocks=result.shape[1],
                 raw_na_pct=round(100*raw.isna().mean(), 3), raw_zero=int((raw == 0).sum()),
                 output_na_pct=round(100*result.isna().to_numpy().mean(), 3),
                 inf=int(np.isinf(result.to_numpy()).sum()), **check_raw(raw, table, result, adjusted))
    details = early_lags(raw, table, result, key)
    stats['early_lags'] = len(details)
    orig = pd.merge_asof
    with patch.object(table, '__read_from_internal__', return_value=subset):
        table.__finance__.cache_clear()
        old = flow.astock.finance_old(key, **options)
        table.__finance__.cache_clear()
        with patch.object(pd, 'merge_asof', lambda *a, **kw: orig(*a, **kw, allow_exact_matches=False)):
            reference = flow.astock.finance_old(key, **options)
        table.__finance__.cache_clear()
        candidate = flow.astock.finance(key, **options)
    aligned = result.reindex_like(candidate)
    stats['sample_stocks'] = len(candidate.columns)
    stats['sample_cells'] = candidate.size
    stats['full_sample_diff'] = int(differences(aligned, candidate).sum())
    stats['strict_diff'] = int(differences(candidate.reindex_like(reference), reference).sum())
    stats['exact'] = aligned.equals(candidate)
    rows, cols = np.where(differences(old.reindex_like(reference), reference))
    changed = pd.MultiIndex.from_arrays([reference.index.get_level_values(0)[rows],reference.columns[cols]])
    announced = subset.index.droplevel(table.report_period)
    stats['original_diff'] = len(rows)
    stats['off_announcement'] = int((~changed.isin(announced)).sum())
    return stats, details


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--sample', type=int, default=120)
    args = parser.parse_args()
    results, details = [], []
    for prefix, names in fields.items():
        for field in names:
            report, early = audit(prefix, field, args.sample)
            print(report['field'], report['exact'], report['early_lags'], flush=True)
            results.append(report)
            details.append(early)
    output = Path(args.output)
    pd.DataFrame(results).to_csv(output, index=False, encoding='utf-8-sig')
    pd.concat(details, ignore_index=True).to_csv(output.with_name(output.stem + '_early.csv'),
                                                index=False, encoding='utf-8-sig')
