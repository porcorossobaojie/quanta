"""Two input adapters; both produce session-by-security panels."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Panels:
    close: pd.DataFrame
    vwap: pd.DataFrame
    cap: pd.DataFrame
    eligible: pd.DataFrame
    quality: pd.DataFrame


def quality_asof(close, reports):
    """Use the newest period known strictly before each session; expire after 180 days."""
    r = reports.dropna().copy()
    r = r[(r.period <= r.ann) & r.assets.gt(0)].sort_values(['code', 'ann', 'period'])
    r = r[r.period.eq(r.groupby('code').period.cummax())].copy()
    r['value'] = 1 - r.debt / r.assets
    # Multiple announcements may map to a single trading day (e.g. weekends).
    r['pos'] = close.index.searchsorted(r.ann, side='right')
    r = r[r.pos < len(close)].drop_duplicates(['code', 'pos'], keep='last')
    r['day'] = close.index.take(r.pos)

    def expand(field):
        return r.pivot(index='day', columns='code', values=field).reindex_like(close).ffill()

    cutoff = close.index - pd.Timedelta(days=180)
    return expand('value').where(expand('period').ge(cutoff, axis=0))


def synthetic(seed):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range('2023-01-02', periods=504, name='day')
    codes = pd.Index([f'S{i:03}' for i in range(300)], name='code')
    shape = len(days), len(codes)
    noise = rng.normal(size=shape)
    shocks = noise * rng.uniform(.009, .025, size=shape[1])
    returns = shocks + rng.normal(.0002, .007, (shape[0], 1))
    returns[1:] -= .055 * shocks[:-1]  # Deliberately plant a short reversal.
    close = pd.DataFrame(20 * np.cumprod(1 + returns, axis=0), index=days, columns=codes)
    vwap = close / (1 + .4 * shocks + rng.normal(0, .003, shape))
    cap = close * rng.lognormal(3, 1, shape[1])
    eligible = pd.DataFrame(rng.random(shape) > .035, index=days, columns=codes)
    reports = pd.MultiIndex.from_product([
        codes, pd.date_range('2022-09-30', days[-1], freq=pd.offsets.QuarterEnd())
    ], names=['code', 'period']).to_frame(index=False)
    reports['ann'] = reports.period + pd.to_timedelta(rng.integers(20, 85, len(reports)), unit='D')
    reports['assets'] = 100.
    reports['debt'] = rng.uniform(10, 90, len(reports))
    return Panels(close, vwap, cap, eligible, quality_asof(close, reports))


def local(path, start, end):
    import duckdb

    with duckdb.connect(str(path.resolve(strict=True)), read_only=True) as db:
        prices = db.execute('''
            SELECT CAST(p.trade_dt AS DATE) AS day, p.astock_code AS code,
                   p.close_adj, p.avgprice_adj, p.volume, d.val_mv
            FROM jq_data.astockeodprices p
            JOIN jq_data.astockeodderivativeindicator d
              ON p.astock_code = d.astock_code
             AND CAST(p.trade_dt AS DATE) = CAST(d.trade_dt AS DATE)
            WHERE CAST(p.trade_dt AS DATE) BETWEEN ? AND ?
        ''', [start, end]).df()
        reports = db.execute('''
            SELECT astock_code AS code, CAST(ann_dt AS DATE) AS ann,
                   CAST(report_period AS DATE) AS period,
                   total_assets AS assets, total_liability AS debt
            FROM jq_data.astockbalancesheet
            WHERE CAST(ann_dt AS DATE) BETWEEN ? AND ? ORDER BY id_key
        ''', [start - pd.Timedelta(days=180), end]).df()
    if prices.empty or reports.empty:
        raise ValueError('No matching daily data or disclosures; check dates and jq_data tables.')
    for frame, fields in [(prices, ['day']), (reports, ['ann', 'period'])]:
        for field in fields:
            frame[field] = pd.to_datetime(frame[field]).astype('datetime64[ns]')

    def positive(field):
        panel = prices.pivot(index='day', columns='code', values=field).astype(float)
        return panel.where(panel > 0)

    close = positive('close_adj')
    return Panels(close, positive('avgprice_adj'), positive('val_mv'),
                  positive('volume').notna(), quality_asof(close, reports))
