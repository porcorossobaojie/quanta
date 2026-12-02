# -*- coding: utf-8 -*-
"""
Builds every image used by README.md.

All numbers come from the local DuckDB store configured in `.env/libs.yaml`,
so the figures are reproducible results rather than decoration.  The heavy
part is cached in `docs/.figure_cache`.

    python docs/make_figures.py            # compute + render
    python docs/make_figures.py --render   # render from cache only
-----------------------------------------------------------------------------
生成 README 所使用的全部图片.

所有数字均取自 `.env/libs.yaml` 配置的本机 DuckDB 数据库, 因此图片是可复现的
结果而不是装饰. 较重的计算缓存在 `docs/.figure_cache`.

    python docs/make_figures.py            # 计算 + 渲染
    python docs/make_figures.py --render   # 仅用缓存渲染
"""

import os
import sys
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.patheffects as pe
import matplotlib.ticker as ticker

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
os.chdir(ROOT)

OUT = ROOT / 'docs' / 'images'
CACHE = ROOT / 'docs' / '.figure_cache'
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- styling ---
CN, EN, MONO = 'Microsoft YaHei', 'Segoe UI', 'Consolas'
INK = '#141b26'
MUTED = '#6b7785'
GRID = '#e4e8ee'
BG = '#ffffff'
TEAL = '#0f9d8f'
AMBER = '#e07b39'
BLUE = '#2f6fdb'
VIOLET = '#6b5bd2'
PINK = '#c94f7c'
SLATE = '#46536b'

plt.rcParams.update({
    'font.sans-serif': [EN, CN, 'DejaVu Sans'],
    'font.family': 'sans-serif',
    'axes.unicode_minus': False,
    'figure.facecolor': BG,
    'axes.facecolor': BG,
    'savefig.facecolor': BG,
    'axes.edgecolor': '#c8cfda',
    'axes.labelcolor': INK,
    'text.color': INK,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.8,
    'axes.axisbelow': True,
    'legend.frameon': False,
    'figure.dpi': 160,
})


def save(fig, name, pad=0.25):
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=pad)
    plt.close(fig)
    print(f'  -> {path.relative_to(ROOT)}')


def titles(ax, title, sub=None):
    ax.text(0, 1.135, title, transform=ax.transAxes, fontsize=13.5, color=INK,
            fontweight='bold', va='bottom', ha='left', fontfamily=EN)
    if sub:
        ax.text(0, 1.028, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED,
                va='bottom', ha='left', fontfamily=CN)


def rounded(ax, x, y, w, h, fc, ec='none', lw=1.0, r=0.02, alpha=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                linewidth=lw, facecolor=fc, edgecolor=ec,
                                alpha=alpha, zorder=z))


# ============================================================== data layer ==
def build_artifacts():
    import quanta                                              # noqa: F401
    from quanta import flow                                    # noqa: F401
    from quanta.faclib import barra
    from quanta.libs.db.main import main as db

    art = {}
    t_all = time.time()

    # ---- inventory -------------------------------------------------------
    inv = db().__command__(
        'select table_name, estimated_size, column_count from duckdb_tables() '
        'order by estimated_size desc'
    )
    art['inv'] = inv

    # ---- factor zoo ------------------------------------------------------
    zoo_spec = [
        ('month_turnover', barra.cn6.month_turnover),
        ('dastd', barra.cn6.dastd),
        ('size', barra.cn6.size),
        ('non_size', barra.cn6.non_size),
        ('asset_growth', barra.cn6.asset_growth),
        ('roa', barra.cn6.roa),
        ('short_term_reversal', barra.cn6.short_term_reversal),
        ('bm', barra.cn6.bm),
        ('ep', barra.cn6.ep),
        ('dp', barra.cn6.dp),
    ]
    rows, panels = [], {}
    for name, fn in zoo_spec:
        t = time.time()
        f = fn()
        panels[name] = f
        ic = f.f.ic(shift=1).loc['2019':].dropna()
        icir = float(ic.mean() / ic.std())
        rows.append({
            'factor': name,
            'ic': float(ic.mean()),
            'icir_ann': icir * np.sqrt(242),
            'coverage': float(f.notna().mean().mean() * 100),
            'sec': time.time() - t,
        })
        print(f'  [{name}] icir={rows[-1]["icir_ann"]:+.2f} in {rows[-1]["sec"]:.1f}s')
    art['zoo'] = pd.DataFrame(rows)

    # ---- decile spread (month_turnover) ---------------------------------
    turn = panels['month_turnover'].loc['2020':]
    art['deciles'] = turn.f.port().loc['2020':]

    # ---- neutralisation -------------------------------------------------
    size = barra.cn6.size().loc['2020':]
    turn, size = turn.align(size, join='inner')
    ind = flow.astock('swl1_code').loc['2020':].reindex(index=turn.index, columns=turn.columns)
    codes = ind.stack().dropna().value_counts()
    indf = ind.astype('float64')
    xs = {f'{int(c)}': (indf == float(c)).reindex_like(turn) for c in codes.head(8).index}

    t = time.time()
    y = turn.stats.standard(axis=1)
    res = y.stats.neutral(size=size, resid=True, **xs)
    print(f'  [neutral] {y.shape} x {len(xs) + 1} factors in {time.time() - t:.1f}s')

    raw_corr = turn.corrwith(size, axis=1).groupby(turn.index.year).mean()
    res_corr = res.resid.corrwith(size, axis=1).groupby(res.resid.index.year).mean()
    corr_ts = pd.DataFrame({
        'raw': turn.corrwith(size, axis=1).rolling(63).mean(),
        'resid': res.resid.corrwith(size, axis=1).rolling(63).mean(),
    }).dropna()

    ic_raw = turn.f.ic().sort_index().loc['2020':].dropna()
    ic_res = res.resid.f.ic().sort_index().loc['2020':].dropna()

    def ind_mean(x, d):
        w = d.reindex_like(x).fillna(False)
        num = x.where(w).sum(axis=1)
        den = w.sum(axis=1).replace(0, np.nan)
        return (num / den).mean()

    art['neutral'] = {
        'raw_corr': raw_corr,
        'res_corr': res_corr,
        'corr_ts': corr_ts,
        'ind_raw': pd.Series({k: ind_mean(y, v) for k, v in xs.items()}),
        'ind_res': pd.Series({k: ind_mean(res.resid, v) for k, v in xs.items()}),
        'ic': pd.Series({
            'raw': float(ic_raw.mean()),
            'resid': float(ic_res.mean()),
            'raw_icir': float(ic_raw.mean() / ic_raw.std() * np.sqrt(242)),
            'resid_icir': float(ic_res.mean() / ic_res.std() * np.sqrt(242)),
        }),
        'shape': f'{y.shape[0]:,} x {y.shape[1]:,}',
        'n_factor': len(xs) + 1,
        'sec': time.time() - t,
    }

    # ---- rollings -------------------------------------------------------
    px = flow.astock('close_adj')
    one = px['600519.XSHG'].dropna().loc['2023':].to_frame()
    art['rolling'] = pd.DataFrame({
        'close': one.iloc[:, 0],
        'ma': one.iloc[:, 0].rolling(21).mean(),
        'top3': one.rollings(21).max(3).mean().iloc[:, 0],
    })

    # ---- quick backtest: low-turnover long-only -------------------------
    mask = turn.f.filtered()
    rank = mask.rank(axis=1)
    low = rank <= 40
    me = low.groupby(low.index.to_period('M')).tail(1)
    pos = me.reindex(turn.index).ffill().where(lambda x: x > 0, 0.0)
    t = time.time()
    summary = pos.f.test().summary()
    ret = flow.astock('ret').reindex_like(turn)
    bench = ret.where(mask.notna()).mean(axis=1)
    real = summary.returns.real.final
    pure = summary.returns.real.pure
    art['bt'] = {
        'real': (1 + real.fillna(0)).cumprod(),
        'pure': (1 + pure.fillna(0)).cumprod(),
        'bench': (1 + bench.fillna(0)).cumprod(),
        'turnover': summary.turnover.real.resample('ME').sum(),
        'ann': float((1 + real.fillna(0)).prod() ** (242 / real.notna().sum()) - 1),
        'sharpe': float(real.mean() / real.std() * np.sqrt(242)),
        'bench_ann': float((1 + bench.fillna(0)).prod() ** (242 / bench.notna().sum()) - 1),
        'bench_sharpe': float(bench.mean() / bench.std() * np.sqrt(242)),
        'turnover_mean': float(summary.turnover.real.mean()),
        'sec': time.time() - t,
        'n_days': int(real.notna().sum()),
    }
    print(f'  [backtest] ann={art["bt"]["ann"]:.1%} sharpe={art["bt"]["sharpe"]:.2f} '
          f'in {art["bt"]["sec"]:.1f}s')

    art['meta'] = {
        'span': f'{panels["size"].index.min():%Y-%m-%d} -> {panels["size"].index.max():%Y-%m-%d}',
        'stocks': int(panels['size'].shape[1]),
        'days': int(panels['size'].shape[0]),
        'tables': int(inv.shape[0]),
        'total_sec': time.time() - t_all,
    }
    return art


def load_artifacts(render_only=False):
    path = CACHE / 'artifacts.pkl'
    if render_only and path.exists():
        print('loading cache', path)
        return pickle.loads(path.read_bytes())
    art = build_artifacts()
    path.write_bytes(pickle.dumps(art))
    print('cached ->', path)
    return art


# ================================================== extra artifacts (v2) ==
def build_extra():
    """Per-accessor material: filters funnel, gen family, rollings, stats, cap."""
    import quanta                                              # noqa: F401
    from quanta import flow
    from quanta.faclib import barra

    art = {}
    START = '2022-01-01'
    t_all = time.time()

    px = flow.astock('close_adj')
    turn = barra.cn6.month_turnover()
    size = barra.cn6.size()
    ret = flow.astock('ret')

    sub = turn.loc[START:]
    ret_sub = ret.reindex_like(sub)
    codes = sub.columns[:400]
    panel = sub.loc[:, codes]

    # ---- I/III: universe funnel ----------------------------------------
    print('  [funnel] filtering the universe...')
    listed = px.f.listing(126)                 # cumulative chain, not independent filters
    no_st = listed.f.not_st()
    tradable = no_st.f.tradestatus()
    funnel = pd.DataFrame({
        'raw': px.notna().sum(axis=1),
        'listing >=126d': listed.notna().sum(axis=1),
        'drop ST': no_st.notna().sum(axis=1),
        'tradable': tradable.notna().sum(axis=1),
        'filtered()': px.f.filtered().notna().sum(axis=1),
        'CSI 300': px.f.index_members('300').notna().sum(axis=1),
    }).loc[START:]
    art['funnel'] = funnel.resample('QE').last().dropna(how='all')

    # ---- II: gen family --------------------------------------------------
    print('  [gen] cut / d_cut / group / roll_weight...')
    art['cut'] = panel.gen.cut(right=40)
    art['dcut'] = panel.gen.d_cut(40, 60, 5)
    art['bins'] = panel.gen.group()
    art['portfolio'] = panel.gen.group().gen.portfolio(ret_sub)
    art['weights'] = panel.gen.weight()

    one = px['600519.XSHG'].dropna().loc['2023':].to_frame()
    art['rollw'] = pd.DataFrame({
        'close': one.iloc[:, 0],
        'mean3': one.iloc[:, 0].rolling(3).mean(),
        'weighted': one.gen.roll_weight([0.2, 0.3, 0.5]).iloc[:, 0],
    })

    # ---- II: rollings family --------------------------------------------
    art['roll_family'] = pd.DataFrame({
        'close': one.iloc[:, 0],
        'hi3': one.rollings(21).max(3).mean().iloc[:, 0],
        'lo3': one.rollings(21).min(3).mean().iloc[:, 0],
        'rank': one.rollings(21).ts_rank().iloc[:, 0],
    })

    # ---- II: stats family -----------------------------------------------
    print('  [stats] standard / z / neutral...')
    x = panel.stats.standard()
    art['std_hist'] = pd.DataFrame({
        'raw': panel.iloc[-1],
        'standardised': x.iloc[-1],
    })
    art['z'] = one.iloc[:, 0].stats.z(periods=60)
    neu = panel.stats.neutral(size=size.reindex_like(panel).fillna(0), resid=True)
    art['neutral_params'] = neu.params['size']
    art['neutral_corr'] = pd.DataFrame({
        'raw': panel.corrwith(size.reindex_like(panel), axis=1).rolling(63).mean(),
        'residual': neu.resid.corrwith(size.reindex_like(panel), axis=1).rolling(63).mean(),
    }).dropna()

    # ---- VI: capital ladder + two engines -------------------------------
    print('  [cap] weight -> share -> assets, test vs Chain...')
    tdt = flow.trade_days.iloc[-1]
    idx = pd.CategoricalIndex(['600519.XSHG', '000001.XSHE', '600036.XSHG',
                               '000002.XSHE', '601318.XSHG'], name='astock_code')
    w = pd.f.Series([0.3, 0.25, 0.2, 0.15, 0.1], idx, state='settle', unit='weight',
                    name=tdt, is_adj=False)
    sh = w.share(cash=1_000_000)
    art['ladder'] = pd.DataFrame({
        'weight': w.reindex(idx),
        'share': sh.reindex(idx),
        'assets': sh.assets().reindex(idx),
    })

    rank = panel.rank(axis=1)
    low = (rank <= 20).astype('float')
    monthly = low.groupby(low.index.to_period('M')).tail(1).dropna(how='all')
    bt = monthly.f.test().summary().returns.real.final
    chain = pd.f.chain(monthly, cash=1_000_000)
    chain()
    settle = chain.settle.dropna()
    art['engines'] = {
        'test': (1 + bt.fillna(0)).cumprod() / (1 + bt.fillna(0)).cumprod().iloc[0],
        'chain': settle,
        'turnover': chain.turnover.dropna(),
    }

    art['meta_extra'] = {'sec': time.time() - t_all,
                        'start': START,
                        'codes': len(codes)}
    print(f'  [extra] done in {art["meta_extra"]["sec"]:.1f}s')
    return art


def load_extra(render_only=False):
    path = CACHE / 'extra.pkl'
    if render_only and path.exists():
        print('loading cache', path)
        return pickle.loads(path.read_bytes())
    art = build_extra()
    path.write_bytes(pickle.dumps(art))
    print('cached ->', path)
    return art



# ================================================================== banner ==
def fig_banner(art, extra):
    fig = plt.figure(figsize=(15.6, 5.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(grad, extent=[0, 100, 0, 100], aspect='auto',
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                  'bg', ['#080e17', '#101d2c', '#16283a']), zorder=0)

    gx, gy = np.meshgrid(np.arange(2, 100, 3.0), np.arange(2, 100, 3.0))
    ax.scatter(gx.ravel(), gy.ravel(), s=1.2, color='#2f4a66', alpha=0.55, zorder=1)

    ax.add_patch(Rectangle((6, 62.5), 0.55, 24, color=TEAL, zorder=3))
    ax.text(8.4, 78, 'quanta', fontsize=74, color='white', fontweight='bold',
            fontfamily=EN, va='center', zorder=4,
            path_effects=[pe.withStroke(linewidth=0.1, foreground='white')])
    ax.text(9.0, 66.5, 'a local-first quantitative research framework',
            fontsize=17.5, color='#8fb3d9', fontfamily=EN, va='center', zorder=4)
    ax.text(9.0, 59.0, '本地优先的量化研究框架 · 从数据同步到因子研究, 再到实盘委托单, 一条链走完',
            fontsize=13.5, color='#7d94ad', fontfamily=CN, va='center', zorder=4)

    stats = [
        (f'{art["meta"]["tables"]}', 'tables in local DuckDB'),
        (f'{art["meta"]["stocks"]:,}', 'A-share codes'),
        (f'{art["meta"]["days"]:,}', 'trading days 2014-2026'),
        ('0.9.0', 'python >= 3.11'),
    ]
    for i, (big, small) in enumerate(stats):
        x = 8.6 + i * 15.2
        ax.text(x, 44.5, big, fontsize=21, color=TEAL, fontweight='bold',
                fontfamily=EN, va='center', zorder=4)
        ax.text(x, 38.4, small, fontsize=9.4, color='#8ea3b8', fontfamily=EN,
                va='center', zorder=4)

    chips = ['pandas accessor', 'DuckDB', 'JQData', 'Numba', 'Barra CN6 / US4',
             'research -> order -> settle']
    x = 8.4
    for c in chips:
        w = 2.05 + 0.72 * len(c)
        rounded(ax, x, 17.5, w, 7.6, '#17324a', ec='#2c5273', lw=0.9, r=3.6, z=3)
        ax.text(x + w / 2, 21.3, c, fontsize=9.6, color='#a9c6e2', ha='center',
                va='center', fontfamily=EN, zorder=4)
        x += w + 1.3

    layers = [('flow  ·  df.f', '#1d4f52'), ('gen / stats / rollings', '#20505c'),
              ('data  ·  faclib', '#24506b'), ('DuckDB  ·  JQData', '#284a76')]
    for i, (label, color) in enumerate(layers):
        y = 64.5 - i * 13.2
        rounded(ax, 72.5, y, 21.5, 10.6, color, ec='#3f6f96', lw=0.8, r=1.6, alpha=0.92, z=3)
        ax.text(83.2, y + 5.3, label, fontsize=10.2, color='#cfe2f3', ha='center',
                va='center', fontfamily=EN, zorder=4)
    ax.annotate('', xy=(72.2, 30.5), xytext=(72.2, 82),
                arrowprops=dict(arrowstyle='-|>', color='#3f6f96', lw=1.4), zorder=3)
    ax.text(70.4, 56, 'one call,\nfull stack', fontsize=9.6, color='#7d94ad', ha='right',
            va='center', fontfamily=EN, zorder=4)

    save(fig, 'banner.png', pad=0)


# ============================================================ architecture ==
def fig_architecture(art, extra):
    layers = [
        dict(color='#eef6f5', edge=TEAL, tag='research surface',
             title='quanta.flow  ·  DataFrame.f',
             chips=['astock("close_adj")', 'flow.astock.help("revenue")', 'filtered()',
                    'index_members("300")', 'label("swl1_code")', 'ic() · ir() · trend()',
                    'port() · test()', 'expose() · concept() · at()']),
        dict(color='#f2f1fb', edge=VIOLET, tag='analytical accessors',
             title='DataFrame.gen · rollings · stats · analysis',
             chips=['.gen.group()', '.gen.portfolio()', '.gen.weight()', '.gen.cut() · d_cut()',
                    '.rollings(21).max(3).mean()', '.rollings(w).ts_rank()',
                    '.stats.standard()', '.stats.neutral()', '.stats.OLS()',
                    '.analysis.sharpe()', '.analysis.maxdown()', '.db.write()']),
        dict(color='#fdf3ec', edge=AMBER, tag='factors & execution',
             title='faclib.barra (CN6 / US4)  ·  strategies.meta  ·  trade.account',
             chips=['size · bm · beta', 'hsigma · dastd · cmra', 'turnover x4', 'momentum x4',
                    'quality x10', 'value / growth / dividend', 'pool() -> ranker()',
                    'ensell() -> enbuy()', 'rebalance() -> signal() -> write()',
                    'pd.f.Series: weight / share / assets', 'pd.f.chain: step backtest']),
        dict(color='#eef3fd', edge=BLUE, tag='data pipelines',
             title='quanta.data  ·  quanta.mins',
             chips=['daily()', 'minute()', 'research_report()', 'dt_table (by trade date)',
                    'id_table (by security id)', 'meta / _common mixin',
                    'YTD -> single quarter']),
        dict(color='#f3f4f7', edge=SLATE, tag='storage & config',
             title='libs.db (engine facade)  ·  config/*.yaml + .env override',
             chips=['DuckDB (local / parquet)', 'MySQL (multi-user)', 'settings("libs")',
                    'libs.yaml · data.yaml · flow.yaml · factors.yaml · trade.yaml']),
    ]

    CHAR, PAD, GAPX, GAPY, CHIPH = 0.545, 1.25, 1.0, 1.35, 2.6
    for L in layers:
        rows, cur, cx = [], [], 6.0
        for c in L['chips']:
            w = PAD + CHAR * len(c)
            if cx + w > 94.0 and cur:
                rows.append(cur)
                cur, cx = [], 6.0
            cur.append((c, cx, w))
            cx += w + GAPX
        rows.append(cur)
        L['rows'] = rows
        L['h'] = 7.6 + len(rows) * (CHIPH + GAPY)

    gap = 3.4
    total = sum(L['h'] for L in layers) + gap * (len(layers) - 1)

    fig = plt.figure(figsize=(12.8, total / 100 * 12.8 * 0.98 + 0.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.5, total + 12.0)
    ax.axis('off')

    ax.text(4, total + 9.4, 'How the stack fits together', fontsize=19, color=INK,
            fontweight='bold', fontfamily=EN, va='center')
    ax.text(4, total + 4.0, '每一层都能单独使用: 有 config 就能读库, 有一个宽表就能做因子研究, 有一个策略类就能出委托单',
            fontsize=10.2, color=MUTED, fontfamily=CN, va='center')

    y_top = total
    for L in layers:
        h = L['h']
        y = y_top - h
        rounded(ax, 4, y, 91, h, L['color'], ec=L['edge'], lw=1.4, r=0.8)
        ax.text(5.8, y_top - 2.7, L['tag'].upper(), fontsize=8.3, color=L['edge'],
                fontweight='bold', fontfamily=EN, va='center')
        ax.text(5.8, y_top - 5.9, L['title'], fontsize=11.6, color=INK,
                fontweight='bold', fontfamily=EN, va='center')
        ry = y_top - 7.9 - CHIPH
        for row in L['rows']:
            for c, cx, w in row:
                rounded(ax, cx, ry, w, CHIPH, 'white', ec=L['edge'], lw=0.8,
                        r=1.2, alpha=0.96, z=3)
                ax.text(cx + w / 2, ry + CHIPH / 2, c, fontsize=7.5, color='#33404f',
                        ha='center', va='center', fontfamily=MONO, zorder=4)
            ry -= CHIPH + GAPY
        y_top = y - gap

    ax.annotate('', xy=(2.2, total - 1.0), xytext=(2.2, gap + 1.0),
                arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=1.6))
    ax.text(0.9, total / 2, 'requests flow up  ·  data flows down', rotation=90,
            fontsize=8.6, color=TEAL, ha='right', va='center', fontfamily=EN)

    save(fig, 'architecture.png', pad=0.14)


# =============================================================== inventory ==
def _domain(table):
    if table.startswith(('astockeod', 'aindexeod', 'afundeod')):
        return 'market prices'
    if table.startswith(('astockincome', 'astockbalancesheet', 'astockcashflow',
                         'astockindicator', 'astockdividend', 'astockforcast',
                         'astockperformance', 'astockemployee')):
        return 'fundamentals'
    if table.startswith(('astockhkhold', 'astockmtss', 'astockpledge',
                         'astockunlockshares', 'astockhktrade')):
        return 'holders & events'
    if table.startswith(('aindexweights', 'afund', 'astockindustrys', 'astockconcept',
                         'astockstatus', 'astocklisting', 'astockresearchreport')):
        return 'reference data'
    return 'factor snapshots'


def fig_inventory(art, extra):
    inv = art['inv'].copy()
    inv['domain'] = inv.table_name.map(_domain)
    inv['est_m'] = inv.estimated_size / 1e6
    colors = {'market prices': BLUE, 'fundamentals': TEAL, 'holders & events': AMBER,
              'reference data': SLATE, 'factor snapshots': PINK}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4),
                             gridspec_kw={'width_ratios': [1.38, 1], 'wspace': 0.3})

    ax = axes[0]
    top = inv.head(14).iloc[::-1]
    ax.barh(top.table_name, top.est_m, color=[colors[d] for d in top.domain],
            height=0.68, edgecolor='none')
    for name, v in zip(top.table_name, top.est_m):
        ax.text(v + 0.4, name, f'{v:,.1f}M', va='center', fontsize=8.2, color=MUTED,
                fontfamily=MONO)
    ax.set_xlim(0, top.est_m.max() * 1.22)
    ax.set_xlabel('estimated rows (millions)', fontsize=9.5, fontfamily=EN)
    ax.tick_params(axis='y', labelsize=9, length=0)
    ax.grid(axis='y', visible=False)
    titles(ax, 'The local store is already populated',
           '本机 DuckDB 中已落地的表 (按行数估计, 前 14 张)')

    ax = axes[1]
    dom = inv.groupby('domain').agg(tables=('table_name', 'count'),
                                    rows=('estimated_size', 'sum')).sort_values('tables')
    ax.barh(dom.index, dom.tables, color=[colors[d] for d in dom.index], height=0.6)
    for name, (tabs, rows) in dom.iterrows():
        ax.text(tabs + 0.35, name, f'{tabs} tables · {rows / 1e6:,.0f}M rows',
                va='center', fontsize=8.5, color=MUTED, fontfamily=EN)
    ax.set_xlim(0, dom.tables.max() * 1.62)
    ax.set_xlabel('number of tables', fontsize=9.5, fontfamily=EN)
    ax.tick_params(axis='y', labelsize=9, length=0)
    ax.grid(axis='y', visible=False)
    titles(ax, f'{len(inv)} tables, one schema',
           '按业务域汇总: 行情 / 财务 / 股东事件 / 参考数据 / 因子快照')

    save(fig, 'data_inventory.png')


# ==================================================================== zoo ===
def fig_zoo(art, extra):
    zoo = art['zoo'].sort_values('icir_ann')
    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    colors = [AMBER if v < 0 else TEAL for v in zoo.icir_ann]
    ax.barh(zoo.factor, zoo.icir_ann, color=colors, height=0.66)
    for name, v, ic in zip(zoo.factor, zoo.icir_ann, zoo.ic):
        ax.text(v + (0.06 if v >= 0 else -0.06), name, f'IC {ic:+.4f}',
                va='center', ha='left' if v >= 0 else 'right', fontsize=8.2,
                color=MUTED, fontfamily=MONO)
    ax.axvline(0, color='#aab3c0', lw=1)
    ax.set_xlabel('annualised IC-IR  (mean IC / std IC x sqrt(242))', fontsize=9.5,
                  fontfamily=EN)
    ax.set_xlim(zoo.icir_ann.min() * 1.6, zoo.icir_ann.max() * 1.6)
    ax.tick_params(axis='y', labelsize=9.5, length=0)
    ax.grid(axis='y', visible=False)
    titles(ax, 'Ten Barra CN6 factors, on live local data',
           '一行 faclib.barra.cn6.<factor>() 得到一张宽表; 再 .f.ic() 直接拿到 IC / IC-IR (2019 至今)')
    save(fig, 'factor_zoo.png')


# =============================================================== deciles ====
def fig_deciles(art, extra):
    dec = art['deciles']
    nav = (1 + dec).cumprod()
    fig = plt.figure(figsize=(12.6, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.24)
    ax = fig.add_subplot(gs[0])

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        'g', ['#0f9d8f', '#6fc3b8', '#d8d3c4', '#e9a97a', '#c0504d'])
    for col in nav.columns:
        i = int(col)
        color = cmap((i - 1) / 9)
        ax.plot(nav.index, nav[col], color=color, lw=2.3 if i in (1, 10) else 1.35,
                alpha=1.0 if i in (1, 10) else 0.85)
    # de-overlap the end labels in log space
    ax.set_yscale('log')
    ends = nav.ffill().iloc[-1]
    lo = float(nav.min().min()) * 0.92
    hi = float(ends.max()) * 1.10
    ax.set_ylim(lo, hi)
    span = np.log10(hi) - np.log10(lo)
    order = [(np.log10(v) - np.log10(lo)) / span for v in ends.sort_values().values]
    MIN = 0.050
    pos = []
    for b in order:
        pos.append(max(b, (pos[-1] + MIN) if pos else 0.02))
    over = pos[-1] - 0.965
    if over > 0:
        pos = [p - over for p in pos]
    for col, p in zip(ends.sort_values().index, pos):
        i = int(col)
        ax.text(1.008, max(p, 0.015), f'g{i}', transform=ax.transAxes, fontsize=8.4,
                color=cmap((i - 1) / 9), fontfamily=EN, fontweight='bold',
                va='center', ha='left')
    ax.set_ylabel('cumulative NAV (log)', fontsize=9.5, fontfamily=EN)
    ax.set_xlim(nav.index[0], nav.index[-1])
    ax.grid(axis='x', visible=False)
    titles(ax, 'Decile monotonicity in one line of pandas',
           'month_turnover 十分组, 2020 至今: .f.port() = 过滤 + .gen.group() + .gen.portfolio()')

    ax2 = fig.add_subplot(gs[1])
    ann = pd.Series({f'g{int(c)}': (1 + dec[c].dropna()).prod() ** (242 / dec[c].notna().sum()) - 1
                     for c in dec.columns})
    colors = [cmap((int(c) - 1) / 9) for c in dec.columns]
    ax2.bar(ann.index, ann.values * 100, color=colors, width=0.68)
    ax2.set_ylim(ann.min() * 100 * 1.22, ann.max() * 100 * 1.26)
    for x, v in zip(ann.index, ann.values * 100):
        ax2.text(x, v + (1.4 if v >= 0 else -1.4), f'{v:.0f}%', ha='center',
                 va='bottom' if v >= 0 else 'top', fontsize=8.2, color=MUTED, fontfamily=MONO)
    ax2.axhline(0, color='#aab3c0', lw=1)
    ax2.set_ylabel('annualised return (%)', fontsize=9.5, fontfamily=EN)
    ax2.grid(axis='x', visible=False)
    titles(ax2, 'Spread stays ordered', '低换手组持续跑赢高换手组')
    save(fig, 'decile_spread.png')


# ============================================================= neutralise ===
def fig_neutral(art, extra):
    n = art['neutral']
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6),
                             gridspec_kw={'width_ratios': [1.15, 1.15], 'wspace': 0.3})

    ax = axes[0]
    ts = n['corr_ts']
    ax.plot(ts.index, ts['raw'], color=AMBER, lw=1.8, label='raw factor')
    ax.plot(ts.index, ts['resid'], color=TEAL, lw=1.8,
            label='after .stats.neutral()')
    ax.fill_between(ts.index, ts['raw'], 0, color=AMBER, alpha=0.10)
    ax.axhline(0, color='#aab3c0', lw=1)
    ax.set_ylabel('63d mean cross-sectional corr with size', fontsize=9.5, fontfamily=EN)
    ax.legend(fontsize=8.8, loc='lower left')
    ax.grid(axis='x', visible=False)
    ic = n['ic']
    titles(ax, 'Size exposure, before and after',
           f'换手率因子与市值的截面相关性: 中性化后压在 0 线上; IC-IR '
           f'{ic["raw_icir"]:+.2f} -> {ic["resid_icir"]:+.2f}')

    ax = axes[1]
    raw = n['ind_raw']
    labels = [f'SW1 {k}' for k in raw.index]
    yy = np.arange(len(labels))[::-1]
    for y, v in zip(yy, raw.values):
        ax.plot([0, v], [y, y], color='#cfd6df', lw=1.6, zorder=1)
    ax.scatter(raw.values, yy, s=54, color=AMBER, zorder=3, label='raw factor')
    ax.scatter(n['ind_res'].values, yy, s=54, color=TEAL, zorder=3, label='residual')
    ax.set_yticks(yy, labels, fontsize=8.8)
    ax.axvline(0, color='#aab3c0', lw=1)
    ax.set_xlabel('mean industry factor value (standardised)', fontsize=9.5, fontfamily=EN)
    ax.legend(fontsize=8.8, loc='lower right')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(min(-0.02, raw.min() * 1.25), max(0.02, raw.max() * 1.3))
    titles(ax, 'Industry tilts removed too',
           f'{n["shape"]} x {n["n_factor"]} regressors in {n["sec"]:.1f}s (numba + einsum)')
    save(fig, 'neutralise.png')


# =============================================================== backtest ===
def fig_backtest(art, extra):
    bt = art['bt']
    fig = plt.figure(figsize=(12.6, 6.7))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1], hspace=0.38)
    ax = fig.add_subplot(gs[0])
    ax.plot(bt['real'].index, bt['real'], color=TEAL, lw=2.2,
            label=f'strategy, real fills + cost (ann {bt["ann"]:.1%}, Sharpe {bt["sharpe"]:.2f})')
    ax.plot(bt['pure'].index, bt['pure'], color=TEAL, lw=1.2, ls='--', alpha=0.85,
            label='strategy, no cost (theoretical)')
    ax.plot(bt['bench'].index, bt['bench'], color=SLATE, lw=1.6,
            label=f'equal-weight filtered universe (ann {bt["bench_ann"]:.1%}, '
                  f'Sharpe {bt["bench_sharpe"]:.2f})')
    ax.set_yscale('log')
    ax.set_ylabel('NAV (log)', fontsize=9.5, fontfamily=EN)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax.set_yticks([], minor=True)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:.2f}x'))
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(axis='x', visible=False)
    titles(ax, 'Filter -> rank -> equal weight -> .f.test().summary()',
           f'低换手 40 只, 月度调仓, {bt["n_days"]:,} 个交易日; 含涨跌停约束与双边成本 0.075%')

    ax2 = fig.add_subplot(gs[1])
    tno = bt['turnover'].dropna()
    ax2.bar(tno.index, tno.values * 100, width=18, color='#9fc7c1')
    ax2.set_ylabel('monthly turnover (%)', fontsize=9.5, fontfamily=EN)
    ax2.set_ylim(0, max(tno.values * 100) * 1.3)
    ax2.grid(axis='x', visible=False)
    ax2.text(0.995, 0.84, f'mean daily turnover {bt["turnover_mean"]:.1%}',
             transform=ax2.transAxes, ha='right', fontsize=8.8, color=MUTED, fontfamily=EN)
    save(fig, 'backtest.png')


# =============================================================== workflow ===
def fig_workflow(art, extra):
    fig = plt.figure(figsize=(13.8, 5.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    ax.text(3.5, 93, 'One object, from research to the order file', fontsize=16.5,
            color=INK, fontweight='bold', fontfamily=EN, va='center')
    ax.text(3.5, 87.5, '研究里验证过的因子, 直接走进策略类的钩子, 再变成券商可读的委托单与结算单',
            fontsize=10.2, color=MUTED, fontfamily=CN, va='center')

    steps = [
        ('factor', 'faclib.barra.cn6.<x>()', 'wide panel: date x code'),
        ('universe', '.f.filtered() / index_members()', 'listing 126d, no ST, tradable'),
        ('rank', 'meta.pool() -> ranker()', 'top N by factor, per date'),
        ('target', 'rebalance() -> signal()', 'weight -> share, rounded to 100'),
        ('order', 'account.pipeline.write()', 'order/<trade_date>.csv'),
        ('settle', 'account.settle()', 'settle/<trade_date>.csv'),
    ]
    accents = [TEAL, BLUE, VIOLET, AMBER, PINK, SLATE]
    w, gap = 13.4, 2.0
    x = 3.5
    for i, (tag, code, note) in enumerate(steps):
        color = accents[i]
        rounded(ax, x, 53, w, 22, 'white', ec=color, lw=1.5, r=1.4)
        ax.text(x + w / 2, 70.0, tag.upper(), fontsize=10.2, color=color, ha='center',
                va='center', fontweight='bold', fontfamily=EN)
        ax.text(x + w / 2, 62.4, code, fontsize=7.9, color=INK, ha='center', va='center',
                fontfamily=MONO)
        ax.text(x + w / 2, 56.6, note, fontsize=7.6, color=MUTED, ha='center', va='center',
                fontfamily=EN)
        if i < len(steps) - 1:
            ax.annotate('', xy=(x + w + gap - 0.35, 64), xytext=(x + w + 0.25, 64),
                        arrowprops=dict(arrowstyle='-|>', color='#b6bfcc', lw=1.3))
        x += w + gap

    rounded(ax, 3.5, 6, 46, 38, '#f6f8fb', ec='#d3dae4', lw=1.0, r=1.2)
    ax.text(5.2, 39.5, 'WORKSPACE ON DISK', fontsize=8.0, color=MUTED,
            fontweight='bold', fontfamily=EN, va='center')
    tree = ['d:/strategys/strategy_001/',
            '  +- order/   2026-11-28.csv    <- written by strategy.write()',
            '  +- settle/  2026-11-27.csv    <- broker fills, read by account.settle()']
    for i, line in enumerate(tree):
        ax.text(5.2, 30.5 - i * 7.4, line, fontsize=8.4, color='#33404f',
                fontfamily=MONO, va='center')

    rounded(ax, 52, 6, 44, 38, '#f6f8fb', ec='#d3dae4', lw=1.0, r=1.2)
    ax.text(53.7, 39.5, 'HOOKS YOU OVERRIDE', fontsize=8.0, color=MUTED,
            fontweight='bold', fontfamily=EN, va='center')
    hooks = ['factor()      your alpha, any date x code panel',
             'pool()        universe from factor().f.filtered()',
             'ranker()      ordering used by ensell() / enbuy()',
             'rebalance()   target shares, min_change filter',
             'write()       one line -> the order csv']
    for i, line in enumerate(hooks):
        ax.text(53.7, 32.4 - i * 6.0, line, fontsize=8.4, color='#33404f',
                fontfamily=MONO, va='center')

    save(fig, 'workflow.png', pad=0.1)

# ============================================================ api map ======
def fig_api_map(art, extra):
    cards = [
        ('pandas · gen', 'df.gen', [
            'group(rule, order)', 'portfolio(ret, weight, shift)',
            'weight(w_df, pct)', 'cut(right, left, rng, pct)',
            'd_cut(count, max_count, delay)', 'roll_weight(array)',
            'peaks(periods, top, bottom, median)'], TEAL),
        ('pandas · rollings', 'df.rollings(w)', [
            'max(n).mean() / .std() / .sum()', 'max(n).apply(func)',
            'max(n).values', 'min(n).mean() / .std() / ...',
            'ts_rank(pct=True)'], VIOLET),
        ('pandas · stats', 'df.stats', [
            'standard(method, rank, axis)', 'z(periods)',
            'const(columns, prefix)', 'OLS(roll, returns)',
            'neutral(**factors, resid)', 'expose(*xs, limit)'], '#6b5bd2'),
        ('pandas · analysis / tools / db', 'df.analysis · tools · db', [
            'sharpe(periods) · maxdown(iscumprod)', 'effective()',
            'log(bias_adj) · shift(n)', 'fillna(fill_list) · array_roll(w)',
            'write(table) · write_parquet(path)'], BLUE),
        ('quanta.flow · data', 'flow.astock / afund / aindex', [
            '__call__(columns, end, quarter_adj, quarter_diff)',
            'finance(column, quarter_adj, quarter_diff)',
            'help(key) · _help', 'multilize(column, value_column)',
            'listing(limit) · not_st(value)', 'code_standard() · traced_index()'], TEAL),
        ('DataFrame.f · universe', 'f accessor', [
            'listing(limit) · not_st(value)', 'tradestatus(periods) · filtered(...)',
            'index_members(code, invert)', 'label(code) · expand()',
            'info(column)', 'at(start, end, head)'], AMBER),
        ('DataFrame.f · signal', 'f accessor', [
            'ic(shift) · ir() · trend(periods)',
            'port(ret) · test(shift) · chain(cash)',
            'corr(others) · expose(**factors)',
            'concept(label, how, expand)',
            'Series.f: info · day_shift · ic_predict'], PINK),
        ('execution & library', 'faclib · cap · account', [
            'barra.cn6.<39 factors>() · us4.<10 factors>',
            'cn6.summary() · merge(key) · neutral()',
            'tech.rsi(ret, periods)',
            'pd.f.Series / unit / chain / merge / industry',
            'meta.pool()->write() · account.settle()'], SLATE),
    ]

    COLS, GAP_X, GAP_Y = 4, 2.0, 2.2
    CARD_W = (100 - 4 - GAP_X * (COLS - 1)) / COLS
    LINE_H = 2.05
    rows = [cards[i:i + COLS] for i in range(0, len(cards), COLS)]
    heights = [[5.6 + len(c[2]) * LINE_H + 1.4 for c in row] for row in rows]
    total = sum(max(h) for h in heights) + GAP_Y * (len(rows) - 1)

    fig = plt.figure(figsize=(15.6, total / 100 * 15.6 * 1.02 + 0.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, total + 9)
    ax.axis('off')
    ax.text(2, total + 6.6, 'The full function surface', fontsize=19, color=INK,
            fontweight='bold', fontfamily=EN, va='center')
    ax.text(2, total + 2.2, '每一块都能单独调用: 有 config 就能读库, 有一个宽表就能做研究, 有一个策略类就能出委托单',
            fontsize=10, color=MUTED, fontfamily=CN, va='center')

    y_top = total
    for row, h_row in zip(rows, heights):
        h = max(h_row)
        x = 2
        for card, ch in zip(row, h_row):
            title, sub, lines, color = card
            ax.add_patch(FancyBboxPatch((x, y_top - h), CARD_W, h - 1.2,
                                        boxstyle='round,pad=0,rounding_size=0.5',
                                        facecolor='white', edgecolor=color, lw=1.3, zorder=2))
            ax.add_patch(FancyBboxPatch((x, y_top - 4.4), CARD_W, 3.2,
                                        boxstyle='round,pad=0,rounding_size=0.5',
                                        facecolor=color, edgecolor='none', alpha=0.13, zorder=2))
            ax.text(x + 1.2, y_top - 2.8, title, fontsize=10.2, color=color,
                    fontweight='bold', fontfamily=EN, va='center', zorder=3)
            ax.text(x + 1.2, y_top - 6.0, sub, fontsize=7.8, color=MUTED,
                    fontfamily=MONO, va='center', zorder=3)
            ly = y_top - 8.6
            for line in lines:
                ax.text(x + 1.4, ly, line, fontsize=7.7, color='#33404f',
                        fontfamily=MONO, va='center', zorder=3)
                ly -= LINE_H
            x += CARD_W + GAP_X
        y_top -= h + GAP_Y

    save(fig, 'api_map.png', pad=0.12)


# ========================================================= gen family ======
def fig_gen_family(art, extra):
    fig = plt.figure(figsize=(13.6, 8.6))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    cut = extra['cut'].astype('float')
    dcut = (extra['dcut'] > 0).astype('float')
    churn_cut = (cut.diff().fillna(0) != 0).sum(axis=1)
    churn_dcut = (dcut.diff().fillna(0) != 0).sum(axis=1)
    ax.plot(churn_cut.index, churn_cut.rolling(21).mean(), color=SLATE, lw=2.0, label='gen.cut(right=40)')
    ax.plot(churn_dcut.index, churn_dcut.rolling(21).mean(), color=TEAL, lw=2.0,
            label='gen.d_cut(40, 60, delay=5)')
    ax.set_ylabel('names swapped per day (21d mean)', fontsize=8.8, fontfamily=EN)
    ax.legend(fontsize=8.4, loc='upper right')
    ax.set_ylim(0, max(churn_cut.rolling(21).mean().max(), churn_dcut.max()) * 1.1)
    ax.grid(axis='x', visible=False)
    titles(ax, 'cut() vs d_cut(): churn', f'同样持有 40 只, d_cut 的持有期让日均换手降到 '
                                         f'{churn_dcut.mean():.1f} 只 / 天 (cut {churn_cut.mean():.1f})')

    ax = fig.add_subplot(gs[0, 1])
    rw = extra['rollw'].iloc[-120:]
    ax.plot(rw.index, rw['close'], color='#c8cfda', lw=1.6, label='close (600519)')
    ax.plot(rw.index, rw['mean3'], color=SLATE, lw=1.3, ls='--', label='rolling(3).mean()')
    ax.plot(rw.index, rw['weighted'], color=AMBER, lw=2.0,
            label='gen.roll_weight([0.2, 0.3, 0.5])')
    ax.legend(fontsize=8.2, loc='upper left')
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('adjusted close', fontsize=8.8, fontfamily=EN)
    titles(ax, 'roll_weight(): a tilted smoother', '最近一期权重最大, 比等权均值更贴当前价 (近 120 个交易日)')

    ax = fig.add_subplot(gs[1, 0])
    bins = extra['bins']
    share = pd.DataFrame({i: (bins == i).sum(axis=1) for i in range(1, 11)}).resample('ME').mean()
    bottom = np.zeros(len(share))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        'g', ['#0f9d8f', '#6fc3b8', '#d8d3c4', '#e9a97a', '#c0504d'])
    for i in range(1, 11):
        col = share[i].values
        ax.fill_between(share.index, bottom, bottom + col, color=cmap((i - 1) / 9), lw=0, alpha=0.95)
        bottom += col
    ax.set_ylabel('names per decile', fontsize=8.8, fontfamily=EN)
    ax.set_ylim(0, bottom.max() * 1.06)
    ax.grid(axis='x', visible=False)
    titles(ax, 'gen.group()', f'默认十分位分箱 (numba 并行); {int(extra["meta_extra"]["codes"])} 只股票 / 每箱约 40 只')

    ax = fig.add_subplot(gs[1, 1])
    port = (1 + extra['portfolio']).cumprod()
    ends = port.ffill().iloc[-1].sort_values()
    lo, hi = float(port.min().min()) * 0.9, float(ends.max()) * 1.12
    ax.set_yscale('log')
    ax.set_ylim(lo, hi)
    for col in port.columns:
        i = int(col)
        ax.plot(port.index, port[col], color=cmap((i - 1) / 9),
                lw=2.0 if i in (1, 10) else 1.1, alpha=1.0 if i in (1, 10) else 0.85)
    span = np.log10(hi) - np.log10(lo)
    pos, last = [], -1.0
    for v in ends.values:
        p = max((np.log10(v) - np.log10(lo)) / span, last + 0.05)
        pos.append(p)
        last = p
    for (col, v), p in zip(ends.sort_values().items(), pos):
        i = int(col)
        ax.text(1.008, min(max(p, 0.02), 0.98), f'g{i}', transform=ax.transAxes, fontsize=7.8,
                color=cmap((i - 1) / 9), fontfamily=EN, fontweight='bold', va='center')
    ax.set_ylabel('cumulative NAV (log)', fontsize=8.8, fontfamily=EN)
    ax.set_xlim(port.index[0], port.index[-1])
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.grid(axis='x', visible=False)
    titles(ax, 'gen.portfolio()', '分组标签 x 收益 = 各箱净值 (.f.port() 的内核)')
    save(fig, 'gen_family.png')


# ====================================================== rollings family ====
def fig_roll_family(art, extra):
    r = extra['roll_family']
    fig = plt.figure(figsize=(13.2, 8.8))
    gs = fig.add_gridspec(3, 1, hspace=0.62)
    specs = [
        ('hi3', 'rollings(21).max(3).mean()', TEAL, '窗口内前 3 大值的均值'),
        ('lo3', 'rollings(21).min(3).mean()', AMBER, '窗口内后 3 小值的均值'),
        ('rank', 'rollings(21).ts_rank()', VIOLET, '当日收盘价在其 21 日窗口中的分位'),
    ]
    for i, (col, label, color, note) in enumerate(specs):
        ax = fig.add_subplot(gs[i])
        ax.plot(r.index, r['close'], color='#c8cfda', lw=0.9)
        ax.plot(r.index, r[col], color=color, lw=1.7, label=label)
        ax.plot([], [], color='#c8cfda', lw=0.9, label='close (600519)')
        if col == 'rank':
            ax.set_ylim(-0.05, 1.05)
            ax.axhline(0.5, color='#c8cfda', lw=1, ls=':')
        ax.legend(fontsize=8.6, loc='upper left', ncols=2)
        ax.grid(axis='x', visible=False)
        if i == 0:
            ax.set_title('rollings: one window, three reductions  /  同一 .rollings(21) 对象, 不同归约',
                         loc='left', fontsize=12.5, color=INK, fontweight='bold',
                         fontfamily=CN, pad=10)
        ax.text(0.995, 0.5, note, transform=ax.transAxes, ha='right', va='center',
                fontsize=8.4, color=MUTED, fontfamily=CN,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.75))
    save(fig, 'roll_family.png')


# ========================================================= stats family ====
def fig_stats_family(art, extra):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.4),
                             gridspec_kw={'wspace': 0.32})
    fmt = matplotlib.dates.DateFormatter('%Y')

    ax = axes[0]
    h = extra['std_hist'].dropna()
    ax.hist(h['raw'], bins=45, color=SLATE, alpha=0.45, label='raw')
    ax.hist(h['standardised'], bins=45, color=TEAL, alpha=0.65, label='standardised')
    ax.set_yticks([])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('cross-section value', fontsize=8.8, fontfamily=EN)
    ax.legend(fontsize=8.4, loc='upper right')
    titles(ax, 'stats.standard()',
           f'原始偏度 {h["raw"].skew():.2f} -> 标准化后均值 0 / 标准差 1')

    ax = axes[1]
    z = extra['z'].dropna()
    ax.plot(z.index, z.values, color=TEAL, lw=1.2)
    ax.axhline(0, color='#aab3c0', lw=1)
    for y in (2, -2):
        ax.axhline(y, color=AMBER, lw=1, ls='--', alpha=0.85)
    ax.set_ylabel('z-score', fontsize=8.8, fontfamily=EN)
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.grid(axis='x', visible=False)
    titles(ax, 'stats.z(60)', '时序 z 分数, ±2 虚线即极端区')

    ax = axes[2]
    c = extra['neutral_corr']
    ax.plot(c.index, c['raw'], color=AMBER, lw=1.5, label='raw')
    ax.plot(c.index, c['residual'], color=TEAL, lw=1.5, label='residual')
    ax.axhline(0, color='#aab3c0', lw=1)
    ax.legend(fontsize=8.4, loc='center left')
    ax.set_ylabel('63d corr with size', fontsize=8.8, fontfamily=EN)
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.grid(axis='x', visible=False)
    titles(ax, 'stats.neutral(size=...)', '逐日 size 暴露被压到 0 (系数面板可回看)')
    save(fig, 'stats_family.png')


# =============================================================== funnel ====
def fig_funnel(art, extra):
    f = extra['funnel']
    last = f.dropna(how='all').iloc[-1]
    stages = ['raw', 'listing >=126d', 'drop ST', 'tradable', 'filtered()']
    colors = [SLATE, '#7c8aa0', BLUE, '#8fb3d9', TEAL]
    vals = [last[s] for s in stages]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4),
                             gridspec_kw={'width_ratios': [1.05, 1], 'wspace': 0.32})

    ax = axes[0]
    y = np.arange(len(stages))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 60, yi, f'{v:,.0f}  ({v / vals[0]:.0%})', va='center', fontsize=8.8,
                color=MUTED, fontfamily=MONO)
    ax.set_yticks(y, stages, fontsize=9)
    ax.set_xlim(0, vals[0] * 1.28)
    ax.set_xlabel('names', fontsize=8.8, fontfamily=EN)
    ax.grid(axis='y', visible=False)
    titles(ax, 'Universe funnel', f'{last.name:%Y-%m} 的股票池逐级过滤; 最终 {vals[-1]:,.0f} 只可交易')

    ax = axes[1]
    ax.plot(f.index, f['raw'], color=SLATE, lw=1.6, label='raw')
    ax.plot(f.index, f['filtered()'], color=TEAL, lw=2.0, label='filtered()')
    ax.plot(f.index, f['CSI 300'], color=AMBER, lw=1.8, label='index_members("300")')
    ax.legend(fontsize=8.4, loc='center right')
    ax.set_ylabel('names', fontsize=8.8, fontfamily=EN)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'))
    ax.grid(axis='x', visible=False)
    ax.set_ylim(0, f['raw'].max() * 1.12)
    titles(ax, 'Same chain over time', '过滤口径稳定; 成分股随指数调整而变')
    save(fig, 'funnel.png')


# ============================================================== engines ====
def fig_engines(art, extra):
    fig = plt.figure(figsize=(13.6, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.26)

    ax = fig.add_subplot(gs[0])
    ax.axis('off')
    lad = extra['ladder']
    cell = [[f'{w:.0%}', f'{s:,.0f}', f'{a:,.0f}'] for w, s, a in
            zip(lad['weight'], lad['share'], lad['assets'])]
    total = f'{lad["assets"].sum():,.0f}'
    rows = [[c.split('.')[0]] + r for c, r in zip(lad.index, cell)] + [['total', '100%', '-', total]]
    tbl = ax.table(cellText=rows,
                   colLabels=['code', 'weight', 'share', 'assets (CNY)'],
                   loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.7)
    for j in range(4):
        tbl[(0, j)].set_facecolor('#e8f4f2')
        tbl[(0, j)].set_text_props(fontweight='bold', color=INK)
    ax.set_title('weight -> share -> assets  (cash = 1,000,000)',
                 loc='left', fontsize=11.5, color=INK, fontweight='bold', fontfamily=EN, pad=4)
    ax.text(0.0, 0.02, 'share 由收盘价换算并取整到 100 股, 差额留在现金; assets 为持仓市值',
            transform=ax.transAxes, fontsize=8.6, color=MUTED, fontfamily=CN, va='bottom')

    ax = fig.add_subplot(gs[1])
    e = extra['engines']
    chain = e['chain']
    nav = chain / float(np.asarray(chain)[0])
    ax.plot(nav.index, nav.values, color=TEAL, lw=2.0,
            label='pd.f.chain(...) equity (cash 1,000,000)')
    ax.set_ylabel('NAV (normalised to 1.0)', fontsize=8.8, fontfamily=EN)
    ax.legend(fontsize=8.6, loc='upper left')
    ax2 = ax.twinx()
    tno = e['turnover']
    ax2.bar(tno.index, np.asarray(tno) * 100, width=18, color=AMBER, alpha=0.35)
    ax2.set_ylabel('turnover per rebalance (%)', fontsize=8.8, fontfamily=EN)
    ax2.set_ylim(0, max(np.asarray(tno) * 100) * 3.4)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
    ax.grid(axis='x', visible=False)
    final = float(np.asarray(chain)[-1])
    ax.text(0.99, 0.05, f'final assets {final:,.0f}  ·  {len(chain)} steps',
            transform=ax.transAxes, ha='right', fontsize=8.8, color=MUTED, fontfamily=EN,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.85))
    titles(ax, 'Chain(): day-by-day capital accounting',
           '每个 Unit = 一次 目标->成交->结算; 现金、整数股、成交价各记账, 换手见灰柱')
    save(fig, 'engines.png')


# ==================================================================== main ==
FIGS = [fig_banner, fig_architecture, fig_inventory, fig_zoo, fig_deciles,
        fig_neutral, fig_backtest, fig_workflow,
        fig_api_map, fig_gen_family, fig_roll_family, fig_stats_family,
        fig_funnel, fig_engines]


def main():
    render_only = '--render' in sys.argv
    t = time.time()
    art = load_artifacts(render_only=render_only)
    extra = load_extra(render_only=render_only)
    print(f'artifacts ready in {time.time() - t:.1f}s')
    for fn in FIGS:
        t = time.time()
        fn(art, extra)
        print(f'{fn.__name__} {time.time() - t:.1f}s')
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
