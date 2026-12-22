"""Static research figures, no GUI required."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


TEAL, NAVY, GOLD = '#008779', '#193657', '#c46b23'


def render(r, output, mode):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#cdd7de',
                         'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'axes.titlepad': 12, 'axes.labelcolor': NAVY, 'text.color': NAVY,
                         'xtick.color': NAVY, 'ytick.color': NAVY, 'font.size': 10})

    def board(title):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
        fig.get_layout_engine().set(w_pad=.28, h_pad=.23)
        fig.suptitle(f'QUANTA    /    {title}    ·    {mode.upper()}', fontsize=17,
                     fontweight='bold', ha='left', x=.035)
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e4ebed')
        return fig, axes.flat

    def series(ax, frame, title, colors=(TEAL, NAVY)):
        for (label, values), color in zip(frame.items(), colors):
            ax.plot(frame.index, values, lw=1.45, label=label, color=color)
        ax.set_title(title)
        ax.xaxis.set_major_locator(matplotlib.dates.AutoDateLocator(minticks=3, maxticks=6))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
        if len(frame.columns) > 1:
            ax.legend(frameon=False, ncol=2, loc='best')

    fig, (a, b, c, d) = board('Signal diagnostics')
    series(a, r['universe'], '01   Universe   /   stocks', (NAVY, TEAL))
    series(b, r['coverage'].min(axis=1).to_frame('Coverage'), '02   Lowest return coverage across deciles')
    b.set_ylim(0, 1.04)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    corr = r['correlation']
    c.grid(False)
    c.imshow(corr, vmin=-1, vmax=1, cmap='BrBG', aspect='auto')
    c.set_xticks(range(len(corr)), corr.columns)
    c.set_yticks(range(len(corr)), corr.index)
    for (i, j), value in np.ndenumerate(corr.values):
        c.text(j, i, f'{value:.2f}', ha='center', va='center', color='white' if abs(value) > .55 else NAVY)
    c.set_title('03   Mean daily factor correlations')
    series(d, r['exposure'], '04   Correlation with log market cap', (GOLD, TEAL))
    fig.savefig(output / 'case_diagnostics.png', dpi=150)
    plt.close(fig)

    fig, (a, b, c, d) = board('Next-session evaluation   /   gross')
    ic = r['ic'].Composite
    series(a, ic.to_frame('Daily').assign(Smoothed=ic.rolling(20).mean()),
           '05   Pearson IC   /   20-session mean', ('#a4bcd0', TEAL))
    series(b, ic.cumsum().to_frame('IC'), '06   Cumulative IC   /   sum, not a return')
    groups = r['returns']
    c.bar(groups.columns, groups.mean() * 10000, color=[GOLD] + ['#abc4ce'] * 8 + [TEAL])
    c.set_xticks(groups.columns)
    c.axhline(0, color=NAVY, lw=.8)
    c.set_title('07   Mean daily returns   /   bp, low to high score')
    nav = (1 + groups[10]).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    series(d, (nav - 1).to_frame('Cumulative').assign(Drawdown=drawdown),
           '08   Highest decile   /   return and drawdown', (TEAL, GOLD))
    d.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(output / 'case_performance.png', dpi=150)
    plt.close(fig)
