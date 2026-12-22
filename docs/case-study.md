# From five signals to a daily A-share portfolio

[简体中文](case-study.zh-CN.md) · [Home](../README.md) · [Guide](guide.md) · [Run the example](../examples/multi_factor/main.py)

**Can a score rank stocks correctly while its highest decile loses money?** Yes. In the seeded simulation below, the top decile beats the bottom by 3.83 basis points per session on average, yet loses 4.57% cumulatively. We will reproduce that result, inspect the score and turn the last ranking into target weights. These are simulated observations, not A-share performance claims.

## 1. Choose an input

From a checkout with the [project dependencies](../pyproject.toml) installed, run:

```bash
python examples/multi_factor/main.py --mode synthetic --seed 42 --output artifacts/case
```

[The simulator](../examples/multi_factor/panels.py) creates 504 weekdays × 300 fictitious stocks, a market component, a weak one-session reversal, random exclusions and delayed quarterly disclosures. Weekdays are not an exchange calendar. No private package, credentials or database are required. The script registers Quanta's pandas accessors using a temporary DuckDB configuration. An optional import warning about `aindexeodprices` is expected with this empty sandbox. The first run includes JIT compilation.

**Existing local data:** use the same pipeline with an explicit DuckDB file. Omit `--output` for console results only.

```bash
python examples/multi_factor/main.py --mode local --database /path/to/Locals.duckdb --start 2023-01-01 --end 2024-12-31
```

The adapter opens the file with `read_only=True`. It does not sync data, load a brokerage account or write orders. `--output` writes only the research files listed below; use a fresh directory for each run. The expected `jq_data` schema is:

| Table | Columns |
|---|---|
| `astockeodprices` | `trade_dt`, `astock_code`, `close_adj`, `avgprice_adj`, `volume` |
| `astockeodderivativeindicator` | `trade_dt`, `astock_code`, `val_mv` |
| `astockbalancesheet` | `id_key`, `astock_code`, `ann_dt`, `report_period`, `total_assets`, `total_liability` |

The daily tables must have one row per date and code. They are inner-joined, so check dates for missing sessions before interpreting a one-row lag. Include at least 63 sessions and 30 complete stocks. Local dates are inclusive and include the warm-up. The display below uses only synthetic data.

## 2. Build a common universe

Each input panel has sessions on rows and stocks on columns. The local screen requires positive volume, valid positive size and all five signals. It is not a full ST, listing-age or price-limit screen. Days with fewer than 30 complete stocks are excluded from scoring.

| Signal | Higher score means | Calculation at close *t* |
|---|---|---|
| Momentum | Stronger earlier trend | Close at *t−5* / close at *t−60* − 1 |
| Reversal | Weaker recent performance | Negative five-session return |
| Low risk | Lower realized volatility | Negative 20-session standard deviation of daily returns |
| Quality | Less balance-sheet leverage | 1 − liabilities / assets |
| Intraday | Weaker finish relative to VWAP | 1 − adjusted close / adjusted VWAP |

The intraday proxy uses the daily VWAP, not a separate minute store. `quality_asof` implements a narrow point-in-time rule for a **stock** variable: a filing is usable only on the first session strictly after announcement. A late older period cannot displace a newer period; revisions take effect prospectively. Values expire 180 calendar days after period end. This is not a quarterly flow-differencing engine. For cumulative income fields see the [financial PIT guide](guide.md#en-pit).

## 3. Combine and remove linear size exposure

In [research()](../examples/multi_factor/main.py), standardize each signal across eligible stocks, average them equally and smooth over ten sessions. Require at least two observations, reapply today's mask, then regress the result on log market capitalization with an intercept.

```python
factors = {k: v.where(universe).stats.standard(axis=1) for k, v in raw.items()}
before = (sum(factors.values()) / len(factors)).rolling(10, min_periods=2).mean().where(universe)
score = before.stats.neutral(size=size, l2=0).resid
```

![Universe, return coverage, factor correlations and size exposure](images/case_diagnostics.png)

The reversal and intraday signals have a mean daily correlation of **0.43**. Equal weighting therefore does not imply independent bets. The residual's absolute daily correlation with log size falls below `1e-12` in this run. This does not guarantee size-neutral **holdings** after ranking.

## 4. Evaluate the next session

```python
ret = p.close.pct_change(fill_method=None)
labels = score.gen.group(rule=10)
stats = labels.gen.portfolio(ret, shift=1, fillna=False, return_stats=True)
ic = score.shift(1).corrwith(ret, axis=1)
```

The portfolio shifts labels internally. For Pearson IC we shift the score explicitly, never twice. Both compare the signal at *t* with the close-to-close return ending at *t+1*. The script keeps dates with returns for all ten groups and checks D10 against an independent pandas mean over yesterday's members. Inspect `coverage` for missing returns within a group.

![Daily and cumulative IC, mean decile returns and D10 drawdown](images/case_performance.png)

| Seed 42 · 2023-03-29 through 2024-12-05 | Result |
|---|---:|
| Evaluated sessions | 442 |
| Mean composite IC | 0.006699 |
| D1 / D10 mean daily return | −4.62 / −0.79 bp |
| D10 cumulative gross return | −4.57% |
| D10 maximum drawdown | −18.84% |

The strongest individual mean IC is intraday (0.058015). The synthetic generator deliberately plants reversal; smoothing can dilute that short-lived effect. Try changing `--seed` before drawing conclusions. Cumulative IC is a sum of correlations, not wealth. These returns omit fees, slippage, fills and trading constraints; using the close to score a stock does not guarantee execution at that close.

## 5. Inspect the next target

`--output` produces seven CSVs: `case_universe`, `case_coverage`, `case_correlation`, `case_exposure`, `case_ic`, `case_returns` and `case_signal`, plus [two PNG dashboards](../examples/multi_factor/plots.py). Returns are decimal fractions. The last signal needs no future return.

```python
import pandas as pd
signal = pd.read_csv('artifacts/case/case_signal.csv', index_col=0)
assert abs(signal.target.sum() - 1) < 1e-10
print(signal.nlargest(5, 'delta'))
```

`target` equally weights the latest D10. `delta` compares it with the previous available target, not actual holdings. A zero target with negative delta is a departure. These are research weights, not share counts or broker instructions.
