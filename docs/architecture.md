# Quanta architecture and extension guide

[简体中文](architecture.zh-CN.md) / [Home](../README.md) / [User guide](guide.md) / [Benchmarks](benchmarks.md)

Quanta keeps dates and security codes on pandas objects at the research boundary. Storage adapters translate local records into panels; numerical routines operate on arrays where that pays off. **A factor panel is the handoff point**: evaluating it and generating account orders are separate operations. This guide follows both paths and identifies where to change the code.

[1. Design principles and module boundaries](#design) / [API call paths](#api-map) / [2. Configuration and initialization](#startup) / [3. Updates and persistence](#storage) / [4. Readers: EOD, PIT and Minute](#readers) / [5. Panel computation and risk controls](#compute) / [6. Grouping, return alignment and diagnostics](#portfolio) / [7. Strategies, accounts and order files](#trade) / [8. Extension points and acceptance checks](#extensions) / [9. Verification, compatibility and performance](#verification)

Tables show selected parameters. See the [API index](api.md) for full signatures. Synthetic examples use the [minimal configuration](guide.md#en-quick). Local examples require synchronized data. Examples stand alone unless an input object is specified.

<a id="design"></a>

## 1. Design principles and module boundaries

<a id="contracts"></a>

### 1.1 Panels, events and positions

| Object | Index and units | Contract |
| --- | --- | --- |
| Prices and signals | Session x security; prices, returns or scores | Preserve pandas labels. Equal shapes do not imply identical dates or column order. |
| Filings | Security, announcement and reporting period | The period identifies the value; disclosure determines visibility. Preserve versions before expansion. |
| Intraday records | Security and timestamp | Choose the information cutoff and aggregation rule before joining daily panels. |
| Portfolio and account | Group IDs, target weights and settled shares | A research portfolio is not an order. Trade quantities come from target shares less settled shares. |

<a id="flow"></a>

### 1.2 Start with one research call

Suppose you have two pandas tables: `score` holds a score for each stock each day, and `ret` holds returns on the day they were realized. Rows are sessions and columns are security codes. The example builds two days of data for ten stocks. The final call measures Tuesday returns for Monday groups:

```python
import numpy as np
import pandas as pd
import quanta

days = pd.bdate_range('2024-01-08', periods=2)
stocks = list('ABCDEFGHIJ')
score = pd.DataFrame([range(10, 0, -1), range(1, 11)], index=days, columns=stocks)
ret = pd.DataFrame(0.0, index=days, columns=stocks)
ret.loc[days[1], 'A'] = 0.02
result = score.gen.group_return(ret, rule=10, shift=1, return_stats=True)
```

Quanta registers `gen` on pandas DataFrames. This accessor lets you group `score` without creating a Quanta-specific data object. `rule=10` splits each day into ten groups. `shift=1` uses the previous period's labels for today's returns. Each column of `result.returns` now represents a group, not a stock. A ranks highest on Monday and lowest on Tuesday. Its 2% Tuesday return belongs to Monday's group 10, not Tuesday's group 1.

| Available inputs | Starting call | Remaining work |
| --- | --- | --- |
| Local market data | `flow.astock(...)` | Read prices and build `score` and `ret`. |
| Scores and returns | `score.gen.group_return(ret, ...)` | Assign labels and calculate returns. |
| Labels and returns | `labels.gen.portfolio(ret, ...)` | Calculate returns directly. |

These are alternative starting points, not sequential calls. For ingestion see [Section 3](#storage). Follow this line through the implementation in [1.5](#api-map), or run the two-stock check in [6.3](#audit). None of these calculations exports orders.

<a id="dependencies"></a>

### 1.3 What loads at import and what a call still needs

Separate two questions: what does `import quanta` register on pandas, and what data does a method need when called? Grouping existing `score` and `ret` tables needs no price query. Startup still selects a configured database engine.

```text
import quanta
  1. Load libs and _pandas           Select storage and register .gen, .stats, etc.
  2. Try flow and mins              Prepare daily, filing and minute readers
  3. Continue to account, strategies Prepare account and strategy entry points
  4. Continue to config, libs, data and faclib
```

The [package initializer](../src/quanta/__init__.py#L1-L15) puts steps 2 through 4 in a single `try`. If an import fails, Python jumps to `except` and skips the remaining statements. A missing calendar table in an empty database can leave `score.gen` available but `flow` unbound. Run the [check in 2.2](#registration) to see what loaded.

**Now follow a method call.** Once `.f` is registered, the two calls below differ inside [expose()](../src/quanta/libs/_flow/_extra_pandas/core.py#L1469-L1487):

| User call | Where the regressors come from | Shared next step |
| --- | --- | --- |
| `score.f.expose(size=size)` | Use the supplied size panel without fetching defaults. | Standardize by date by default, then call `stats.neutral()`. |
| `score.f.expose()` | With no regressors supplied, compute size, momentum and other defaults from `faclib.barra`. | Standardize by date by default, then call `stats.neutral()`. |

Passing `size` bypasses only the lookup inside this call. It does not change startup. Use the [full dependency diagram](images/module_dependencies.png) to locate cross-module references.

<a id="source"></a>

### 1.4 Public entry points and implementation map

Paths start at [src/quanta](../src/quanta/). Names such as `flow` are public aliases, not top-level source directories.

| Source | Responsibility and entry points |
| --- | --- |
| [Package initializer](../src/quanta/__init__.py) / [config](../src/quanta/config/_internal.py) | Register accessors, expose aliases, resolve project settings and credentials. |
| [data](../src/quanta/data/__init__.py) / [JoinQuant](../src/quanta/data/joinquant/__init__.py) | `daily()`, `minute()` and `check()`; provider-specific synchronization and missing-record checks. |
| [libs/db](../src/quanta/libs/db/main.py) / [libs/utils](../src/quanta/libs/utils/) | Database selection, shared storage methods, calendars, caches and decorators. |
| [libs/_flow](../src/quanta/libs/_flow/) / [libs/_mins](../src/quanta/libs/_mins/) | `flow` for daily fields, filing windows and [`.f`](../src/quanta/libs/_flow/_extra_pandas/main.py); `mins` for intraday partitions. |
| [libs/_pandas](../src/quanta/libs/_pandas/__init__.py) | [tools](../src/quanta/libs/_pandas/tools/main.py) shifts and fills; [rollings](../src/quanta/libs/_pandas/rollings/main.py) window operations; [stats](../src/quanta/libs/_pandas/stats/main.py) regression and transformations. |
| [Other pandas accessors](../src/quanta/libs/_pandas/) | [gen](../src/quanta/libs/_pandas/gen/main.py) groups, weights and returns; [analysis](../src/quanta/libs/_pandas/analysis/main.py) performance diagnostics; [db](../src/quanta/libs/_pandas/db/main.py) writes. |
| [faclib](../src/quanta/faclib/) | [Shared descriptors](../src/quanta/faclib/barra/_base.py), [CN6](../src/quanta/faclib/barra/cn6.py) and [US4](../src/quanta/faclib/barra/us4.py) model definitions. |
| [strategies](../src/quanta/strategies/meta/main.py) / [trade](../src/quanta/trade/) | Rank a universe, reconcile targets with settled holdings, read settlements and export orders. |

<a id="api-map"></a>

### 1.5 Follow one call from scores to group returns

Trace `score.gen.group_return(...)` from 1.2. The left column names the functions and the right shows what they pass on. Indentation marks the caller. Siblings run in the order shown.

```text
score.gen.group_return(ret, ...)          Input: two date-by-security tables
  portfolio.group_return()               Receive scores, returns and grouping rule
    1. group_codes()                     Encode one group per date and stock
    2. _calculate()                      Use the return calendar and securities
       2a. _align()                      Match prior labels to current returns
       2b. aggregate()                   Accumulate returns, weights and counts
       2c. frame()                       Restore date and group labels
  Return PortfolioResult                 Read result.returns and result.coverage
```

**Track one stock.** A belongs to group 10 on Monday and earns 2% on Tuesday. `group_codes()` determines Monday's membership. With `shift=1`, `_align()` moves that membership to Tuesday. Only then does `aggregate()` include the 2% in Tuesday's group 10 weighted mean. Changing `shift` does not change Monday's ranking.

| Starting call | Before the shared calculation | What is skipped |
| --- | --- | --- |
| [`score.f.port()`](../src/quanta/libs/_flow/_extra_pandas/core.py#L780-L815) | With no `ret`, read local returns and apply eligibility filters before calling `gen.group_return()`. | Passing `ret` bypasses this automatic eligibility filter. |
| [`score.gen.group_return(ret)`](../src/quanta/libs/_pandas/gen/portfolio/__init__.py) | [group_codes()](../src/quanta/libs/_pandas/gen/group/__init__.py#L148) encodes group assignments. | No intermediate table of visible labels is needed. |
| [`labels.gen.portfolio(ret)`](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L270) | Accept existing labels, for example from `score.gen.group(rule=10)`. | No new ranking is performed. |

All three paths reach [_calculate()](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L206-L267). For a date mismatch inspect [_align()](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L115-L120). If membership is right but returns are wrong, inspect [aggregate()](../src/quanta/libs/_pandas/gen/portfolio/_aggregate.py#L83-L111). Without `return_stats=True` the return value is the return table itself.

**Source lookup for other entry points**

| Public entry | Implementation | Responsibility |
| --- | --- | --- |
| `config.settings()` | [config/_internal.py](../src/quanta/config/_internal.py) | Merge package and project settings |
| `data.daily() / minute() / check()` | [data/joinquant/__init__.py](../src/quanta/data/joinquant/__init__.py) | Run daily jobs, minute jobs or local checks |
| `flow.astock.help() / astock()` | [_flow/_main/_base.py](../src/quanta/libs/_flow/_main/_base.py) | Look up fields or dispatch table reads |
| `flow.astock.finance()` | [_flow/_main/_finance.py](../src/quanta/libs/_flow/_main/_finance.py#L418-L424) | Build filing windows, see [4.2](#pit) |
| `events.lag() / to_frame()` | [_pandas/gen/event/_event.py](../src/quanta/libs/_pandas/gen/event/_event.py) | Select one slot or expand all slots |
| `mins.astock() / shift()` | [_mins/_base.py](../src/quanta/libs/_mins/_base.py) | Select dates for the partition cache |
| `df.tools / pd.tools` | [_pandas/tools/core.py](../src/quanta/libs/_pandas/tools/core.py) | Align dates, construct windows and decay weights |
| `df.rollings(w)` | [_pandas/rollings/core.py](../src/quanta/libs/_pandas/rollings/core.py#L608) | Create a window for extremes or ranks |
| `df.f.filtered() / index_members()` | [_flow/_extra_pandas/main.py](../src/quanta/libs/_flow/_extra_pandas/main.py) | Align historical eligibility to input labels |
| `df.f.event()` | [_flow/_extra_pandas/main.py](../src/quanta/libs/_flow/_extra_pandas/main.py#L124) | Build per-stock event windows |
| `df.f.ic() / port()` | [_flow/_extra_pandas/core.py](../src/quanta/libs/_flow/_extra_pandas/core.py) | Compute correlations or prepare portfolio inputs |
| `df.f.expose()` | [_flow/_extra_pandas/core.py](../src/quanta/libs/_flow/_extra_pandas/core.py#L1469-L1487) | Select controls and estimate exposures |
| `df.stats.standard() / z() / const() / OLS()` | [_pandas/stats/core.py](../src/quanta/libs/_pandas/stats/core.py) | Standardize, encode categories or fit models |
| `df.stats.expose()` | [_pandas/stats/core.py](../src/quanta/libs/_pandas/stats/core.py#L463) | Adjust scores toward target correlations, unlike `f.expose()` |
| `df.stats.neutral()` | [_pandas/stats/_neutral.py](../src/quanta/libs/_pandas/stats/_neutral.py#L93) | Select a fitting method, see [5.1](#arrays) |
| `df.gen.cut() / d_cut() / roll_weight()` | [_pandas/gen/core.py](../src/quanta/libs/_pandas/gen/core.py) | Select securities or apply rolling weights |
| `df.analysis.sharpe() / maxdown()` | [_pandas/analysis/core.py](../src/quanta/libs/_pandas/analysis/core.py) | Compute metrics from returns or wealth |
| `df.db.write() / write_parquet()` | [_pandas/db/main.py](../src/quanta/libs/_pandas/db/main.py) | Write to a database or file explicitly |
| `strategy.signal() / write()` | [strategies/meta/main.py](../src/quanta/strategies/meta/main.py#L294-L307) | Extract share changes or export them through the account pipeline |
| `account.settle()` | [trade/account/main.py](../src/quanta/trade/account/main.py) | Read settled holdings through the adapter |

<a id="startup"></a>

## 2. Configuration and initialization

<a id="engine"></a>

### 2.1 Settings precedence and engine binding

```text
project/
└── src/
    └── quanta/
        ├── __init__.py              # Public exports
        ├── config/
        │   └── _internal.py         # Project settings and credentials
        └── libs/
            └── db/
                ├── main.py          # Bind the storage engine
                └── _engines/
                    ├── DuckDB.py    # DuckDB backend
                    └── MySQL.py     # MySQL backend
```

1. [Configuration](../src/quanta/config/_internal.py#L21) searches upward from the working directory for a `.env` **directory**, falling back to the working directory. `settings()` loads package YAML first, then project overrides. A dotenv file is a separate mechanism. Keep local credentials out of package defaults.
2. Importing [libs](../src/quanta/libs/__init__.py) binds `db` to a [facade class](../src/quanta/libs/db/main.py#L12) whose base is selected by `settings('libs').db.recommend_settings`. This is inheritance at import time, not per-query routing. Restart in the desired working directory after changing the engine or schema.

<a id="registration"></a>

### 2.2 Accessor registration and optional modules

1. [Accessor discovery](../src/quanta/libs/_pandas/__init__.py#L15) imports each discovered subdirectory's `main` module. Decorators register accessors on pandas classes. A failed submodule is reported and discovery continues. The initializer also modifies process-wide warning and Matplotlib settings.
2. [Top-level aliases](../src/quanta/__init__.py#L4) share **one** `try` block. The first failure skips later aliases. A successful `import quanta` alone does not establish that `flow`, `strategies` or `faclib` loaded. Inspect the first diagnostic and test the specific entry point in a fresh process.

**Checkout note:** [faclib initialization](../src/quanta/faclib/__init__.py) imports `tech` after `barra`, but the `tech` package is absent in this working tree. This can interrupt strategy and factor imports. The model paths above describe source responsibilities, not a guarantee of runtime availability.

Inspect the actual entry points in a fresh interpreter. This check does not call `daily()` or `write()`; imports can still access the configured database and calendar.

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `quanta.config` | `settings(yaml_file, env_file=None)` | Merge package defaults and project overrides. |
| `pandas.DataFrame` | `gen`, `stats`, `rollings` | Register general accessors at import. |
| `pandas.DataFrame` | `f` | Expose finance operations when the market extension loads. |

**Demo: inspect registered entry points (synthetic)**

```python
import pandas as pd
import quanta

print({key: hasattr(pd.DataFrame, key) for key in ('gen', 'stats', 'rollings', 'f')})
print({key: key in vars(quanta) for key in ('flow', 'mins', 'strategies', 'faclib')})
```

[Configuration and minimum prerequisites](guide.md#en-config)

<a id="storage"></a>

## 3. Updates and persistence

<a id="sync"></a>

### 3.1 Update jobs and storage responsibilities

```text
project/
└── src/
    └── quanta/
        └── data/
            ├── __init__.py        # Update entry points
            └── joinquant/
                ├── __init__.py    # Authentication, updates and checks
                ├── id_table/
                │   └── main.py    # Update by security
                ├── dt_table/
                │   └── main.py    # Update by session
                └── mt_table/
                    └── main.py    # Minute partitions
```

[Daily synchronization](../src/quanta/data/joinquant/__init__.py#L15) authenticates, runs `id_table` before `dt_table`, and leaves minute synchronization to a separate call. The [shared backend](../src/quanta/libs/db/_engines/meta.py#L164) also provides Parquet operations.

Updates require explicit calls. A field lookup reads local state and does not backfill missing sessions. Run updates and research in separate processes and rebuild readers after an update.

| Entry | Implementation | Acceptance check |
| --- | --- | --- |
| `data.daily()` | [id_table](../src/quanta/data/joinquant/id_table/main.py) by security and [dt_table](../src/quanta/data/joinquant/dt_table/main.py) by date | Check last date, security counts and duplicate business keys. |
| `data.minute()` | [mt_table](../src/quanta/data/joinquant/mt_table/main.py) writes date partitions | Check session hours, partition dates and boundary records. |
| `data.check()` | [Missing records](../src/quanta/data/joinquant/__init__.py#L30) | Only eligible all-null rows are reported. Check individual fields separately. |

**Demo: Inspect missing rows after an update (local, no synchronization)**

```python
import quanta.data

missing = quanta.data.check()
print(missing)
```

<a id="writes"></a>

### 3.2 Explicit writes versus read-only research

[`df.db.write()`](../src/quanta/libs/_pandas/db/main.py#L35) passes table, index and conflict policy to the selected backend. The default `append` policy is not deduplication. Define date, security and version keys before rerunning a study. Use an isolated store for verification.

[Update and inspection examples](guide.md#en-store)

<a id="readers"></a>

## 4. Readers: EOD, PIT and Minute

<a id="eod"></a>

### 4.1 EOD: field dispatch and labels

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _flow/
                └── _main/
                    ├── __init__.py    # Register asset readers
                    ├── _base.py       # Field lookup and dispatch
                    └── _connect.py    # Table reads and caching
```

Trace `flow.astock('close_adj')`:

1. [Flow initialization](../src/quanta/libs/_flow/_main/__init__.py) builds names from `portfolio_types` in [data.yaml](../src/quanta/config/data.yaml); [mins](../src/quanta/libs/_mins/__init__.py) uses the same list. [flow.yaml](../src/quanta/config/flow.yaml) and [factors.yaml](../src/quanta/config/factors.yaml) supply field mappings.
2. [Table discovery](../src/quanta/libs/_flow/_main/_base.py#L17) builds `TABLE_DIC` from cached schema metadata. Readers are grouped by asset type and attached to its instance. Registering a key in YAML does not create its physical column.
3. [Dispatch](../src/quanta/libs/_flow/_main/_base.py#L216) groups requested fields by table, calls [table readers](../src/quanta/libs/_flow/_main/_connect.py#L218) and concatenates multiple results by column. Inspect the returned axes: multi-field reads can have hierarchical columns. Do not feed them unchanged to a routine expecting one column per security.

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `flow.astock` | `help(col)` | Look up fields and source tables. |
| `flow` | `astock(columns, end=...)` | Read by table and restore date and security labels. |

**Demo: Check adjusted price axes (local)**

```python
from quanta import flow

print(flow.astock.help('close'))
prices = flow.astock('close_adj')
assert prices.index.is_monotonic_increasing and prices.index.is_unique
assert prices.columns.is_unique
print(prices.shape)
```

<a id="pit"></a>

### 4.2 PIT: event planning, snapshots and lazy expansion

```text
project/
└── src/
    └── quanta/
        └── libs/
            ├── _flow/
            │   └── _main/
            │       ├── _base.py               # Resolve the filing field
            │       └── _finance.py            # Effective dates and snapshots
            └── _pandas/
                └── gen/
                    └── event/
                        ├── _event.py          # Event windows and lags
                        └── _event_stats.py    # Window statistics
```

**Start with the two calls a researcher makes (local filings required).** Point-in-time (PIT) means reconstructing what was known at each date. The first call prepares a reusable filing window. The second produces daily values for one quarter.

```python
from quanta import flow

events = flow.astock.finance(
    'income-net_profit',
    quarter_adj=3,
    periods=4,
    missing_policy='strict',
)
latest = events.lag(0)
print(latest.tail())
```

**First call: `events = flow.astock.finance(...)`**

The input is a column of cumulative net profit. Each record carries two dates: `period` identifies the reporting period and `ann` identifies when the company disclosed it. An original filing and its correction share a reporting period. Deduplicating by period first would discard what investors saw before the correction.

| Order | Function | What it produces |
| --- | --- | --- |
| 1. Resolve the field | [_base.finance()](../src/quanta/libs/_flow/_main/_base.py#L317-L325) | `__columns_to_tables__()` resolves the field to a table and column. An unknown field raises `KeyError` here. |
| 2. Read disclosures | [_finance.finance()](../src/quanta/libs/_flow/_main/_finance.py#L413-L419) | Read the trading calendar and call `table.__read_from_internal__(column)` for the raw series indexed by security and both dates. |
| 3. Order the records | [_prepare_events()](../src/quanta/libs/_flow/_main/_finance.py#L79-L97) | Return `plan` and ordered `values`. On a cache miss, [_plan_events()](../src/quanta/libs/_flow/_main/_finance.py#L30) uses `searchsorted(..., side='right')` to find the first session after disclosure. Updates effective for one security on the same day form a batch. |
| 4. Save the visible quarters | [_build_report_state()](../src/quanta/libs/_flow/_main/_finance.py#L140) | Update the affected quarters in each batch. With `quarter_adj=3`, convert cumulative profit into quarterly amounts. Save the visible sequence as a snapshot. A later correction leaves earlier snapshots intact. |
| 5. Return a window | [Call to event_window.from_source()](../src/quanta/libs/_flow/_main/_finance.py#L421-L424) | `_finance_source` holds the calendar, plan, expiry boundaries and snapshots. `events` wraps this source. No full daily history of every quarter has been built yet. |

**Second call: which output do you want?** The two branches are alternatives, not consecutive steps.

```text
events                                  Window returned by the first call
├── latest = events.lag(0)              Latest quarter on each date
│   └── _reduce() calls source.reduce()  Result: date x security
└── history = events.to_frame()         All quarter slots on each date
    └── values calls source.expand()    Result: (date, relative quarter) x security
```

Use [lag(0)](../src/quanta/libs/_pandas/gen/event/_event.py#L419-L447) for a latest-quarter score without expanding and filtering a larger table. Use [to_frame()](../src/quanta/libs/_pandas/gen/event/_event.py#L918-L931) to inspect which quarters a revision changed. Both reuse `events` without reading the filing table again.

**Check steps 3 and 4 against one correction**

**When can a backtest use the Q1 revision announced on September 2?** Security A reported first-half profit of 200. On September 2 it revised Q1 profit from 80 to 90. Quanta applies the revision on September 3, the first trading session strictly after disclosure.

![Q1 and Q2 profits are 80 and 120 on September 2, then 90 and 110 on September 3. Both total 200.](images/pit_replay.png)

**How to read the chart:** Timeline markers are evenly spaced events, not elapsed days. Each bar is a snapshot for the same security. Blue represents Q1 and green represents Q2. The bars have equal length because the revision only reallocates profit between quarters.

Here Q2 is the latest reported quarter. `lag(0)` reads the green segment and `lag(1)` the blue segment. The [replay example](../examples/financial_pit.py#L36-L40) also checks that the entire history through September 2 is unchanged.

**Window settings and caching**

`periods` counts calendar quarters including holes. `lag(0)` selects the latest slot, not the latest nonmissing value. For a missing differencing base, `strict` gives NaN, `cumulative` keeps the total and `legacy` follows disclosed rows. `drop_zero=True` masks raw zeros before differencing in the modern modes. Here **`shift` extends the expiry boundary in quarters**, not the publication date or the portfolio signal lag.

The [plan cache](../src/quanta/libs/_flow/_main/_finance.py#L84-L92) reuses ordering and date mappings, not field values. When enabled it checks index identity, the plan key and the calendar.

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `flow.astock` | `finance(column, quarter_adj, periods)` | Replay filings by effective session and return a window. |
| `events` | `lag(n=0)` | Select a relative quarter without skipping gaps. |
| `events` | `to_frame()` | Materialize all window positions for inspection. |

<a id="minutes"></a>

### 4.3 Minute: partitions and stateful windows

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _mins/
                ├── __init__.py    # Create intraday readers
                ├── _base.py       # Initialize and shift windows
                └── _connect.py    # Partition reads and LRU cache
```

The [minute reader](../src/quanta/libs/_mins/_connect.py#L121) addresses `date=...` partitions and maintains an LRU cache. Define a daily cutoff and aggregate minute observations before joining them to daily scores.

`mins.astock(end=..., window=...)` initializes the window. [`.shift(n)`](../src/quanta/libs/_mins/_base.py#L135) reads relative to the latest cached date, moving later for positive offsets. The same `shift(-1)` call can therefore address different sessions after different reads. Pass `end` explicitly for independent reproducible jobs.

[Reader interfaces and examples](guide.md#en-readers)

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `mins` | `astock(end, window)` | Load a session window and update the cache. |
| `mins.astock` | `shift(n)` | Move relative to the current window and reuse overlapping partitions. |

**Demo: Compare adjacent two-session windows (local)**

```python
from quanta import mins

current = mins.astock(end='2024-08-23', window=2)
previous = mins.astock.shift(n=-1)
print(current.shape, previous.shape)
```

<a id="compute"></a>

## 5. Panel computation and risk controls

<a id="arrays"></a>

### 5.1 From accessors to numerical kernels

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _pandas/
                ├── __init__.py    # Load accessors
                ├── tools/
                │   ├── main.py    # Frame and series APIs
                │   └── core.py    # Alignment and array transforms
                └── rollings/
                    ├── main.py    # Rolling API
                    └── core.py    # Extremes and time-series ranks
```

A dense `T x N` float64 panel costs `8TN` bytes before labels and temporaries. At 3,000 dates and 5,500 securities that is about **126 MiB per array**. Wide panels make per-date ranking and per-security windows straightforward, but expanding sparse events or copying each regressor can dominate memory use.

**Trace `fit = score.stats.neutral(size=size, resid=True)`**

`score` holds the signal to adjust. `size` measures company size on the same dates for the same stocks. Suppose both tables contain 20 sessions and 50 stocks. The default call fits one regression per date, using that day's stocks to explain the relationship between scores and size.

| Call order | Work performed | Data at this step |
| --- | --- | --- |
| 1. [stats/main.py](../src/quanta/libs/_pandas/stats/main.py#L64-L96) | The accessor passes its owner `score`, the `size` panel and options to `core.neutral()`. | Two tables labeled by date and security. |
| 2. [stats/core.py](../src/quanta/libs/_pandas/stats/core.py#L459-L460) | Forward the arguments to `_neutral.neutral()`. No second regression occurs here. | Still the original tables. |
| 3. [Validate and choose an algorithm](../src/quanta/libs/_pandas/stats/_neutral.py#L98-L126) | Check label order and convert to arrays. With no `periods`, call `_cross()`. | 20 dates, each with up to 50 valid observations. |
| 4. [Restore labels](../src/quanta/libs/_pandas/stats/_neutral.py#L121-L126) | Wrap coefficients and residuals in labeled tables and return `fit`. | `fit.params` is 20 x 2 (intercept and size coefficient). `fit.resid` holds 20 x 50 adjusted scores. |

**Where does a rolling regression diverge?** The first two steps stay the same. At step 3, `neu_axis=0, periods=10` fits each stock on its latest ten rows instead of fitting stocks together on each date.

```text
_neutral.neutral()                   Was periods supplied?
├── No: _cross()                      Fit the full observation axis
└── Yes: fit rolling windows          How many predictors?
    ├── One: simple()                 For example, size alone
    └── Several: multiple()           For example, size and beta
```

The rolling path returns coefficients in column blocks. It also prepares a rolling residual object when `resid=True`. Set `resid=False` for coefficients alone. Run the [synthetic check in 5.3](#exposures) to test the first call above.

<a id="regression"></a>

### 5.2 Regression dispatch, precision and memory

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _pandas/
                └── stats/
                    ├── main.py           # Statistics accessor
                    ├── core.py           # Scaling and regression API
                    ├── _neutral.py       # Axis checks and fit dispatch
                    ├── _regression.py    # Rolling fit kernels
                    └── _residual.py      # Rolling residuals
```

[`.stats.neutral()` implementation](../src/quanta/libs/_pandas/stats/_neutral.py#L93) checks axes, dtype and regularization. A DataFrame regressor must match the response labels **in order**. Nonrolling fits return a coefficient table and optional labeled residuals. Rolling fits select [single- or multiple-regressor kernels](../src/quanta/libs/_pandas/stats/_regression.py), reserve the first `p - 1` positions on the rolling axis and write coefficient blocks into the final labeled result. Requested [rolling residuals](../src/quanta/libs/_pandas/stats/_residual.py) use input snapshots for deferred reads; deferral does not mean zero memory cost.

| Task | Parameters and default precision | Result shape |
| --- | --- | --- |
| Daily cross-sectional fit | `neu_axis=1, periods=None`, float64 | Date x parameter coefficients; residuals retain the input axes. |
| Rolling fit per security | `neu_axis=0, periods=p`, float32 | Date x (parameter, security). Use `resid=False` for coefficients alone. |

`periods` selects rolling versus full-axis fitting; `neu_axis` selects the observation axis. For `k` parameters including any intercept, the [wrapper](../src/quanta/libs/_pandas/stats/_neutral.py#L119-L123) passes minimum observation counts of `2k+3` for full-axis and `2k+1` for rolling fits. Use `l2=0` and `dtype="float64"` for comparison with an unpenalized double-precision reference.

<a id="exposures"></a>

### 5.3 Eligibility, neutralization and exposure estimation

```text
project/
└── src/
    └── quanta/
        ├── libs/
        │   └── _flow/
        │       └── _extra_pandas/
        │           ├── main.py       # Register finance accessors
        │           └── core.py       # Eligibility and exposure estimation
        └── faclib/
            └── barra/
                ├── _base.py          # Shared descriptors
                ├── cn6.py            # CN6 definitions
                └── us4.py            # US4 definitions
```

Apply [historical membership](../src/quanta/libs/_flow/_extra_pandas/main.py#L188-L195) and trading status at the signal date. Align size and industry controls to scores. Hold observations fixed when comparing exposures before and after neutralization; otherwise a sample change can move the coefficients.

| Interface | Purpose | Inspect |
| --- | --- | --- |
| `stats.neutral()` | Fit the supplied controls by date | `resid` contains the adjusted scores. |
| [`f.expose()`](../src/quanta/libs/_flow/_extra_pandas/core.py#L1427) | Estimate style loadings, defaulting to Barra descriptors | `params` contains coefficients, not portfolio risk contributions. |
| [`stats.expose()`](../src/quanta/libs/_pandas/stats/core.py#L463) | Adjust toward target mean cross-sectional correlations | Check the resulting scores and realized correlations. |

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `DataFrame.stats` | `neutral(neu_axis, l2, resid, **key_factors)` | Fit controls along the observation axis. |
| `fit` | `params` | Intercept and factor coefficients per cross-section. |
| `fit` | `resid` | Residual panel with the original labels. |

**Demo: Verify labels and residual correlations (synthetic)**

```python
import numpy as np
import pandas as pd
import quanta

rng = np.random.default_rng(42)
dates = pd.bdate_range('2024-01-02', periods=20)
size = pd.DataFrame(rng.normal(size=(20, 50)), index=dates)
score = 0.8 * size + rng.normal(size=size.shape)
fit = score.stats.neutral(neu_axis=1, l2=0.0, resid=True, size=size)
assert fit.resid.index.equals(score.index)
assert fit.resid.columns.equals(score.columns)
rho = fit.resid.corrwith(size, axis=1)
assert rho.notna().all() and rho.abs().max() < 1e-10
```

<a id="windows"></a>

### 5.4 Fixed versus event windows

[`rollings(21).max(3).mean()`](../src/quanta/libs/_pandas/rollings/core.py#L658) reduces the three largest observations in a 21-row window. [`f.event(periods=4, mask=...)`](../src/quanta/libs/_flow/_extra_pandas/main.py#L124) counts qualifying events per security instead. The fourth event back need not be the same number of sessions ago across stocks.

[Accessor tables and research examples](guide.md#en-features)

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `DataFrame.rollings(w)` | `max(count) / min(count)` | Select extreme observations before aggregation. |
| `selected` | `mean()` | Average the selected observations. |
| `DataFrame.f` | `event(periods, mask=...)` | Track separate event histories by security. Requires the finance accessor. |

**Demo: Check fixed-window selection (synthetic)**

```python
import pandas as pd
import quanta

panel = pd.DataFrame({'A': [1.0, 8.0, 2.0, 4.0]})
selected = panel.rollings(4).max(2)
assert selected.mean().iloc[-1, 0] == 6.0
```

<a id="portfolio"></a>

## 6. Grouping, return alignment and diagnostics

<a id="labels"></a>

### 6.1 Labels and two aggregation paths

```text
project/
└── src/
    └── quanta/
        └── libs/
            └── _pandas/
                ├── gen/
                │   ├── main.py              # Grouping and portfolio API
                │   ├── group/
                │   │   ├── __init__.py      # Encode and decode groups
                │   │   └── _rank.py         # Cross-sectional ranking
                │   └── portfolio/
                │       ├── __init__.py      # Align labels, weights and returns
                │       └── _aggregate.py    # Aggregate group returns
                └── analysis/
                    └── core.py              # Sharpe and drawdown
```

`score.gen.group()` materializes labeled assignments for auditing and reuse across weights. `score.gen.group_return()` passes the internal [GroupResult](../src/quanta/libs/_pandas/gen/group/__init__.py#L15) to the [portfolio layer](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L214-L235), decoding only observed groups. External assignment panels use `pd.factorize`. Both paths produce sorted group columns.

<a id="timing"></a>

### 6.2 Signal, weight and return calendars

[Grouping](../src/quanta/libs/_pandas/gen/group/_rank.py) produces reusable assignments. The [portfolio wrapper](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L270) owns calendar alignment and the [Numba reduction](../src/quanta/libs/_pandas/gen/portfolio/_aggregate.py#L6) aggregates independent dates. Keep these semantics separate:

- Sorted returns define the calendar. With `fillna=True`, new dates inherit entire rows before signal lagging; missing cells within an existing row are not repaired. With `False`, signals shift before alignment.
- `shift` delays assignments; `weight_shift` delays weights independently after alignment. `roll` averages current and subsequent returns arithmetically, **not** by compounding. Incomplete trailing windows are missing.
- Assigned members and valid contributors differ. A missing return or weight excludes a contribution; a zero weight can still count as valid. `min_count` masks the return, not the diagnostics. Check both with `return_stats=True`.

For Monday and Wednesday signals against Monday-Wednesday returns, `shift=1, fillna=True` uses Monday's signal on Tuesday and Wednesday. With `fillna=False`, shifting the sparse signal rows first matches Monday's signal only to Wednesday. A lag of one depends on the [alignment order](../src/quanta/libs/_pandas/gen/portfolio/__init__.py#L115-L120).

<a id="audit"></a>

### 6.3 Executable check: members versus valid observations

Use the [minimal configuration](guide.md#en-quick). No market data is needed. A and B share a group but B has no return. The date remains in the result even though the group fails the two-observation threshold.

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `DataFrame.gen` | `group(rule, order)` | Create reusable group labels. |
| `DataFrame.gen` | `portfolio(returns, shift, weight_shift, min_count)` | Aggregate labeled returns on the return calendar. |
| `PortfolioResult` | `count`, `valid_count`, `coverage` | Track membership, valid observations and coverage. |

**Demo: a labeled date with insufficient observations (synthetic)**

```python
import pandas as pd
import quanta

days = pd.bdate_range('2024-01-08', periods=3)
labels = pd.DataFrame(1.0, index=days[[0, 2]], columns=['A', 'B'])
ret = pd.DataFrame({'A': [0.0, 0.02, 0.01], 'B': [0.0, None, 0.03]}, index=days)
result = labels.gen.portfolio(ret, shift=1, min_count=2, return_stats=True)
assert result.count.loc[days[1], 1] == 2
assert result.valid_count.loc[days[1], 1] == 1
assert result.coverage.loc[days[1], 1] == 0.5
assert pd.isna(result.returns.loc[days[1], 1])
assert abs(result.returns.loc[days[2], 1] - 0.02) < 1e-12
sparse = labels.gen.portfolio(ret, shift=1, fillna=False)
assert sparse.index.equals(days[2:])
```

Inspect `count`, `valid_count`, `weight_sum` and then `returns`. Even 100% coverage cannot make a zero weight sum a valid denominator. See the [aggregation kernel](../src/quanta/libs/_pandas/gen/portfolio/_aggregate.py#L83-L111).

<a id="trade"></a>

## 7. Strategies, accounts and order files

```text
project/
└── src/
    └── quanta/
        ├── strategies/
        │   └── meta/
        │       └── main.py        # Universe, rebalance and signals
        └── trade/
            ├── account/
            │   └── main.py        # Read settled holdings
            └── pipeline/
                └── tonghua/
                    └── main.py    # Settlement and order files
```

The [strategy base](../src/quanta/strategies/meta/main.py#L29) supplies a class-level `factor()`, universe and ranking methods, sell/hold/buy decisions and `rebalance()`. [Signal generation](../src/quanta/strategies/meta/main.py#L288) subtracts settled holdings from targets and filters small changes. `write()` strips exchange suffixes and delegates to the account pipeline. The [account constructor](../src/quanta/trade/account/main.py#L32) creates directories; the pipeline is resolved by name and constructed with `broker`. A [file adapter](../src/quanta/trade/pipeline/tonghua/main.py) reads settlements and writes instructions. File creation is not execution or fill confirmation. Research returns do not call `write()`.

The [multi-factor study](case-study.md) exports target weights and changes from prior targets. They are neither fills nor share orders reconciled with actual account holdings.

| Entry point | Method or attribute (selected parameters) | Responsibility |
| --- | --- | --- |
| `strategy` | `rebalance()` | Compare targets with settled positions. |
| `strategy` | `signal()` | Calculate changes in shares. |
| `strategy` | `write()` | Export an order file without confirming fills. |

**Demo: Inspect a rebalance (local, requires an initialized strategy, no order export)**

```python
positions = strategy.rebalance()
changes = strategy.signal()
print(positions.head())
print(changes.head())
```

<a id="extensions"></a>

## 8. Extension points and acceptance checks

These are source-level integration points, not a runtime plugin registry. Prefer the narrowest change that solves the task.

| Goal | Change | Verify before integration |
| --- | --- | --- |
| Add a daily field or provider | Write records with the existing security, date and table keys. For a new provider, isolate authentication and fetching beside [JoinQuant](../src/quanta/data/joinquant/) and expose a deliberate [data entry point](../src/quanta/data/__init__.py). Update field mappings where needed. | Repeat one date without duplicates; start a fresh process, check `flow.astock.help()` with the field name and compare a panel cell to the stored row. For filings keep announcement and report dates separately. |
| Add an engine | Compare [DuckDB](../src/quanta/libs/db/_engines/DuckDB.py) and [MySQL](../src/quanta/libs/db/_engines/MySQL.py). Implement the reader, writer and schema methods used by callers, reuse shared Parquet helpers and add the class to `ENGINES` with matching [settings](../src/quanta/config/libs.yaml). | Round-trip nulls, timestamps and security codes; verify schema discovery and repeated writes in an isolated database. |
| Add a pandas operation | For an existing accessor, add a thin public method like [`.gen.group()`](../src/quanta/libs/_pandas/gen/main.py#L34). Keep validation and label restoration outside the array kernel. For a new accessor, create a subpackage with `main.py` and register a unique name using the pandas decorator. | Import in a clean process; compare index, columns, missing mask and values with a small pandas reference. Test ties, all-missing rows, reordered columns and one-row windows. |
| Add a factor or strategy | Start with a function returning one date-by-security panel. Share descriptors in the Barra base only when models agree on definitions. Override `factor()` as a class method on the strategy base rather than changing order serialization. | Truncate inputs at a historical date and compare earlier signals. Check that later disclosures cannot change earlier scores. Compare targets and holdings without calling `write()`. |
| Add a broker format | Implement `read(path)` and `write(df, path)` with a `broker` constructor argument. Export the class by name in [trade.pipeline](../src/quanta/trade/pipeline/__init__.py) and select it in local account settings. | Use temporary directories and sample settlements. Check identifiers, share units, sign, encoding and output date; never use a live order directory for tests. |

<a id="verification"></a>

## 9. Verification, compatibility and performance

<a id="smoke"></a>

### 9.1 Minimum verification path

Run from a checkout with dependencies installed. The three research examples use temporary configuration and require neither market downloads nor order export.

```bash
python examples/quickstart.py
python examples/financial_pit.py
python examples/multi_factor/main.py --mode synthetic --seed 42
python docs/generate_api.py --check
```

Check for a `231 x 10` return panel, unchanged pre-revision history in the filing example and independently computed next-session top-decile returns in the multi-factor example. The last command checks only the [API index](api.md) against source.

<a id="compat"></a>

### 9.2 Compatibility checks for this checkout

The following differences apply to `30c2829`. A stale test interface alone does not establish a numerical regression.

| Location | Current behavior | Verification |
| --- | --- | --- |
| [Legacy finance tests](../tests/test_finance.py#L20-L21) | Removed private methods can stop test collection. | Check the fixture before evaluating financial calculations. |
| [PIT tests](../tests/test_finance_pit.py#L20-L24) | Tests expect `.loc` or `.shape` on a window. | Materialize with `.to_frame()` when a DataFrame is required; see the [standalone example](../examples/financial_pit.py). |
| [`f.ir()`](../src/quanta/libs/_flow/_extra_pandas/main.py#L241-L249) | Positional forwarding sends listing age to the signal lag. | Compute `ic(shift=1)` explicitly before rolling ICIR. |
| [`stats.z()`](../src/quanta/libs/_pandas/stats/core.py#L67-L71) | An explicit `min_periods` currently selects the full window. | Compare the first valid date against pandas. |

<a id="performance"></a>

### 9.3 Correctness and benchmarking

For numerical changes, inspect [panel benchmarks](../tests/benchmark_panels.py), [local PIT benchmarks](../tests/benchmark_pit_local.py) and the [portfolio profiler](../tests/profile_portfolio.py). Check correctness before timing. Report input shape, missingness, dtype, thread counts, cold compilation and warm medians separately. Peak process RSS includes the runtime and inputs. Synthetic PIT and local filing histories have different event densities; do not extrapolate one to the other. See [measurement methodology](benchmarks.md).
