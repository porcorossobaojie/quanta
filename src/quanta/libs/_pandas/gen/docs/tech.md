# Tech: Generation, Grouping and Portfolio (gen)

## Architecture

`gen` is a Python orchestration layer around validated NumPy layouts. It has
three layers:

- access and convenience wrappers in `main.py` and `core.py`;
- reusable computations in `group/`, `portfolio/` and `event/`;
- Numba kernels in `group/_rank.py`, `portfolio/_aggregate.py`,
  `event/_event_stats.py` and `event/_window_fit.py`.

`dev.py` contains development prototypes and is not imported by the package.

```
gen/
├── core.py           # weight, cut, d_cut, roll_weight and peaks
├── main.py           # DataFrame.gen and Series.gen accessors
├── group/
│   ├── __init__.py   # rules, GroupResult, group_codes and group
│   └── _rank.py      # rank_into and _rank_row
├── portfolio/
│   ├── __init__.py   # alignment, labels and PortfolioResult
│   └── _aggregate.py # aggregate
├── event/
│   ├── __init__.py   # event_window export
│   ├── _event.py     # event detection and window methods
│   ├── _event_stats.py # reductions, expansion and snapshots
│   └── _window_fit.py  # window_mean and fit_slope
└── docs/             # this four-file manual
```

The main call paths are:

```
DataFrame.gen.group
  -> group() -> group_codes() -> rank_into()/ _rank_row() -> GroupResult.frame()

DataFrame.gen.portfolio
  -> portfolio() -> _calculate() -> aggregate()

DataFrame.gen.group_return
  -> group_codes() -> _calculate() -> aggregate()

DataFrame.gen.weight, cut, d_cut, roll_weight, peaks
  -> gen.core functions

DataFrame.f.event / event_window
  -> _change_source.reduce() or .expand()
  -> reduce_events() or expand_events()

Financial event source
  -> event_window.from_source() -> write_snapshots()
```

Python handles validation, calendar alignment, DataFrame labels and error paths.
Numba functions receive validated contiguous arrays and write into preallocated
outputs. There is no Python fallback inside an `@njit` function. `cache=True`
caches compiled artifacts, not computed results.

## Composition and responsibilities

The public APIs are thin adapters over stages with separate jobs. Accessors apply
their own defaults and forward to the standalone implementations:

```python
# main.py
return group(self._obj, rule=rule, order=order)

# group/__init__.py
def group(df, rule, order=True):
    return group_codes(df, rule, order).frame()

# portfolio/__init__.py
def group_return(...):
    return _calculate(group_codes(df, rule, order), returns, ...)
```

| Stage | Main code | Responsibility | Handoff |
|---|---|---|---|
| Accessors | `main.py` | Register `DataFrame.gen`/`Series.gen`, apply defaults and argument order | Calls standalone functions |
| Group orchestration | `group/__init__.py` | Validate rules and columns, create packed codes, decode labels | `DataFrame -> GroupResult/DataFrame` |
| Group kernel | `group/_rank.py` | Rank valid cells and append digits per date | Mutates the shared `codes` array |
| Portfolio orchestration | `portfolio/__init__.py` | Align calendar and weights, decode labels, allocate buffers, build outputs | `labels/GroupResult -> DataFrame/PortfolioResult` |
| Portfolio kernel | `portfolio/_aggregate.py` | Accumulate weighted returns, counts, valid counts and weight sums | Fills `result`, stats buffers and `keep` |
| Event detection and API | `event/_event.py` | Detect finite events, snapshot compact arrays, validate query ranges | `DataFrame -> event_window` |
| Event reductions | `event/_event_stats.py` | Compute one window per event, fill daily intervals, expand or write snapshots | Compact event state -> daily results |
| Event fitting | `event/_window_fit.py` | Compute compensated means and ridge-penalized slopes | Window values -> scalar mean or slope |
| Root helpers | `core.py` | Implement weight, cut, d_cut, roll_weight and peaks | `DataFrame -> DataFrame` |

The main data contracts between stages are:

- `GroupResult.codes` with its `radices` is the handoff from grouping to
  portfolio. -1 means exclusion; 0 is a missing conditional digit. Portfolio
  decodes only codes that survive alignment and remaps them to sorted labels.
- `PortfolioResult` contains `returns`, `count`, `valid_count` and `weight_sum`
  on the same kept index and columns; `coverage` is derived from two of these.
- Event windows hand `bounds`, calendar `rows` and finite `values` from detection
  to reductions. The compact arrays are used by all daily statistics without
  building a dense lag cube.
- Financial event windows skip detection and call `from_source()`; their source
  produces snapshots that `write_snapshots()` reduces with the same `_stat`.
- `DataFrame.f.event` is registered by the flow accessor and delegates to the
  same `event_window` implementation.
- `Series.gen.roll_weight()` converts the Series to a one-column DataFrame, calls
  the shared `roll_weight()`, and returns the first column as a Series.

## Grouping

### Rules and column alignment

`group_codes()` accepts a single-level DataFrame or exactly two-level
`(factor, asset)` columns. A dict rule is valid only with two-level columns: its
keys select factors and their order. Without a dict, factors keep first-appearance
order. Selected factors use the sorted intersection of their asset columns.

For each factor, `_edges()` converts a positive count into
`np.arange(n + 1) / n`. An explicit edge array must be one-dimensional, finite,
start at 0, end at 1 and be strictly increasing. Each factor radix is
`len(edges)`, reserving digit 0 for missing conditional bins.

`max_code` is `prod(radices) - 1`. After an int64 overflow check, the smallest
signed dtype that fits is selected from int8, int16, int32 and int64. A code has
shape `(dates, assets)`: -1 excludes an asset, and 0 is a missing digit. On every
active factor, the existing code is multiplied by the new radix and the new digit
is added, producing a mixed-radix code.

| Object | Shape | Meaning |
|---|---|---|
| values | (dates, assets) | Factor values for one factor |
| codes | (dates, assets) | Signed integer; -1 excluded, 0 missing digit |
| edges | (bins + 1,) | Increasing percentile boundaries |
| radices | (factors,) | Bins + 1 for each factor |

### Numba: rank_into and _rank_row

`rank_into` is decorated with:

```python
@njit(parallel=True, cache=True)
```

It calls `_rank_row` for each date under `prange(values.shape[0])`. Each worker
writes a different row of `codes`. `_rank_row` is decorated with
`@njit(cache=True)` and performs the following work for one date:

1. It uses dense parent arrays when `parent_count` is small. For conditional
   grouping with `parent_count > max(256, asset_count)`, it uses a sparse lookup
   mapping observed parent codes to compact slots and sets
   `capacity = min(parent_count, max(256, asset_count))`. Unconditional factors
   use capacity 1.
2. It allocates per-row `counts`, `ranks`, `bins`, `positions`, `parents` and
   `valid_values`. `bins` starts at 1.
3. It reads `prefix = codes[j]`. A conditional factor is active only when the
   prefix is non-negative and `prefix % previous_radix` is nonzero. A non-negative
   code is multiplied by the new radix first, appending a zero digit. An inactive
   row or NaN value either becomes -1 (unconditional) or keeps the trailing zero
   (conditional), then is skipped. A valid value resolves its parent id, increments
   the parent count and stores value, original position and parent id.
4. It sorts valid values once with `np.argsort(valid_values[:valid_size])`.
   The default quicksort is not stable. For each sorted value it increments the
   parent rank, computes `pct = rank / count[parent]`, advances `bin_id` while
   `bin_id < radix - 1 and pct > edges[bin_id]`, records the bin and adds it to the
   code. Starting at 1 and using strict `>` makes bins right-closed.
5. Ties receive consecutive ranks from the parent cursor. They are not averaged
   and can be split by an edge. Validity uses `np.isnan`; non-NaN infinities are
   ranked as ordinary values.

```python
prefix = np.int64(codes[j])
active = not conditional or (prefix >= 0 and prefix % previous_radix != 0)
if prefix >= 0:
    codes[j] = prefix * radix
if not active or np.isnan(values[j]):
    if not conditional:
        codes[j] = -1
    continue
```

```python
for k in np.argsort(valid_values[:valid_size]):
    parent_id = parents[k]
    ranks[parent_id] += 1
    pct = ranks[parent_id] / counts[parent_id]
    bin_id = bins[parent_id]
    while bin_id < radix - 1 and pct > edges[bin_id]:
        bin_id += 1
    bins[parent_id] = bin_id
    j = positions[k]
    if codes[j] >= 0:
        codes[j] += bin_id
```
`group_codes()` calls `rank_into` once per factor with
`conditional = bool(order and i)`. The first factor is always independent. With
`order=True`, later factors are ranked within valid parents; digit 0 stops later
ranking and a missing first factor becomes -1. With `order=False`, each factor is
ranked independently and any missing factor sets the final code to -1.

Multi-factor inputs and non-integer/non-float or float16 inputs are converted to
float64 in Python and passed as contiguous arrays. Leading complexity is
`O(F * D * A log A)` for F factors, D dates and A assets per date. Memory is
dominated by the shared code array and per-row buffers.

### Example: two factors and a missing branch

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.group import group_codes

assets = list("ABCD")
cols = pd.MultiIndex.from_product(
    [["value", "size"], assets], names=["factor", "asset"]
)
frame = pd.DataFrame(
    [[4, 3, 2, 1, 1, 2, 3, 4]],
    index=pd.to_datetime(["2024-01-02"]),
    columns=cols,
)
conditional = group_codes(frame, {"value": 2, "size": 2}, order=True)
independent = group_codes(frame, {"value": 2, "size": 2}, order=False)
assert conditional.codes.tolist() == [[7, 8, 4, 5]]
assert conditional.radices == (3, 3)
assert conditional.frame().iloc[0].tolist() == ["2_1", "2_2", "1_1", "1_2"]
assert independent.codes.tolist() == [[7, 7, 5, 5]]
assert independent.frame().iloc[0].tolist() == ["2_1", "2_1", "1_2", "1_2"]
```

Value bins are `[2, 2, 1, 1]`. With `order=True`, size is ranked inside each
value parent: parent 2 gives A/B ranks 1/2 and parent 1 gives C/D ranks 1/2.
Each code is `parent * 3 + digit`, and radices are `(3, 3)`. With `order=False`,
size bins come from one row-wide ranking.

A conditionally missing factor appends zero and stops later ranking:

```python
cols3 = pd.MultiIndex.from_product(
    [["value", "size", "quality"], ["A", "B"]], names=["factor", "asset"]
)
frame3 = pd.DataFrame(
    [[4, 1, 1, np.nan, 1, 2]],
    index=pd.to_datetime(["2024-01-02"]),
    columns=cols3,
)
missing = group_codes(
    frame3, {"value": 2, "size": 2, "quality": 2}, order=True
)
assert missing.codes.tolist() == [[26, 9]]
assert missing.frame().iloc[0].tolist() == ["2_2_2", "1_0_0"]
```

### Labels and GroupResult

`GroupResult` stores `codes`, `index`, `columns`, `radices` and `multi`.
`labels(unique)` decodes distinct codes using reversed `divmod` over the radices:

- one factor returns float labels;
- multiple factors return underscore-separated strings;
- the caller handles `-1`.

`frame()` converts a single-factor code array to float and maps negatives to NaN.
For multiple factors it factorizes flattened codes, decodes each unique code once,
maps `-1` to NaN and reshapes back to the original dimensions. `group()` returns
`frame()`. `group_codes()` skips DataFrame construction and returns the code
container for downstream calculations.

## Portfolio aggregation

### Calendar alignment and labels

`_calculate()` sorts the return calendar. With `roll > 1`, it replaces returns by
`rolling(roll).mean().shift(1 - roll)`. This is a forward average from the current
row through `roll - 1` rows ahead; the final `roll - 1` rows can be NaN.

```python
s = pd.Series([1.0, 2.0, 3.0, 4.0])
print(s.rolling(3).mean().shift(1 - 3).tolist())
# [2.0, 3.0, nan, nan]
```
`_align()` applies signal timing. With `fillna=True`, whole signal rows are
forward-filled to the return calendar using
`reindex(..., method='ffill', fill_value=missing)`, then shifted by `shift`.
Original in-row NaNs are preserved. With `fillna=False`, the shift happens first
and the final reindex happens afterward. The final axes always match the sorted
return table. Weight tables use the same row-carry policy through `fillna_func`
when `fillna=True`, then are reindexed, shifted by `weight_shift` and converted to
float64.

```python
if fillna:
    frame = frame.sort_index().reindex(
        returns.index, method='ffill', fill_value=missing
    )
if shift:
    frame = frame.shift(shift, fill_value=missing)
return frame.reindex(
    index=returns.index, columns=returns.columns, fill_value=missing
)
```

Assignments can be existing labels or a `GroupResult`. Packed codes are aligned
with missing value -1; only observed codes are decoded. If the maximum code is at
most 65535, a dense `remap` of length `max_code + 1` is used. Larger ranges are
factorized to compact IDs first. Labels are sorted before remapping, so output
columns follow sorted labels, with strings sorted lexicographically. Rows with no
assigned member are removed by the kernel's row mask.

Buffers are allocated conditionally:

- `counts` is allocated only for `return_stats`;
- `valid` is allocated for `return_stats` or `min_count > 1`;
- `sums` is allocated only for `return_stats`.

`weight_shift` and `min_count` are validated as integers, with booleans rejected.
A positive `weight_shift` requires a weight table.

### Numba: aggregate

`aggregate` is decorated with:

```python
@njit(parallel=True, cache=True, error_model='numpy')
```

It allocates a `(dates, groups)` result and a boolean `keep` row mask. Each
`prange(rows)` worker processes one date:

- negative codes and remapped IDs below zero are skipped;
- any valid assigned code sets `keep[i]` and increments `counts` (if supplied)
  before return or weight checks;
- NaN returns are skipped;
- `weights=None` means 1.0, otherwise raw weights are used; NaN weights skip the
  asset, while zero and negative weights are retained;
- a non-NaN weight accumulates `return * weight`, adds to the group weight sum and
  increments `valid` when that buffer exists.

After the asset loop, `sums` is stored for each group. `valid < minimum` sets the
group return to NaN; otherwise the accumulated return is divided by the weight
sum. `error_model='numpy'` keeps arithmetic close to NumPy.

```python
for i in prange(rows):
    weight_total = np.zeros(groups, np.float64)
    for j in range(cols):
        ...
        result[i, group_id] += asset_return * asset_weight
        weight_total[group_id] += asset_weight
    for group_id in range(groups):
        ...
        result[i, group_id] /= weight_total[group_id]
```

`PortfolioResult` uses the same kept index and sorted columns:

- `count`: assigned members before return or weight filtering;
- `valid_count`: members with non-missing return and required weight;
- `weight_sum`: raw valid weight sum;
- `coverage`: `valid_count / count`, with NaN for empty groups.

`min_count` masks only returns. `group_return()` creates a `GroupResult` with
`group_codes()` and uses the same `_calculate()` path without building string
labels first.

### Example: weighted groups and statistics

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.portfolio import portfolio

index = pd.to_datetime(["2024-01-02"])
assets = list("ABCD")
labels = pd.DataFrame([[1, 1, 2, 2]], index=index, columns=assets)
returns = pd.DataFrame(
    [[0.01, 0.03, 0.02, 0.04]], index=index, columns=assets
)
weights = pd.DataFrame([[1, 3, 1, 1]], index=index, columns=assets)
result = portfolio(
    labels, returns, weights, shift=0, roll=1, fillna=False, return_stats=True
)
assert np.allclose(result.returns.iloc[0], [0.025, 0.03])
assert result.count.iloc[0].tolist() == [2, 2]
assert result.valid_count.iloc[0].tolist() == [2, 2]
assert result.weight_sum.iloc[0].tolist() == [4.0, 2.0]
```

For labels `[1, 1, 2, 2]`, factorize gives codes `[0, 0, 1, 1]` and remap
`[0, 1]`. Group 1 is `(0.01 * 1 + 0.03 * 3) / 4 = 0.025`; group 2 is
`(0.02 + 0.04) / 2 = 0.03`. If C's return is NaN and `min_count=2`, the returns
are `[0.025, NaN]`, `count` stays `[2, 2]`, `valid_count` becomes `[2, 1]`, and
`weight_sum` becomes `[4.0, 1.0]`.

## Event windows

### Event detection and compact storage

`_events()` validates a unique increasing index, unique columns and a single-level
index. Without a mask, the first row and any row whose previous value is missing
use the current value as the difference; other rows use adjacent differences.
Events satisfy `abs(delta) > threshold`. With a mask, the threshold must be zero,
mask labels are reindexed with missing flags False, and only finite values can
trigger. Flags are ANDed with finite raw values.

```python
delta[:, :1] = raw[:, :1]
with np.errstate(invalid='ignore'):
    np.subtract(raw[:, 1:], raw[:, :-1], out=delta[:, 1:])
np.copyto(delta, raw, where=np.isnan(delta))
flags = np.abs(delta, out=delta) > threshold
flags &= np.isfinite(raw)
```
Accepted events are packed by column and then in time order using
`group_bounds()` and `np.nonzero`:

| State | Shape | Meaning |
|---|---|---|
| bounds | (columns + 1,) | Cumulative event counts |
| rows | (total_events,) | Calendar row for each event |
| values | (total_events,) | Finite event value for each row |

`_change_source` stores these arrays. Event detection snapshots them, so later
edits to the source DataFrame do not change an existing window. Event positions
are newest-first: position 0 is the latest event. Statistics use
`[offset, offset + count)`, with `count` defaulting to `periods`;
`offset + count` must not exceed `periods`. `values` and `to_frame` materialize
history, while ordinary statistics use the compact stream.

### Example: event positions and windows

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.event import event_window

series = pd.DataFrame({"A": [70, 80, 90, 100, 120, 150, 150, 150]})
window = event_window(series, periods=6)
assert window.lag(0).iat[-1, 0] == 150
assert window.lag(4).iat[-1, 0] == 80
assert window.sum(3).iat[-1, 0] == 370
assert np.isclose(window.mean(3, offset=1).iat[-1, 0], (120 + 100 + 90) / 3)
assert np.isclose(window.std(3, offset=2).iat[-1, 0], 10)
assert window.values.shape == (8, 1, 6)
assert window.values[-1, 0].tolist() == [70.0, 80.0, 90.0, 100.0, 120.0, 150.0]
```

For this input the compact event rows are `[0, 1, 2, 3, 4, 5]` and event
values are `[70, 80, 90, 100, 120, 150]`. Repeated 150 rows add no event because
their adjacent difference is zero. Position 0 is newest, so the final row holds
positions 0 through 5 as `[150, 120, 100, 90, 80, 70]`. The window
`[offset=1, count=3)` contains `[120, 100, 90]`; the window
`[offset=2, count=3)` contains `[100, 90, 80]`.

### Numba: event statistics

Operation codes are `LAG, DIFF, PCT, COUNT, SUM, MEAN, STD, MIN, MAX, SLOPE, CORR,
FIT, VARIATION`. The per-event primitive `_stat()` (`@njit(cache=True)`) handles:

- endpoints: LAG takes the last slot, DIFF subtracts the first from the last, and
  PCT divides by the first with NaN for a zero base;
- FIT delegates to `fit_slope`;
- VARIATION normalizes by the compensated window mean and uses Welford for a
  sample standard deviation;
- SUM and MEAN use compensated (Kahan) summation;
- STD uses Welford and `ddof`;
- MIN and MAX keep extrema;
- SLOPE and CORR use `j - left` as the time position, preserving missing-event
  spacing. Correlation is clipped to [-1, 1] and is NaN for a constant series.

```python
if op == LAG:
    return values[right - 1]
if op == DIFF:
    return values[right - 1] - values[left]
if op == PCT:
    base = values[left]
    return values[right - 1] / base - 1.0 if base != 0 else np.nan
```

`interval_stop` (`@njit(cache=True, inline='always')`) returns the next event row
or the calendar length. `reduce_events` (`@njit(cache=True, parallel=True)`) uses
one worker per column, computes each event window once and fills the calendar
interval until the next event:

```python
right = k + 1 - offset
left = max(begin, right - count)
available = max(0, right - left)
...
value = _stat(values, left, right, op, ddof, minimum, fit,
              count - available)
stop = interval_stop(rows, k, end, days)
out[column, rows[k]:stop] = value
```

Before the first event, COUNT is zero and other operations are NaN. COUNT ignores
`min_periods`; aggregate operations apply it. `expand_events`
(`@njit(cache=True, parallel=True)`) parallelizes by column and materializes
`(columns, days, periods)` with NaN, right-aligning each interval's history so
the latest event occupies the final slot.

```python
for k in range(begin, end):
    stop = interval_stop(rows, k, end, days)
    width = min(periods, k - begin + 1)
    for day in range(rows[k], stop):
        out[column, day, periods - width:] = values[k + 1 - width:k + 1]
```

### Snapshot kernels

Financial snapshot sources use `write_snapshots` (`@njit(cache=True,
parallel=True)`) and `_aggregate` (`@njit(cache=True)`). Snapshot arrays are
newest-first and carry an expiry in calendar units. `_aggregate` maps requested
lags onto the valid overlap, removes expired recent positions, reverses the
overlap to oldest-first and calls `_stat`. `write_snapshots` assigns one worker
per output column, computes `offset = max(0, time_bins[day] - due[i])`, stops when
expiry leaves too few valid snapshots, splits intervals at offset changes with
`searchsorted`, and writes a scalar statistic or a right-aligned expansion.

```python
offset = max(0, time_bins[day] - due[i])
size = periods - offset
...
if time_bins[limit - 1] > due[i] + offset:
    stop = np.searchsorted(time_bins, due[i] + offset, side='right')
```

### Fitting kernels

`window_mean` (`@njit(cache=True)`) computes a compensated mean in chronological
order, skips NaN and returns NaN below the minimum. `fit_slope`
(`@njit(cache=True)`) normalizes by the mean or absolute mean, optionally casts
normalized observations to float32, preserves gaps with left padding and
accumulates normal equations with ridge penalties on intercept and slope.
`fit_options` validates the normalization mode, minimum of 2, nonnegative finite
`l2` and float32/float64 in Python.

```python
j_pos = j + padding
...
mean = sx / count
penalty = ridge * mean / (count + ridge)
return (sxy - mean * sy + penalty * sy) / (sxx - mean * sx + ridge + penalty * sx)
```

## Other helpers

- `weight()` masks weights where the value frame is NaN. With no weight table,
  `pct=True` divides each row by the number of non-null cells; `pct=False` returns
  the input. With a table, `fillna=True` carries whole weight rows, and `pct=True`
  normalizes valid weights by their row `nansum`.
- `cut()` ranks each row with pandas. It starts from `[left, right]`, keeps prior
  selections inside `[left - rng_left, right + rng_right]` and adjusts toward a
  count of `right - left` (or that fraction of the non-null count when
  `pct=True`).
- `d_cut()` ranks each row descending. It keeps a previous selection at rank at
  most `count + max_count`. A held asset that appears in at least one but fewer
  than `delay` of the previous `delay` result rows is forced to remain. Selected
  output values are full current-row ranks.
- `roll_weight()` applies weights oldest to newest through `array_roll`. The
  numerator uses `df.fillna(fillna)`; the denominator sums weights only over
  originally non-null cells. The first `window - 1` rows are NaN.
- `peaks()` optionally standardizes with `df.stats.standard(axis=0)` and smooths
  with Savitzky-Golay. Peaks use `width=periods//2`; troughs use
  `width=periods//3`. Trough intervals overwrite peaks. The neutral mask uses a
  centered count of `abs(x) < median` values (threshold `periods // (3/2)`), then a
  centered rolling max over `periods`.

### Example: helper calls

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.core import (
    cut, d_cut, peaks, roll_weight, weight
)

raw = pd.DataFrame([[2.0, 4.0], [np.nan, 6.0]], columns=["A", "B"])
pd.testing.assert_frame_equal(
    weight(raw), pd.DataFrame([[1.0, 2.0], [np.nan, 6.0]], columns=["A", "B"])
)

selection = pd.DataFrame(
    [[5.0, 4.0, 3.0, 2.0], [5.0, 1.0, 4.0, 3.0]], columns=list("ABCD")
)
assert d_cut(selection, 2, 1, 1).values.tolist() == [
    [1.0, 2.0, 0.0, 0.0], [1.0, 0.0, 2.0, 0.0]
]
assert cut(
    selection, left=1, right=2, rng_left=0, rng_right=1, pct=False
).values.tolist() == [[True, True, False, False], [True, False, False, False]]

smooth = roll_weight(
    pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}), [0.5, 0.5, 0.25], 0
)
assert smooth["A"].iloc[2:].tolist() == [1.8, 2.8]

signal = pd.DataFrame({"A": [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0]})
flags = peaks(
    signal, periods=3, top=0.5, bottom=0.5, median=None,
    standard=False, smooth=False
)
assert flags["A"].iloc[2:4].tolist() == [1.0, 1.0]
```

## Invariants

- Grouping does not sort or validate the row index; rows are ranked independently.
  Portfolio sorts the return calendar. Event windows require a unique, strictly
  increasing index and unique columns.
- Group ties receive sequential ranks and may cross percentile edges. The order
  of equal values within one parent is not an averaged-rank contract.
- Group validity checks `np.isnan`, not a general finite condition; infinities can
  participate in rankings. Event values must be finite.
- Portfolio weights are raw and unnormalized. Zero weights count as valid, NaN
  weights skip a member, and a zero weight sum can produce non-finite returns.
- `count` counts assigned members before return or weight filters. `valid_count`
  requires a non-missing return and required weight. `min_count` masks returns
  only, not statistics.
- `roll` is a forward average. A strategy that must avoid look-ahead keeps the
  default `shift=1` and accounts for the forward definition of `roll`.
- `event_window.offset + count <= periods`; `count` defaults to `periods`.
  `min_periods` is ignored by `count`, and `lag`/`diff`/`pct_change` check their
  endpoints rather than the aggregate minimum.

## Source map

| Component | Source |
|---|---|
| GroupResult, rules and `group_codes` | [group/__init__.py](../group/__init__.py#L15-L238) |
| `rank_into` and `_rank_row` | [group/_rank.py](../group/_rank.py#L7-L172) |
| Portfolio alignment and decode | [portfolio/__init__.py](../portfolio/__init__.py#L63-L267) |
| Portfolio aggregation kernel | [portfolio/_aggregate.py](../portfolio/_aggregate.py#L7-L111) |
| Event detection and `event_window` | [event/_event.py](../event/_event.py#L25-L931) |
| Event reductions and snapshots | [event/_event_stats.py](../event/_event_stats.py#L239-L463) |
| Event fitting kernels | [event/_window_fit.py](../event/_window_fit.py#L23-L76) |
| Root helpers | [core.py](../core.py#L19-L481) |
| Accessor wrappers | [main.py](../main.py#L18-L149) |

---

# 技术说明: 生成, 分组与组合 (gen)

## 架构

`gen` 是在已校验 NumPy 布局之上的 Python 编排层, 分为三层:

- `main.py` 和 `core.py` 中的访问与便利包装;
- `group/`, `portfolio/` 和 `event/` 中的可复用计算;
- `group/_rank.py`, `portfolio/_aggregate.py`, `event/_event_stats.py` 和
  `event/_window_fit.py` 中的 Numba 内核.

`dev.py` 是开发原型, 不被包导入.

```
gen/
├── core.py           # weight, cut, d_cut, roll_weight 与 peaks
├── main.py           # DataFrame.gen 与 Series.gen 访问器
├── group/
│   ├── __init__.py   # 规则, GroupResult, group_codes 与 group
│   └── _rank.py      # rank_into 与 _rank_row
├── portfolio/
│   ├── __init__.py   # 对齐, 标签与 PortfolioResult
│   └── _aggregate.py # aggregate
├── event/
│   ├── __init__.py   # 导出 event_window
│   ├── _event.py     # 事件识别与窗口方法
│   ├── _event_stats.py # 归约, 展开与快照
│   └── _window_fit.py  # window_mean 与 fit_slope
└── docs/             # 本四文件手册
```

主要调用路径:

```
DataFrame.gen.group
  -> group() -> group_codes() -> rank_into()/ _rank_row() -> GroupResult.frame()

DataFrame.gen.portfolio
  -> portfolio() -> _calculate() -> aggregate()

DataFrame.gen.group_return
  -> group_codes() -> _calculate() -> aggregate()

DataFrame.gen.weight, cut, d_cut, roll_weight, peaks
  -> gen.core 函数

DataFrame.f.event / event_window
  -> _change_source.reduce() 或 .expand()
  -> reduce_events() 或 expand_events()

财务事件源
  -> event_window.from_source() -> write_snapshots()
```

Python 负责校验, 日历对齐, DataFrame 标签和错误路径. Numba 函数接收已校验的
连续数组并写入预分配输出; `@njit` 内没有 Python 回退. `cache=True` 缓存编译
产物, 不缓存计算结果.

## 函数组合与职责分工

公开 API 是若干单职责阶段之上的薄适配层. 访问器应用自身默认值和参数顺序, 然后
转发到同一套独立实现:

```python
# main.py
return group(self._obj, rule=rule, order=order)

# group/__init__.py
def group(df, rule, order=True):
    return group_codes(df, rule, order).frame()

# portfolio/__init__.py
def group_return(...):
    return _calculate(group_codes(df, rule, order), returns, ...)
```

| 阶段 | 主要代码 | 职责 | 交接物 |
|---|---|---|---|
| 访问器 | `main.py` | 注册 `DataFrame.gen`/`Series.gen`, 应用默认值和参数顺序 | 调用独立函数 |
| 分组编排 | `group/__init__.py` | 校验规则与列, 生成紧凑编码, 解码标签 | `DataFrame -> GroupResult/DataFrame` |
| 分组内核 | `group/_rank.py` | 按日期排名有效单元格并追加组号位 | 原地更新共享 `codes` |
| 组合编排 | `portfolio/__init__.py` | 对齐日历与权重, 解码标签, 分配缓冲区, 构造输出 | `标签/GroupResult -> DataFrame/PortfolioResult` |
| 组合内核 | `portfolio/_aggregate.py` | 累计加权收益, 成员数, 有效数和权重和 | 填充 `result`, 统计缓冲区和 `keep` |
| 事件识别与接口 | `event/_event.py` | 识别有限事件, 保存紧凑数组快照, 校验查询范围 | `DataFrame -> event_window` |
| 事件归约 | `event/_event_stats.py` | 每个事件计算一次窗口, 填充日历区间, 展开或写入快照 | 紧凑事件状态 -> 每日结果 |
| 事件拟合 | `event/_window_fit.py` | 计算补偿均值和带岭惩罚的斜率 | 窗口值 -> 标量均值或斜率 |
| 根辅助函数 | `core.py` | 实现 weight, cut, d_cut, roll_weight 和 peaks | `DataFrame -> DataFrame` |

阶段之间最重要的数据契约:

- `GroupResult.codes` 与 `radices` 是分组到组合的交接物. -1 表示排除; 0 表示条件
  分组缺失位. 组合只解码对齐后仍存在的编码, 再映射到排序后的标签.
- `PortfolioResult` 在相同的保留索引和列上包含 `returns`, `count`,
  `valid_count` 和 `weight_sum`; `coverage` 由其中两项派生.
- 事件窗口把 `bounds`, 日历 `rows` 和有限 `values` 从识别阶段交给归约阶段.
  普通统计使用紧凑数组, 不构造密集滞后立方体.
- 财务事件窗口跳过事件识别, 调用 `from_source()`; 其事件源生成快照,
  `write_snapshots()` 使用同一个 `_stat` 做归约.
- `DataFrame.f.event` 由 flow 访问器注册, 转发到同一个 `event_window` 实现.
- `Series.gen.roll_weight()` 将 Series 转为单列 DataFrame, 调用共享的
  `roll_weight()`, 再把第一列作为 Series 返回.

## 分组

### 规则与列对齐

`group_codes()` 接受单层 DataFrame 或恰好两层的 `(factor, asset)` 列. 字典规则
仅适用于两层列: 键选择因子及顺序. 无字典时因子保持首次出现顺序. 所选因子使用
资产列的排序交集.

每个因子的 `_edges()` 将正整数组数转为 `np.arange(n + 1) / n`. 显式边界数组
必须一维, 有限, 从 0 开始, 到 1 结束且严格递增. 每个因子的进制为
`len(edges)`, 为条件分组缺失保留 0 位.

`max_code` 为 `prod(radices) - 1`. 在 int64 溢出检查后, 选择能容纳它的最小
有符号 dtype (int8, int16, int32 或 int64). 编码形状为 `(dates, assets)`:
-1 排除资产, 0 表示缺失位. 每个有效因子先把已有编码乘以新进制, 再加新组号,
形成混合进制编码.

| 对象 | 形状 | 含义 |
|---|---|---|
| values | (dates, assets) | 单个因子的值 |
| codes | (dates, assets) | 有符号整数; -1 为排除, 0 为缺失位 |
| edges | (bins + 1,) | 严格递增的百分位边界 |
| radices | (factors,) | 每个因子的组数加一 |

### Numba: rank_into 与 _rank_row

`rank_into` 的装饰器为:

```python
@njit(parallel=True, cache=True)
```

它在 `prange(values.shape[0])` 下对每个日期调用 `_rank_row`. 每个工作线程写入
`codes` 的不同行. `_rank_row` 使用 `@njit(cache=True)`, 处理一天:

1. 父组空间较小时使用密集数组. 条件分组且
   `parent_count > max(256, asset_count)` 时, 用稀疏查找把观察到的父编码映射到
   紧凑槽位, 并设 `capacity = min(parent_count, max(256, asset_count))`.
   非条件因子容量为 1.
2. 分配每行的 `counts`, `ranks`, `bins`, `positions`, `parents` 和
   `valid_values`; `bins` 从 1 开始.
3. 读取 `prefix = codes[j]`. 条件因子仅在编码非负且
   `prefix % previous_radix` 非零时有效. 非负编码先乘以新进制, 追加 0 位.
   无效行或 NaN 要么变为 -1 (非条件), 要么保留末尾 0 (条件) 并跳过. 有效值
   解析父组 id, 增加其计数, 保存值, 原位置和父组 id.
4. 用 `np.argsort(valid_values[:valid_size])` 对有效值排序一次, 默认快速排序
   非稳定. 对每个值增加父组排名, 计算 `pct = rank / count[parent]`, 在
   `bin_id < radix - 1 and pct > edges[bin_id]` 时推进 `bin_id`, 记录组号并加入
   编码. 组号从 1 开始, 使用严格 `>`, 所以分箱右闭.
5. 并列值从父组游标获得连续排名, 不取平均, 可能被边界拆开. 有效性仅检查
   `np.isnan`; 非 NaN 的无穷值作为普通数值参与排名.

```python
prefix = np.int64(codes[j])
active = not conditional or (prefix >= 0 and prefix % previous_radix != 0)
if prefix >= 0:
    codes[j] = prefix * radix
if not active or np.isnan(values[j]):
    if not conditional:
        codes[j] = -1
    continue
```

```python
for k in np.argsort(valid_values[:valid_size]):
    parent_id = parents[k]
    ranks[parent_id] += 1
    pct = ranks[parent_id] / counts[parent_id]
    bin_id = bins[parent_id]
    while bin_id < radix - 1 and pct > edges[bin_id]:
        bin_id += 1
    bins[parent_id] = bin_id
    j = positions[k]
    if codes[j] >= 0:
        codes[j] += bin_id
```
`group_codes()` 每个因子调用一次 `rank_into`,
`conditional = bool(order and i)`. 首因子总是独立排名. `order=True` 时后续因子
在各有效父组内排名; 0 位停止后续排名, 首因子缺失变为 -1. `order=False` 时各
因子独立排名, 任一因子缺失将最终编码设为 -1.

多因子及非整数/非浮点或 float16 输入在 Python 层转为 float64 连续数组.
F 个因子, D 个日期, 每日 A 个资产时, 主要复杂度为
`O(F * D * A log A)`. 内存主要由编码数组和逐行缓冲区构成.

### 示例: 两个因子与缺失分支

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.group import group_codes

assets = list("ABCD")
cols = pd.MultiIndex.from_product(
    [["value", "size"], assets], names=["factor", "asset"]
)
frame = pd.DataFrame(
    [[4, 3, 2, 1, 1, 2, 3, 4]],
    index=pd.to_datetime(["2024-01-02"]),
    columns=cols,
)
conditional = group_codes(frame, {"value": 2, "size": 2}, order=True)
independent = group_codes(frame, {"value": 2, "size": 2}, order=False)
assert conditional.codes.tolist() == [[7, 8, 4, 5]]
assert conditional.radices == (3, 3)
assert conditional.frame().iloc[0].tolist() == ["2_1", "2_2", "1_1", "1_2"]
assert independent.codes.tolist() == [[7, 7, 5, 5]]
assert independent.frame().iloc[0].tolist() == ["2_1", "2_1", "1_2", "1_2"]
```

value 组号为 `[2, 2, 1, 1]`. `order=True` 时, size 在每个 value 父组内排名:
父组 2 中 A/B 的排名为 1/2, 父组 1 中 C/D 的排名为 1/2. 编码为
`parent * 3 + digit`, 进制为 `(3, 3)`. `order=False` 时, size 组号来自整行排名.

条件因子的缺失值追加 0 位并停止后续排名:

```python
cols3 = pd.MultiIndex.from_product(
    [["value", "size", "quality"], ["A", "B"]], names=["factor", "asset"]
)
frame3 = pd.DataFrame(
    [[4, 1, 1, np.nan, 1, 2]],
    index=pd.to_datetime(["2024-01-02"]),
    columns=cols3,
)
missing = group_codes(
    frame3, {"value": 2, "size": 2, "quality": 2}, order=True
)
assert missing.codes.tolist() == [[26, 9]]
assert missing.frame().iloc[0].tolist() == ["2_2_2", "1_0_0"]
```

### 标签与 GroupResult

`GroupResult` 保存 `codes`, `index`, `columns`, `radices` 和 `multi`.
`labels(unique)` 对去重编码按进制逆序 `divmod` 解码:

- 单因子返回浮点标签;
- 多因子返回下划线连接的字符串;
- `-1` 由调用方处理.

`frame()` 对单因子把编码转为 float, 负数映射为 NaN. 多因子先对展平编码
factorize, 每个唯一编码只解码一次, `-1` 映射为 NaN, 再重塑回原维度.
`group()` 返回 `frame()`; `group_codes()` 不构造 DataFrame, 返回编码容器供下游
计算使用.

## 组合聚合

### 日历对齐与标签

`_calculate()` 先排序收益日历. `roll > 1` 时, 用
`rolling(roll).mean().shift(1 - roll)` 替换收益. 这是当前行到之后 `roll - 1`
行的向前平均值; 最后 `roll - 1` 行可能为 NaN.

```python
s = pd.Series([1.0, 2.0, 3.0, 4.0])
print(s.rolling(3).mean().shift(1 - 3).tolist())
# [2.0, 3.0, nan, nan]
```
`_align()` 处理信号时点. `fillna=True` 时, 先用
`reindex(..., method='ffill', fill_value=missing)` 把整行信号延续到收益日历,
再按 `shift` 平移; 原行内 NaN 保留. `fillna=False` 时先平移, 再最终重索引.
最终轴始终匹配排序后的收益表. 权重表在 `fillna=True` 时通过 `fillna_func`
使用相同的整行延续, 然后重索引, 按 `weight_shift` 平移并转为 float64.

```python
if fillna:
    frame = frame.sort_index().reindex(
        returns.index, method='ffill', fill_value=missing
    )
if shift:
    frame = frame.shift(shift, fill_value=missing)
return frame.reindex(
    index=returns.index, columns=returns.columns, fill_value=missing
)
```

分组来源可以是已有标签或 `GroupResult`. 紧凑编码用缺失值 -1 对齐, 只解码实际
出现的编码. 最大编码不超过 65535 时使用长度为 `max_code + 1` 的密集 `remap`;
更大的范围先 factorize 为紧凑 id. 标签在映射前排序, 因此输出列按排序标签排列,
字符串按字典序. 内核返回的行掩码删除没有分配成员的日期.

缓冲区按条件分配:

- `counts` 只在 `return_stats` 时分配;
- `valid` 在 `return_stats` 或 `min_count > 1` 时分配;
- `sums` 只在 `return_stats` 时分配.

`weight_shift` 与 `min_count` 校验为整数, 排除布尔值. 正 `weight_shift` 要求
提供权重表.

### Numba: aggregate

`aggregate` 的装饰器为:

```python
@njit(parallel=True, cache=True, error_model='numpy')
```

它分配 `(dates, groups)` 结果和布尔行掩码 `keep`. 每个 `prange(rows)` 工作线程
处理一天:

- 跳过负编码和映射后小于 0 的 id;
- 任意有效分配编码设置 `keep[i]`, 并在收益/权重检查前增加 `counts` (若有);
- 跳过 NaN 收益;
- `weights=None` 表示 1.0, 否则使用原始权重; NaN 权重跳过资产, 零或负权重保留;
- 非 NaN 权重累计 `return * weight`, 加到组权重和, 若存在 `valid` 则递增.

资产循环后为每组写入 `sums`. `valid < minimum` 时组收益设为 NaN, 否则累计收益
除以权重和. `error_model='numpy'` 让算术贴近 NumPy.

```python
for i in prange(rows):
    weight_total = np.zeros(groups, np.float64)
    for j in range(cols):
        ...
        result[i, group_id] += asset_return * asset_weight
        weight_total[group_id] += asset_weight
    for group_id in range(groups):
        ...
        result[i, group_id] /= weight_total[group_id]
```

`PortfolioResult` 使用相同的保留索引和排序列:

- `count`: 收益/权重过滤前的已分配成员数;
- `valid_count`: 非缺失收益且权重满足要求的成员数;
- `weight_sum`: 有效原始权重和;
- `coverage`: `valid_count / count`, 空组为 NaN.

`min_count` 只遮蔽收益, 不遮蔽统计量. `group_return()` 先用 `group_codes()`
创建 `GroupResult`, 再走同一个 `_calculate()` 路径, 不先构造字符串标签.

### 示例: 加权分组与统计量

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.portfolio import portfolio

index = pd.to_datetime(["2024-01-02"])
assets = list("ABCD")
labels = pd.DataFrame([[1, 1, 2, 2]], index=index, columns=assets)
returns = pd.DataFrame(
    [[0.01, 0.03, 0.02, 0.04]], index=index, columns=assets
)
weights = pd.DataFrame([[1, 3, 1, 1]], index=index, columns=assets)
result = portfolio(
    labels, returns, weights, shift=0, roll=1, fillna=False, return_stats=True
)
assert np.allclose(result.returns.iloc[0], [0.025, 0.03])
assert result.count.iloc[0].tolist() == [2, 2]
assert result.valid_count.iloc[0].tolist() == [2, 2]
assert result.weight_sum.iloc[0].tolist() == [4.0, 2.0]
```

标签 `[1, 1, 2, 2]` 经 factorize 得到编码 `[0, 0, 1, 1]`, 重映射为 `[0, 1]`.
组 1 的收益为 `(0.01 * 1 + 0.03 * 3) / 4 = 0.025`; 组 2 为
`(0.02 + 0.04) / 2 = 0.03`. 如果 C 的收益为 NaN 且 `min_count=2`, 收益为
`[0.025, NaN]`, `count` 仍为 `[2, 2]`, `valid_count` 变为 `[2, 1]`,
`weight_sum` 变为 `[4.0, 1.0]`.

## 事件窗口

### 事件识别与紧凑存储

`_events()` 校验唯一递增索引, 唯一列和单层索引. 无掩码时, 首行及前值缺失处用
当前值作为差分, 其他行使用相邻差分. 事件满足 `abs(delta) > threshold`.
有掩码时阈值必须为 0, 掩码按标签重索引且缺失标记为 False, 只有有限值可触发;
标记与有限输入值相与.

```python
delta[:, :1] = raw[:, :1]
with np.errstate(invalid='ignore'):
    np.subtract(raw[:, 1:], raw[:, :-1], out=delta[:, 1:])
np.copyto(delta, raw, where=np.isnan(delta))
flags = np.abs(delta, out=delta) > threshold
flags &= np.isfinite(raw)
```
接受的事件用 `group_bounds()` 和 `np.nonzero` 按列,按时间打包:

| 状态 | 形状 | 含义 |
|---|---|---|
| bounds | (columns + 1,) | 每列累计事件数 |
| rows | (total_events,) | 各事件日历行 |
| values | (total_events,) | 与 rows 对齐的有限事件值 |

`_change_source` 保存这些数组. 事件识别会保存快照, 之后修改源 DataFrame 不会
改变已有窗口. 事件位置最新优先: 位置 0 是最新事件. 统计窗口为
`[offset, offset + count)`, `count` 默认 `periods`, 且
`offset + count` 不得超过 `periods`. `values` 与 `to_frame` 物化历史, 普通统计
使用紧凑事件流.

### 示例: 事件位置与窗口

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.event import event_window

series = pd.DataFrame({"A": [70, 80, 90, 100, 120, 150, 150, 150]})
window = event_window(series, periods=6)
assert window.lag(0).iat[-1, 0] == 150
assert window.lag(4).iat[-1, 0] == 80
assert window.sum(3).iat[-1, 0] == 370
assert np.isclose(window.mean(3, offset=1).iat[-1, 0], (120 + 100 + 90) / 3)
assert np.isclose(window.std(3, offset=2).iat[-1, 0], 10)
assert window.values.shape == (8, 1, 6)
assert window.values[-1, 0].tolist() == [70.0, 80.0, 90.0, 100.0, 120.0, 150.0]
```

对该输入, 紧凑事件行号为 `[0, 1, 2, 3, 4, 5]`, 事件值为
`[70, 80, 90, 100, 120, 150]`. 重复的 150 行没有新增事件, 因为相邻差分为 0.
位置 0 为最新事件, 所以最后一行位置 0 到 5 为 `[150, 120, 100, 90, 80, 70]`.
窗口 `[offset=1, count=3)` 包含 `[120, 100, 90]`; 窗口
`[offset=2, count=3)` 包含 `[100, 90, 80]`.

### Numba: 事件统计

操作码为 `LAG, DIFF, PCT, COUNT, SUM, MEAN, STD, MIN, MAX, SLOPE, CORR, FIT,
VARIATION`. 逐事件原语 `_stat()` (`@njit(cache=True)`) 处理:

- 端点: LAG 取末位, DIFF 用末位减首位, PCT 除以首位并在基数为零时返回 NaN;
- FIT 委托 `fit_slope`;
- VARIATION 先用补偿窗口均值归一化, 再用 Welford 计算样本标准差;
- SUM 与 MEAN 使用补偿 (Kahan) 求和;
- STD 使用 Welford 与 `ddof`;
- MIN/MAX 保留极值;
- SLOPE 与 CORR 使用 `j - left` 作为时间位置, 保留缺失事件间距. 相关系数裁剪
  到 [-1, 1], 常数序列为 NaN.

```python
if op == LAG:
    return values[right - 1]
if op == DIFF:
    return values[right - 1] - values[left]
if op == PCT:
    base = values[left]
    return values[right - 1] / base - 1.0 if base != 0 else np.nan
```

`interval_stop` (`@njit(cache=True, inline='always')`) 返回下一事件行或日历长度.
`reduce_events` (`@njit(cache=True, parallel=True)`) 每列一个工作线程, 每个事件
只计算一次窗口, 并写入到下一事件前的日历区间:

```python
right = k + 1 - offset
left = max(begin, right - count)
available = max(0, right - left)
...
value = _stat(values, left, right, op, ddof, minimum, fit,
              count - available)
stop = interval_stop(rows, k, end, days)
out[column, rows[k]:stop] = value
```

首个事件前 COUNT 为 0, 其他运算为 NaN. COUNT 忽略 `min_periods`, 聚合运算
使用. `expand_events` (`@njit(cache=True, parallel=True)`) 按列并行, 用 NaN
物化 `(columns, days, periods)`, 将区间历史右对齐, 使最新事件位于末位.

```python
for k in range(begin, end):
    stop = interval_stop(rows, k, end, days)
    width = min(periods, k - begin + 1)
    for day in range(rows[k], stop):
        out[column, day, periods - width:] = values[k + 1 - width:k + 1]
```

### 快照内核

财务快照源使用 `write_snapshots` (`@njit(cache=True, parallel=True)`) 和
`_aggregate` (`@njit(cache=True)`). 快照数组最新优先, 并携带以日历单位为单位的
过期时间. `_aggregate` 将请求滞后映射到有效重叠区间, 去除过期的近期位置,
反转为从旧到新后调用 `_stat`. `write_snapshots` 每个输出列一个工作线程, 计算
`offset = max(0, time_bins[day] - due[i])`, 在过期导致有效快照不足时停止,
用 `searchsorted` 在偏移变化处切分区间, 写入标量统计或右对齐展开.

```python
offset = max(0, time_bins[day] - due[i])
size = periods - offset
...
if time_bins[limit - 1] > due[i] + offset:
    stop = np.searchsorted(time_bins, due[i] + offset, side='right')
```

### 拟合内核

`window_mean` (`@njit(cache=True)`) 按时间正序计算补偿均值, 跳过 NaN, 有效数
不足时返回 NaN. `fit_slope` (`@njit(cache=True)`) 按均值或绝对均值归一化,
可选把归一化观测转为 float32, 用左侧 padding 保留空位, 并在对截距和斜率都施加
岭惩罚的正规方程上累加. `fit_options` 在 Python 层校验归一化模式, 最小值 2,
非负有限 `l2` 和 float32/float64.

```python
j_pos = j + padding
...
mean = sx / count
penalty = ridge * mean / (count + ridge)
return (sxy - mean * sy + penalty * sy) / (sxx - mean * sx + ridge + penalty * sx)
```

## 其他辅助函数

- `weight()` 在值表为 NaN 处遮蔽权重. 无权重表时, `pct=True` 按每行非空个数
  相除; `pct=False` 原样返回. 有权重表时, `fillna=True` 按整行延续权重;
  `pct=True` 先按行 `nansum` 归一化再相乘.
- `cut()` 用 pandas 逐行排名. 它从 `[left, right]` 开始, 在
  `[left - rng_left, right + rng_right]` 内保留上次选择, 并调整到数量
  `right - left` (pct=True 时为该比例乘非空数量).
- `d_cut()` 逐行降序排名. 保留排名不超过 `count + max_count` 的已选标的.
  已选资产在前 `delay` 个结果行中出现至少一次但少于 `delay` 次时强制保留.
  选中输出为当前完整行排名.
- `roll_weight()` 通过 `array_roll` 从旧到新应用权重. 分子为
  `df.fillna(fillna)`; 分母只对原始非空单元格累加权重. 前 `window - 1` 行为
  NaN.
- `peaks()` 可选先用 `df.stats.standard(axis=0)` 标准化, 并用 Savitzky-Golay
  平滑. 峰值使用 `width=periods//2`; 谷值使用 `width=periods//3`; 谷值覆盖
  峰值. 中性掩码使用 `abs(x) < median` 的居中计数 (阈值
  `periods // (3/2)`), 再对 `periods` 做居中滚动最大值.

### Example: helper calls

```python
import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.core import (
    cut, d_cut, peaks, roll_weight, weight
)

raw = pd.DataFrame([[2.0, 4.0], [np.nan, 6.0]], columns=["A", "B"])
pd.testing.assert_frame_equal(
    weight(raw), pd.DataFrame([[1.0, 2.0], [np.nan, 6.0]], columns=["A", "B"])
)

selection = pd.DataFrame(
    [[5.0, 4.0, 3.0, 2.0], [5.0, 1.0, 4.0, 3.0]], columns=list("ABCD")
)
assert d_cut(selection, 2, 1, 1).values.tolist() == [
    [1.0, 2.0, 0.0, 0.0], [1.0, 0.0, 2.0, 0.0]
]
assert cut(
    selection, left=1, right=2, rng_left=0, rng_right=1, pct=False
).values.tolist() == [[True, True, False, False], [True, False, False, False]]

smooth = roll_weight(
    pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}), [0.5, 0.5, 0.25], 0
)
assert smooth["A"].iloc[2:].tolist() == [1.8, 2.8]

signal = pd.DataFrame({"A": [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0]})
flags = peaks(
    signal, periods=3, top=0.5, bottom=0.5, median=None,
    standard=False, smooth=False
)
assert flags["A"].iloc[2:4].tolist() == [1.0, 1.0]
```

## 不变量

- 分组不排序或校验行索引; 每行独立. 组合先排序收益日历. 事件窗口要求索引唯一
  严格递增且列唯一.
- 分组并列值获得连续排名, 可能跨百分位边界; 同一父组内并列值的顺序不承诺为
  平均排名.
- 分组有效性只检查 `np.isnan`, 不是通用有限性检查; 无穷值可参与排名. 事件值
  必须有限.
- 组合权重为原始值, 不归一化. 零权重计为有效, NaN 权重跳过成员, 权重和为零
  可产生非有限收益.
- `count` 在收益/权重过滤前统计已分配成员. `valid_count` 要求非缺失收益及所需
  权重. `min_count` 只遮蔽收益, 不遮蔽统计量.
- `roll` 是向前平均. 需要避免前视的策略保留默认 `shift=1`, 并显式处理 `roll`
  的向前定义.
- `event_window.offset + count <= periods`; `count` 默认 `periods`.
  `min_periods` 不被 `count` 使用, `lag`/`diff`/`pct_change` 检查端点而不是
  聚合最小值.

## 源码地图

| 组件 | 源码 |
|---|---|
| GroupResult, 规则与 `group_codes` | [group/__init__.py](../group/__init__.py#L15-L238) |
| `rank_into` 与 `_rank_row` | [group/_rank.py](../group/_rank.py#L7-L172) |
| 组合对齐与解码 | [portfolio/__init__.py](../portfolio/__init__.py#L63-L267) |
| 组合聚合内核 | [portfolio/_aggregate.py](../portfolio/_aggregate.py#L7-L111) |
| 事件识别与 `event_window` | [event/_event.py](../event/_event.py#L25-L931) |
| 事件归约与快照 | [event/_event_stats.py](../event/_event_stats.py#L239-L463) |
| 事件拟合内核 | [event/_window_fit.py](../event/_window_fit.py#L23-L76) |
| 根辅助函数 | [core.py](../core.py#L19-L481) |
| 访问器包装 | [main.py](../main.py#L18-L149) |
