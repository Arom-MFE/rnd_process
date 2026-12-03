# Data reference

The folder structure of everything the scripts store, the columns of each stored table, its status and reason values, and the function that loads it. The methods behind the columns are described in the [README](../README.md#methodology).

## Contents

- [Folder structure](#folder-structure)
- [Input data](#input-data)
- [Slices](#slices)
- [Points](#points)
- [Row tables](#row-tables)
- [Block results](#block-results)
- [Correction tables](#correction-tables)

## Folder structure

`data/` and `outputs/` are built by the scripts and are git-ignored. In the paths below:

| Placeholder | Meaning |
| --- | --- |
| &lt;asset&gt; | `options` or `index` |
| &lt;symbol&gt; | an option root such as `SPXW`, or an index symbol such as `SPX` |
| &lt;name&gt; | the `name` of a pull entry, such as `quote` |
| &lt;run&gt; | the density run: `RUN_NAME`, called `SOURCE_RUN` in the later scripts |
| &lt;rules&gt; | `RULES_NAME` |
| &lt;correction&gt; | `CORRECTION_NAME` |
| &lt;root&gt; | the option root, such as `SPXW` |
| &lt;table&gt; | `curves`, `state`, `fits`, `params` or `rows` |
| &lt;YYYY&gt;, &lt;YYYY-MM-DD&gt; | the year and the date of a session or a fit date |
| &lt;start&gt;_&lt;end&gt; | the first and the last trade date of a block |
| &lt;expiration&gt; | an expiration date |

Input data, from `scripts/pull_data.py`:

```
data/<asset>/<symbol>/<name>/<YYYY>/<YYYY-MM-DD>.parquet   one symbol, one pull, one session
data/<asset>/<symbol>/<name>/_spec.json                    the method and args the folder was written with
data/manifest.csv                                          one row per pull attempt
```

Densities, from `scripts/run_rnd.py`:

```
outputs/rnd/<run>/options/<root>/slices/<YYYY>/<YYYY-MM-DD>.parquet   one row per expiry of one session
outputs/rnd/<run>/options/<root>/points/<YYYY>/<YYYY-MM-DD>.parquet   one row per out-of-the-money quote of one session
outputs/rnd/<run>/options/<root>/slices/_spec.json                    the method settings (the same under points/)
outputs/rnd/<run>/figures/<root>/<YYYY-MM-DD>/<expiration>.png         written when FIGURES is True in a store run
outputs/rnd_trials/<run>/<root>/<YYYY-MM-DD>/<expiration>.png          written when FIGURES is True in a trial
```

Closes, row tables and block results, from `scripts/run_evaluation.py`, for the fitted density under the run name and for the lognormal one under the run name followed by `_lognormal`:

```
outputs/closes/index/<symbol>/close/<YYYY>/<YYYY-MM-DD>.parquet                    one index close per session, written once
outputs/closes/index/<symbol>/close/_spec.json                                     where the closes are taken from
outputs/evaluation/<rules>/<run>/options/<root>/rows/<YYYY>/<YYYY-MM-DD>.parquet   the rows of one trade date
outputs/evaluation/<rules>/<run>/options/<root>/rows/_spec.json                    the rules the rows were built with
outputs/evaluation/<rules>/<run>/results/<start>_<end>/                            the results of one block
outputs/evaluation/<rules>/<run>_lognormal/                                        the same for the lognormal density
```

Corrections, from `scripts/run_correction.py` (curves), `scripts/run_state_correction.py` (state, fits and params) and `scripts/plot_correction.py` (figures):

```
outputs/evaluation/<rules>/<run>_<correction>/options/<root>/curves/<YYYY>/<YYYY-MM-DD>.parquet   one fit date: one curve per distance
outputs/evaluation/<rules>/<run>_<correction>/options/<root>/state/<YYYY>/<YYYY-MM-DD>.parquet    the variables of every row of one trade date
outputs/evaluation/<rules>/<run>_<correction>/options/<root>/fits/<YYYY>/<YYYY-MM-DD>.parquet     one fit: coefficients, errors, level and training means
outputs/evaluation/<rules>/<run>_<correction>/options/<root>/params/<YYYY>/<YYYY-MM-DD>.parquet   the shift, stretch and reason of every row of one trade date
outputs/evaluation/<rules>/<run>_<correction>/options/<root>/rows/<YYYY>/<YYYY-MM-DD>.parquet     the corrected rows of one trade date
outputs/evaluation/<rules>/<run>_<correction>/options/<root>/<table>/_spec.json                   the settings, the same in each table folder
outputs/evaluation/<rules>/<run>_<correction>/results/<start>_<end>/                             the results of one block
outputs/evaluation/<rules>/<run>_<correction>/figures/<root>/<YYYY-MM-DD>/<expiration>.png         one chosen expiry
```

## Input data

Each file in `data/` holds one symbol, one pull and one session.

### Folders

| Folder | Method | Contents |
| --- | --- | --- |
| `options/SPXW/quote`, `options/SPX/quote` | `option_at_time_quote` | the NBBO of every contract at the session close: the last quote at or before it |
| `options/SPXW/greeks_eod`, `options/SPX/greeks_eod` | `option_history_greeks_eod` | ThetaData's end-of-day report: OHLC, volume, the closing NBBO and its model values |
| `options/SPXW/open_interest`, `options/SPX/open_interest` | `option_history_open_interest` | open interest, reported about 06:30 ET for the session before |
| `index/SPX/eod`, `index/VIX/eod` | `index_history_eod` | the daily index report: open, high, low, close |
| `index/SPX/bars_5m` | `index_history_ohlc` | 5-minute SPX bars from the open to the close |

The density estimation reads `quote`, and the accuracy evaluation takes the SPX close from `greeks_eod` or `eod`; no later step reads `open_interest` or `bars_5m`.

Option files hold only live contracts. A row is kept when its expiration is at most `max_dte` calendar days after the session, falls on an NYSE session and settles after the snapshot time.

So an SPX contract is gone on its expiration day, and an SPXW contract expiring that day is not in that day's close snapshot.

### Stamp columns

Our columns come first in every file.

| Column | Description |
| --- | --- |
| `root` | option files: the option root |
| `settle` | option files: `AM` or `PM` |
| `symbol` | index files: the index symbol |
| `asof_date` | the session, stored as a date |
| `asof_time_et` | the requested time of day as `"HH:MM"` Eastern, or the session close for daily reports |

### Vendor columns

ThetaData's columns follow, as returned and with their types; timestamps are timezone aware, America/New_York. Its own model values carry the suffix `_th`. They rest on ThetaData's own time to expiry and rate, so they are kept apart from values computed here.

| Column | Description |
| --- | --- |
| `expiration` | `"YYYY-MM-DD"` text; an expiry is identified by `root` and `expiration` together, so the two roots never mix |
| `right` | `"CALL"` or `"PUT"` |
| `implied_vol_th`, `iv_error_th` | ThetaData's implied vol and its error |
| `delta_th`, `gamma_th` and the other greeks | ThetaData's greeks |
| `d1_th`, `d2_th`, `dual_delta_th`, `dual_gamma_th` | ThetaData's model terms |
| `underlying_price_th`, `underlying_timestamp_th` | the underlying price and time ThetaData used |

### Manifest

`data/manifest.csv` has one row per pull attempt.

| Column | Description |
| --- | --- |
| `asset`, `symbol`, `name`, `date` | the folder and the session of the attempt |
| `mode` | the `MODE` of the run |
| `status` | `ok`, `empty` or `error` |
| `rows`, `expiries` | the rows and expirations stored |
| `file` | the file written |
| `pulled_at_utc` | when the attempt was made, in UTC |
| `seconds` | the time taken |
| `message` | the rows dropped by the contract window, by reason, or the error |

### Loading results

```python
from pathlib import Path
from datapull import storage

quotes = storage.load(
    Path("data"), "options", "SPXW", "quote", "2025-11-20", "2025-11-28",
    columns=["asof_date", "expiration", "strike", "right", "bid", "ask"],
    filters=[("expiration", "==", "2025-12-19")],
)
```

`storage.load` returns every stored session in the range in date order, and prints how many sessions in it have no file.

## Slices

One row per expiry of one session. A density is never stored as a grid: it is rebuilt from its slices row and gives exactly what the fit gave.

### Identity

| Column | Description |
| --- | --- |
| `root`, `settle`, `asof_date`, `asof_time_et`, `expiration` | as in the quote file |
| `tau_years` | the time from the snapshot to settlement in years, from `datapull/trading_calendar.py` |
| `calendar_days` | the calendar days from `asof_date` to `expiration` |

### Forward and quotes

| Column | Description |
| --- | --- |
| `forward` | the forward $F$, from put-call parity |
| `discount` | the discount factor $D$, from put-call parity |
| `parity_pairs` | the strikes where both the call and the put are usable |
| `parity_rmse` | the parity misfit, in index points |
| `quotes_otm` | the out-of-the-money quotes |
| `points_used` | the out-of-the-money quotes used in the fit |
| `puts_used`, `calls_used` | the used puts and the used calls |
| `k_min`, `k_max` | the range of $k = \ln(K/F)$ over the used points |

### Curve and fit

| Column | Description |
| --- | --- |
| `smile` | the curve, `svi` |
| `fit_objective` | `vol` or `price` |
| `a`, `b`, `rho`, `m`, `s` | the raw SVI parameters $a$, $b$, $\rho$, $m$ and $s$ |
| `atm_vol_pct` | the fitted vol at the forward, in percent |
| `rms_vol_error_pct`, `max_vol_error_pct` | the fit against the mids, in vol points |
| `share_inside_spread` | the share of used points where the fit lies between bid and ask |
| `variance_gap_pct` | the log-contract variance over the used strikes from fitted prices, against the same from the mids, in percent |

### Density checks

| Column | Description |
| --- | --- |
| `g_min` | the lowest butterfly function $g(k)$ on the check grid; below zero, the density is negative |
| `mass` | the integral of the density |
| `mean_over_forward` | its mean divided by the forward |
| `w_min` | the lowest total variance |
| `slope_left`, `slope_right` | the two wing slopes |
| `mass_below_quotes` | the probability below the lowest used strike |
| `mass_above_quotes` | the probability above the highest used strike |
| `q01`, `q05`, `q50`, `q95`, `q99` | quantiles as $K/F$ |
| `calendar_gap` | the smallest total variance of this expiry minus that of the previous ok expiry, over the range of $k$ both quote; below zero, calendar order is broken |
| `valid` | the density is non-negative, has mass one and has the forward as its mean, within tolerance |

### Status

`status` is `ok`, or why the expiry was not fitted; the columns after the failing step are empty.

| Status | Meaning |
| --- | --- |
| `ok` | the expiry is fitted |
| `too few put-call pairs` | fewer pairs with a usable call and put than `FORWARD_PAIRS` |
| `discount not positive` | the parity fit gives a discount factor of zero or below |
| `too few points` | fewer used puts or used calls than `MIN_POINTS_PER_SIDE` |
| `fit did not converge` | the curve fit stops before converging; its parameters are kept |

### Loading results

```python
from pathlib import Path
import numpy as np
from rnd import store

slices = store.load_slices(Path("outputs"), "svi_v2", "SPXW", "2026-11-24", "2026-11-24")
row = slices[slices["expiration"] == "2026-12-18"].iloc[0]
strike = np.linspace(6000, 8500, 6)
density = store.density_from_row(row, strike)            # per index point
probability = store.distribution_from_row(row, strike)   # of ending at or below strike
```

A row whose `status` is not `ok` has no density and raises.

## Points

One row per out-of-the-money quote, puts below the forward and calls at or above it, of every expiry with a forward. Points load with `load_points` of `rnd.store`, which takes the same arguments as `load_slices`.

### Quote

| Column | Description |
| --- | --- |
| `root`, `settle`, `asof_date`, `asof_time_et`, `expiration` | as in slices |
| `strike` | the strike $K$ |
| `right` | `CALL` or `PUT` |
| `bid`, `ask` | the quote |
| `quote_age_seconds` | the age of the quote at the snapshot |

### Total variance

| Column | Description |
| --- | --- |
| `k` | $\ln(K/F)$ |
| `w_bid`, `w_mid`, `w_ask` | the total variance implied by bid, mid and ask |
| `w_fit` | the fitted total variance, on the used points of ok expiries only |

### Status

`status` is `used`, or why the quote is not used; the first reason that applies is kept.

| Status | Meaning |
| --- | --- |
| `used` | used in the fit |
| `no quote` | no bid or no ask |
| `bid below minimum` | the bid is below `MIN_BID` |
| `ask not above bid` | the ask is not above the bid |
| `stale` | older than `MAX_QUOTE_AGE_SECONDS` at the snapshot |
| `no total variance` | no total variance matches the bid, the mid or the ask |

## Row tables

One row per slices row of the density run, in the same order, for the fitted density and for the lognormal one. A corrected row table has the same columns; only `u`, `z`, `log_density`, `q_forward`, `q_spot`, `in_strict` and `in_extended` differ.

### Identity and distance

| Column | Description |
| --- | --- |
| `root`, `settle`, `asof_date`, `asof_time_et`, `expiration` | as in slices |
| `asof_session_index` | the position of the trade date in the trading calendar |
| `sessions_to_expiry` | the distance $h$ |
| `calendar_days` | the calendar days to expiry |
| `closed_days` | the calendar days minus $h$ |
| `tau_years` | as in slices |
| `settle_at` | when the expiry settles |

### Density as priced

| Column | Description |
| --- | --- |
| `forward` | the forward $F$ |
| `atm_total_variance` | the total variance $w_0$ at the forward |
| `atm_vol_pct`, `k_min`, `k_max`, `status`, `valid` | as in slices |

### Outcome

| Column | Description |
| --- | --- |
| `close` | $S_T$, the index close on the expiration date |
| `spot` | $S_t$, the index close on the trade date |
| `close_over_forward` | the close divided by the forward |
| `outcome_inside_quotes` | the close lies within the quoted range of $k$ |

### Position

| Column | Description |
| --- | --- |
| `u` | the position $u = Q(S_T)$ |
| `z` | the normal score $z = N^{-1}(u)$ |
| `log_density` | the log of the density at the close, per index point |
| `q_forward` | $Q(F)$, the chance of ending at or below the forward |
| `q_spot` | $Q(S_t)$, the chance of ending at or below the spot |
| `below_forward`, `below_spot` | whether the close ended at or below the forward and the spot |

### Sample flags

| Column | Description |
| --- | --- |
| `has_close` | the close at expiry is known |
| `passes_screen` | the quality screen of the rules is passed |
| `session_excluded` | the trade date is left out |
| `within_horizon` | the expiry lies within `MAX_CALENDAR_DAYS` |
| `in_extended` | the row is in the `extended` sample |
| `in_strict` | the row is in the `strict` sample |

### Loading results

```python
from pathlib import Path
from evaluation import closes, store

rows = store.load_rows(Path("outputs"), "rules_v1", "svi_v2", "SPXW", "2026-11-02", "2026-11-27")
strict = rows[rows["in_strict"]]
spx = closes.load(Path("outputs"), "SPX", "2026-11-02", "2026-11-27")
```

The lognormal rows load under the name `svi_v2_lognormal`. The closes behind `close` and `spot` are stored once per session with the columns `symbol`, `asof_date`, `close`, `close_timestamp` and `source`, the file the close was taken from.

## Block results

Each block of trade dates has one results folder per source, written again on every run.

### Files

| File | Contents |
| --- | --- |
| `_spec.json` | everything the results of the block depend on |
| `coverage.csv` | one line per distance over all rows of the block |
| `measures.csv` | one line per sample, split, distance and measure |
| `bucket_shares.csv` | the share of rows in each of `CHART_BUCKETS` equal buckets of $u$, at the headline distances, on all rows and on non-overlapping rows |
| `baseline_measures.csv` | corrections only: `measures.csv` of the raw density on the corrected rows |
| `against_svi_v2_lognormal.csv` | the fitted density only: its log density at the close minus the lognormal one, on the same rows |
| `against_svi_v2.csv` | corrections only: the log score gain over the raw density |
| `against_svi_v2_beta_v1.csv`, `against_svi_v2_calendar_v1.csv` | regression corrections only: the log density minus that of each correction in `COMPARE_WITH`, on the rows both correct |
| `figures/` | `centre`, `width`, `gap_forward` and the first inside share against distance, and one bucket chart per headline distance, for the strict sample |

### Measures

The `measure` column holds the measures of the [accuracy evaluation](../README.md#accuracy-evaluation), from `centre` to `gap_spot`, and three more.

| Measure | Description |
| --- | --- |
| `second_moment` | the mean of $z^2$, right value 1, with no band |
| `bucket_chi_square` | the chi-square of the counts of non-overlapping $u$ in equal buckets, against equal counts |
| `largest_gap` | the largest distance between the distribution of non-overlapping $u$ and the uniform one |

### Columns of measures.csv

| Column | Description |
| --- | --- |
| `sample` | `strict` or `extended` |
| `split` | `all`, and up to `CLOSED_DAYS_SPLIT_UP_TO` also `no_closed_days` and `closed_days_inside` |
| `distance` | the distance $h$ |
| `measure` | the measure |
| `right_value` | the value of the measure if the densities are right |
| `rows` | the rows of the group |
| `overlap`, `effective_rows` | how much the windows overlap, and the rows over `overlap` |
| `clipped_rows` | the rows whose position lies past the clip |
| `estimate`, `band_low`, `band_high` | the estimate on all rows and its band, widened for overlapping windows |
| `band_degrees` | the degrees of freedom of the band |
| `no_overlap_rows`, `no_overlap_value` | the first set of non-overlapping rows, and the measure on them |
| `range_low`, `range_high`, `inside_range` | the range of the exact test on those rows, and whether the value lies in it |
| `starts`, `lowest`, `mean`, `highest` | the spread of the non-overlapping value over every starting row |
| `buckets` | the buckets of the bucket test |

Two rows at distance $h$ whose trade dates lie $d$ sessions apart share a fraction $\max(0, 1 - d/h)$ of their windows; `overlap` is the mean over the rows of these fractions summed over all rows.

### Columns of the comparison files

| Column | Description |
| --- | --- |
| `sample`, `distance` | as in `measures.csv` |
| `rows`, `rows_left_out` | the rows compared, and the rows left out for a missing log density |
| `overlap`, `effective_rows` | as in `measures.csv` |
| `estimate`, `band_low`, `band_high` | the mean log density difference and its band |
| `no_overlap_rows`, `no_overlap_value` | the non-overlapping rows and their mean difference |
| `test_value`, `range_low`, `range_high`, `inside_range` | the $t$ test on the non-overlapping rows, its range, and whether it lies in it |
| `starts`, `lowest`, `mean`, `highest` | as in `measures.csv` |

### Columns of coverage.csv and bucket_shares.csv

| Column | Description |
| --- | --- |
| `distance`, `rows`, `ok` | in `coverage.csv`: the distance, its rows and its rows with status ok |
| `has_close`, `passes_screen`, `session_excluded`, `within_horizon`, `in_extended`, `in_strict` | in `coverage.csv`: the rows with each flag |
| `median_calendar_days` | in `coverage.csv`: the median calendar days of the distance |
| `sample`, `distance`, `rows` | in `bucket_shares.csv`: the group |
| `row_set` | in `bucket_shares.csv`: `all` or `no_overlap` |
| `bucket`, `share` | in `bucket_shares.csv`: the bucket and its share of the rows |

### Loading results

```python
from pathlib import Path
from evaluation import store

block = store.load_block(Path("outputs"), "rules_v1", "svi_v2", ("2022-01-03", "2026-11-27"))
lines = block["measures"]
centre = lines[(lines["sample"] == "strict") & (lines["split"] == "all") & (lines["measure"] == "centre")]
```

`load_block` returns the spec and the tables of the block in a dict.

## Correction tables

### Curves

One row per fit date and distance of a beta curve correction.

| Column | Description |
| --- | --- |
| `root`, `fit_date`, `distance` | the curve |
| `pool_low`, `pool_high` | the distances that train it |
| `training_rows`, `training_windows` | its training rows, and the whole windows of its distance they span |
| `first_training_asof_date`, `last_training_expiration` | the first trade date and the last expiration of its training rows |
| `status` | `ok`, or why the curve is not fitted |
| `shape_low`, `shape_high` | the shapes $a$ and $b$ |
| `log_likelihood` | the log likelihood of the fit |
| `mean_position` | the mean position under the curve, $a/(a+b)$ |

### State

One row per raw row of a regression correction.

| Column | Description |
| --- | --- |
| `root`, `asof_date`, `expiration`, `sessions_to_expiry` | the keys of the row |
| `log_distance`, `closed`, `skew`, `vol`, `move` | the five variables, not centred |
| `vol_reference_sessions` | the distance of the expiry that sets `vol` |

### Fits

One row per fit date of a regression correction; the columns of a variable appear only when the variable is used.

| Column | Description |
| --- | --- |
| `root`, `fit_date`, `status` | the fit |
| `training_rows`, `training_trade_dates` | its training rows and their trade dates |
| `rows_without_state` | the number of training rows left out for a missing variable |
| `rows_at_floor` | the number of squared residuals raised to the floor |
| `first_training_asof_date`, `last_training_expiration` | as in curves |
| `centre_constant`, `centre_skew`, `centre_vol`, `centre_move` | the shift coefficients $\theta_0$ and $\theta_j$ |
| `width_constant`, `width_log_distance`, `width_closed`, `width_vol`, `width_move` | the intercept $\alpha$ and the slopes $g_j$ of the stretch regression |
| the same names ending in `_error` | the standard errors, widened for overlapping windows |
| the same names ending in `_classic_error` | the classic standard errors |
| `centre_r_squared`, `centre_rmse`, `width_r_squared`, `width_rmse` | the $R^2$ and the root mean squared error of each regression |
| `level` | the level |
| `mean_skew`, `mean_vol`, `mean_move` | the training means of the centred variables |

### Params

One row per raw row of a regression correction.

| Column | Description |
| --- | --- |
| `root`, `asof_date`, `expiration`, `sessions_to_expiry` | the keys of the row |
| `fit_date`, `status`, `training_rows`, `last_training_expiration` | the fit in force |
| `shift`, `stretch` | the shift and the stretch of the row |
| `reason` | why the row is or is not corrected |

### Status

| Status | Meaning |
| --- | --- |
| `ok` | fitted and used |
| `too few rows` | fewer training rows than `MIN_TRAINING_ROWS` |
| `too few windows` | beta curve: training rows spanning fewer windows than `MIN_TRAINING_WINDOWS` |
| `fit did not converge` | beta curve: the likelihood fit does not converge |
| `design not full rank` | regression: a design is not of full column rank |
| `warm-up` | regression: one of the first `WARM_UP_FITS` fits, fitted but not used |

### Reasons

Each run prints its rows by reason, and a regression correction stores the `reason` of every row in params; the first reason that applies is kept.

| Reason | Meaning |
| --- | --- |
| `no position` | no close or no fitted density, so no raw position |
| `no fit date in force` | the trade date lies before the first fit date |
| `distance past the last curve` | beta curve: the distance has no curve |
| a status other than `ok` | the curve or fit in force is not ok |
| `no state` | regression: a variable of the row is missing |
| `corrected` | the row is corrected |

### Loading results

```python
from pathlib import Path
from correction import store

curves = store.load_curves(Path("outputs"), "rules_v1", "svi_v2", "beta_v1", "SPXW", "2026-11-02", "2026-11-02")
fits = store.load_fits(Path("outputs"), "rules_v1", "svi_v2", "state_v1", "SPXW", "2026-11-02", "2026-11-02")
params = store.load_params(Path("outputs"), "rules_v1", "svi_v2", "state_v1", "SPXW", "2026-11-25", "2026-11-25")
block = store.load_block(Path("outputs"), "rules_v1", "svi_v2", "beta_v1", ("2022-01-03", "2026-11-27"))
gain = block["comparison"]       # corrected minus raw log density, by sample and distance
baseline = block["baseline"]     # the raw density, measured on the corrected rows
```

`load_state` and `load_rows` take the same arguments as `load_params`; `load_rows` returns the corrected rows.
