# Configuration

Each script opens with a block of settings in capitals, set before the script is run. This page gives, for each script, its purpose, its command, its settings, the settings saved with each run, and what a run prints and how it resumes. Every script runs from the repository root.

## Contents

- [Data pull](#data-pull)
- [Density estimation](#density-estimation)
- [Accuracy evaluation](#accuracy-evaluation)
- [Beta curve correction](#beta-curve-correction)
- [Regression correction](#regression-correction)
- [Regression tables](#regression-tables)
- [Correction figures](#correction-figures)

## Data pull

Pulls option and index data from ThetaData into `data/`: each task is one pull entry, one symbol and one session, with one call to the `thetadata` library and, unless the result is empty, one Parquet file.

```
venv/bin/python scripts/pull_data.py
```

The pull runs after 17:15 ET, when ThetaData has built its end-of-day reports. On a Mac, `caffeinate -i venv/bin/python scripts/pull_data.py` keeps a long run from being stopped by sleep.

| `MODE` | Sessions | Purpose |
| --- | --- | --- |
| `"current"` | the latest completed session | the close of each day, in a daily run |
| `"history"` | every session from `START` to `END` | a fixed range |
| `"update"` | every session from `START` to the latest completed session | catching up after a break, gaps included |

| Setting | Description |
| --- | --- |
| `MODE` | Which sessions: `"current"`, `"history"` or `"update"`, as above. |
| `START` | First session, `"YYYY-MM-DD"`; read in history and update mode. |
| `END` | Last session, `"YYYY-MM-DD"`; read in history mode only. |
| `OPTION_ROOTS` | Option roots the option entries pull: `SPXW` settles PM (at the close), `SPX` AM (at the open). |
| `INDEX_SYMBOLS` | Index symbols the `eod` entry pulls. |
| `MAX_DTE` | Longest option expiry kept, in calendar days; changing it means new pull names. |
| `PULLS` | One entry per pull, with the keys below. |
| `OVERWRITE` | `True` pulls again even if the file exists. |
| `RETRY_EMPTY` | `True` tries again past sessions that came back empty. |
| `WORKERS` | Tasks pulled at once, from 1 to 8; it changes nothing that is stored. |
| `DATA_DIR` | Where data is stored: `data/`. |

Each entry of `PULLS` has exactly these keys:

| Key | Description |
| --- | --- |
| `on` | `True` or `False`; an entry that is off is still checked but pulls nothing. |
| `name` | The folder name: lowercase letters, digits and underscores. |
| `method` | A `ThetaClient` method; it must start with `option_` or `index_`. |
| `symbols` | The roots or index symbols to pull. |
| `args` | Fixed arguments of the method; the pull fills `symbol` and the dates itself. |

- Time arguments (`time_of_day`, `start_time`, `end_time`) are written as `"close"`, `"open"` or `"HH:MM"` and resolved for each session from the trading calendar, so early closes are followed. An entry sets every one its method takes, and `start_time` may not come after `end_time`.
- Option entries set `max_dte`.
- Every check runs before the first call, so a bad entry stops the run with nothing fetched.

The first run of a pull saves its method and args as `_spec.json` in its folder, and a later run with other settings for that folder stops; a changed setting therefore needs a new pull name. The `on` flag is not saved.

- The run prints a first line (mode, sessions, task count, pulls that are off, workers), one line per task it pulls, and a summary: ok, empty, error, skipped as stored, skipped as empty before, the first and last session, and the wall time. The inventory of `data/` follows.
- With `WORKERS` above 1, task lines print as tasks finish, so they can come out of run order.
- Ctrl+C then starts no new task, waits for the running ones and records each, so every file written has its manifest row. A second Ctrl+C quits without recording them: their files are still written, with no manifest row.
- With `WORKERS` 1, Ctrl+C ends the run at once, and the task it interrupts gets no manifest row.
- A wrong key, a missing subscription or a lost connection ends the run after its summary; starting it again resumes.
- Files are written once, under a temporary name that is renamed when complete. A stored file is skipped, so a stopped run resumes when it is started again.
- Errors are always tried again. An empty result pulled on the session's own day is tried again by later runs, since the vendor may not have published yet.
- An empty result pulled on a later day is final and is skipped as "empty before", unless `RETRY_EMPTY` is True. The latest completed session is always tried again.

## Density estimation

Fits one risk-neutral density per expiry of each stored session into `outputs/rnd/`.

```
venv/bin/python scripts/run_rnd.py
```

| Setting | Description |
| --- | --- |
| `RUN_NAME` | The results folder under `outputs/rnd/`: lowercase letters, digits and underscores. |
| `ROOTS` | Option roots to fit, such as `["SPXW"]`. |
| `START` | First session to fit. |
| `END` | Last session to fit; a session with no quote file is named and skipped. |
| `EXPIRATIONS` | `"*"` for a store run, or a list of `"YYYY-MM-DD"` for a trial. |
| `FIGURES` | `True` draws one figure per fitted expiry. |
| `MIN_BID` | Quotes with a lower bid are not used, in index points. |
| `MAX_QUOTE_AGE_SECONDS` | Quotes older than this at the snapshot are not used. |
| `FORWARD_PAIRS` | The put-call pairs nearest the money that set the forward. |
| `MIN_POINTS_PER_SIDE` | The fewest used puts and the fewest used calls an expiry needs to be fitted. |
| `SMILE` | The curve: `"svi"`, raw SVI. |
| `FIT_OBJECTIVE` | `"vol"` fits implied vols; `"price"` fits normalized prices and does not converge on many expiries yet. |
| `BUTTERFLY_PENALTY` | The weight of the penalty on negative density. |
| `OVERWRITE` | `True` fits stored sessions again and replaces their files. |
| `DATA_DIR` | Where quotes are read: `data/`. |
| `OUTPUT_DIR` | Where results are written: `outputs/`. |

| `EXPIRATIONS` | Fits | Writes |
| --- | --- | --- |
| `"*"` | every expiry of every session | slices and points under `outputs/rnd/` |
| `["2026-12-18", ...]` | only the listed expirations, each of which must be in every session of the range | nothing to the store; it prints a table per session |

The seven method settings, `MIN_BID` to `BUTTERFLY_PENALTY`, are saved with the run; changing one means a new `RUN_NAME`. A run under the same `RUN_NAME` with other settings stops before any fit.

- The run prints a first line: run name, store run or trial, roots, first and last session, number of sessions.
- It prints one line per root and session it fits: expiries, how many are ok and valid, out-of-the-money quotes by status, seconds.
- It prints a line for a session whose quote file has quotes with no bid or ask, which are marked `no quote`, and one line naming each root and session with no quote file.
- It ends with a summary: root sessions fitted, skipped as stored and with no quote file, the totals of expiries, ok and valid, and seconds. A store run ends with the inventory of its run folder.
- A store run skips the sessions already stored under `RUN_NAME` unless `OVERWRITE` is True, so a stopped run resumes when it is started again.
- Points are written first and slices last, so a slices file means the session is stored in full; a points file left without its slices file by a stopped run is replaced, with a printed line.
- Figures are drawn only for sessions fitted in that run; for a session already stored, a trial or `OVERWRITE` draws them. A figure shows the smile against the quotes on the left and the density on the right.

## Accuracy evaluation

Stores one index close per session, places each expiry's close inside its density in a row table for the fitted and the lognormal density, and scores each block of trade dates.

```
venv/bin/python scripts/run_evaluation.py
```

| Setting | Description |
| --- | --- |
| `RULES_NAME` | The name of the sample rules; results go under `outputs/evaluation/`, in a folder of this name. |
| `SOURCE_RUN` | The density run to score, a `RUN_NAME` of the density estimation. |
| `ROOT` | The option root; PM-settled roots only, such as `"SPXW"`. |
| `INDEX_SYMBOL` | The index whose closes are the outcomes, `"SPX"`. |
| `HISTORY_START` | First trade date loaded. |
| `HISTORY_END` | Last trade date loaded; a later end needs no new names. |
| `BLOCKS` | Pairs of first and last trade date; each block is scored on its own. |
| `MAX_PARITY_RMSE_OVER_FORWARD` | Screen: the largest put-call parity misfit, as a share of the forward. |
| `MAX_RMS_VOL_ERROR_PCT` | Screen: the largest rms fit error, in vol points. |
| `MAX_ABS_VARIANCE_GAP_PCT` | Screen: the largest variance gap, in percent. |
| `MIN_DISCOUNT` | Screen: the smallest discount factor. |
| `MIN_SHARE_OK_PER_SESSION` | A trade date whose share of fitted expiries is lower is left out. |
| `EXCLUDED_SESSIONS` | Trade dates left out by hand. |
| `MAX_CALENDAR_DAYS` | The longest expiry scored, in calendar days. |
| `POSITION_CLIP` | How far the position is kept from 0 and 1 before its normal score is taken. |
| `HEADLINE_DISTANCES` | Distances, in trading days, shown in the printed tables and the bucket charts. |
| `TAIL_SIZES` | Tail sizes of the share measures, whole percents. |
| `CONFIDENCE_LEVEL` | The level of every band and range. |
| `CLOSED_DAYS_SPLIT_UP_TO` | The largest distance split by whether closed days fall in its window. |
| `MIN_EXPECTED_PER_BUCKET` | The fewest expected rows per bucket in the bucket test. |
| `MAX_BUCKETS` | The most buckets in the bucket test, an even number. |
| `CHART_BUCKETS` | Buckets in the bucket charts. |
| `RELIABLE_CALENDAR_DAYS` | The figures mark the first distance whose median calendar days lie above it. |
| `DATA_DIR` | Where the closes are read: `data/`. |
| `OUTPUT_DIR` | Where densities are read and results written: `outputs/`. |
| `FIGURES` | `True` draws the figures of each block. |

The rules, `MAX_PARITY_RMSE_OVER_FORWARD` to `POSITION_CLIP`, are saved with the rows; changing one means a new `RULES_NAME`. The measure settings, `HEADLINE_DISTANCES` to `RELIABLE_CALENDAR_DAYS`, are saved with each block's results, which every run replaces.

- The run prints a first line (rules name, density run, root, index, sessions) and a line on the closes: sessions, already stored, added from the option file, added from the index file, and without a close.
- It then prints one line per density with the sessions and rows written, the counts of each sample flag, and the trade dates left out.
- For each block and density it prints the block folder and a table of the strict sample at the headline distances: rows, effective and non-overlapping rows, and `centre`, `width` and the first inside share with their bands.
- It ends with the wall time and the inventories of the closes and of both row tables.
- A close is stored once and never rewritten, so a later run adds only the missing closes. Row tables and block results are written again on every run.
- A block is written into a temporary folder that replaces the block folder when complete; a folder left by a stopped run is removed by the next run, with a printed line.

## Beta curve correction

Fits one beta curve per fit date and distance, corrects the raw rows with the curve in force on each, and scores the corrected rows block by block against the raw density on the same rows.

```
venv/bin/python scripts/run_correction.py
```

| Setting | Description |
| --- | --- |
| `RULES_NAME` | The rules of the accuracy evaluation whose rows the correction reads. |
| `SOURCE_RUN` | The density run whose fitted rows train the curves. |
| `ROOT` | The option root. |
| `HISTORY_START` | First trade date loaded. |
| `HISTORY_END` | Last trade date loaded. |
| `CORRECTION_NAME` | The correction's name; it writes to the folder named by `SOURCE_RUN`, an underscore and this name. |
| `METHOD` | The curve: `"beta"`. |
| `TRAINING_SAMPLE` | The rows that train the curves: `"strict"` or `"extended"`. |
| `REFIT` | `"monthly"` fits on the first session of each month; `"once"` fits on `FIRST_FIT_DATE` only. |
| `FIRST_FIT_DATE` | The first fit date; with `"once"`, the only one. |
| `MAX_DISTANCE` | The largest distance with a curve, in trading days. |
| `POOL_FROM_DISTANCE` | Past this distance, nearby distances train the curve too. |
| `POOL_SHARE` | The share of the distance pooled on each side, a whole percent. |
| `MIN_TRAINING_WINDOWS` | The fewest whole windows of the distance the training rows must span. |
| `MIN_TRAINING_ROWS` | The fewest training rows a curve needs. |
| `BLOCKS` | Blocks to score; each must already be scored for the raw density by `scripts/run_evaluation.py`. |
| `FIGURES` | `True` draws the figures of each block. |
| `OUTPUT_DIR` | Where everything is read and written: `outputs/`. |

`HISTORY_START` and everything from `CORRECTION_NAME` to `MIN_TRAINING_ROWS` are saved with the curves and the corrected rows; changing one means a new `CORRECTION_NAME`. A later `HISTORY_END` only adds fit dates.

- The run prints a first line (correction, method, rules, raw source, root, sessions), the fit dates, the rows of the training sample with those whose position lies past the clip, the curves fitted and the files written, the curves by status, and the first fit date with status ok at a few distances.
- It then prints the corrected rows written, the rows by reason, and the corrected sample flags against the raw ones.
- For each block it prints the block folder and a table of the strict sample at the headline distances: rows, and `centre`, `width` and `gap_forward` of the baseline and of the corrected rows, with the log score gain and its band.
- It ends with the wall time and the inventory of the correction folder.
- Curves, corrected rows and block results are written again on every run, each block through a temporary folder as in the accuracy evaluation. Before any row is written, a check stops the run if a corrected row would use a fit dated after its trade date or trained on an expiry on or after it.

## Regression correction

Builds the state of every raw row, fits the regression once per fit date over all distances, corrects the raw rows, and scores them block by block against the raw density and against other stored corrections.

```
venv/bin/python scripts/run_state_correction.py
```

As set, the script runs `state_v1`. For `calendar_v1`, the settings are `CORRECTION_NAME = "calendar_v1"`, `CENTRE_VARIABLES = []`, `WIDTH_VARIABLES = ["log_distance", "closed"]` and `COMPARE_WITH = ["beta_v1"]`; `calendar_v1` runs first, since `state_v1` compares with it.

| Setting | Description |
| --- | --- |
| `RULES_NAME` | The rules of the accuracy evaluation whose rows the correction reads. |
| `SOURCE_RUN` | The density run whose fitted rows train the fits. |
| `ROOT` | The option root. |
| `HISTORY_START` | First trade date loaded. |
| `HISTORY_END` | Last trade date loaded. |
| `CORRECTION_NAME` | The correction's name; it writes to the folder named by `SOURCE_RUN`, an underscore and this name. |
| `CENTRE_VARIABLES` | The variables of the shift; the constant is always in. |
| `WIDTH_VARIABLES` | The variables of the stretch; the level is always in. |
| `TRAINING_SAMPLE` | The rows that train the fits: `"strict"` or `"extended"`. |
| `REFIT` | `"monthly"` fits on the first session of each month; `"once"` fits on `FIRST_FIT_DATE` only. |
| `FIRST_FIT_DATE` | The first fit date; with `"once"`, the only one. |
| `WARM_UP_FITS` | The number of first fit dates that are fitted but not used. |
| `MIN_TRAINING_ROWS` | The fewest training rows a fit needs. |
| `VOL_REFERENCE_DISTANCE` | The distance, in trading days, of the expiry that sets `vol`. |
| `MOVE_SESSIONS` | The sessions over which `move` is taken. |
| `SESSIONS_PER_YEAR` | The unit of the centre coefficients: they are per year of this many sessions. |
| `BLOCKS` | Blocks to score; each must already be scored for the raw density by `scripts/run_evaluation.py`. |
| `COMPARE_WITH` | Stored corrections to compare with, on the rows both correct. |
| `FIGURES` | `True` draws the figures of each block. |
| `OUTPUT_DIR` | Where everything is read and written: `outputs/`. |

`HISTORY_START` and everything from `CORRECTION_NAME` to `SESSIONS_PER_YEAR` are saved with the state, the fits, the row parameters and the corrected rows; changing one means a new `CORRECTION_NAME`. A later `HISTORY_END` only adds fit dates.

- The run prints a first line, the state rows written, the training rows with a missing variable, the fit dates with both variable lists, the fits by status, the first fit date with status ok, and the coefficients of the first ok and of the last fit.
- It then prints the row parameters and corrected rows written, the rows by reason, the corrected sample flags, and the spread of shift and stretch over the corrected rows.
- For each block it prints the block folder and a table as in the beta curve correction, with one more log score gain column per correction in `COMPARE_WITH`.
- It ends with the wall time and the inventory of the correction folder.
- State, fits, row parameters, corrected rows and block results are written again on every run, behind the same look-ahead check as the beta curve correction.

## Regression tables

Prints the shift regression (`centre`) and the stretch regression (`width`) of one stored fit of a regression correction, and writes nothing.

```
venv/bin/python scripts/show_regression.py
```

| Setting | Description |
| --- | --- |
| `RULES_NAME` | The rules of the accuracy evaluation. |
| `SOURCE_RUN` | The density run. |
| `ROOT` | The option root. |
| `CORRECTION_NAME` | The regression correction to show. |
| `FIT_DATE` | `"latest"`, or a fit date as `"YYYY-MM-DD"`. |
| `STEPS` | Which regressions: `"centre"` for the shift, `"width"` for the stretch. |
| `CONFIDENCE_LEVEL` | The level of the intervals. |
| `TRIAL` | `True` refits in memory with the two lists below. |
| `CENTRE_VARIABLES` | The centre variables of a trial. |
| `WIDTH_VARIABLES` | The width variables of a trial. |
| `OUTPUT_DIR` | Where the fits are read: `outputs/`. |

Nothing is saved. Each regression prints a header line with its rows and trade dates, and its $R^2$, adjusted $R^2$ and root mean squared error.

Each coefficient follows with its standard error widened for overlapping windows, its test statistic, $p$-value and interval, and its classic standard error. With `TRIAL` True the script refits in memory as of `FIT_DATE` with other variable lists.

## Correction figures

Draws, for each chosen (trade date, expiration) pair, the curve in force and the raw against the corrected density, after checking the rebuilt values against the stored rows. It reads a beta curve correction and changes nothing stored.

```
venv/bin/python scripts/plot_correction.py
```

| Setting | Description |
| --- | --- |
| `RULES_NAME` | The rules of the accuracy evaluation. |
| `SOURCE_RUN` | The density run the correction starts from. |
| `CORRECTION_NAME` | The beta curve correction to draw. |
| `ROOT` | The option root. |
| `EXPIRIES` | The (trade date, expiration) pairs to draw. |
| `OUTPUT_DIR` | Where everything is read and the figures written: `outputs/`. |

Nothing is saved with the run. It prints a first line and one line per figure with the median, the 5% and 95% points and the chance below the forward of the raw and the corrected density, and what was checked. Each figure is written in place, so a later run replaces it.
