# Accuracy and Correction of Option-Implied Probability Densities

This repository estimates risk-neutral densities of the S&P 500 index from SPXW option quotes, measures how accurately they priced the index at expiry, and fits and scores corrections to them.

## Overview

The question is whether the probabilities implied by S&P 500 index option prices are accurate, and whether they can be corrected. The data are SPXW option quotes at each session's close and SPX index closes, pulled from ThetaData through its official `thetadata` library.

One risk-neutral density is fitted per expiry and trade date, and the index close at expiry is placed inside it. Accuracy is measured by distance to expiry over many trade dates, and corrections fitted on past outcomes only are scored against the raw density on the same rows. The results are Parquet tables, CSV files, figures and two notebooks.

## Methodology

### Density estimation

Each expiry is built from the option quotes at the session close, using a quote when it has a bid and an ask and its bid is at least `MIN_BID`. Its ask must also be above its bid, and the quote at most `MAX_QUOTE_AGE_SECONDS` old. Each out-of-the-money quote that passes is converted to the total variance at which the Black price matches its bid, mid and ask.

The discount factor and the forward follow from put-call parity. The parity line is fitted by least squares on the strikes where the call and the put both pass, with each pair weighted by one over its squared spread:

$$C - P = D (F - K)$$

where
- $K$: the strike
- $C$: the call mid price at strike $K$
- $P$: the put mid price at strike $K$
- $D$: the discount factor
- $F$: the forward

The discount factor is minus the slope of the fitted line. The forward is the median of $K + (C - P)/D$ over the `FORWARD_PAIRS` pairs with the smallest $|C - P|$.

A raw SVI curve is fitted to the mid total variances, with a penalty wherever the density would be negative:

$$w(k) = a + b \left( \rho (k - m) + \sqrt{(k - m)^2 + s^2} \right)$$

where
- $k$: the log-moneyness, $k = \ln(K/F)$
- $w(k)$: the total implied variance at $k$
- $w'$: the first derivative of $w$ in $k$
- $w''$: the second derivative of $w$ in $k$

The five parameters $a$, $b$, $\rho$, $m$ and $s$ are stored as `a`, `b`, `rho`, `m` and `s`.

The distribution follows from the curve in closed form:

$$Q(K) = N(-d_2) + \varphi(d_2) \frac{w'(k)}{2 \sqrt{w(k)}}$$

where
- $Q(K)$: the probability that the index ends at or below $K$
- $N$: the standard normal distribution
- $\varphi$: the standard normal density
- $d_2 = -k/\sqrt{w} - \sqrt{w}/2$

The density follows in the same way:

$$q(K) = \frac{g(k)}{K \sqrt{2 \pi w(k)}} \exp\left( -\frac{d_2^2}{2} \right)$$

Here $q(K)$ is the density per index point.

The function $g(k)$ in its numerator is:

$$g(k) = \left( 1 - \frac{k w'(k)}{2 w(k)} \right)^2 - \frac{w'(k)^2}{4} \left( \frac{1}{w(k)} + \frac{1}{4} \right) + \frac{w''(k)}{2}$$

Here $g(k)$ is the butterfly function, and the density is non-negative where $g(k) \ge 0$.

An expiry is `valid` when, on a fine grid of strikes, the lowest $g(k)$ is not below zero, $\int q(K) dK = 1$ and $\int K q(K) dK = F$, each within a small tolerance.

### Accuracy evaluation

A row is one expiry seen on one trade date, at distance $h$, the number of trading sessions to expiry. Its position is $u = Q(S_T)$, with $S_T$ the index close on the expiration date. Its normal score is $z = N^{-1}(u)$, with $u$ kept at least `POSITION_CLIP` away from 0 and 1. If the densities are right, $u$ is uniform on $(0, 1)$ and $z$ is standard normal, which sets the right value of each measure:

| Measure | Definition | Right value |
| --- | --- | --- |
| `centre` | mean of $z$ | 0 |
| `width` | variance of $z$ | 1 |
| `share_low_05`, `share_low_10` | share of rows with $u$ below the tail size, one per entry of `TAIL_SIZES` | the tail size |
| `share_high_05`, `share_high_10` | share of rows with $u$ above one minus the tail size | the tail size |
| `share_inside_90`, `share_inside_80` | share of rows with $u$ between those two levels | one minus twice the tail size |
| `gap_forward` | share of closes at or below the forward, minus the mean priced probability of that | 0 |
| `gap_spot` | the same at the spot | 0 |

Both gaps are computed as:

$$\text{gap} = \frac{1}{n} \sum_{i=1}^{n} \left( \mathbf{1}(S_{T,i} \le L_i) - Q_i(L_i) \right)$$

where
- $n$: the number of rows
- $Q_i$: the distribution of row $i$
- $\mathbf{1}(\cdot)$: one when its condition holds and zero otherwise
- $L_i$: the forward $F_i$ for `gap_forward`, and the spot $S_{t,i}$ for `gap_spot`

The spot $S_{t,i}$ is the index close on the trade date.

A row is in the `extended` sample when its fit is ok and its close is known. It must also pass the quality screen of the rules, its expiry must lie within `MAX_CALENDAR_DAYS`, and its trade date must not be left out. The `strict` sample also requires a `valid` density. Every measure is also computed for a lognormal benchmark with mean $F$ and total variance $w_0 = w(0)$, the at-the-money total variance of the row.

Rows at one distance a few sessions apart share most of their window to expiry. Every band is therefore computed on the effective number of rows, the row count over the mean overlap. The exact tests use only rows whose windows do not overlap.

### Corrections

A correction maps each raw position $u$ through a curve on $(0, 1)$, which reweights the raw density:

$$p(K) = q(K) c\left( Q(K) \right)$$

where
- $p(K)$: the corrected density
- $c$: the density of the curve, with the parameters in force for the row

The corrected position $u'$ is the distribution of the curve at $u$.

Fitting walks forward: every fit uses only rows whose expiry closed before its fit date. When `REFIT` is `"monthly"`, fits are made on the first session of each month. Each trade date uses the latest fit on or before it, and a fit without enough history corrects nothing.

Raw and corrected densities are scored on the same rows, the raw one on exactly the rows the correction corrects. They are compared at the close by the log score gain:

$$\text{gain} = \frac{1}{n} \sum_{i=1}^{n} \left( \ln p_i(S_{T,i}) - \ln q_i(S_{T,i}) \right)$$

where
- $p_i$: the corrected density of row $i$
- $q_i$: the raw density of row $i$

The gain is the mean of $\ln c(u_i)$. It lies above 0 when the correction put more density where the closes landed.

The beta curve has one pair of shapes per fit date and distance. They are fitted by maximum likelihood to the raw positions of the training rows at that distance. The density of the curve is:

$$c(u) = \frac{u^{a-1} (1-u)^{b-1}}{B(a, b)}$$

where
- $a$: the first shape, stored as `shape_low`
- $b$: the second shape, stored as `shape_high`
- $B$: the beta function

The corrected position is $u' = I_u(a, b)$, the regularized incomplete beta function, so $a = b = 1$ leaves the density unchanged.

The regression models $z = \text{shift} + \text{stretch} \cdot \text{shock}$, with a standard normal shock. It moves $u$ to $u' = N\left( (z - \text{shift}) / \text{stretch} \right)$. It is fitted once per fit date over all distances by least squares, after `WARM_UP_FITS` warm-up fits that correct nothing. The shift is the fitted part of a regression of $z$:

$$z_i = \sqrt{h_i / Y} \left( \theta_0 + \sum_j \theta_j \tilde{x}_{ij} \right) + e_i$$

where
- $h_i$: the distance of row $i$
- $Y$: `SESSIONS_PER_YEAR`
- $\tilde{x}_{ij}$: the centre variables of row $i$
- $\theta_0$: the constant coefficient
- $\theta_j$: the coefficient of centre variable $j$
- $e_i$: the residual of row $i$

The variables `skew`, `vol` and `move` are measured from their training mean.

The stretch comes from the residuals of that regression:

$$\text{stretch}_i^2 = \text{level} \cdot \exp\left( \sum_j g_j x_{ij} \right)$$

where
- $x_{ij}$: the width variables of row $i$, measured the same way
- $g_j$: the slope of width variable $j$

The slopes come from the regression of $\ln \max(e_i^2, \text{floor})$ on the width variables, with intercept $\alpha$ and the floor a small constant.

The level takes the place of $\alpha$:

$$\text{level} = \frac{1}{n} \sum_{i=1}^{n} e_i^2 \exp\left( -\sum_j g_j x_{ij} \right)$$

Here the level is set so that $e_i^2 / \text{stretch}_i^2$ averages to one over the training rows.

The five variables are:

| Variable | Definition |
| --- | --- |
| `log_distance` | $\ln h_i$ |
| `closed` | $\ln(c_i / h_i)$, with $c_i$ the calendar days to expiry |
| `skew` | the tilt of the smile at the forward, defined below |
| `vol` | $\ln \sqrt{w_0^{\ast} / h^{\ast}}$, with $w_0^{\ast}$ and $h^{\ast}$ the at-the-money total variance and the distance of the screened expiry nearest `VOL_REFERENCE_DISTANCE` sessions on the trade date |
| `move` | the index return over the last `MOVE_SESSIONS` sessions in units of its volatility, defined below |

The skew is defined as:

$$\text{skew} = \frac{Q(F) - N\left( \sqrt{w_0} / 2 \right)}{\varphi\left( \sqrt{w_0} / 2 \right)}$$

Here the skew is $w'(0) / (2 \sqrt{w_0})$ for the fitted density.

The move is defined as:

$$\text{move} = \frac{\ln(S_t / S_{t-M})}{\sqrt{M} \exp(\text{vol}_{t-M})}$$

where
- $M$: `MOVE_SESSIONS`
- $S_{t-M}$: the index close $M$ sessions before the trade date
- $\text{vol}_{t-M}$: the `vol` of that session

The two versions use these variables:

| Version | Shift variables | Stretch variables |
| --- | --- | --- |
| `calendar_v1` | none | `log_distance`, `closed` |
| `state_v1` | `skew`, `vol`, `move` | `log_distance`, `closed`, `vol`, `move` |

## Pipeline

| Step | Package | Script | Reads | Writes |
| --- | --- | --- | --- | --- |
| Data pull | `datapull/` | `scripts/pull_data.py` | ThetaData | `data/` |
| Density estimation | `rnd/` | `scripts/run_rnd.py` | option quotes in `data/` | `outputs/rnd/` |
| Accuracy evaluation | `evaluation/` | `scripts/run_evaluation.py` | densities, and index closes in `data/` | `outputs/closes/`, `outputs/evaluation/` |
| Beta curve correction | `correction/` | `scripts/run_correction.py` | row tables and block results of the accuracy evaluation | `outputs/evaluation/` |
| Regression correction | `correction/` | `scripts/run_state_correction.py` | the same, and the rows of the corrections it compares with | `outputs/evaluation/` |
| Regression tables | `correction/` | `scripts/show_regression.py` | fits and state of a regression correction | nothing; it prints |
| Correction figures | `correction/` | `scripts/plot_correction.py` | densities, curves and corrected rows | `outputs/evaluation/` |

## Repository structure

```
datapull/          data pull: ThetaData client, pull entries, trading calendar, storage
rnd/               density estimation, and the tables and figures of rnd.ipynb
evaluation/        accuracy evaluation: closes, row tables, measures, block results
correction/        corrections and their scoring, and the tables and figures of evaluation.ipynb
scripts/           one entry point per step of the pipeline, each opening with its settings
docs/              configuration and data reference
rnd.ipynb          the stored densities
evaluation.ipynb   the accuracy of the raw density and of the corrections
requirements.txt   pinned packages
```

## Installation

The code runs on Python 3.14 in a virtual environment at the repository root. The third command adds the Jupyter kernel that the notebooks need, which `requirements.txt` does not install:

```
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/pip install ipykernel==7.4.0
```

A `.env` file at the repository root holds one key per ThetaData subscription, for options and for indices. The options key serves every `option_` method and the index key every `index_` method. The file is git-ignored and never committed, and no Theta Terminal is needed.

```
THETADATA_OPTIONS_API_KEY=<options key>
THETADATA_INDEX_API_KEY=<index key>
```

## Usage

The scripts run from the repository root in this order, each configured by the settings at its top, as given in the [configuration](docs/configuration.md):

```
venv/bin/python scripts/pull_data.py
venv/bin/python scripts/run_rnd.py
venv/bin/python scripts/run_evaluation.py
venv/bin/python scripts/run_correction.py
venv/bin/python scripts/run_state_correction.py
venv/bin/python scripts/show_regression.py
venv/bin/python scripts/plot_correction.py
```

The later steps need the pull entries `quote`, `greeks_eod` and `eod` switched on in `PULLS`. `scripts/run_state_correction.py` runs twice, first for `calendar_v1` and then for `state_v1`, which compares with it. The measures of one block of the accuracy evaluation, for example, load as follows:

```python
from pathlib import Path
from evaluation import store

block = store.load_block(Path("outputs"), "rules_v1", "svi_v2", ("2022-01-03", "2026-11-27"))
measures = block["measures"]
```

## Outputs

The scripts build two git-ignored folders. The [data reference](docs/data_reference.md) gives the folder structure, the columns, and the status and reason values of every stored table.

| Folder | Contents |
| --- | --- |
| `data/` | raw vendor data, one Parquet file per symbol, pull and session, and `data/manifest.csv` |
| `outputs/rnd/` | densities: one slices file and one points file per session |
| `outputs/rnd_trials/` | figures of trial runs |
| `outputs/closes/` | one index close per session |
| `outputs/evaluation/` | row tables, block results and corrections, by rules name |

## Notebooks

Both notebooks run from the repository root on the venv kernel and only read stored results. `rnd.ipynb` reads the densities and the row table of the accuracy evaluation, so both must have been run:

- how the densities are built: quote screen, put-call parity, total variance, SVI fit, closed-form density and checks;
- the stored history by calendar year and by fit status;
- over time, the at-the-money vol and the 5%, 50% and 95% points of the expiry nearest one distance;
- one expiry in detail: its stored numbers, its smile against the quotes and its density;
- one trade date at the core distances: quantiles, chances below the forward and the spot, and the densities against the index level and the return;
- every expiry of that trade date: the fitted smiles and the quality of each fit;
- probabilities read off one density: moves of a given size and the chance of ending below the forward.

`evaluation.ipynb` reads the block results of the accuracy evaluation and of the three corrections, so all four must have been run:

- the rows of the sample at each core distance, over the full history and over a later comparison window;
- how accuracy is measured: the measures and their right values;
- the raw density over the full history: estimates with bands, the measures against distance, and where the closes landed;
- every distance from 1 to 10: the raw density, the corrections side by side, and the split by closed days;
- the beta curve: method and settings, fitted shapes, raw against corrected on the same rows, and where the closes landed;
- the calendar regression: method and settings, regression tables, coefficient paths, raw against corrected, and where the closes landed;
- the state regression: the same, with its variables;
- all corrections side by side: measures, log score gains, a scoreboard, and where the closes landed in both windows;
- one density at one distance, raw and under each correction, with its numbers.

## Documentation

- [Configuration](docs/configuration.md): the settings of every script, what each run saves, what it prints and how it resumes.
- [Data reference](docs/data_reference.md): the folder structure, columns, status and reason values of every stored table, and how each is loaded.

## Conventions

- Stored data is read through the load functions of each package, never by building file paths.
- Every run checks its inputs before anything is fetched, fitted or written, and names each problem.
- Every run saves its settings as `_spec.json` beside what it writes. A run under the same name with other settings stops, so a changed setting or method constant needs a new name, in lowercase letters, digits and underscores.
- Raw files and densities are written once and replaced only with `OVERWRITE`, and closes are never rewritten. The tables of the accuracy evaluation and the corrections are written again on every run.
- Sessions, day counts, settlement times and times to expiry come from `datapull/trading_calendar.py`, and distances are counted in trading sessions.
- Timestamps are timezone aware, America/New_York.
