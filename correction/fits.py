"""One pooled fit of the normal state correction per fit date, trained only on expiries that closed before it."""
import datetime
import numbers
import re

import numpy as np
import pandas as pd

from correction import apply, state, training
from correction.curves import TOO_FEW_ROWS
from correction.normal import fit as normal_fit
from datapull import trading_calendar
from evaluation.measures import SAMPLES
from evaluation.sample import DATE_PATTERN
from rnd.pipeline import OK

SETTING_KEYS = (
    "centre_variables", "width_variables", "training_sample", "refit", "first_fit_date", "warm_up_fits",
    "min_training_rows", "vol_reference_distance", "move_sessions", "sessions_per_year",
)
LIST_SETTINGS = ("centre_variables", "width_variables")
COUNT_SETTINGS = ("min_training_rows", "vol_reference_distance", "move_sessions", "sessions_per_year")
NOT_FULL_RANK = "design not full rank"
WARM_UP = "warm-up"
# statuses whose fitted columns are kept
FITTED_STATUSES = (OK, WARM_UP)
LEAD_COLUMNS = [
    "root", "fit_date", "status", "training_rows", "training_trade_dates", "rows_without_state", "rows_at_floor",
    "first_training_asof_date", "last_training_expiration",
]
COUNT_COLUMNS = ["training_rows", "training_trade_dates", "rows_without_state"]
ROW_COLUMNS = ["root", "asof_date", "expiration", "asof_session_index", "sessions_to_expiry", "z"]
# the row parameters table: the row's keys, the fit in force, the curve's parameters and why the row is corrected or not
IN_FORCE_COLUMNS = ["fit_date", "status", "training_rows", "last_training_expiration"]
PARAMETER_COLUMNS = [*state.KEY_COLUMNS, *IN_FORCE_COLUMNS, "shift", "stretch", "reason"]
NO_STATE = "no state"


def _is_int(value, smallest: int) -> bool:
    """True for an int of at least smallest; bools are refused."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= smallest


def variable_list_problems(key: str, value) -> list:
    """Problems with a variable list: not a list, a name outside state.VARIABLES, a repeat."""
    if not isinstance(value, list):
        return [f"{key} must be a list of names from {list(state.VARIABLES)}, got {value!r}"]
    problems = [f"{key}: {name!r} is not one of {list(state.VARIABLES)}" for name in value if name not in state.VARIABLES]
    repeated = sorted({repr(name) for name in value if value.count(name) > 1})
    if repeated:
        problems.append(f"{key} names {', '.join(repeated)} more than once")
    return problems


def _first_fit_date_problems(value) -> list:
    """Problems with first_fit_date: not YYYY-MM-DD text, outside the loaded calendar, or not an NYSE session."""
    if not isinstance(value, str) or not re.fullmatch(DATE_PATTERN, value):
        return [f"first_fit_date must be 'YYYY-MM-DD' text, got {value!r}"]
    try:
        is_session = trading_calendar.session_on(value) is not None
    except ValueError as error:
        return [f"first_fit_date {value!r}: {error}"]
    return [] if is_session else [f"first_fit_date {value} is not an NYSE session"]


def validate_settings(settings) -> None:
    """Raise one ValueError listing every problem with the state correction settings."""
    if not isinstance(settings, dict):
        kind = type(settings).__name__
        raise ValueError(f"state correction settings must be a dict with keys {list(SETTING_KEYS)}, got {kind}")
    problems = []
    missing = [key for key in SETTING_KEYS if key not in settings]
    unknown = [key for key in settings if key not in SETTING_KEYS]
    if missing:
        problems.append(f"missing keys {missing}")
    if unknown:
        problems.append(f"unknown keys {unknown}")
    lists_ok = True
    for key in LIST_SETTINGS:
        if key in settings:
            list_problems = variable_list_problems(key, settings[key])
            problems += list_problems
            lists_ok = lists_ok and not list_problems
    if "training_sample" in settings and settings["training_sample"] not in SAMPLES:
        problems.append(f"training_sample must be one of {list(SAMPLES)}, got {settings['training_sample']!r}")
    if "refit" in settings and settings["refit"] not in training.REFITS:
        problems.append(f"refit must be one of {list(training.REFITS)}, got {settings['refit']!r}")
    if "first_fit_date" in settings:
        problems += _first_fit_date_problems(settings["first_fit_date"])
    if "warm_up_fits" in settings and not _is_int(settings["warm_up_fits"], 0):
        problems.append(f"warm_up_fits must be an int of at least 0, got {settings['warm_up_fits']!r}")
    for key in COUNT_SETTINGS:
        if key in settings and not _is_int(settings[key], 1):
            problems.append(f"{key} must be an int of at least 1, got {settings[key]!r}")
    smallest = settings.get("min_training_rows")
    if lists_ok and not missing and _is_int(smallest, 1):
        # a fit needs one row more than the columns of its larger design
        columns = 1 + max(len(settings[key]) for key in LIST_SETTINGS)
        if smallest < columns + 1:
            problems.append(f"min_training_rows must be at least {columns + 1} for a design of {columns} columns, "
                            f"got {smallest}")
    if problems:
        raise ValueError("state correction settings have problems:\n  " + "\n  ".join(problems))


def fit_columns(settings: dict) -> list:
    """Columns of the fits table: the lead columns, each step's terms with both errors and fit numbers, level, means."""
    columns = list(LEAD_COLUMNS)
    for step in normal_fit.STEPS:
        for term in normal_fit.terms(step, settings):
            name = normal_fit.column(step, term)
            columns += [name, name + normal_fit.ERROR_SUFFIX, name + normal_fit.CLASSIC_SUFFIX]
        columns += [normal_fit.column(step, "r_squared"), normal_fit.column(step, "rmse")]
    return columns + [normal_fit.LEVEL, *[normal_fit.mean_column(name) for name in normal_fit.means_used(settings)]]


def _fit_date_problems(fit_dates) -> list:
    """Problems with fit_dates: not a non-empty list of datetime.date in strictly rising order."""
    if not isinstance(fit_dates, list) or not fit_dates or any(type(day) is not datetime.date for day in fit_dates):
        return [f"fit_dates must be a non-empty list of datetime.date, got {fit_dates!r}"]
    if any(later <= earlier for earlier, later in zip(fit_dates, fit_dates[1:])):
        return ["fit_dates must rise strictly"]
    return []


def _alignment_problems(rows, state_table) -> list:
    """Problems with the state: a different row count, or keys that differ from the rows' in order."""
    missing = [column for column in [*state.KEY_COLUMNS, *state.VARIABLES] if column not in state_table.columns]
    if missing:
        return [f"state lacks the columns {missing}"]
    if len(state_table) != len(rows):
        return [f"rows and state hold {len(rows)} and {len(state_table)} rows"]
    return [f"state {column} differs from the rows'" for column in state.KEY_COLUMNS
            if column in rows.columns
            and not rows[column].reset_index(drop=True).equals(state_table[column].reset_index(drop=True))]


def _root(rows, state_table, fit_dates, settings) -> str:
    """Raise one ValueError listing every problem with the inputs of fit_all; returns the one root of rows."""
    problems = []
    try:
        validate_settings(settings)
    except ValueError as error:
        problems.append(str(error).replace("\n", "\n  "))
    problems += _fit_date_problems(fit_dates)
    flag_columns = list(SAMPLES.values())
    missing = [column for column in [*ROW_COLUMNS, *flag_columns] if column not in rows.columns]
    if missing:
        problems.append(f"rows lack the columns {missing}")
    problems += _alignment_problems(rows, state_table)
    roots = rows["root"].unique().tolist() if "root" in rows.columns else []
    if len(roots) != 1:
        problems.append(f"rows must hold exactly one root, got {roots}")
    if problems:
        raise ValueError("fit_all inputs have problems:\n  " + "\n  ".join(problems))
    return roots[0]


def _sample_rows(rows, state_table, settings: dict) -> pd.DataFrame:
    """The training sample's rows with their state and parsed expiration dates, in row order; raise on a missing z."""
    flag = SAMPLES[settings["training_sample"]]
    joined = pd.concat([rows[[*ROW_COLUMNS, flag]].reset_index(drop=True),
                        state_table[list(state.VARIABLES)].reset_index(drop=True)], axis=1)
    flagged = joined[joined[flag].astype(bool)]
    without_z = flagged["z"].isna()
    if without_z.any():
        raise ValueError(f"{int(without_z.sum())} rows of the {settings['training_sample']} sample have no z")
    return flagged.assign(expiration_date=training.expiration_dates(flagged))


def _fit_record(used, without_state: int, settings: dict) -> dict:
    """Counts, dates and the fit of one fit date's rows; the status is set by the caller."""
    record = {
        "training_rows": len(used), "training_trade_dates": int(used["asof_date"].nunique()),
        "rows_without_state": without_state, "rows_at_floor": None,
        "first_training_asof_date": used["asof_date"].min() if len(used) else None,
        "last_training_expiration": used["expiration_date"].max() if len(used) else None,
    }
    if len(used) < settings["min_training_rows"]:
        return {**record, "status": TOO_FEW_ROWS}
    result = normal_fit.fit(used, settings)
    if not result["full_rank"]:
        return {**record, "status": NOT_FULL_RANK}
    return {**record, "status": OK, "rows_at_floor": result["rows_at_floor"], **result["values"]}


def fit_all(rows, state_table, fit_dates: list, settings: dict) -> pd.DataFrame:
    """One fit per fit date, in order; rows and state_table hold the same keys in the same order."""
    root = _root(rows, state_table, fit_dates, settings)
    flagged = _sample_rows(rows, state_table, settings)
    has_state = flagged[normal_fit.used_variables(settings)].notna().all(axis=1)
    records = []
    for position, fit_date in enumerate(fit_dates):
        closed = flagged["expiration_date"] < fit_date
        # rows missing a variable of either list leave both steps
        record = _fit_record(flagged[closed & has_state], int((closed & ~has_state).sum()), settings)
        if record["status"] == OK and position < settings["warm_up_fits"]:
            record["status"] = WARM_UP
        records.append({"root": root, "fit_date": fit_date, **record})
    fits = pd.DataFrame(records, columns=fit_columns(settings))
    return fits.astype({**{column: "int64" for column in COUNT_COLUMNS}, "rows_at_floor": "Int64"})


def fit_for(fits, asof_dates) -> pd.DataFrame:
    """Each trade date's fit: the fits row at the latest fit date on or before it; every column missing when none."""
    asof_dates = pd.Series(asof_dates)
    repeated = fits["fit_date"].duplicated()
    if repeated.any():
        raise ValueError(f"fits hold {int(repeated.sum())} repeated fit dates")
    fit_dates = sorted(fits["fit_date"])
    # side right: a trade date that is itself a fit date uses that date's fit, whose expiries closed before it
    position = np.searchsorted(np.array(fit_dates, dtype="datetime64[D]"),
                               np.array(asof_dates.tolist(), dtype="datetime64[D]"), side="right") - 1
    keys = pd.DataFrame({"fit_date_in_force": [fit_dates[index] if index >= 0 else None for index in position]})
    # no fallback: a trade date before the first fit date leaves every column missing
    assigned = keys.merge(fits, how="left", left_on="fit_date_in_force", right_on="fit_date")
    if len(assigned) != len(keys):
        raise ValueError(f"the fit lookup gave {len(assigned)} rows for {len(keys)} trade dates")
    return assigned[list(fits.columns)].set_axis(asof_dates.index)


def _parameter_problems(rows, state_table, fits, settings) -> list:
    """Problems with the inputs of row_parameters."""
    try:
        validate_settings(settings)
    except ValueError as error:
        return [str(error).replace("\n", "\n  ")]
    problems = []
    missing = [column for column in [*state.KEY_COLUMNS, "u"] if column not in rows.columns]
    if missing:
        problems.append(f"rows lack the columns {missing}")
    problems += _alignment_problems(rows, state_table)
    if list(fits.columns) != fit_columns(settings):
        problems.append("fits do not have the columns of fit_columns(settings)")
    return problems


def row_parameters(rows, state_table, fits, settings: dict) -> pd.DataFrame:
    """One row per raw row, same keys and order: the fit in force, shift and stretch, and why the row is corrected or not."""
    problems = _parameter_problems(rows, state_table, fits, settings)
    if problems:
        raise ValueError("row_parameters inputs have problems:\n  " + "\n  ".join(problems))
    in_force = fit_for(fits, rows["asof_date"])
    state_rows = state_table.set_axis(rows.index)
    shift, stretch = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    # only an ok fit is used; a warm-up fit keeps its values but corrects nothing
    usable = np.flatnonzero((in_force["status"] == OK).to_numpy())
    for group in in_force.iloc[usable].groupby("fit_date", sort=False).indices.values():
        at = usable[group]
        values = normal_fit.shift_and_stretch(in_force.iloc[at[0]], state_rows.iloc[at], settings)
        shift[at], stretch[at] = values["shift"].to_numpy(), values["stretch"].to_numpy()
    status = in_force["status"].to_numpy(dtype=object)
    reason = np.select(
        [rows["u"].isna().to_numpy(), in_force["fit_date"].isna().to_numpy(), status != OK,
         np.isnan(shift) | np.isnan(stretch)],
        [apply.NO_POSITION, apply.NO_FIT_DATE, status, NO_STATE],
        default=apply.CORRECTED,
    )
    table = rows[state.KEY_COLUMNS].assign(
        **{column: in_force[column] for column in IN_FORCE_COLUMNS}, shift=shift, stretch=stretch,
        reason=pd.Series(reason, index=rows.index, dtype="str"),
    )
    return table.astype({"training_rows": "Int64"})[PARAMETER_COLUMNS]
