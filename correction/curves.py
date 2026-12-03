"""One fitted curve per fit date and trading-day distance, trained only on expiries that closed before the fit date."""
import datetime
import math
import numbers

import numpy as np
import pandas as pd

from correction import training
from correction.methods import METHODS
from evaluation.measures import SAMPLES
from rnd.pipeline import OK

LEAD_COLUMNS = [
    "root", "fit_date", "distance", "pool_low", "pool_high", "training_rows", "training_windows",
    "first_training_asof_date", "last_training_expiration", "status",
]
FIT_COLUMNS = ["log_likelihood", "mean_position"]
COUNT_COLUMNS = ["distance", "pool_low", "pool_high", "training_rows", "training_windows"]
ROW_COLUMNS = ["root", "asof_date", "expiration", "asof_session_index", "sessions_to_expiry", "u"]
TOO_FEW_ROWS = "too few rows"
TOO_FEW_WINDOWS = "too few windows"


def curve_columns(method_name: str) -> list:
    """Columns of the curves table: the lead columns, the method's PARAM_NAMES, then log_likelihood and mean_position."""
    return [*LEAD_COLUMNS, *METHODS[method_name].PARAM_NAMES, *FIT_COLUMNS]


def _fit_date_problems(fit_dates) -> list:
    """Problems with fit_dates: not a non-empty list of datetime.date in strictly rising order."""
    if not isinstance(fit_dates, list) or not fit_dates or any(type(day) is not datetime.date for day in fit_dates):
        return [f"fit_dates must be a non-empty list of datetime.date, got {fit_dates!r}"]
    if any(later <= earlier for earlier, later in zip(fit_dates, fit_dates[1:])):
        return ["fit_dates must rise strictly"]
    return []


def _root(rows, fit_dates, method_name, settings, position_clip) -> str:
    """Raise one ValueError listing every problem with the inputs of fit_all; returns the one root of rows."""
    problems = [] if method_name in METHODS else [f"method must be one of {list(METHODS)}, got {method_name!r}"]
    try:
        training.validate_settings(settings)
    except ValueError as error:
        problems.append(str(error).replace("\n", "\n  "))
    problems += _fit_date_problems(fit_dates)
    if isinstance(position_clip, bool) or not isinstance(position_clip, numbers.Real) or not 0 < position_clip < 0.5:
        problems.append(f"position_clip must be a number strictly between 0 and 0.5, got {position_clip!r}")
    flag_columns = list(SAMPLES.values())
    missing = [column for column in [*ROW_COLUMNS, *flag_columns] if column not in rows.columns]
    if missing:
        problems.append(f"rows lack the columns {missing}")
    roots = rows["root"].unique().tolist() if "root" in rows.columns else []
    if len(roots) != 1:
        problems.append(f"rows must hold exactly one root, got {roots}")
    if problems:
        raise ValueError("fit_all inputs have problems:\n  " + "\n  ".join(problems))
    return roots[0]


def _curve(group, distance: int, method, settings: dict, position_clip: float) -> dict:
    """Counts, dates, status and fitted values of one curve from its training rows."""
    windows = training.training_windows(group, distance)
    record = {
        "training_rows": len(group), "training_windows": windows,
        "first_training_asof_date": group["asof_date"].min() if len(group) else None,
        "last_training_expiration": group["expiration_date"].max() if len(group) else None,
        **{name: math.nan for name in [*method.PARAM_NAMES, *FIT_COLUMNS]},
    }
    if len(group) < settings["min_training_rows"]:
        return {**record, "status": TOO_FEW_ROWS}
    if windows < settings["min_training_windows"]:
        return {**record, "status": TOO_FEW_WINDOWS}
    positions = np.clip(group["u"].to_numpy(dtype=float), position_clip, 1 - position_clip)
    params, log_likelihood, status = method.fit(positions)
    if status != OK:
        return {**record, "status": status}
    return {
        **record, "status": status, **dict(zip(method.PARAM_NAMES, (float(value) for value in params))),
        "log_likelihood": log_likelihood, "mean_position": method.mean(params),
    }


def fit_all(rows, fit_dates: list, method_name: str, settings: dict, position_clip: float) -> pd.DataFrame:
    """One curve per fit date and per distance from 1 to max_distance, in that order."""
    root = _root(rows, fit_dates, method_name, settings, position_clip)
    method = METHODS[method_name]
    # the sample rows and their expiration dates are taken once; every mask below keeps their order,
    # so each curve sees the same rows in the same order as training.training_rows
    flagged = rows[rows[SAMPLES[settings["training_sample"]]].astype(bool)]
    flagged = flagged.assign(expiration_date=training.expiration_dates(flagged))
    records = []
    for fit_date in fit_dates:
        closed = flagged[flagged["expiration_date"] < fit_date]
        for distance in range(1, settings["max_distance"] + 1):
            low, high = training.pool_range(distance, settings)
            group = closed[closed["sessions_to_expiry"].between(low, high)]
            records.append({
                "root": root, "fit_date": fit_date, "distance": distance, "pool_low": low, "pool_high": high,
                **_curve(group, distance, method, settings, position_clip),
            })
    curves = pd.DataFrame(records, columns=curve_columns(method_name))
    return curves.astype({column: "int64" for column in COUNT_COLUMNS})


def curve_for(curves, asof_dates, distances) -> pd.DataFrame:
    """Each input row's curve: the curves row at the latest fit date on or before its trade date and at its distance."""
    asof_dates = pd.Series(asof_dates)
    distances = np.asarray(distances, dtype=np.int64)
    if len(asof_dates) != len(distances):
        raise ValueError(f"asof_dates and distances differ in length: {len(asof_dates)} and {len(distances)}")
    repeated = curves.duplicated(["fit_date", "distance"])
    if repeated.any():
        raise ValueError(f"curves hold {int(repeated.sum())} repeated (fit_date, distance) rows")
    fit_dates = sorted(curves["fit_date"].unique())
    # side right: a trade date that is itself a fit date uses that date's curve, whose expiries closed before it
    position = np.searchsorted(np.array(fit_dates, dtype="datetime64[D]"),
                               np.array(asof_dates.tolist(), dtype="datetime64[D]"), side="right") - 1
    keys = pd.DataFrame({
        "fit_date_in_force": [fit_dates[index] if index >= 0 else None for index in position],
        "row_distance": distances,
    })
    # no fallback: a missing fit date or a distance with no curves row leaves every column missing
    assigned = keys.merge(curves, how="left", left_on=["fit_date_in_force", "row_distance"],
                          right_on=["fit_date", "distance"])
    if len(assigned) != len(keys):
        raise ValueError(f"the curve lookup gave {len(assigned)} rows for {len(keys)} inputs")
    return assigned[list(curves.columns)].set_axis(asof_dates.index)
