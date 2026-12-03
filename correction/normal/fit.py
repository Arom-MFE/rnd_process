"""Fit of the normal state correction: a centre step for the shift, then a width step and a level for the stretch."""
import math

import numpy as np
import pandas as pd

from correction import regression, state

# squared residuals below this are raised to it before their log is taken
RESIDUAL_FLOOR = 1e-6
# largest miss of mean(residual^2 / stretch^2) from 1 that the level may leave
LEVEL_TOLERANCE = 1e-9
CENTRE = "centre"
WIDTH = "width"
STEPS = (CENTRE, WIDTH)
CONSTANT = "constant"
# the shift has no constant of its own, so its R squared is uncentred
HAS_CONSTANT = {CENTRE: False, WIDTH: True}
ERROR_SUFFIX = "_error"
CLASSIC_SUFFIX = "_classic_error"
LEVEL = "level"


def terms(step: str, settings: dict) -> list:
    """The terms of a step in design order: the constant, then the step's variables in list order."""
    return [CONSTANT, *settings[f"{step}_variables"]]


def column(step: str, term: str) -> str:
    """The fits column of a step's coefficient or summary number, e.g. centre_skew."""
    return f"{step}_{term}"


def mean_column(name: str) -> str:
    """The fits column of a centred variable's training mean."""
    return f"mean_{name}"


def used_variables(settings: dict) -> list:
    """Variables in either list, in the order of state.VARIABLES."""
    chosen = set(settings["centre_variables"]) | set(settings["width_variables"])
    return [name for name in state.VARIABLES if name in chosen]


def means_used(settings: dict) -> list:
    """Centred variables in either list, in the order of state.CENTRED."""
    return [name for name in state.CENTRED if name in used_variables(settings)]


def scale(rows, settings: dict) -> np.ndarray:
    """sqrt(sessions_to_expiry / sessions_per_year), so centre coefficients are per year of sessions."""
    return np.sqrt(rows["sessions_to_expiry"].to_numpy(dtype=float) / settings["sessions_per_year"])


def _designed(rows, name: str, means) -> np.ndarray:
    """A variable as it enters a design: minus its training mean when it is in state.CENTRED, as it is otherwise."""
    values = rows[name].to_numpy(dtype=float)
    return values - means[name] if name in state.CENTRED else values


def centre_design(rows, means, settings: dict) -> np.ndarray:
    """Columns scale, then scale times each centre variable; no separate intercept."""
    row_scale = scale(rows, settings)
    variables = [row_scale * _designed(rows, name, means) for name in settings["centre_variables"]]
    return np.column_stack([row_scale, *variables])


def width_design(rows, means, settings: dict) -> np.ndarray:
    """Columns a constant, then each width variable."""
    variables = [_designed(rows, name, means) for name in settings["width_variables"]]
    return np.column_stack([np.ones(len(rows)), *variables])


def _step_values(step: str, record: dict, design, first, last, settings: dict) -> dict:
    """A step's coefficients with overlap and classic errors, R squared and rmse, by fits column name."""
    errors = regression.overlap_errors(record, regression.overlap_sum(design, first, last))
    classic = regression.classic_errors(record)
    values = {}
    for term, coefficient, error, classic_error in zip(terms(step, settings), record["coefficients"], errors, classic):
        values[column(step, term)] = float(coefficient)
        values[column(step, term) + ERROR_SUFFIX] = float(error)
        values[column(step, term) + CLASSIC_SUFFIX] = float(classic_error)
    values[column(step, "r_squared")] = record["r_squared"]
    values[column(step, "rmse")] = record["rmse"]
    return values


def _not_full_rank(step: str, record: dict) -> dict:
    """The result of a fit stopped by a design that is not of full column rank."""
    return {"full_rank": False, "short_step": step, "rank": record["rank"], "rows_at_floor": None, "values": {}}


def fit(training, settings: dict) -> dict:
    """Both steps and the level on the training rows; values are keyed by fits column names."""
    means = {name: float(training[name].mean()) for name in means_used(settings)}
    first = training["asof_session_index"].to_numpy(dtype=np.int64)
    # a row's window runs from the session after its trade date to its expiry
    last = first + training["sessions_to_expiry"].to_numpy(dtype=np.int64)
    centre_x = centre_design(training, means, settings)
    centre = regression.fit(centre_x, training["z"].to_numpy(dtype=float), HAS_CONSTANT[CENTRE])
    if not centre["full_rank"]:
        return _not_full_rank(CENTRE, centre)
    squared = centre["residuals"] ** 2
    width_x = width_design(training, means, settings)
    width = regression.fit(width_x, np.log(np.maximum(squared, RESIDUAL_FLOOR)), HAS_CONSTANT[WIDTH])
    if not width["full_rank"]:
        return _not_full_rank(WIDTH, width)
    slopes_part = width_x[:, 1:] @ width["coefficients"][1:]
    # level = mean of residual^2 exp(-slopes . variables), so residual^2 / stretch^2 averages to 1
    level = float(np.mean(squared * np.exp(-slopes_part)))
    miss = abs(float(np.mean(squared / (level * np.exp(slopes_part)))) - 1)
    if not miss <= LEVEL_TOLERANCE:
        raise ValueError(f"mean of residual^2 / stretch^2 misses 1 by {miss:.3g}, above {LEVEL_TOLERANCE}")
    values = {
        **_step_values(CENTRE, centre, centre_x, first, last, settings),
        **_step_values(WIDTH, width, width_x, first, last, settings),
        LEVEL: level, **{mean_column(name): mean for name, mean in means.items()},
    }
    return {"full_rank": True, "short_step": None, "rank": None, "rows_at_floor": int((squared < RESIDUAL_FLOOR).sum()),
            "values": values}


def shift_and_stretch(fit_values, rows, settings: dict) -> pd.DataFrame:
    """shift and stretch (a standard deviation) of rows from a mapping with the fits columns; missing without a variable."""
    if not math.isfinite(float(fit_values[LEVEL])):
        raise ValueError("the fit has no fitted values: its level is missing")
    means = {name: float(fit_values[mean_column(name)]) for name in means_used(settings)}
    centre = np.array([fit_values[column(CENTRE, term)] for term in terms(CENTRE, settings)], dtype=float)
    slopes = np.array([fit_values[column(WIDTH, term)] for term in settings["width_variables"]], dtype=float)
    shift = centre_design(rows, means, settings) @ centre
    stretch = np.sqrt(float(fit_values[LEVEL]) * np.exp(width_design(rows, means, settings)[:, 1:] @ slopes))
    # each part is missing where one of its own variables is
    shift[rows[settings["centre_variables"]].isna().any(axis=1).to_numpy()] = np.nan
    stretch[rows[settings["width_variables"]].isna().any(axis=1).to_numpy()] = np.nan
    return pd.DataFrame({"shift": shift, "stretch": stretch}, index=rows.index)
