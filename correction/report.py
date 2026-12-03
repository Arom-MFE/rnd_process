"""Regression tables of one state correction fit: from its stored fits row, or a trial fit in memory with other lists."""
import numbers
import re

import pandas as pd

from correction import fits, regression, store
from correction.normal import fit as normal_fit
from correction.state import CENTRED
from datapull import trading_calendar
from datapull.datasets import SETTLEMENT
from evaluation import store as evaluation_store
from evaluation.measures import SAMPLES
from evaluation.sample import DATE_PATTERN

LATEST = "latest"
TRIAL_ROW_COLUMNS = [*fits.ROW_COLUMNS, *SAMPLES.values()]

# display names of the two regressions and their terms, for the tables of regression_tables
REGRESSION_NAMES = {normal_fit.CENTRE: "Shift regression", normal_fit.WIDTH: "Stretch regression"}
DEPENDENT_VARIABLES = {
    normal_fit.CENTRE: "z, the normal score of the close under the raw density",
    normal_fit.WIDTH: f"ln(max(e^2, {normal_fit.RESIDUAL_FLOOR:g})), e the residual of the shift regression",
}
CONSTANT_LABELS = {normal_fit.CENTRE: "constant (theta_0)", normal_fit.WIDTH: "constant (alpha)"}
TERM_LABELS = {"log_distance": "ln(h)", "closed": "ln(c / h)", "skew": "skew", "vol": "vol", "move": "move"}
SHIFT_NOTE = ("The shift regression has no separate intercept, so its R squared is the uncentred one and is not a "
              "measure of predictability.")
HEADER_COLUMN = "Value"
INTERVAL_COLUMN = "{level} interval"
MEAN_COLUMN = "Training mean"
CLASSIC_COLUMN = "Classic standard error"
CAPTION_TOP = [{"selector": "caption", "props": "caption-side: top; text-align: left; padding-bottom: 6px"}]
CAPTION_BOTTOM = [{"selector": "caption", "props": "caption-side: bottom; text-align: left; padding-top: 6px"}]


def _fit_date_problems(fit_date) -> list:
    """Problems with fit_date: neither "latest" nor YYYY-MM-DD text naming an NYSE session."""
    if fit_date == LATEST:
        return []
    if not isinstance(fit_date, str) or not re.fullmatch(DATE_PATTERN, fit_date):
        return [f"fit_date must be {LATEST!r} or 'YYYY-MM-DD' text, got {fit_date!r}"]
    try:
        is_session = trading_calendar.session_on(fit_date) is not None
    except ValueError as error:
        return [f"fit_date {fit_date!r}: {error}"]
    return [] if is_session else [f"fit_date {fit_date} is not an NYSE session"]


def _check_inputs(rules_name, source_run, root, correction_name, fit_date, steps, confidence_level, trial,
                  centre_variables, width_variables) -> None:
    """Raise one ValueError listing every problem with the inputs; the lists are checked in trial mode only."""
    problems = []
    names = (("rules_name", rules_name), ("source_run", source_run), ("correction_name", correction_name))
    for label, value in names:
        if not isinstance(value, str) or not re.fullmatch(evaluation_store.NAME_PATTERN, value):
            problems.append(f"{label} must be lowercase letters, digits and underscores, got {value!r}")
    if not isinstance(root, str) or root not in SETTLEMENT:
        problems.append(f"root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    problems += _fit_date_problems(fit_date)
    known = list(normal_fit.STEPS)
    steps_ok = isinstance(steps, list) and steps and all(step in known for step in steps)
    if not (steps_ok and len(set(steps)) == len(steps)):
        problems.append(f"steps must be a non-empty list of {known} with no repeats, got {steps!r}")
    is_number = isinstance(confidence_level, numbers.Real) and not isinstance(confidence_level, bool)
    if not (is_number and 0 < confidence_level < 1):
        problems.append(f"confidence_level must lie strictly between 0 and 1, got {confidence_level!r}")
    if not isinstance(trial, bool):
        problems.append(f"trial must be True or False, got {trial!r}")
    elif trial:
        problems += fits.variable_list_problems("centre_variables", centre_variables)
        problems += fits.variable_list_problems("width_variables", width_variables)
    if problems:
        raise ValueError("regression table inputs have problems:\n  " + "\n  ".join(problems))


def _stored_row(output_dir, rules_name, source_run, correction_name, root, day, settings: dict):
    """The stored fits row of day; raise when there is none or its columns are not those of the stored settings."""
    stored = store.load_fits(output_dir, rules_name, source_run, correction_name, root, day, day)
    if stored.empty:
        raise ValueError(f"{store.source_name(source_run, correction_name)} has no stored fit on {day}; "
                         f"fit dates are the first session of each month from first_fit_date")
    if list(stored.columns) != fits.fit_columns(settings):
        raise ValueError(f"the stored fits of {day} do not have the columns of the stored settings")
    return stored.iloc[0]


def _trial_row(output_dir, rules_name, source_run, correction_name, root, history_start, day, settings: dict):
    """A fit in memory on day from the stored state and the raw rows, with the trial settings; nothing is written."""
    raw_name = store.raw_source_name(source_run)
    raw_rows = evaluation_store.load_rows(output_dir, rules_name, raw_name, root, history_start, day,
                                          columns=TRIAL_ROW_COLUMNS)
    state_table = store.load_state(output_dir, rules_name, source_run, correction_name, root, history_start, day)
    return fits.fit_all(raw_rows, state_table, [day], settings).iloc[0]


def _step_summary(fit_row, step: str, settings: dict, confidence_level: float) -> dict:
    """The regression.table summary of one step of a fits row: coefficient frame and fit numbers."""
    terms = normal_fit.terms(step, settings)
    names = [normal_fit.column(step, term) for term in terms]
    return regression.table(
        terms, [fit_row[name] for name in names], [fit_row[name + normal_fit.ERROR_SUFFIX] for name in names],
        [fit_row[name + normal_fit.CLASSIC_SUFFIX] for name in names], int(fit_row["training_rows"]), len(terms),
        fit_row[normal_fit.column(step, "r_squared")], fit_row[normal_fit.column(step, "rmse")],
        normal_fit.HAS_CONSTANT[step], confidence_level,
    )


def _step_text(fit_row, step: str, settings: dict, confidence_level: float, label: str) -> str:
    """The table of one step of a fits row, as text."""
    summary = _step_summary(fit_row, step, settings, confidence_level)
    return regression.format_table(summary, step, label, fit_row["fit_date"], fit_row["status"],
                                   int(fit_row["training_trade_dates"]))


def show(output_dir, rules_name: str, source_run: str, root: str, correction_name: str, fit_date, steps: list,
         confidence_level: float, trial: bool, centre_variables=None, width_variables=None) -> str:
    """Text of the tables of the steps asked for at one fit date; a trial fits other lists in memory and writes nothing."""
    _check_inputs(rules_name, source_run, root, correction_name, fit_date, steps, confidence_level, trial,
                  centre_variables, width_variables)
    args = store.read_state_settings(output_dir, rules_name, source_run, correction_name, root)
    settings = {key: args[key] for key in fits.SETTING_KEYS}
    if fit_date == LATEST:
        day = store.last_fit_date(output_dir, rules_name, source_run, correction_name, root)
    else:
        day = trading_calendar.parse_date(fit_date)
    label = store.source_name(source_run, correction_name)
    if trial:
        # a trial has no warm-up, so its status is ok or a real failure
        settings = {**settings, "centre_variables": centre_variables, "width_variables": width_variables,
                    "warm_up_fits": 0}
        fit_row = _trial_row(output_dir, rules_name, source_run, correction_name, root, args["history_start"], day,
                             settings)
        label += " (trial)"
    else:
        fit_row = _stored_row(output_dir, rules_name, source_run, correction_name, root, day, settings)
    if fit_row["status"] not in fits.FITTED_STATUSES:
        raise ValueError(f"{label} on {day} has status {fit_row['status']!r} with {fit_row['training_rows']} rows; "
                         f"there are no coefficients to show")
    return "\n\n".join(_step_text(fit_row, step, settings, confidence_level, label) for step in steps)


def term_label(step: str, term: str) -> str:
    """A term in plain words: the constant of each regression by its symbol, a variable by its name or formula."""
    return CONSTANT_LABELS[step] if term == normal_fit.CONSTANT else TERM_LABELS[term]


def _stored_fit(output_dir, rules_name, source_run, root, correction_name, fit_date, confidence_level) -> tuple:
    """(settings, stored fits row, label) of one fit date, checked as show checks a stored fit."""
    _check_inputs(rules_name, source_run, root, correction_name, fit_date, list(normal_fit.STEPS), confidence_level,
                  False, None, None)
    args = store.read_state_settings(output_dir, rules_name, source_run, correction_name, root)
    settings = {key: args[key] for key in fits.SETTING_KEYS}
    if fit_date == LATEST:
        day = store.last_fit_date(output_dir, rules_name, source_run, correction_name, root)
    else:
        day = trading_calendar.parse_date(fit_date)
    label = store.source_name(source_run, correction_name)
    fit_row = _stored_row(output_dir, rules_name, source_run, correction_name, root, day, settings)
    if fit_row["status"] not in fits.FITTED_STATUSES:
        raise ValueError(f"{label} on {day} has status {fit_row['status']!r} with {fit_row['training_rows']} rows; "
                         f"there are no coefficients to show")
    return settings, fit_row, label


def _number_text(value) -> str:
    """A header value as text: floats with the regression's coefficient decimals, anything else as it is."""
    return f"{value:.{regression.COEFFICIENT_DECIMALS}f}" if isinstance(value, float) else str(value)


def _header(summary: dict, fit_row, step: str, label: str):
    """The header block of one regression as a Styler: what was fitted, on which rows, and how well."""
    kind = "centred" if summary["has_constant"] else "uncentred"
    items = {
        "Correction": label, "Fit date": str(fit_row["fit_date"]), "Status": fit_row["status"],
        "Training rows": int(summary["rows"]), "Trade dates in the training rows": int(fit_row["training_trade_dates"]),
        "Dependent variable": DEPENDENT_VARIABLES[step], "Number of coefficients": int(summary["columns"]),
        f"R squared ({kind})": float(summary["r_squared"]), "Root mean squared error": float(summary["rmse"]),
    }
    if step == normal_fit.WIDTH:
        items["Level"] = float(fit_row[normal_fit.LEVEL])
    frame = pd.DataFrame({HEADER_COLUMN: pd.Series(items, dtype=object)})
    caption = f"{REGRESSION_NAMES[step]} of {label}, fit date {fit_row['fit_date']}"
    return frame.style.format(_number_text).set_caption(caption).set_table_styles(CAPTION_TOP)


def _coefficients(summary: dict, fit_row, step: str, confidence_level: float):
    """The coefficient block of one regression as a Styler, with the training mean of each centred variable."""
    table = summary["frame"]
    level = f"{confidence_level:.0%}"
    low, high = table[f"low {level}"], table[f"high {level}"]
    decimals = regression.COEFFICIENT_DECIMALS
    means = [fit_row[normal_fit.mean_column(term)] if term in CENTRED else float("nan") for term in table["term"]]
    frame = pd.DataFrame({
        "Term": [term_label(step, term) for term in table["term"]], "Coefficient": table["coef"],
        "Standard error": table["std err"], "z": table["z"], "p value": table["p"],
        INTERVAL_COLUMN.format(level=level): [f"{a:.{decimals}f} to {b:.{decimals}f}" for a, b in zip(low, high)],
        MEAN_COLUMN: means, CLASSIC_COLUMN: table["classic err"],
    })
    formats = {column: f"{{:.{decimals}f}}" for column in
               ["Coefficient", "Standard error", MEAN_COLUMN, CLASSIC_COLUMN]}
    formats.update({"z": f"{{:.{regression.Z_DECIMALS}f}}", "p value": f"{{:.{regression.P_DECIMALS}f}}"})
    caption = (f"Standard error: widened for rows whose windows share sessions; z, p value and the {level} interval "
               f"come from it. Training mean: the mean a centred variable is taken from before it enters the "
               f"regression; blank for a term that is not centred. Classic standard error: as if every row were "
               f"independent, for comparison.")
    if step == normal_fit.CENTRE:
        caption += " " + SHIFT_NOTE
    styler = frame.style.format(formats, na_rep="").hide(axis="index")
    return styler.set_caption(caption).set_table_styles(CAPTION_BOTTOM)


def regression_tables(output_dir, rules_name: str, source_run: str, root: str, correction_name: str, fit_date,
                      confidence_level: float) -> list:
    """Header and coefficient Stylers of the shift and the stretch regression of one stored fit, in that order."""
    settings, fit_row, label = _stored_fit(output_dir, rules_name, source_run, root, correction_name, fit_date,
                                           confidence_level)
    tables = []
    for step in normal_fit.STEPS:
        summary = _step_summary(fit_row, step, settings, confidence_level)
        tables += [_header(summary, fit_row, step, label), _coefficients(summary, fit_row, step, confidence_level)]
    return tables
