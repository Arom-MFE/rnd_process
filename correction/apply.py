"""Correct the raw row table with the curve in force on each row, guard the result, and build the matched baseline."""
import numpy as np
import pandas as pd

from correction.methods import METHODS
from evaluation import positions
from rnd.pipeline import OK

POSITION_COLUMNS = ["u", "z", "log_density", "q_forward", "q_spot"]
FLAG_COLUMNS = ["in_strict", "in_extended"]
KEY_COLUMNS = ["asof_date", "expiration"]
CHANCE_COLUMNS = ["q_forward", "q_spot"]
LISTED_CASES = 10
NO_POSITION = "no position"
NO_FIT_DATE = "no fit date in force"
PAST_LAST_CURVE = "distance past the last curve"
CORRECTED = "corrected"


def _check_aligned(rows, other, label: str) -> None:
    """Raise unless other has one row per row of rows, with the same index."""
    if len(rows) != len(other) or not rows.index.equals(other.index):
        raise ValueError(f"{label} must have one row per row of the raw table, with the same index")


def has_curve(rows, assigned) -> pd.Series:
    """True where the raw u is present and the assigned curve has status ok."""
    _check_aligned(rows, assigned, "assigned")
    return rows["u"].notna() & (assigned["status"] == OK)


def corrected_mask(rows, assigned) -> pd.Series:
    """True on the rows a correction changes: reason "corrected" in a row parameters table, else has_curve."""
    if "reason" in assigned.columns:
        _check_aligned(rows, assigned, "row parameters")
        return assigned["reason"] == CORRECTED
    return has_curve(rows, assigned)


def reasons(rows, assigned, curves) -> pd.Series:
    """Why each row is or is not corrected; the first matching reason wins."""
    _check_aligned(rows, assigned, "assigned")
    status = assigned["status"].astype(object).to_numpy()
    text = np.select(
        [
            rows["u"].isna().to_numpy(),
            (rows["asof_date"] < min(curves["fit_date"])).to_numpy(),
            # with a fit date in force, a row with no curve at all lies past the last distance of the table
            assigned.isna().all(axis=1).to_numpy(),
            status != OK,
        ],
        [NO_POSITION, NO_FIT_DATE, PAST_LAST_CURVE, status],
        default=CORRECTED,
    )
    return pd.Series(text, index=rows.index, dtype=object)


def _corrected_positions(rows, assigned, with_curve, method, position_clip: float) -> dict:
    """u, log_density, q_forward and q_spot of the rows with a curve, one curve at a time; missing elsewhere."""
    raw = {column: rows[column].to_numpy(dtype=float) for column in ["u", "log_density", *CHANCE_COLUMNS]}
    clipped = np.clip(raw["u"], position_clip, 1 - position_clip)
    corrected = {column: np.full(len(rows), np.nan) for column in raw}
    params = assigned[list(method.PARAM_NAMES)].to_numpy(dtype=float)
    chosen = np.flatnonzero(with_curve)
    groups = assigned.iloc[chosen].groupby(["fit_date", "distance"], sort=False).indices
    for group in groups.values():
        at = chosen[group]
        curve = params[at[0]]
        # corrected position = beta distribution function at the clipped raw position
        corrected["u"][at] = method.distribution(clipped[at], curve)
        # corrected log density = raw log density + log of the curve's density at the clipped raw position
        corrected["log_density"][at] = raw["log_density"][at] + method.log_density(clipped[at], curve)
        for column in CHANCE_COLUMNS:
            present = at[~np.isnan(raw[column][at])]
            corrected[column][present] = method.distribution(raw[column][present], curve)
    return corrected


def _assembled(rows, corrected: dict, with_curve, position_clip: float) -> pd.DataFrame:
    """The raw table with the corrected position columns, z from the corrected u, and the flags kept only where corrected."""
    # z comes from the corrected u by the same function and clip rows.build uses for the raw z
    table = rows.assign(
        **corrected, z=positions.normal_score(corrected["u"], position_clip),
        **{flag: rows[flag] & with_curve for flag in FLAG_COLUMNS},
    )[list(rows.columns)]
    changed = [column for column in rows.columns if table[column].dtype != rows[column].dtype]
    if changed:
        raise ValueError(f"corrected rows changed the type of columns {changed}")
    return table


def corrected_rows(rows, assigned, method_name: str, position_clip: float) -> pd.DataFrame:
    """The raw table with corrected positions where a row has a curve; elsewhere positions missing and flags False."""
    method = METHODS[method_name]
    with_curve = has_curve(rows, assigned).to_numpy()
    corrected = _corrected_positions(rows, assigned, with_curve, method, position_clip)
    return _assembled(rows, corrected, with_curve, position_clip)


def corrected_from_parameters(rows, parameters, method_name: str, position_clip: float) -> pd.DataFrame:
    """The raw table corrected row by row with each "corrected" row's own parameters; elsewhere as corrected_rows."""
    method = METHODS[method_name]
    chosen = corrected_mask(rows, parameters).to_numpy()
    raw = {column: rows[column].to_numpy(dtype=float) for column in ["u", "log_density", *CHANCE_COLUMNS]}
    clipped = np.clip(raw["u"], position_clip, 1 - position_clip)
    params = [parameters[name].to_numpy(dtype=float) for name in method.PARAM_NAMES]
    corrected = {column: np.full(len(rows), np.nan) for column in raw}
    # every curve function takes one parameter value per row here, in place of one curve for many rows
    corrected["u"][chosen] = method.distribution(clipped[chosen], [values[chosen] for values in params])
    corrected["log_density"][chosen] = (raw["log_density"][chosen]
                                        + method.log_density(clipped[chosen], [values[chosen] for values in params]))
    for column in CHANCE_COLUMNS:
        present = chosen & ~np.isnan(raw[column])
        corrected[column][present] = method.distribution(raw[column][present], [values[present] for values in params])
    return _assembled(rows, corrected, chosen, position_clip)


def _cases(frame) -> str:
    """The first few rows of frame as text, for error messages."""
    text = frame.head(LISTED_CASES).to_string(index=False)
    return text + (f"\n... and {len(frame) - LISTED_CASES} more" if len(frame) > LISTED_CASES else "")


def check_no_look_ahead(rows, assigned) -> None:
    """Raise if a corrected row uses a fit date after its trade date, or a training expiry on or after either date."""
    with_curve = corrected_mask(rows, assigned)
    cases = pd.DataFrame({
        "asof_date": rows["asof_date"], "expiration": rows["expiration"], "fit_date": assigned["fit_date"],
        "last_training_expiration": assigned["last_training_expiration"],
    })[with_curve]
    late_fit = cases["fit_date"] > cases["asof_date"]
    late_training = cases["last_training_expiration"] >= cases["asof_date"]
    training_after_fit = cases["last_training_expiration"] >= cases["fit_date"]
    bad = late_fit | late_training | training_after_fit
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} corrected rows look ahead: fit_date after asof_date on {int(late_fit.sum())}, "
            f"last_training_expiration on or after asof_date on {int(late_training.sum())}, "
            f"last_training_expiration on or after fit_date on {int(training_after_fit.sum())}\n{_cases(cases[bad])}"
        )


def _key_problems(raw_rows, other) -> list:
    """Problems with the row keys: a different row count, or asof_date and expiration not equal in order."""
    if len(raw_rows) != len(other):
        return [f"the tables hold {len(raw_rows)} and {len(other)} rows"]
    return [f"{column} differs from the raw table" for column in KEY_COLUMNS if not raw_rows[column].equals(other[column])]


def _position_problems(raw_rows, corrected, with_curve) -> list:
    """Problems with where the position columns are missing and where the flags are True."""
    missing = corrected[POSITION_COLUMNS].isna()
    always_present = ["u", "z", "log_density"]
    counts = {
        "rows with no curve but a position": int((~missing[~with_curve]).any(axis=1).sum()),
        "rows with no curve but a sample flag True": int(corrected.loc[~with_curve, FLAG_COLUMNS].any(axis=1).sum()),
        "rows with a curve but no u, z or log_density": int(missing.loc[with_curve, always_present].any(axis=1).sum()),
        **{f"rows with a curve whose {column} is missing other than where the raw one is":
           int((missing.loc[with_curve, column] != raw_rows.loc[with_curve, column].isna()).sum())
           for column in CHANCE_COLUMNS},
        **{f"rows with {flag} True where the raw one is False": int((corrected[flag] & ~raw_rows[flag]).sum())
           for flag in FLAG_COLUMNS},
    }
    return [f"{label}: {count}" for label, count in counts.items() if count]


def check_only_positions_changed(raw_rows, corrected, assigned) -> None:
    """Raise unless only the five position columns and the two sample flags differ, and only as the curves allow."""
    problems = _key_problems(raw_rows, corrected)
    if not problems:
        if list(corrected.columns) != list(raw_rows.columns):
            problems.append("the columns or their order differ from the raw table")
        else:
            problems += [f"{column} changed type" for column in raw_rows.columns
                         if corrected[column].dtype != raw_rows[column].dtype]
            kept = [column for column in raw_rows.columns if column not in POSITION_COLUMNS + FLAG_COLUMNS]
            problems += [f"{column} differs from the raw table" for column in kept
                         if not corrected[column].equals(raw_rows[column])]
            problems += _position_problems(raw_rows, corrected, corrected_mask(raw_rows, assigned))
    if problems:
        raise ValueError("the corrected table differs from the raw one beyond the positions:\n  " + "\n  ".join(problems))


def matched_baseline(raw_rows, corrected) -> pd.DataFrame:
    """The raw table with the corrected table's sample flags: the raw density scored on the rows the correction scores."""
    problems = _key_problems(raw_rows, corrected)
    if problems:
        raise ValueError("the matched baseline needs the same keys in the same order:\n  " + "\n  ".join(problems))
    return raw_rows.assign(**{flag: corrected[flag].to_numpy() for flag in FLAG_COLUMNS})


def matched_pair(first, second) -> tuple:
    """Two corrected tables of the same raw rows, each with in_strict and in_extended True only where both have them."""
    problems = _key_problems(first, second)
    if problems:
        raise ValueError("a matched pair needs the same keys in the same order:\n  " + "\n  ".join(problems))
    both = {flag: first[flag].to_numpy() & second[flag].to_numpy() for flag in FLAG_COLUMNS}
    return first.assign(**both), second.assign(**both)
