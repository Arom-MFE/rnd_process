"""Least squares with classic standard errors, and with standard errors widened for rows whose windows share sessions."""
import math
import numbers

import numpy as np
import pandas as pd
from scipy.stats import norm

COEFFICIENT_DECIMALS = 4
Z_DECIMALS = 2
P_DECIMALS = 3


def fit(design, target, has_constant: bool) -> dict:
    """Least squares of target on the columns of design; the record carries the rank so a short-rank design is reported."""
    x, y = np.asarray(design, dtype=float), np.asarray(target, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError(f"design must be rows by columns and target one value per row, got {x.shape} and {y.shape}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("design and target must hold finite numbers only")
    rows, columns = x.shape
    if rows < columns + 1:
        raise ValueError(f"a fit of {columns} columns needs at least {columns + 1} rows, got {rows}")
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ coefficients
    squares = float(residuals @ residuals)
    # R squared is centred with a constant in the design and uncentred without one
    total = float(((y - y.mean()) ** 2).sum()) if has_constant else float(y @ y)
    full_rank = int(rank) == columns
    return {
        "coefficients": coefficients, "residuals": residuals, "rows": rows, "columns": columns, "rank": int(rank),
        "full_rank": full_rank, "residual_sum_of_squares": squares,
        "r_squared": 1 - squares / total if total > 0 else math.nan,
        "rmse": math.sqrt(squares / (rows - columns)),
        "inverse": np.linalg.inv(x.T @ x) if full_rank else None,
    }


def _inverse(record) -> np.ndarray:
    """The inverse of X'X of a fit; raise for a design that is not of full column rank."""
    if record["inverse"] is None:
        raise ValueError(f"the design has rank {record['rank']} of {record['columns']} columns; it has no standard errors")
    return record["inverse"]


def classic_errors(record) -> np.ndarray:
    """Standard errors as if every row were independent: sqrt of the diagonal of rmse^2 (X'X)^-1."""
    return np.sqrt(np.diag(record["rmse"] ** 2 * _inverse(record)))


def overlap_sum(design, first_session, last_session) -> np.ndarray:
    """Sum over sessions d of g_d g_d', g_d adding design_row / sqrt(last - first) over rows with first < d <= last."""
    x = np.asarray(design, dtype=float)
    first, last = (np.asarray(values, dtype=np.int64) for values in (first_session, last_session))
    if x.ndim != 2 or first.shape != (x.shape[0],) or last.shape != (x.shape[0],):
        raise ValueError(f"first and last session need one value per design row, got {first.shape} and {last.shape}")
    lengths = last - first
    if (lengths < 1).any():
        raise ValueError(f"last_session must lie after first_session; it does not on {int((lengths < 1).sum())} rows")
    weights = x / np.sqrt(lengths)[:, None]
    base = int(first.min())
    # difference array over sessions base + 1 to the last one: a row starts at first + 1 and stops after last
    changes = np.zeros((int(last.max()) - base + 1, x.shape[1]))
    np.add.at(changes, first - base, weights)
    np.add.at(changes, last - base, -weights)
    by_session = np.cumsum(changes, axis=0)[:-1]
    # equals X'RX with R = shared sessions / sqrt(length_1 length_2) for every pair of rows
    return by_session.T @ by_session


def overlap_errors(record, overlap) -> np.ndarray:
    """Standard errors widened for shared sessions: sqrt of the diagonal of rmse^2 (X'X)^-1 S (X'X)^-1."""
    inverse = _inverse(record)
    return np.sqrt(np.diag(record["rmse"] ** 2 * inverse @ np.asarray(overlap, dtype=float) @ inverse))


def table(terms, coefficients, overlap_errors, classic_errors, rows: int, columns: int, r_squared: float, rmse: float,
          has_constant: bool, confidence_level: float) -> dict:
    """The coefficient frame (z, p and interval from the overlap errors) and the fit's summary numbers."""
    is_number = isinstance(confidence_level, numbers.Real) and not isinstance(confidence_level, bool)
    if not (is_number and 0 < confidence_level < 1):
        raise ValueError(f"confidence_level must lie strictly between 0 and 1, got {confidence_level!r}")
    coefficients, errors, classic = (np.asarray(values, dtype=float)
                                     for values in (coefficients, overlap_errors, classic_errors))
    critical = norm.ppf(0.5 + confidence_level / 2)
    z = coefficients / errors
    level = f"{confidence_level:.0%}"
    frame = pd.DataFrame({
        "term": list(terms), "coef": coefficients, "std err": errors, "z": z, "p": 2 * norm.sf(np.abs(z)),
        f"low {level}": coefficients - critical * errors, f"high {level}": coefficients + critical * errors,
        "classic err": classic,
    })
    # adjusted R squared: with a constant (n - 1) / (n - k), without one n / (n - k)
    ratio = (rows - 1) / (rows - columns) if has_constant else rows / (rows - columns)
    return {
        "frame": frame, "rows": rows, "columns": columns, "r_squared": r_squared,
        "adjusted_r_squared": 1 - (1 - r_squared) * ratio, "rmse": rmse, "has_constant": has_constant,
    }


def format_table(summary: dict, step: str, correction: str, fit_date, status: str, trade_dates: int) -> str:
    """The table as text: a header line, a line of fit numbers, then the coefficients."""
    kind = "centred" if summary["has_constant"] else "uncentred"
    header = (f"{step} step, {correction}, fit date {fit_date}, status {status}: {summary['rows']:,} rows, "
              f"{trade_dates:,} trade dates")
    numbers_line = (f"R squared {summary['r_squared']:.{COEFFICIENT_DECIMALS}f} ({kind}), adjusted R squared "
                    f"{summary['adjusted_r_squared']:.{COEFFICIENT_DECIMALS}f}, root MSE "
                    f"{summary['rmse']:.{COEFFICIENT_DECIMALS}f}")
    frame = summary["frame"]
    formats = {column: f"{{:.{COEFFICIENT_DECIMALS}f}}".format for column in frame.columns if column != "term"}
    formats["z"] = f"{{:.{Z_DECIMALS}f}}".format
    formats["p"] = f"{{:.{P_DECIMALS}f}}".format
    return "\n".join([header, numbers_line, frame.to_string(index=False, formatters=formats)])
