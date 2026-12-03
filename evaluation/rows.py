"""One row per stored expiry: how far it runs, what the density said, where the close fell, and the sample flags."""
import numpy as np
import pandas as pd

from datapull import trading_calendar
from evaluation import positions, sample
from rnd import pipeline

FITTED = "fitted"
LOGNORMAL = "lognormal"
SOURCES = (FITTED, LOGNORMAL)
SETTLE = "PM"
LISTED_KEYS = 10

IDENTITY_COLUMNS = ["root", "settle", "asof_date", "asof_time_et", "expiration"]
DISTANCE_COLUMNS = ["asof_session_index", "sessions_to_expiry", "calendar_days", "closed_days", "tau_years", "settle_at"]
ODDS_COLUMNS = ["forward", "atm_total_variance", "atm_vol_pct", "k_min", "k_max", "status", "valid"]
OUTCOME_COLUMNS = ["close", "spot", "close_over_forward", "outcome_inside_quotes"]
POSITION_COLUMNS = ["u", "z", "log_density", "q_forward", "q_spot", "below_forward", "below_spot"]
ROW_COLUMNS = [
    *IDENTITY_COLUMNS, *DISTANCE_COLUMNS, *ODDS_COLUMNS, *OUTCOME_COLUMNS, *POSITION_COLUMNS, *sample.FLAG_COLUMNS,
]
SCREEN_COLUMNS = ["parity_rmse", "discount", "rms_vol_error_pct", "variance_gap_pct"]


def slice_columns() -> list:
    """The slices columns build reads: identity, inputs, screen inputs, smile and every curve's parameters."""
    columns = [
        *IDENTITY_COLUMNS, "tau_years", "calendar_days", "forward", "atm_vol_pct", "k_min", "k_max", "status", "valid",
        *SCREEN_COLUMNS, "smile",
    ]
    parameters = [name for curve in pipeline.SMILES.values() for name in curve.PARAM_NAMES]
    return columns + [name for name in dict.fromkeys(parameters) if name not in columns]


def _keys(frame) -> str:
    """The first few (asof_date, expiration) keys of frame as text, for error messages."""
    keys = [f"{day} {expiration}" for day, expiration in zip(frame["asof_date"], frame["expiration"])]
    text = ", ".join(keys[:LISTED_KEYS])
    return text + (f" and {len(keys) - LISTED_KEYS} more" if len(keys) > LISTED_KEYS else "")


def _check_slices(slices, source: str) -> None:
    """Raise on an unknown source, an empty frame, a settle other than PM or a repeated (asof_date, expiration)."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if slices.empty:
        raise ValueError("the slices frame is empty; there is nothing to build")
    not_pm = slices[slices["settle"] != SETTLE]
    if not not_pm.empty:
        raise ValueError(f"{len(not_pm)} slices rows settle other than {SETTLE}: {_keys(not_pm)}")
    repeated = slices[slices.duplicated(["asof_date", "expiration"], keep=False)]
    if not repeated.empty:
        raise ValueError(f"{len(repeated)} slices rows share an (asof_date, expiration): {_keys(repeated)}")


def _session_positions() -> dict:
    """Position of each NYSE session in the whole loaded calendar; the fixed origin keeps it stable across runs."""
    sessions = trading_calendar.sessions_between(trading_calendar.CALENDAR_START, trading_calendar.CALENDAR_END)
    return {session.date: position for position, session in enumerate(sessions)}


def _session_index(days, session_positions: dict, label: str, frame) -> np.ndarray:
    """Session index of each date in days; raise naming the rows whose date is not an NYSE session."""
    index = days.map(session_positions)
    missing = index.isna().to_numpy()
    if missing.any():
        raise ValueError(f"{label} is not an NYSE session on {int(missing.sum())} rows: {_keys(frame[missing])}")
    return index.to_numpy(dtype=np.int64)


def _distance_columns(frame, expiry_days) -> dict:
    """Session index, sessions to expiry, calendar days the market is closed, and the settlement time."""
    session_positions = _session_positions()
    asof_index = _session_index(frame["asof_date"], session_positions, "asof_date", frame)
    expiry_index = _session_index(expiry_days, session_positions, "expiration", frame)
    sessions_to_expiry = expiry_index - asof_index
    closed_days = frame["calendar_days"].to_numpy(dtype=np.int64) - sessions_to_expiry
    negative = closed_days < 0
    if negative.any():
        raise ValueError(f"calendar_days is below sessions_to_expiry on {int(negative.sum())} rows: {_keys(frame[negative])}")
    settle_at = {day: trading_calendar.settlement_time(day, SETTLE) for day in frame["expiration"].unique()}
    return {
        "asof_session_index": asof_index, "sessions_to_expiry": sessions_to_expiry, "closed_days": closed_days,
        "settle_at": pd.to_datetime(frame["expiration"].map(settle_at)).dt.tz_convert(trading_calendar.EASTERN),
    }


def _nullable(values, missing) -> pd.arrays.BooleanArray:
    """A nullable boolean column: values where missing is False, missing elsewhere."""
    return pd.arrays.BooleanArray(np.asarray(values, dtype=bool), np.asarray(missing, dtype=bool))


def _outcome_columns(frame, expiry_days, closes) -> dict:
    """Close on the expiration and on asof_date, close over forward, and whether ln(close / forward) lies in [k_min, k_max]."""
    close = expiry_days.map(closes).to_numpy(dtype=float)
    spot = frame["asof_date"].map(closes).to_numpy(dtype=float)
    forward, k_min, k_max = (frame[column].to_numpy(dtype=float) for column in ("forward", "k_min", "k_max"))
    k_close = np.log(close / forward)
    inside = (k_min <= k_close) & (k_close <= k_max)
    missing = np.isnan(k_close) | np.isnan(k_min) | np.isnan(k_max)
    return {
        "close": close, "spot": spot, "close_over_forward": close / forward,
        "outcome_inside_quotes": _nullable(inside, missing),
    }


def _ok_by_curve(frame) -> list:
    """(curve, row mask, parameters of shape (parameters, rows)) for the ok rows of each smile."""
    ok = (frame["status"] == pipeline.OK).to_numpy()
    groups = []
    for smile in frame.loc[ok, "smile"].unique():
        if smile not in pipeline.SMILES:
            raise ValueError(f"smile {smile!r} is not one of {list(pipeline.SMILES)}")
        curve = pipeline.SMILES[smile]
        mask = ok & (frame["smile"] == smile).to_numpy()
        params = frame.loc[mask, list(curve.PARAM_NAMES)].to_numpy(dtype=float).T
        groups.append((curve, mask, params))
    return groups


def _atm_total_variance(frame, groups: list) -> np.ndarray:
    """Total variance at k = 0 of each ok row; missing on every other row."""
    total_variance = np.full(len(frame), np.nan)
    for curve, mask, params in groups:
        total_variance[mask] = positions.atm_total_variance(curve, params)
    return total_variance


def _probability(source: str, strike, forward, curve, params, total_variance) -> tuple:
    """(probability at or below strike, log density) under the source's density."""
    if source == FITTED:
        return positions.fitted(strike, forward, curve, params)
    return positions.lognormal(strike, forward, total_variance)


def _require_positive_variance(frame, mask, total_variance) -> None:
    """Raise naming the rows of mask whose total variance at k = 0 is not finite and above 0."""
    bad = mask & ~(np.isfinite(total_variance) & (total_variance > 0))
    if bad.any():
        raise ValueError(f"atm_total_variance is not finite and above 0 on {int(bad.sum())} rows: {_keys(frame[bad])}")


def _require_probability(frame, u) -> None:
    """Raise naming the scored rows whose u is not finite or lies outside [0, 1]."""
    scored = (frame["status"] == pipeline.OK).to_numpy() & ~np.isnan(frame["close"].to_numpy(dtype=float))
    bad = scored & ~(np.isfinite(u) & (u >= 0) & (u <= 1))
    if bad.any():
        raise ValueError(f"u is not finite or lies outside [0, 1] on {int(bad.sum())} rows: {_keys(frame[bad])}")


def _position_columns(frame, groups: list, total_variance, source: str, position_clip: float) -> dict:
    """u, z, log density, probabilities at the forward and at spot, and the two below flags; ok rows only."""
    close, spot, forward = (frame[column].to_numpy(dtype=float) for column in ("close", "spot", "forward"))
    u, log_density, q_forward, q_spot = (np.full(len(frame), np.nan) for _ in range(4))
    ok = np.zeros(len(frame), dtype=bool)
    for curve, mask, params in groups:
        if source == LOGNORMAL:
            _require_positive_variance(frame, mask, total_variance)
        shared = (forward[mask], curve, params, total_variance[mask])
        u[mask], log_density[mask] = _probability(source, close[mask], *shared)
        q_forward[mask] = _probability(source, forward[mask], *shared)[0]
        q_spot[mask] = _probability(source, spot[mask], *shared)[0]
        ok |= mask
    _require_probability(frame, u)
    return {
        "u": u, "z": positions.normal_score(u, position_clip), "log_density": log_density,
        "q_forward": q_forward, "q_spot": q_spot,
        "below_forward": _nullable(close <= forward, ~ok | np.isnan(close)),
        "below_spot": _nullable(close <= spot, ~ok | np.isnan(close) | np.isnan(spot)),
    }


def build(slices, closes, source: str, rules: dict, position_clip: float) -> pd.DataFrame:
    """One row per slices row in the same order, for source "fitted" or "lognormal"; rules set flags and drop nothing."""
    _check_slices(slices, source)
    frame = slices.reset_index(drop=True)
    expiry_days = frame["expiration"].map(trading_calendar.parse_date)
    frame = frame.assign(**_distance_columns(frame, expiry_days), **_outcome_columns(frame, expiry_days, closes))
    groups = _ok_by_curve(frame)
    total_variance = _atm_total_variance(frame, groups)
    frame = frame.assign(atm_total_variance=total_variance)
    frame = frame.assign(**_position_columns(frame, groups, total_variance, source, position_clip))
    return sample.flags(frame, rules)[ROW_COLUMNS]


def clip_counts(rows, position_clip: float) -> dict:
    """Rows whose u lies below position_clip or above 1 - position_clip, and scored rows with no log density."""
    u = rows["u"]
    scored = (rows["status"] == pipeline.OK) & rows["close"].notna()
    return {
        "clipped": int(((u < position_clip) | (u > 1 - position_clip)).sum()),
        "missing log_density": int((scored & rows["log_density"].isna()).sum()),
    }
