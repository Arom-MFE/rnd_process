"""The state of each raw row, known on its trade date: distance, closed days, skew, recent vol and recent move."""
import numbers

import numpy as np
import pandas as pd
from scipy.special import ndtr

from datapull import trading_calendar

VARIABLES = ("log_distance", "closed", "skew", "vol", "move")
# variables a fit centres on their training mean; the others keep their own zero
CENTRED = ("skew", "vol", "move")
# the only row columns build reads, so no outcome of the expiry can reach the state
INPUT_COLUMNS = [
    "root", "asof_date", "expiration", "sessions_to_expiry", "calendar_days", "atm_total_variance", "q_forward",
    "spot", "passes_screen",
]
KEY_COLUMNS = ["root", "asof_date", "expiration", "sessions_to_expiry"]
STATE_COLUMNS = [*KEY_COLUMNS, *VARIABLES, "vol_reference_sessions"]
SETTING_KEYS = ("vol_reference_distance", "move_sessions")


def _check(rows, settings) -> None:
    """Raise one ValueError listing missing columns, bad settings, distances below 1 and non-positive variances."""
    problems = []
    missing = [column for column in INPUT_COLUMNS if column not in rows.columns]
    if missing:
        problems.append(f"rows lack the columns {missing}")
    for key in SETTING_KEYS:
        value = settings.get(key) if isinstance(settings, dict) else None
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            problems.append(f"{key} must be an int of at least 1, got {value!r}")
    if not missing:
        if (rows["sessions_to_expiry"] < 1).any():
            problems.append(f"sessions_to_expiry is below 1 on {int((rows['sessions_to_expiry'] < 1).sum())} rows")
        if rows["passes_screen"].isna().any():
            problems.append(f"passes_screen is missing on {int(rows['passes_screen'].isna().sum())} rows")
        if (rows["atm_total_variance"] <= 0).any():
            problems.append(f"atm_total_variance is 0 or below on {int((rows['atm_total_variance'] <= 0).sum())} rows")
    if problems:
        raise ValueError("state inputs have problems:\n  " + "\n  ".join(problems))


def _skew(frame) -> np.ndarray:
    """(q_forward - N(a)) / phi(a), a = sqrt(w) / 2: the smile's slope term w'(0) / (2 sqrt(w(0))) of the fitted density."""
    half_vol = np.sqrt(frame["atm_total_variance"].to_numpy(dtype=float)) / 2
    # phi = standard normal density
    phi = np.exp(-half_vol**2 / 2) / np.sqrt(2 * np.pi)
    return (frame["q_forward"].to_numpy(dtype=float) - ndtr(half_vol)) / phi


def _vol_by_date(frame, reference_distance: int) -> pd.DataFrame:
    """vol and vol_reference_sessions per trade date, from the screened row nearest reference_distance sessions."""
    variance = frame["atm_total_variance"]
    usable = frame["passes_screen"].to_numpy(dtype=bool) & np.isfinite(variance.to_numpy(dtype=float)) & (variance > 0)
    candidates = frame.loc[usable, ["asof_date", "sessions_to_expiry", "atm_total_variance"]]
    candidates = candidates.assign(gap=(candidates["sessions_to_expiry"] - reference_distance).abs())
    # nearest the reference distance; on a tie the row with fewer sessions
    reference = candidates.sort_values(["asof_date", "gap", "sessions_to_expiry"], kind="stable")
    reference = reference.drop_duplicates("asof_date", keep="first")
    sessions = reference["sessions_to_expiry"].to_numpy(dtype=float)
    # vol = log of the volatility per session
    vol = np.log(np.sqrt(reference["atm_total_variance"].to_numpy(dtype=float) / sessions))
    return pd.DataFrame({"vol": vol, "vol_reference_sessions": sessions}, index=reference["asof_date"].to_numpy())


def _spot_by_date(frame) -> pd.Series:
    """The one spot of each trade date; raise when a date carries two."""
    distinct = frame.groupby("asof_date")["spot"].nunique(dropna=False)
    if (distinct > 1).any():
        days = [str(day) for day in distinct.index[distinct > 1][:10]]
        raise ValueError(f"spot takes more than one value on {int((distinct > 1).sum())} trade dates: {', '.join(days)}")
    return frame.groupby("asof_date")["spot"].first()


def _sessions_before(days, sessions_back: int) -> dict:
    """The NYSE session sessions_back sessions before each day, from the trading calendar; None before its start."""
    calendar = [session.date for session in
                trading_calendar.sessions_between(trading_calendar.CALENDAR_START, trading_calendar.CALENDAR_END)]
    position = {day: index for index, day in enumerate(calendar)}
    earlier = {}
    for day in days:
        if day not in position:
            raise ValueError(f"trade date {day} is not an NYSE session")
        index = position[day] - sessions_back
        earlier[day] = calendar[index] if index >= 0 else None
    return earlier


def _move_by_date(spot, vol, move_sessions: int) -> pd.Series:
    """ln(spot_t / spot_s) / (sqrt(move_sessions) exp(vol_s)), s the session move_sessions before t; missing without s."""
    earlier = _sessions_before(spot.index, move_sessions)
    spot_before = np.array([spot.get(earlier[day], np.nan) for day in spot.index], dtype=float)
    vol_before = np.array([vol.get(earlier[day], np.nan) for day in spot.index], dtype=float)
    # move = return over move_sessions sessions in units of its spread at the vol of session s
    move = np.log(spot.to_numpy(dtype=float) / spot_before) / (np.sqrt(move_sessions) * np.exp(vol_before))
    return pd.Series(move, index=spot.index)


def build(rows, settings: dict) -> pd.DataFrame:
    """One state row per raw row, same keys and order: the five variables, uncentred, and vol_reference_sessions."""
    _check(rows, settings)
    frame = rows[INPUT_COLUMNS]
    sessions = frame["sessions_to_expiry"].to_numpy(dtype=float)
    by_date = _vol_by_date(frame, settings["vol_reference_distance"])
    spot = _spot_by_date(frame)
    move = _move_by_date(spot, by_date["vol"], settings["move_sessions"])
    trade_dates = frame["asof_date"]
    state = frame[KEY_COLUMNS].assign(
        log_distance=np.log(sessions),
        closed=np.log(frame["calendar_days"].to_numpy(dtype=float) / sessions),
        skew=_skew(frame),
        vol=trade_dates.map(by_date["vol"]).to_numpy(dtype=float),
        move=trade_dates.map(move).to_numpy(dtype=float),
        vol_reference_sessions=trade_dates.map(by_date["vol_reference_sessions"]).astype("Int64"),
    )
    return state[STATE_COLUMNS]
