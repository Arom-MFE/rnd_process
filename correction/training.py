"""Which stored rows may train a curve: the sample flag, the pool of distances, and expiries closed before the fit date."""
import math
import numbers
import re

from datapull import trading_calendar
from evaluation.measures import PERCENT, SAMPLES, WHOLE_PERCENT_TOLERANCE
from evaluation.sample import DATE_PATTERN

SETTING_KEYS = (
    "training_sample", "refit", "first_fit_date", "max_distance", "pool_from_distance", "pool_share",
    "min_training_windows", "min_training_rows",
)
MONTHLY = "monthly"
ONCE = "once"
REFITS = (MONTHLY, ONCE)
COUNT_SETTINGS = ("max_distance", "pool_from_distance", "min_training_windows", "min_training_rows")


def _is_int_at_least_one(value) -> bool:
    """True for an int of at least 1; bools are refused."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 1


def _first_fit_date_problems(value) -> list:
    """Problems with first_fit_date: not YYYY-MM-DD text, outside the loaded calendar, or not an NYSE session."""
    if not isinstance(value, str) or not re.fullmatch(DATE_PATTERN, value):
        return [f"first_fit_date must be 'YYYY-MM-DD' text, got {value!r}"]
    try:
        is_session = trading_calendar.session_on(value) is not None
    except ValueError as error:
        return [f"first_fit_date {value!r}: {error}"]
    return [] if is_session else [f"first_fit_date {value} is not an NYSE session"]


def _is_whole_percent(share) -> bool:
    """True when share in percent lies within WHOLE_PERCENT_TOLERANCE of a whole number."""
    return abs(share * PERCENT - round(share * PERCENT)) <= WHOLE_PERCENT_TOLERANCE


def _pool_share_problems(share) -> list:
    """Problems with pool_share: not a finite number from 0 to below 1, or not a whole percent."""
    if isinstance(share, bool) or not isinstance(share, numbers.Real) or not math.isfinite(share):
        return [f"pool_share must be a finite number, got {share!r}"]
    if not 0 <= share < 1:
        return [f"pool_share must lie from 0 to below 1, got {share!r}"]
    if not _is_whole_percent(share):
        return [f"pool_share {share!r} is not a whole percent"]
    return []


def validate_settings(settings) -> None:
    """Raise one ValueError listing every problem with the correction settings."""
    if not isinstance(settings, dict):
        kind = type(settings).__name__
        raise ValueError(f"correction settings must be a dict with keys {list(SETTING_KEYS)}, got {kind}")
    problems = []
    missing = [key for key in SETTING_KEYS if key not in settings]
    unknown = [key for key in settings if key not in SETTING_KEYS]
    if missing:
        problems.append(f"missing keys {missing}")
    if unknown:
        problems.append(f"unknown keys {unknown}")
    if "training_sample" in settings and settings["training_sample"] not in SAMPLES:
        problems.append(f"training_sample must be one of {list(SAMPLES)}, got {settings['training_sample']!r}")
    if "refit" in settings and settings["refit"] not in REFITS:
        problems.append(f"refit must be one of {list(REFITS)}, got {settings['refit']!r}")
    if "first_fit_date" in settings:
        problems += _first_fit_date_problems(settings["first_fit_date"])
    for key in COUNT_SETTINGS:
        if key in settings and not _is_int_at_least_one(settings[key]):
            problems.append(f"{key} must be an int of at least 1, got {settings[key]!r}")
    pool_from, largest = settings.get("pool_from_distance"), settings.get("max_distance")
    if _is_int_at_least_one(pool_from) and _is_int_at_least_one(largest) and pool_from > largest:
        problems.append(f"pool_from_distance {pool_from} is above max_distance {largest}")
    if "pool_share" in settings:
        problems += _pool_share_problems(settings["pool_share"])
    if problems:
        raise ValueError("correction settings have problems:\n  " + "\n  ".join(problems))


def fit_dates(history_start, history_end, refit: str, first_fit_date) -> list:
    """Fit dates in order: the first session of each month in the history range from first_fit_date on, or that day alone."""
    first = trading_calendar.parse_date(first_fit_date)
    if refit == ONCE:
        start, end = trading_calendar.parse_date(history_start), trading_calendar.parse_date(history_end)
        if not start <= first <= end:
            raise ValueError(f"first_fit_date {first} lies outside the history range {start} to {end}")
        return [first]
    if refit != MONTHLY:
        raise ValueError(f"refit must be one of {list(REFITS)}, got {refit!r}")
    month_starts = {}
    for session in trading_calendar.sessions_between(history_start, history_end):
        month_starts.setdefault((session.date.year, session.date.month), session.date)
    return [day for day in month_starts.values() if day >= first]


def pool_range(distance: int, settings: dict) -> tuple:
    """(low, high) distances that train the curve at distance, both ends included."""
    if not _is_int_at_least_one(distance):
        raise ValueError(f"distance must be an int of at least 1, got {distance!r}")
    if distance <= settings["pool_from_distance"]:
        return distance, distance
    # whole numbers throughout, so no float floor decides the edge
    half = (round(settings["pool_share"] * PERCENT) * distance) // PERCENT
    return distance - half, distance + half


def expiration_dates(rows):
    """The expiration text of each row as a datetime.date, parsed once per distinct value."""
    parsed = {text: trading_calendar.parse_date(text) for text in rows["expiration"].unique()}
    return rows["expiration"].map(parsed)


def training_rows(rows, fit_date, distance: int, settings: dict):
    """Rows of the training sample whose distance lies in the pool and whose expiration is before fit_date."""
    low, high = pool_range(distance, settings)
    flagged = rows[SAMPLES[settings["training_sample"]]].astype(bool)
    in_pool = rows["sessions_to_expiry"].between(low, high)
    closed = expiration_dates(rows) < trading_calendar.parse_date(fit_date)
    return rows[flagged & in_pool & closed]


def training_windows(training, distance: int) -> int:
    """Whole windows of distance sessions from the first trade date to the last expiry of the training rows."""
    if training.empty:
        return 0
    expiry_index = training["asof_session_index"] + training["sessions_to_expiry"]
    return int((expiry_index.max() - training["asof_session_index"].min()) // distance)
