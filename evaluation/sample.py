"""Sample rules: which rows of a row table count, set as flags and never by dropping rows."""
import collections
import math
import numbers
import re

from datapull import trading_calendar
from rnd import pipeline

RULE_KEYS = (
    "max_parity_rmse_over_forward", "max_rms_vol_error_pct", "max_abs_variance_gap_pct", "min_discount",
    "min_share_ok_per_session", "excluded_sessions", "max_calendar_days",
)
LIMIT_RULES = ("max_parity_rmse_over_forward", "max_rms_vol_error_pct", "max_abs_variance_gap_pct", "min_discount")
SHARE_RULES = ("max_parity_rmse_over_forward", "min_share_ok_per_session")
DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"
FLAG_COLUMNS = ["has_close", "passes_screen", "session_excluded", "within_horizon", "in_strict", "in_extended"]


def _is_finite_number(value) -> bool:
    """True for a finite real number; bools are refused."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _number_problems(rules: dict) -> list:
    """Problems with the limits, the shares and max_calendar_days."""
    problems = []
    for key in dict.fromkeys(LIMIT_RULES + SHARE_RULES):
        if key not in rules:
            continue
        value = rules[key]
        if not _is_finite_number(value):
            problems.append(f"{key} must be a finite number, got {value!r}")
        elif key in LIMIT_RULES and value <= 0:
            problems.append(f"{key} is a limit and must be above 0, got {value!r}")
        elif key in SHARE_RULES and not 0 <= value <= 1:
            problems.append(f"{key} is a share and must lie from 0 to 1, got {value!r}")
    if "max_calendar_days" in rules:
        value = rules["max_calendar_days"]
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            problems.append(f"max_calendar_days must be an int, got {value!r}")
        elif value <= 0:
            problems.append(f"max_calendar_days is a limit and must be above 0, got {value!r}")
    return problems


def _excluded_problems(excluded) -> list:
    """Problems with excluded_sessions: not a list, an entry that is not a real session as YYYY-MM-DD, a repeat."""
    if not isinstance(excluded, list):
        return [f"excluded_sessions must be a list of 'YYYY-MM-DD' texts, got {excluded!r}"]
    problems = []
    for value in excluded:
        if not isinstance(value, str) or not re.fullmatch(DATE_PATTERN, value):
            problems.append(f"excluded session {value!r} is not 'YYYY-MM-DD' text")
            continue
        try:
            is_session = trading_calendar.session_on(value) is not None
        except ValueError as error:
            problems.append(f"excluded session {value!r}: {error}")
            continue
        if not is_session:
            problems.append(f"excluded session {value} is not an NYSE session")
    repeated = sorted(value for value, count in collections.Counter(map(repr, excluded)).items() if count > 1)
    if repeated:
        problems.append(f"excluded sessions given more than once: {', '.join(repeated)}")
    return problems


def validate_rules(rules) -> None:
    """Raise one ValueError listing every problem with the sample rules."""
    if not isinstance(rules, dict):
        raise ValueError(f"rules must be a dict with keys {list(RULE_KEYS)}, got {type(rules).__name__}")
    problems = []
    missing = [key for key in RULE_KEYS if key not in rules]
    unknown = [key for key in rules if key not in RULE_KEYS]
    if missing:
        problems.append(f"missing keys {missing}")
    if unknown:
        problems.append(f"unknown keys {unknown}")
    problems += _number_problems(rules)
    if "excluded_sessions" in rules:
        problems += _excluded_problems(rules["excluded_sessions"])
    if problems:
        raise ValueError("sample rules have problems:\n  " + "\n  ".join(problems))


def passes_screen(slices, rules: dict):
    """True where parity, fit error, variance gap and discount all pass their limits; False where any input is missing."""
    # a comparison with a missing value is False, so a missing input fails the screen
    parity_ok = slices["parity_rmse"] <= rules["max_parity_rmse_over_forward"] * slices["forward"]
    vol_ok = slices["rms_vol_error_pct"] <= rules["max_rms_vol_error_pct"]
    gap_ok = slices["variance_gap_pct"].abs() <= rules["max_abs_variance_gap_pct"]
    discount_ok = slices["discount"] >= rules["min_discount"]
    return parity_ok & vol_ok & gap_ok & discount_ok


def excluded_sessions(slices, rules: dict) -> set:
    """Trade dates left out: those whose share of ok rows is below min_share_ok_per_session, and those listed by hand."""
    share_ok = (slices["status"] == pipeline.OK).groupby(slices["asof_date"]).mean()
    below = set(share_ok.index[share_ok < rules["min_share_ok_per_session"]])
    return below | {trading_calendar.parse_date(day) for day in rules["excluded_sessions"]}


def flags(rows, rules: dict):
    """rows with the six sample flags added as bool columns; rows also carries the slices columns the screen reads."""
    has_close = rows["close"].notna()
    screen = passes_screen(rows, rules)
    session_excluded = rows["asof_date"].isin(sorted(excluded_sessions(rows, rules)))
    within_horizon = rows["calendar_days"] <= rules["max_calendar_days"]
    in_extended = (rows["status"] == pipeline.OK) & has_close & screen & ~session_excluded & within_horizon
    return rows.assign(
        has_close=has_close, passes_screen=screen, session_excluded=session_excluded, within_horizon=within_horizon,
        in_strict=in_extended & rows["valid"], in_extended=in_extended,
    )
