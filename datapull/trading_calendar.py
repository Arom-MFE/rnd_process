"""Trading sessions, settlement times and day counts (NYSE, Eastern time)."""
import datetime
import functools
import re
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

EASTERN = ZoneInfo("America/New_York")
CALENDAR_START = datetime.date(2012, 1, 1)
CALENDAR_END = datetime.date(2035, 12, 31)
DAYS_PER_YEAR = 365
SECONDS_PER_YEAR = DAYS_PER_YEAR * 24 * 60 * 60
SETTLE_TYPES = ("AM", "PM")
# margin after the close, so a run right at the bell does not count that session as done
COMPLETION_LAG = datetime.timedelta(minutes=1)


@dataclass(frozen=True)
class Session:
    """One NYSE session; open_et and close_et are timezone aware, Eastern."""
    date: datetime.date
    open_et: datetime.datetime
    close_et: datetime.datetime


def parse_date(value) -> datetime.date:
    """A datetime.date, or text as YYYY-MM-DD or YYYYMMDD."""
    # exact type check: a datetime or Timestamp would silently lose its time and zone
    if type(value) is datetime.date:
        return value
    if isinstance(value, str):
        digits = None
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            digits = value.replace("-", "")
        elif re.fullmatch(r"\d{8}", value):
            digits = value
        if digits is not None:
            try:
                return datetime.date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
            except ValueError as error:
                raise ValueError(f"not a real calendar date: {value!r}") from error
    raise ValueError(f"date must be a datetime.date or text YYYY-MM-DD or YYYYMMDD, got {value!r}")


def _check_in_range(day: datetime.date) -> None:
    """Raise if day is outside the loaded calendar."""
    if not CALENDAR_START <= day <= CALENDAR_END:
        raise ValueError(f"{day} is outside the loaded NYSE calendar, {CALENDAR_START} to {CALENDAR_END}")


def _check_settle(settle: str) -> None:
    """Raise unless settle is AM or PM."""
    if settle not in SETTLE_TYPES:
        raise ValueError(f"settle must be one of {SETTLE_TYPES}, got {settle!r}")


def _require_aware(value, label: str) -> None:
    """Raise unless value is a timezone-aware datetime."""
    if not isinstance(value, datetime.datetime) or value.utcoffset() is None:
        raise ValueError(f"{label} must be a timezone-aware datetime, got {value!r}")


@functools.cache
def _schedule() -> pd.DataFrame:
    """NYSE schedule for the loaded range: index is datetime.date, market_open and market_close Eastern."""
    nyse = mcal.get_calendar("NYSE")
    schedule = nyse.schedule(start_date=CALENDAR_START, end_date=CALENDAR_END, tz="America/New_York")
    schedule.index = schedule.index.date
    return schedule


def _to_session(day: datetime.date, row: pd.Series) -> Session:
    """One schedule row as a Session."""
    return Session(day, row["market_open"].to_pydatetime(), row["market_close"].to_pydatetime())


def sessions_between(start, end) -> list[Session]:
    """Every session from start to end, both ends included."""
    start_day, end_day = parse_date(start), parse_date(end)
    _check_in_range(start_day)
    _check_in_range(end_day)
    if start_day > end_day:
        raise ValueError(f"start {start_day} is after end {end_day}")
    schedule = _schedule()
    window = schedule[(schedule.index >= start_day) & (schedule.index <= end_day)]
    return [_to_session(day, row) for day, row in window.iterrows()]


def session_on(day) -> Session | None:
    """The session on day, or None if the market is closed."""
    day = parse_date(day)
    _check_in_range(day)
    schedule = _schedule()
    if day not in schedule.index:
        return None
    return _to_session(day, schedule.loc[day])


def _require_session(day) -> Session:
    """The session on day; raise if the market is closed."""
    session = session_on(day)
    if session is None:
        raise ValueError(f"{parse_date(day)} is not an NYSE session")
    return session


def latest_completed(now: datetime.datetime | None = None) -> Session:
    """The most recent session whose close was at least one minute before now; now defaults to the clock."""
    if now is None:
        now = datetime.datetime.now(EASTERN)
    _require_aware(now, "now")
    now_et = now.astimezone(EASTERN)
    _check_in_range(now_et.date())
    schedule = _schedule()
    completed = schedule[schedule["market_close"] <= now_et - COMPLETION_LAG]
    if completed.empty:
        raise ValueError(f"no session in the loaded calendar closed before {now_et}")
    return _to_session(completed.index[-1], completed.iloc[-1])


def resolve_time_of_day(session: Session, spec: str) -> datetime.time:
    """'close', 'open' or 'HH:MM' as an Eastern time of day for session."""
    if spec == "close":
        return session.close_et.time()
    if spec == "open":
        return session.open_et.time()
    # minutes only: the library slows down or hangs on sub-minute times
    if isinstance(spec, str) and re.fullmatch(r"\d{2}:\d{2}", spec):
        hour, minute = int(spec[:2]), int(spec[3:])
        if hour < 24 and minute < 60:
            return datetime.time(hour, minute)
    raise ValueError(f"time of day must be 'close', 'open' or 'HH:MM' with no seconds, got {spec!r}")


def settlement_time(expiration, settle: str) -> datetime.datetime:
    """When a contract settles: AM at the open of expiration day, PM at its close."""
    _check_settle(settle)
    session = _require_session(expiration)
    return session.open_et if settle == "AM" else session.close_et


def tau_years(asof: datetime.datetime, settle_at: datetime.datetime) -> float:
    """Time from asof to settle_at in years of DAYS_PER_YEAR days; both timezone aware."""
    _require_aware(asof, "asof")
    _require_aware(settle_at, "settle_at")
    # timestamp() gives real elapsed seconds; subtracting two Eastern datetimes ignores daylight saving
    return (settle_at.timestamp() - asof.timestamp()) / SECONDS_PER_YEAR


def calendar_days(start, end) -> int:
    """Whole calendar days from start to end; negative if end is before start."""
    # plain date arithmetic with no range check, so far-dated expirations can still be counted
    return (parse_date(end) - parse_date(start)).days


def sessions_to_expiry(asof_date, expiration, settle: str) -> int:
    """Full sessions after asof_date that the contract lives through."""
    _check_settle(settle)
    asof_day = parse_date(asof_date)
    _check_in_range(asof_day)
    expiry_day = _require_session(expiration).date
    dates = _schedule().index
    # an AM contract ends at the open, so expiration day only counts for PM
    lived_through = dates <= expiry_day if settle == "PM" else dates < expiry_day
    return int(((dates > asof_day) & lived_through).sum())


def asof_timestamp(asof_date, asof_time_et) -> datetime.datetime:
    """The asof_date and asof_time_et stamp columns as one timezone-aware Eastern datetime."""
    day = parse_date(asof_date)
    _check_in_range(day)
    if isinstance(asof_time_et, datetime.time):
        time_of_day = asof_time_et
    elif isinstance(asof_time_et, str) and re.fullmatch(r"\d{2}:\d{2}(:\d{2})?", asof_time_et):
        time_of_day = datetime.time.fromisoformat(asof_time_et)
    else:
        raise ValueError(f"asof_time_et must be a datetime.time or text HH:MM or HH:MM:SS, got {asof_time_et!r}")
    if time_of_day.tzinfo is not None:
        raise ValueError(f"asof_time_et is Eastern wall time and must carry no zone, got {asof_time_et!r}")
    return datetime.datetime.combine(day, time_of_day, tzinfo=EASTERN)
