"""Pull entries: checking them, turning one entry, symbol and session into one library call,
and shaping the response (contract window, stamp columns, _th tags)."""
import ast
import datetime
import functools
import inspect
import re
import textwrap

import pandas as pd
from thetadata import ThetaClient

from datapull import trading_calendar
from datapull.trading_calendar import Session

SETTLEMENT = {"SPX": "AM", "SPXW": "PM"}
ASSET_PREFIXES = {"option_": "options", "index_": "index"}
ENTRY_KEYS = {"on", "name", "method", "symbols", "args"}
FILLED_BY_PULL = ("symbol", "date", "start_date", "end_date")
# args written as "close", "open" or "HH:MM" and resolved for each session
TIME_ARGS = ("time_of_day", "start_time", "end_time")
ASOF_FORMAT = "%H:%M"
# ThetaData's model outputs and the inputs it used, as named in its greeks and implied volatility responses
VENDOR_MODEL_COLUMNS = (
    "implied_vol", "bid_implied_vol", "ask_implied_vol", "iv_error",
    "delta", "gamma", "theta", "vega", "rho", "epsilon", "lambda",
    "vanna", "charm", "vomma", "veta", "vera", "speed", "zomma", "color", "ultima",
    "d1", "d2", "dual_delta", "dual_gamma",
    "underlying_price", "underlying_timestamp",
)
VENDOR_MODEL_SUFFIX = "_th"
# why an option row falls outside the contract window, in the order the rules are applied
WINDOW_REASONS = ("beyond max_dte", "expiration not a session", "settled")


class SessionHoursError(ValueError):
    """A resolved time arg falls outside its session's open to close."""


def _asset_or_none(method) -> str | None:
    """The asset a method's prefix maps to, or None."""
    for prefix, asset in ASSET_PREFIXES.items():
        if isinstance(method, str) and method.startswith(prefix):
            return asset
    return None


def asset_for(method: str) -> str:
    """'options' for option_ methods, 'index' for index_ methods; anything else raises."""
    asset = _asset_or_none(method)
    if asset is None:
        raise ValueError(f"method must start with {' or '.join(ASSET_PREFIXES)}, got {method!r}")
    return asset


def _is_method(method) -> bool:
    """True if method names a public ThetaClient method."""
    return isinstance(method, str) and not method.startswith("_") and callable(getattr(ThetaClient, method, None))


def _parameters(method: str) -> dict[str, inspect.Parameter]:
    """The method's parameters by name, without self."""
    parameters = dict(inspect.signature(getattr(ThetaClient, method)).parameters)
    parameters.pop("self")
    return parameters


@functools.cache
def _sent_only_when_truthy(method: str) -> frozenset[str]:
    """Parameters the library puts in the query only under `if name:`, read from the method's source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(ThetaClient, method))))
    names = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.Name)):
            continue
        for statement in node.body:
            targets = statement.targets if isinstance(statement, ast.Assign) else []
            if any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "query"
                   and t.attr == node.test.id for t in targets):
                names.add(node.test.id)
    return frozenset(names)


def _date_parameters(parameters: dict) -> list[str]:
    """The date parameters the pull fills: date if the method takes it, else start_date and end_date."""
    return ["date"] if "date" in parameters else ["start_date", "end_date"]


def _entry_problems(entry: dict) -> list[str]:
    """Problems with the entry's keys, on flag, name, method and symbols."""
    problems = []
    missing, unknown = sorted(ENTRY_KEYS - set(entry)), sorted(set(entry) - ENTRY_KEYS)
    if missing or unknown:
        problems.append(f"keys must be exactly {sorted(ENTRY_KEYS)}; missing {missing}, unknown {unknown}")
    # only the two bools: 1, "yes" or None would switch a pull on or off by accident
    if "on" in entry and not isinstance(entry["on"], bool):
        problems.append(f"on must be True or False, got {entry['on']!r}")
    name, method, symbols = entry.get("name"), entry.get("method"), entry.get("symbols")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
        problems.append(f"name must be lowercase letters, digits and underscores, got {name!r}")
    if _asset_or_none(method) is None:
        problems.append(f"method must start with option_ or index_; {method!r} is refused")
    if not _is_method(method):
        problems.append(f"{method!r} is not a ThetaClient method")
    if not isinstance(symbols, list) or not symbols or not all(isinstance(s, str) and s for s in symbols):
        problems.append(f"symbols must be a non-empty list of text, got {symbols!r}")
    elif _asset_or_none(method) == "options":
        unknown_roots = [s for s in symbols if s not in SETTLEMENT]
        if unknown_roots:
            problems.append(f"option roots {unknown_roots} have no settle type; known roots are {sorted(SETTLEMENT)}")
    return problems


def _reference_session() -> Session:
    """Any real session; time args are checked before the pull's sessions are known."""
    return trading_calendar.latest_completed()


def _time_arg_problems(method: str, args: dict, parameters: dict) -> list[str]:
    """Each time arg the method takes must be set and resolve, and start_time must not come after end_time."""
    reference = _reference_session()
    problems, resolved = [], {}
    for name in TIME_ARGS:
        if name not in parameters:
            continue
        if name not in args:
            # the library's own default, such as 16:00:00, would not follow early closes
            problems.append(f"{method} takes {name}; set it in args to 'close', 'open' or 'HH:MM'")
            continue
        try:
            resolved[name] = trading_calendar.resolve_time_of_day(reference, args[name])
        except ValueError as error:
            problems.append(f"{name}: {error}")
    if {"start_time", "end_time"} <= set(resolved) and resolved["start_time"] > resolved["end_time"]:
        problems.append(
            f"start_time {args['start_time']!r} ({resolved['start_time']:%H:%M}) is after "
            f"end_time {args['end_time']!r} ({resolved['end_time']:%H:%M}) on the {reference.date} session"
        )
    return problems


def _args_problems(method: str, args: dict) -> list[str]:
    """Problems with args against the method's signature."""
    parameters = _parameters(method)
    truthy_only = _sent_only_when_truthy(method)
    problems = []
    for name, value in args.items():
        if name in FILLED_BY_PULL:
            problems.append(f"args must not set {name}; the pull fills it from the symbol and session")
        elif name not in parameters:
            problems.append(f"{name} is not a parameter of {method}")
        elif name in truthy_only and not value:
            problems.append(
                f"{name}={value!r} is falsy; the library only sends {name} when it is truthy, "
                f"so it would drop it and the server default would apply"
            )
    if _asset_or_none(method) == "options" and "max_dte" not in args:
        problems.append("option entries must set max_dte in args; the contract window is bounded by it")
    problems += _time_arg_problems(method, args, parameters)
    if "date" not in parameters and not {"start_date", "end_date"} <= set(parameters):
        problems.append(f"{method} takes neither date nor start_date and end_date, so it cannot be pulled by session")
    if "symbol" not in parameters:
        problems.append(f"{method} takes no symbol")
    # a missing time arg is reported once, by _time_arg_problems
    covered = {"symbol", *_date_parameters(parameters), *TIME_ARGS, *args}
    uncovered = [n for n, p in parameters.items() if p.default is inspect.Parameter.empty and n not in covered]
    if uncovered:
        problems.append(f"{method} requires {uncovered}; add them to args")
    return problems


def validate_pull(entry: dict) -> None:
    """Raise one error listing every problem with a pull entry."""
    if not isinstance(entry, dict):
        raise ValueError(f"a pull entry must be a dict, got {entry!r}")
    problems = _entry_problems(entry)
    args = entry.get("args")
    if not isinstance(args, dict):
        problems.append(f"args must be a dict, got {args!r}")
    elif _is_method(entry.get("method")):
        problems += _args_problems(entry["method"], args)
    if problems:
        listed = "\n".join(f"  - {problem}" for problem in problems)
        raise ValueError(f"pull entry {entry.get('name')!r} has {len(problems)} problem(s):\n{listed}")


def spec_for(entry: dict) -> dict:
    """The method and args as storage.ensure_spec saves them; on is left out and time args stay as written."""
    return {"method": entry["method"], "args": dict(entry["args"])}


def _session_time(session: Session, name: str, spec: str) -> datetime.time:
    """One time arg resolved for session; raises SessionHoursError if it falls outside open to close."""
    resolved = trading_calendar.resolve_time_of_day(session, spec)
    if not session.open_et.time() <= resolved <= session.close_et.time():
        raise SessionHoursError(
            f"{name} {spec!r} is {resolved:%H:%M}, outside the "
            f"{session.date} session {session.open_et:%H:%M} to {session.close_et:%H:%M}"
        )
    return resolved


def build_call(entry: dict, symbol: str, session: Session) -> tuple[dict, str]:
    """The kwargs for one call on one session, and the asof time as HH:MM Eastern."""
    parameters = _parameters(entry["method"])
    kwargs = {"symbol": symbol, **{name: session.date for name in _date_parameters(parameters)}, **entry["args"]}
    # the library formats a datetime.time itself, so resolved times are passed as they are
    for name in TIME_ARGS:
        if name in entry["args"]:
            kwargs[name] = _session_time(session, name, entry["args"][name])
    asof_time = kwargs["time_of_day"] if "time_of_day" in entry["args"] else session.close_et.time()
    return kwargs, asof_time.strftime(ASOF_FORMAT)


def _window_reason(expiration, settle: str, session: Session, asof_et, max_dte: int) -> str:
    """Why contracts with this expiration are outside the window, or an empty string to keep them."""
    # inclusive, as the server applies max_dte
    if trading_calendar.calendar_days(session.date, expiration) > max_dte:
        return "beyond max_dte"
    if trading_calendar.session_on(expiration) is None:
        return "expiration not a session"
    if trading_calendar.settlement_time(expiration, settle) <= asof_et:
        return "settled"
    return ""


def enforce_window(df: pd.DataFrame, root: str, session: Session, asof_hhmm: str, max_dte: int
                   ) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rows of live contracts in the window, and the rows dropped per reason in WINDOW_REASONS order."""
    if "expiration" not in df.columns:
        raise ValueError(f"cannot apply the contract window without an expiration column; columns are {list(df.columns)}")
    if root not in SETTLEMENT:
        raise ValueError(f"option root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    asof_et = trading_calendar.asof_timestamp(session.date, asof_hhmm)
    # judge each expiration once: a frame has tens of expirations and thousands of rows
    reason_by_expiration = {
        expiration: _window_reason(expiration, SETTLEMENT[root], session, asof_et, max_dte)
        for expiration in df["expiration"].unique()
    }
    reasons = df["expiration"].map(reason_by_expiration)
    dropped = {reason: int((reasons == reason).sum()) for reason in WINDOW_REASONS}
    return df[reasons == ""], dropped


def _tag_vendor_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """ThetaData's model columns renamed to <name>_th, so they never mix with values we compute."""
    renames = {name: name + VENDOR_MODEL_SUFFIX for name in VENDOR_MODEL_COLUMNS if name in df.columns}
    taken = [new_name for new_name in renames.values() if new_name in df.columns]
    if taken:
        raise ValueError(f"cannot tag ThetaData model columns: {taken} already exist in the vendor frame")
    return df.rename(columns=renames)


def _our_columns(asset: str, symbol: str, session: Session, asof_hhmm: str) -> dict:
    """Our stamp columns and their values, in file order; asof_date is a datetime.date."""
    if not re.fullmatch(r"\d{2}:\d{2}", asof_hhmm):
        raise ValueError(f"asof_hhmm must be HH:MM, got {asof_hhmm!r}")
    if asset == "options":
        if symbol not in SETTLEMENT:
            raise ValueError(f"option root {symbol!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
        front = {"root": symbol, "settle": SETTLEMENT[symbol]}
    elif asset == "index":
        front = {"symbol": symbol}
    else:
        raise ValueError(f"asset must be 'options' or 'index', got {asset!r}")
    return {**front, "asof_date": session.date, "asof_time_et": asof_hhmm}


def stamp(df: pd.DataFrame, asset: str, symbol: str, session: Session, asof_hhmm: str) -> pd.DataFrame:
    """Our columns in front, then vendor columns with their types and model columns tagged _th."""
    df = _tag_vendor_model_columns(df)
    ours = _our_columns(asset, symbol, session, asof_hhmm)
    front = {}
    for name, value in ours.items():
        if name not in df.columns:
            front[name] = pd.Series(value, index=df.index)
            continue
        if not df[name].eq(value).all():
            found = sorted(df[name].astype(str).unique())[:5]
            raise ValueError(f"vendor column {name!r} holds {found}, which differs from our value {value!r}")
        # same values: move the vendor column to the front rather than add a copy
        front[name] = df[name]
    vendor = df.drop(columns=[name for name in ours if name in df.columns])
    return pd.concat([pd.DataFrame(front, index=df.index), vendor], axis=1)
