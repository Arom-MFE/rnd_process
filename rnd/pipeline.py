"""One session and root of stored quotes to one fitted density per expiry, as the slices and points frames."""
import math
import numbers
import time

import numpy as np
import pandas as pd

from datapull import trading_calendar
from datapull.datasets import SETTLEMENT
from rnd import black, checks, forward, quotes, svi

SMILES = {"svi": svi}
OBJECTIVES = ("vol", "price")
SETTINGS_KEYS = (
    "min_bid", "max_quote_age_seconds", "forward_pairs", "min_points_per_side",
    "smile", "fit_objective", "butterfly_penalty",
)
POSITIVE_NUMBER_SETTINGS = ("min_bid", "max_quote_age_seconds", "butterfly_penalty")

OK = "ok"
TOO_FEW_POINTS = "too few points"
FIT_NOT_CONVERGED = "fit did not converge"
USED = "used"
NO_TOTAL_VARIANCE = "no total variance"

STAMP_COLUMNS = ["root", "settle", "asof_date", "asof_time_et", "expiration"]
COUNT_COLUMNS = ["parity_pairs", "quotes_otm", "points_used", "puts_used", "calls_used"]
SLICE_COLUMNS = [
    *STAMP_COLUMNS, "tau_years", "calendar_days",
    "forward", "discount", "parity_pairs", "parity_rmse", "quotes_otm", "points_used", "puts_used", "calls_used",
    "k_min", "k_max", "smile", "fit_objective", "a", "b", "rho", "m", "s",
    "atm_vol_pct", "rms_vol_error_pct", "max_vol_error_pct", "share_inside_spread", "variance_gap_pct",
    "g_min", "mass", "mean_over_forward", "w_min", "slope_left", "slope_right",
    "mass_below_quotes", "mass_above_quotes", "q01", "q05", "q50", "q95", "q99", "calendar_gap", "valid", "status",
]
POINT_COLUMNS = [
    *STAMP_COLUMNS, "strike", "right", "bid", "ask", "quote_age_seconds", "status",
    "k", "w_bid", "w_mid", "w_ask", "w_fit",
]


def _is_positive_number(value) -> bool:
    """True for a finite real number above zero; bools are refused."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _is_int_at_least(value, minimum: int) -> bool:
    """True for an integer of at least minimum; bools are refused."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= minimum


def validate_settings(settings) -> None:
    """Raise one ValueError listing every problem with settings."""
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be a dict with keys {list(SETTINGS_KEYS)}, got {type(settings).__name__}")
    problems = []
    missing = [key for key in SETTINGS_KEYS if key not in settings]
    unknown = [key for key in settings if key not in SETTINGS_KEYS]
    if missing:
        problems.append(f"missing keys {missing}")
    if unknown:
        problems.append(f"unknown keys {unknown}")
    if "smile" in settings and not (isinstance(settings["smile"], str) and settings["smile"] in SMILES):
        problems.append(f"smile must be one of {list(SMILES)}, got {settings['smile']!r}")
    if "fit_objective" in settings and settings["fit_objective"] not in OBJECTIVES:
        problems.append(f"fit_objective must be one of {list(OBJECTIVES)}, got {settings['fit_objective']!r}")
    for key in POSITIVE_NUMBER_SETTINGS:
        if key in settings and not _is_positive_number(settings[key]):
            problems.append(f"{key} must be a positive number, got {settings[key]!r}")
    if "forward_pairs" in settings and not _is_int_at_least(settings["forward_pairs"], 2):
        problems.append(f"forward_pairs must be an int of at least 2, got {settings['forward_pairs']!r}")
    if "min_points_per_side" in settings and not _is_int_at_least(settings["min_points_per_side"], 1):
        problems.append(f"min_points_per_side must be a positive int, got {settings['min_points_per_side']!r}")
    if problems:
        raise ValueError("settings have problems:\n  " + "\n  ".join(problems))


def _settle(marked, root: str) -> str:
    """The file's one settle type, which must be the root's; the root column must be root."""
    roots = marked["root"].unique().tolist()
    settles = marked["settle"].unique().tolist()
    if roots != [root]:
        raise ValueError(f"quote file for {root} holds roots {roots}")
    if root not in SETTLEMENT:
        raise ValueError(f"option root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    if settles != [SETTLEMENT[root]]:
        raise ValueError(f"{root} settles {SETTLEMENT[root]}, but its quote file has settle {settles}")
    return settles[0]


def _chosen_expirations(marked, expirations) -> list:
    """Expirations to fit in file order: every one for "*", else the listed ones, each of which must be stored."""
    stored = marked["expiration"].unique().tolist()
    if isinstance(expirations, str) and expirations == "*":
        return stored
    if not isinstance(expirations, (list, tuple)) or not expirations:
        raise ValueError(f"expirations must be '*' or a non-empty list of 'YYYY-MM-DD' texts, got {expirations!r}")
    unknown = [expiration for expiration in expirations if expiration not in stored]
    if unknown:
        raise ValueError(f"expirations {unknown} are not in the quote file, which holds {stored[0]} to {stored[-1]}")
    return [expiration for expiration in stored if expiration in expirations]


def _start_row(chain, asof, settle: str, settings: dict) -> dict:
    """Stamp columns, time to expiry and settings of one expiry; valid stays False until the checks pass."""
    first = chain.iloc[0]
    expiration = first["expiration"]
    settle_at = trading_calendar.settlement_time(expiration, settle)
    return {
        "root": first["root"],
        "settle": settle,
        "asof_date": first["asof_date"],
        "asof_time_et": first["asof_time_et"],
        "expiration": expiration,
        "tau_years": trading_calendar.tau_years(asof, settle_at),
        "calendar_days": trading_calendar.calendar_days(first["asof_date"], expiration),
        "smile": settings["smile"],
        "fit_objective": settings["fit_objective"],
        "valid": False,
    }


def _solve_ok(price, k, is_call, quote_ok):
    """Total variance for ok quotes from normalized prices; NaN for the rest, which are never solved."""
    total_variance = np.full(len(price), np.nan)
    total_variance[quote_ok] = black.implied_total_variance(price[quote_ok], k[quote_ok], is_call[quote_ok])
    return total_variance


def _otm_points(chain, forward_price: float, discount: float):
    """Out-of-the-money quotes of one expiry with k, total variance from bid, mid and ask, and a point status."""
    chain_is_call = chain["right"] == "CALL"
    otm = chain[(chain_is_call & (chain["strike"] >= forward_price)) | (~chain_is_call & (chain["strike"] < forward_price))]
    is_call = (otm["right"] == "CALL").to_numpy()
    k = np.log(otm["strike"].to_numpy() / forward_price)
    quote_ok = (otm["status"] == quotes.OK).to_numpy()
    bid, ask = otm["bid"].to_numpy(), otm["ask"].to_numpy()
    scale = discount * forward_price
    w_bid = _solve_ok(bid / scale, k, is_call, quote_ok)
    w_mid = _solve_ok((bid + ask) / 2 / scale, k, is_call, quote_ok)
    w_ask = _solve_ok(ask / scale, k, is_call, quote_ok)
    solved = np.isfinite(w_bid) & np.isfinite(w_mid) & np.isfinite(w_ask) & (w_ask > w_bid)
    status = np.where(quote_ok, np.where(solved, USED, NO_TOTAL_VARIANCE), otm["status"].to_numpy())
    points = otm.assign(status=status, k=k, w_bid=w_bid, w_mid=w_mid, w_ask=w_ask, w_fit=np.nan)
    return points[POINT_COLUMNS]


def _fit_and_check(row: dict, points, settings: dict, curve):
    """Fit the curve to the used points, then fill w_fit and the checks; returns (row, points)."""
    used = points[points["status"] == USED]
    forward_price, discount = row["forward"], row["discount"]
    k = used["k"].to_numpy()
    is_call = (used["right"] == "CALL").to_numpy()
    mid = ((used["bid"] + used["ask"]) / 2).to_numpy()
    w_mid = used["w_mid"].to_numpy()
    params, converged = curve.fit(
        k, w_mid, settings["fit_objective"], settings["butterfly_penalty"], mid / (discount * forward_price), is_call
    )
    row.update(zip(curve.PARAM_NAMES, params))
    if not converged:
        row["status"] = FIT_NOT_CONVERGED
        return row, points
    points.loc[used.index, "w_fit"] = curve.total_variance(params, k)[0]
    row.update(checks.slice_checks(
        curve, params, forward_price, discount, row["tau_years"], used["strike"].to_numpy(), is_call, mid,
        used["w_bid"].to_numpy(), w_mid, used["w_ask"].to_numpy(),
    ))
    row["status"] = OK
    return row, points


def _fit_expiration(chain, asof, settle: str, settings: dict, curve):
    """One expiry from quotes to checks; returns (row, out-of-the-money points or None when there is no forward)."""
    row = _start_row(chain, asof, settle, settings)
    pairs = forward.put_call_pairs(chain)
    forward_price, discount, parity_rmse, status = forward.forward_and_discount(
        pairs["strike"], pairs["call_bid"], pairs["call_ask"], pairs["put_bid"], pairs["put_ask"], settings["forward_pairs"]
    )
    row.update(parity_pairs=len(pairs), forward=forward_price, discount=discount, parity_rmse=parity_rmse, status=status)
    if status != forward.OK:
        return row, None
    points = _otm_points(chain, forward_price, discount)
    used = points[points["status"] == USED]
    calls_used = int((used["right"] == "CALL").sum())
    row.update(
        quotes_otm=len(points), points_used=len(used), puts_used=len(used) - calls_used, calls_used=calls_used,
        k_min=used["k"].min(), k_max=used["k"].max(),
    )
    if min(row["puts_used"], row["calls_used"]) < settings["min_points_per_side"]:
        row["status"] = TOO_FEW_POINTS
        return row, points
    return _fit_and_check(row, points, settings, curve)


def _params(row: dict, curve) -> np.ndarray:
    """A row's fitted parameters in the curve's PARAM_NAMES order."""
    return np.array([row[name] for name in curve.PARAM_NAMES])


def _slices_frame(rows: list, marked):
    """Row dicts as the slices frame: SLICE_COLUMNS order, Int64 counts, stamp columns typed as in the quote file."""
    slices = pd.DataFrame(rows).reindex(columns=SLICE_COLUMNS)
    slices[COUNT_COLUMNS] = slices[COUNT_COLUMNS].astype("Int64")
    for column in STAMP_COLUMNS:
        slices[column] = slices[column].astype(marked[column].dtype)
    slices["valid"] = slices["valid"].astype(bool)
    return slices


def _print_summary(root: str, session_date, slices, points, seconds: float) -> None:
    """One line: expiries, how many ok and valid, out-of-the-money quotes per status, seconds."""
    per_status = ", ".join(f"{status} {count}" for status, count in points["status"].value_counts().items())
    print(
        f"rnd {root} {trading_calendar.parse_date(session_date)}: {len(slices)} expiries, "
        f"ok {int((slices['status'] == OK).sum())}, valid {int(slices['valid'].sum())}; "
        f"out-of-the-money quotes: {per_status or 'none'}; {seconds:.1f} s"
    )


def run_session(data_dir, root: str, session_date, settings: dict, expirations="*"):
    """Fit every requested expiry of one session and root; returns (slices, points) as DataFrames."""
    started = time.perf_counter()
    validate_settings(settings)
    curve = SMILES[settings["smile"]]
    loaded = quotes.load_session(data_dir, root, session_date)
    marked = quotes.mark(loaded, settings["min_bid"], settings["max_quote_age_seconds"])
    asof = quotes.snapshot_time(marked)
    settle = _settle(marked, root)
    rows, point_frames, previous = [], [], None
    for expiration in _chosen_expirations(marked, expirations):
        chain = marked[marked["expiration"] == expiration]
        row, points = _fit_expiration(chain, asof, settle, settings, curve)
        if row["status"] == OK:
            # each expiry is fitted on its own; only this check looks at its neighbour
            row["calendar_gap"] = np.nan if previous is None else checks.calendar_gap(
                curve, _params(row, curve), row["k_min"], row["k_max"],
                _params(previous, curve), previous["k_min"], previous["k_max"],
            )
            previous = row
        rows.append(row)
        if points is not None:
            point_frames.append(points)
    slices = _slices_frame(rows, marked)
    points = pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame(columns=POINT_COLUMNS)
    _print_summary(root, session_date, slices, points, time.perf_counter() - started)
    return slices, points
