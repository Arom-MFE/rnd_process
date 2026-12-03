"""Draw chosen stored expiries, raw against corrected, after checking the rebuilt values against the stored rows."""
import re

import numpy as np
import pandas as pd

from correction import curves, density, plots, store
from correction.methods import METHODS
from datapull import storage, trading_calendar
from datapull.datasets import SETTLEMENT
from evaluation import store as evaluation_store
from evaluation.sample import DATE_PATTERN
from rnd import store as rnd_store
from rnd.pipeline import OK

# largest difference between a rebuilt value and the stored one that still counts as the same value
CONSISTENCY_TOLERANCE = 1e-9
GUARDED_COLUMNS = ("q_forward", "q_spot", "u", "log_density")
SPEC_KEYS = ("method", "position_clip", "history_start")
STORED_KINDS = ("slice", density.RAW, density.CORRECTED)


def _is_date_text(value) -> bool:
    """True for a real calendar date written as YYYY-MM-DD."""
    if not isinstance(value, str) or re.fullmatch(DATE_PATTERN, value) is None:
        return False
    try:
        trading_calendar.parse_date(value)
    except ValueError:
        return False
    return True


def _session_problems(day: str) -> list:
    """A problem when the trade date is not an NYSE session of the loaded calendar; empty otherwise."""
    try:
        is_session = trading_calendar.session_on(day) is not None
    except ValueError as error:
        return [f"trade date {day}: {error}"]
    return [] if is_session else [f"trade date {day} is not an NYSE session"]


def _expiry_problems(expiries) -> list:
    """Problems with expiries: not a non-empty list of date text pairs, a trade date off session, repeats."""
    if not isinstance(expiries, list) or not expiries:
        return [f"expiries must be a non-empty list of (trade date, expiration) pairs, got {expiries!r}"]
    problems, seen = [], set()
    for pair in expiries:
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2 and all(_is_date_text(day) for day in pair)):
            problems.append(f"pair {pair!r} must be two 'YYYY-MM-DD' texts: trade date, expiration")
        elif tuple(pair) in seen:
            problems.append(f"pair {tuple(pair)!r} is given more than once")
        else:
            problems += _session_problems(pair[0])
            seen.add(tuple(pair))
    return problems


def _check_inputs(rules_name, source_run, correction_name, root, expiries) -> None:
    """Raise one ValueError listing every problem with the names, the root and the pairs."""
    problems = []
    for label, value in (("rules_name", rules_name), ("source_run", source_run), ("correction_name", correction_name)):
        if not isinstance(value, str) or not re.fullmatch(evaluation_store.NAME_PATTERN, value):
            problems.append(f"{label} must be lowercase letters, digits and underscores, got {value!r}")
    if not isinstance(root, str) or root not in SETTLEMENT:
        problems.append(f"root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    problems += _expiry_problems(expiries)
    if problems:
        raise ValueError("correction figure inputs have problems:\n  " + "\n  ".join(problems))


def _stored_settings(output_dir, rules_name: str, source_run: str, correction_name: str, root: str) -> dict:
    """method, position_clip and history_start from the stored curves spec; raise when there is none."""
    folder = store.correction_folder(output_dir, rules_name, source_run, correction_name)
    try:
        spec = storage.read_spec(folder, store.ASSET, root, store.NAME)
    except FileNotFoundError as error:
        raise ValueError(
            f"no stored curves of {store.source_name(source_run, correction_name)} for {root} under rules "
            f"{rules_name}: {error}; run scripts/run_correction.py with these names first"
        ) from error
    args = spec["args"]
    if spec["method"] != store.METHOD or args.get("method") not in METHODS:
        raise ValueError(f"the curves spec under {folder} is not a correction spec with a known method: {spec!r}")
    return {key: args[key] for key in SPEC_KEYS}


def _one_row(frame, expiration: str):
    """The row of frame with this expiration, or None; raise if several rows share it."""
    if frame.empty:
        return None
    match = frame[frame["expiration"] == expiration]
    if len(match) > 1:
        raise ValueError(f"{len(match)} stored rows share expiration {expiration} on one trade date")
    return match.iloc[0] if len(match) else None


def _load_day(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, day: str) -> dict:
    """The stored slices, raw rows and corrected rows of one trade date."""
    return {
        "slice": rnd_store.load_slices(output_dir, source_run, root, day, day),
        density.RAW: evaluation_store.load_rows(output_dir, rules_name, store.raw_source_name(source_run), root, day, day),
        density.CORRECTED: store.load_rows(output_dir, rules_name, source_run, correction_name, root, day, day),
    }


def _stored_problems(record: dict) -> list:
    """Problems with a pair's stored slice and rows."""
    problems = []
    if record["slice"] is None:
        problems.append(f"{record['label']}: no stored slice")
    elif record["slice"]["status"] != OK:
        problems.append(f"{record['label']}: the stored slice has status {record['slice']['status']!r}")
    missing = [kind for kind in (density.RAW, density.CORRECTED) if record[kind] is None]
    if missing:
        problems.append(f"{record['label']}: no stored {' or '.join(missing)} row")
    return problems


def _curve_problem(record: dict, table) -> str:
    """Why a pair has no curve with status ok in force on its trade date, or empty when it has one."""
    curve, day, distance = record["curve"], record["asof_date"], record[density.CORRECTED]["sessions_to_expiry"]
    if curve is not None and curve["status"] == OK:
        return ""
    if table.empty or day < min(table["fit_date"]):
        return f"{record['label']}: no curve, no fit date on or before {day}"
    if pd.isna(curve["status"]):
        return (f"{record['label']}: no curve at distance {distance}; the curves run from distance "
                f"{table['distance'].min()} to {table['distance'].max()}")
    return (f"{record['label']}: the curve of fit date {curve['fit_date']} at distance {distance} has status "
            f"{curve['status']!r}, not {OK!r}")


def _assign_curves(output_dir, rules_name, source_run, correction_name, root, records: list, history_start) -> list:
    """Put the curve in force on each record with a stored row; returns the problems of the records with no ok curve."""
    with_row = [record for record in records if record[density.CORRECTED] is not None]
    if not with_row:
        return []
    start, last_day = trading_calendar.parse_date(history_start), max(record["asof_date"] for record in with_row)
    # one load up to the latest trade date: curve_for only takes fit dates on or before each row's own trade date
    table = (store.load_curves(output_dir, rules_name, source_run, correction_name, root, start, last_day)
             if last_day >= start else pd.DataFrame())
    if table.empty:
        assigned = [None] * len(with_row)
    else:
        found = curves.curve_for(table, [record["asof_date"] for record in with_row],
                                 [record[density.CORRECTED]["sessions_to_expiry"] for record in with_row])
        assigned = [curve for _, curve in found.iterrows()]
    for record, curve in zip(with_row, assigned):
        record["curve"] = curve
    return [problem for problem in (_curve_problem(record, table) for record in with_row) if problem]


def _gather(output_dir, rules_name, source_run, correction_name, root, expiries, history_start) -> list:
    """Each pair's stored slice, raw row, corrected row and curve; raise listing every pair that lacks one."""
    days = {}
    for day, _ in expiries:
        if day not in days:
            days[day] = _load_day(output_dir, rules_name, source_run, correction_name, root, day)
    records = [
        {"label": f"{root} trade date {day}, expiration {expiration}", "asof_date": trading_calendar.parse_date(day),
         "expiration": expiration, "curve": None,
         **{kind: _one_row(days[day][kind], expiration) for kind in STORED_KINDS}}
        for day, expiration in expiries
    ]
    problems = [problem for record in records for problem in _stored_problems(record)]
    problems += _assign_curves(output_dir, rules_name, source_run, correction_name, root, records, history_start)
    if problems:
        raise ValueError("these expiries cannot be drawn:\n  " + "\n  ".join(problems))
    return records


def rebuilt_values(slice_row, row, params, method_name: str, position_clip: float) -> dict:
    """The corrected q_forward and q_spot, and u and log_density when closed, rebuilt from the slice and the curve."""
    method = METHODS[method_name]
    values = dict.fromkeys(GUARDED_COLUMNS, np.nan)
    values["q_forward"] = float(density.corrected_distribution(slice_row, params, method_name, slice_row["forward"]))
    if np.isfinite(row["spot"]):
        values["q_spot"] = float(density.corrected_distribution(slice_row, params, method_name, row["spot"]))
    if np.isfinite(row["close"]):
        # the raw position is clipped before the curve is applied, as in the stored rows
        clipped = np.clip(rnd_store.distribution_from_row(slice_row, row["close"]), position_clip, 1 - position_clip)
        values["u"] = float(method.distribution(clipped, params))
        # corrected log density = raw log density plus the curve's log density at the clipped raw position
        raw_log_density = np.log(rnd_store.density_from_row(slice_row, row["close"]))
        values["log_density"] = float(raw_log_density + method.log_density(clipped, params))
    return values


def raw_values(slice_row, row) -> dict:
    """The raw q_forward and q_spot rebuilt from the slice."""
    values = {"q_forward": float(rnd_store.distribution_from_row(slice_row, slice_row["forward"])), "q_spot": np.nan}
    if np.isfinite(row["spot"]):
        values["q_spot"] = float(rnd_store.distribution_from_row(slice_row, row["spot"]))
    return values


def check_against_stored(label: str, side: str, rebuilt: dict, stored_row) -> list:
    """Columns of rebuilt checked against stored_row where it holds a value; raise naming each one that differs."""
    checked, mismatches = [], []
    for column, value in rebuilt.items():
        if pd.isna(stored_row[column]):
            continue
        stored = float(stored_row[column])
        checked.append(column)
        if not abs(value - stored) <= CONSISTENCY_TOLERANCE:
            mismatches.append(f"{side} {column}: rebuilt {value!r}, stored {stored!r}")
    if mismatches:
        raise ValueError(
            f"{label}: rebuilt values differ from the stored {side} row by more than {CONSISTENCY_TOLERANCE}:\n  "
            + "\n  ".join(mismatches)
        )
    return checked


def _check_record(record: dict, settings: dict) -> list:
    """The stored values checked for one pair, each named with its side; raw is checked too when the expiry is open."""
    method_name, slice_row = settings["method"], record["slice"]
    params = density.curve_params(record["curve"], method_name)
    corrected_row = record[density.CORRECTED]
    rebuilt = rebuilt_values(slice_row, corrected_row, params, method_name, settings["position_clip"])
    checked = [f"{density.CORRECTED} {column}"
               for column in check_against_stored(record["label"], density.CORRECTED, rebuilt, corrected_row)]
    if not np.isfinite(corrected_row["close"]):
        # an open expiry has no corrected position stored, so the raw side is what can be checked
        raw = check_against_stored(record["label"], density.RAW, raw_values(slice_row, record[density.RAW]),
                                   record[density.RAW])
        checked += [f"{density.RAW} {column}" for column in raw]
    return checked


def _labelled(label: str, error: ValueError) -> str:
    """The error's message, starting with the pair's label once."""
    message = str(error)
    # check_against_stored already names the pair; other errors do not
    text = message if message.startswith(label) else f"{label}: {message}"
    return text.replace("\n", "\n  ")


def _rebuild_all(records: list, settings: dict) -> None:
    """Summary and checked columns of every pair; raise listing every pair that fails, before any figure is drawn."""
    failures = []
    for record in records:
        try:
            params = density.curve_params(record["curve"], settings["method"])
            strikes = plots.strike_grid(record["slice"])
            record["summary"] = density.summary(record["slice"], params, settings["method"], strikes)
            record["checked"] = _check_record(record, settings)
        except ValueError as error:
            failures.append(_labelled(record["label"], error))
    if failures:
        raise ValueError("rebuilt densities fail their checks:\n  " + "\n  ".join(failures))


def _summary_text(summary: dict) -> str:
    """Median, 5%, 95% and the chance below the forward of each side, on one line."""
    return "; ".join(
        f"{side} median {numbers['median']:.1f}, 5% {numbers['quantile_05']:.1f}, 95% {numbers['quantile_95']:.1f}, "
        f"below forward {numbers['below_forward']:.3f}"
        for side, numbers in summary.items()
    )


def _checked_text(record: dict) -> str:
    """What the guard checked for one pair, and that an open expiry is drawn without its close."""
    checked = "checked " + (", ".join(record["checked"]) if record["checked"] else "nothing")
    if np.isfinite(record[density.CORRECTED]["close"]):
        return checked
    return f"no close yet, so the stored corrected row holds no position; drawn without the close; {checked}"


def _result_row(record: dict, root: str, file_path) -> dict:
    """One row of the returned table: the pair, its distance and curve, the summary numbers and the figure path."""
    row = record[density.CORRECTED]
    numbers = {f"{side}_{name}": value for side, values in record["summary"].items() for name, value in values.items()}
    return {
        "root": root, "asof_date": record["asof_date"], "expiration": record["expiration"],
        "sessions_to_expiry": int(row["sessions_to_expiry"]), "calendar_days": int(row["calendar_days"]),
        "fit_date": record["curve"]["fit_date"], "closed": bool(np.isfinite(row["close"])), **numbers,
        "checked": ", ".join(record["checked"]), "figure": str(file_path),
    }


def draw(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, expiries: list) -> pd.DataFrame:
    """Rebuild, check and draw each (trade date, expiration) pair from what is stored; returns one row per pair."""
    _check_inputs(rules_name, source_run, correction_name, root, expiries)
    settings = _stored_settings(output_dir, rules_name, source_run, correction_name, root)
    folder_name = store.source_name(source_run, correction_name)
    print(f"correction figures {folder_name} ({settings['method']}): rules {rules_name}, root {root}, "
          f"{len(expiries)} expiries")
    records = _gather(output_dir, rules_name, source_run, correction_name, root, expiries, settings["history_start"])
    _rebuild_all(records, settings)
    rows = []
    for record in records:
        file_path = store.figure_path(output_dir, rules_name, source_run, correction_name, root, record["asof_date"],
                                      record["expiration"])
        plots.density_figure(record["slice"], record[density.RAW], record["curve"], settings["method"],
                             record["summary"], folder_name, file_path)
        print(f"wrote {file_path}: {_summary_text(record['summary'])}; {_checked_text(record)}")
        rows.append(_result_row(record, root, file_path))
    return pd.DataFrame(rows)
