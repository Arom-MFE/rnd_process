"""Fit stored quote sessions root by root: a store run writes the results, a trial only prints them."""
import collections
import re
import time
from pathlib import Path

from datapull import show_inventory, storage, trading_calendar
from datapull.datasets import SETTLEMENT
from rnd import pipeline, plots, store

ALL_EXPIRATIONS = "*"
DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"
QUOTE_ASSET = "options"
QUOTE_NAME = "quote"
TRIALS_FOLDER = "rnd_trials"
FIGURES_FOLDER = "figures"
FIGURE_SUFFIX = ".png"
NO_QUOTE_FILE = "no quote file"
STORED = "skipped as stored"
SUMMARY_COUNTS = ("fitted", STORED, NO_QUOTE_FILE, "expiries", "ok", "valid")
TRIAL_COLUMNS = [
    "expiration", "forward", "points_used", "atm_vol_pct", "rms_vol_error_pct",
    "share_inside_spread", "variance_gap_pct", "g_min", "valid", "status",
]


def _problem(check, *args) -> list:
    """The message of the ValueError check raises, as a one-item list; empty when it passes."""
    try:
        check(*args)
    except ValueError as error:
        return [str(error).replace("\n", "\n  ")]
    return []


def _is_date_text(value) -> bool:
    """True for a real calendar date written as YYYY-MM-DD."""
    if not isinstance(value, str) or re.fullmatch(DATE_PATTERN, value) is None:
        return False
    return not _problem(trading_calendar.parse_date, value)


def _is_expirations(expirations) -> bool:
    """True for "*" or a non-empty list of YYYY-MM-DD texts."""
    if isinstance(expirations, str):
        return expirations == ALL_EXPIRATIONS
    return isinstance(expirations, list) and bool(expirations) and all(_is_date_text(e) for e in expirations)


def _roots_problems(roots) -> list:
    """Problems with roots: not a non-empty list, or roots with no settle type."""
    if not isinstance(roots, list) or not roots:
        return [f"roots must be a non-empty list of option roots, got {roots!r}"]
    unknown = [root for root in roots if root not in SETTLEMENT]
    return [f"roots {unknown} have no settle type; known roots are {sorted(SETTLEMENT)}"] if unknown else []


def _check_inputs(output_dir, run_name, roots, start, end, settings, expirations, figures, overwrite) -> list:
    """Raise one ValueError listing every problem with the inputs; returns the sessions from start to end."""
    problems = _problem(pipeline.validate_settings, settings) + _problem(store.run_folder, output_dir, run_name)
    problems += _roots_problems(roots)
    sessions = []
    try:
        sessions = trading_calendar.sessions_between(start, end)
    except ValueError as error:
        problems.append(f"START and END: {error}")
    else:
        if not sessions:
            problems.append(f"no NYSE session from START {start} to END {end}")
    if not _is_expirations(expirations):
        problems.append(f"expirations must be '*' or a non-empty list of 'YYYY-MM-DD' texts, got {expirations!r}")
    for label, value in (("figures", figures), ("overwrite", overwrite)):
        if not isinstance(value, bool):
            problems.append(f"{label} must be True or False, got {value!r}")
    if problems:
        raise ValueError("run settings have problems:\n  " + "\n  ".join(problems))
    return sessions


def _first_line(run_name: str, roots: list, sessions: list, expirations) -> str:
    """Run name, store or trial, roots, first and last session and the number of sessions."""
    if expirations == ALL_EXPIRATIONS:
        kind = "store run"
    else:
        kind = f"trial of expirations {', '.join(expirations)}; nothing is written to the store"
    return (
        f"rnd {run_name}: {kind}; roots {', '.join(roots)}; "
        f"sessions {sessions[0].date} to {sessions[-1].date}, {len(sessions)} session(s)"
    )


def _skip_reason(data_dir, output_dir, run_name: str, root: str, day, is_trial: bool, overwrite: bool) -> str:
    """Why a root and session is not fitted, or empty when it is to be fitted."""
    if not storage.has(data_dir, QUOTE_ASSET, root, QUOTE_NAME, day):
        return NO_QUOTE_FILE
    if not is_trial and not overwrite and store.has_session(output_dir, run_name, root, day):
        return STORED
    return ""


def _figure_folder(output_dir, run_name: str, root: str, day, is_trial: bool) -> Path:
    """One session's figure folder: under rnd_trials for a trial, under the run folder for a store run."""
    if is_trial:
        return Path(output_dir) / TRIALS_FOLDER / run_name / root / day.isoformat()
    return store.run_folder(output_dir, run_name) / FIGURES_FOLDER / root / day.isoformat()


def _draw_figures(slices, points, folder: Path) -> None:
    """One figure per expiry with status ok, named by its expiration."""
    fitted = slices[slices["status"] == pipeline.OK]
    for _, row in fitted.iterrows():
        plots.expiry_figure(row, points, folder / f"{row['expiration']}{FIGURE_SUFFIX}")
    print(f"figures: {len(fitted)} of {len(slices)} expiries drawn in {folder}")


def _count_fit(counts: collections.Counter, slices) -> None:
    """Add one fitted session and its expiries, ok and valid to the run's counts."""
    counts["fitted"] += 1
    counts["expiries"] += len(slices)
    counts["ok"] += int((slices["status"] == pipeline.OK).sum())
    counts["valid"] += int(slices["valid"].sum())


def _print_summary(counts: collections.Counter, seconds: float) -> None:
    """Root sessions fitted and skipped, expiries, ok and valid, and the run's seconds."""
    print(
        f"done: fitted {counts['fitted']}, {STORED} {counts[STORED]}, {NO_QUOTE_FILE} {counts[NO_QUOTE_FILE]}; "
        f"expiries {counts['expiries']}, ok {counts['ok']}, valid {counts['valid']}; {seconds:.1f} s"
    )


def run(data_dir, output_dir, run_name: str, roots: list, start, end, settings: dict, expirations, figures: bool,
        overwrite: bool) -> dict:
    """Fit every root and session from start to end; expirations "*" stores the results, a list is a trial."""
    started = time.perf_counter()
    sessions = _check_inputs(output_dir, run_name, roots, start, end, settings, expirations, figures, overwrite)
    is_trial = expirations != ALL_EXPIRATIONS
    print(_first_line(run_name, roots, sessions, expirations))
    if not is_trial:
        # every settings guard runs before the first fit, so a mismatch stops the run with nothing fitted
        for root in roots:
            store.ensure_settings(output_dir, run_name, root, settings)
    counts = collections.Counter()
    for session in sessions:
        for root in roots:
            reason = _skip_reason(data_dir, output_dir, run_name, root, session.date, is_trial, overwrite)
            if reason:
                counts[reason] += 1
                if reason == NO_QUOTE_FILE:
                    print(f"{root} {session.date}: {NO_QUOTE_FILE}")
                continue
            slices, points = pipeline.run_session(data_dir, root, session.date, settings, expirations)
            if is_trial:
                print(slices[TRIAL_COLUMNS].to_string(index=False))
            else:
                store.write_session(output_dir, run_name, root, session.date, slices, points, overwrite)
            if figures:
                _draw_figures(slices, points, _figure_folder(output_dir, run_name, root, session.date, is_trial))
            _count_fit(counts, slices)
    _print_summary(counts, time.perf_counter() - started)
    if not is_trial:
        show_inventory(store.run_folder(output_dir, run_name))
    return {label: counts[label] for label in SUMMARY_COUNTS}
