"""Fit one curve per fit date and distance, correct the raw rows with them, and score the corrected rows block by block."""
import re
import time

from correction import apply, curves, scoring, store, training
from correction.methods import METHODS
from datapull import show_inventory, trading_calendar
from datapull.datasets import SETTLEMENT
from evaluation import rows
from evaluation import store as evaluation_store
from evaluation.measures import SAMPLES
from rnd.pipeline import OK

# distances whose first ok fit date is printed, in trading days
SHOWN_DISTANCES = (1, 5, 10, 21, 42, 63, 126, 252)
# methods fitted as one curve per distance; the normal method is fitted by run_state
CURVE_METHODS = [name for name in METHODS if name != store.NORMAL_METHOD]


def _problem(check, *args) -> list:
    """The message of the ValueError check raises, as a one-item list; empty when it passes."""
    try:
        check(*args)
    except ValueError as error:
        return [str(error).replace("\n", "\n  ")]
    return []


def _name_problems(output_dir, rules_name, source_run, correction_name, root, method) -> list:
    """Problems with the names, the root, the method, and a correction folder that is a raw source's or a state one's."""
    problems = []
    names = (("rules_name", rules_name), ("source_run", source_run), ("correction_name", correction_name))
    for label, value in names:
        if not isinstance(value, str) or not re.fullmatch(evaluation_store.NAME_PATTERN, value):
            problems.append(f"{label} must be lowercase letters, digits and underscores, got {value!r}")
    names_ok = not problems
    if not isinstance(root, str) or root not in SETTLEMENT:
        problems.append(f"root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    if not isinstance(method, str) or method not in CURVE_METHODS:
        hint = "; the normal method is fitted by scripts/run_state_correction.py" if method == store.NORMAL_METHOD else ""
        problems.append(f"method must be one of {CURVE_METHODS}, got {method!r}{hint}")
    if isinstance(source_run, str) and isinstance(correction_name, str):
        folder_name = store.source_name(source_run, correction_name)
        raw_names = [evaluation_store.source_name(source_run, source) for source in rows.SOURCES]
        if folder_name in raw_names:
            problems.append(f"correction folder {folder_name} is the folder of a raw source; choose another correction_name")
        elif names_ok and store.holds_state_or_fits(output_dir, rules_name, source_run, correction_name):
            problems.append(f"correction folder {folder_name} holds the state or fits of a state correction; "
                            f"choose another correction_name")
    return problems


def _check_inputs(output_dir, rules_name, source_run, root, history_start, history_end, correction_name, method,
                  settings, blocks, figures) -> tuple:
    """Raise one ValueError listing every problem; returns the history sessions, the fit dates and each block's settings."""
    name_problems = _name_problems(output_dir, rules_name, source_run, correction_name, root, method)
    settings_problems = _problem(training.validate_settings, settings)
    problems = name_problems + settings_problems
    sessions, dates, history = [], [], None
    try:
        sessions = trading_calendar.sessions_between(history_start, history_end)
    except ValueError as error:
        problems.append(f"HISTORY_START and HISTORY_END: {error}")
    else:
        if not sessions:
            problems.append(f"no NYSE session from HISTORY_START {history_start} to HISTORY_END {history_end}")
        history = (trading_calendar.parse_date(history_start), trading_calendar.parse_date(history_end))
    # fit dates follow from the settings and the range, so they are checked only when both are readable
    if sessions and not settings_problems:
        try:
            dates = training.fit_dates(history_start, history_end, settings["refit"], settings["first_fit_date"])
        except ValueError as error:
            problems.append(f"fit dates: {error}")
        else:
            if not dates:
                problems.append(f"no fit date from first_fit_date {settings['first_fit_date']} to HISTORY_END {history_end}")
    block_problems = scoring.block_problems(blocks, history)
    problems += block_problems
    if not isinstance(figures, bool):
        problems.append(f"figures must be True or False, got {figures!r}")
    block_settings = []
    # the raw results are read only for valid names and blocks, so each block missing on disk is named on its own
    if not name_problems and not block_problems:
        block_settings, missing_blocks = scoring.raw_block_settings(output_dir, rules_name, source_run, blocks)
        problems += missing_blocks
    if problems:
        raise ValueError("correction run inputs have problems:\n  " + "\n  ".join(problems))
    return sessions, dates, block_settings


def _sample_line(raw_rows, settings: dict, position_clip: float) -> str:
    """Rows of the training sample, and how many of them have u past the clip."""
    u = raw_rows.loc[raw_rows[SAMPLES[settings["training_sample"]]].astype(bool), "u"]
    clipped = int(((u < position_clip) | (u > 1 - position_clip)).sum())
    return (f"training sample {settings['training_sample']}: {len(u)} rows; u past position_clip {position_clip} "
            f"on {clipped}, clipped before every fit")


def _status_counts(table) -> dict:
    """Curves per status, most common first."""
    return {status: int(count) for status, count in table["status"].value_counts().items()}


def _first_ok_line(table, max_distance: int) -> str:
    """The first fit date with status ok at each shown distance up to max_distance."""
    first_ok = table[table["status"] == OK].groupby("distance")["fit_date"].min()
    parts = [f"{distance} {first_ok.get(distance, 'none')}" for distance in SHOWN_DISTANCES if distance <= max_distance]
    return "first fit date with status ok, by distance: " + ", ".join(parts)


def run(output_dir, rules_name: str, source_run: str, root: str, history_start, history_end, correction_name: str,
        method: str, settings: dict, blocks: list, figures: bool) -> dict:
    """Fit the curves, correct and store the raw rows, then score each block against the matched baseline."""
    started = time.perf_counter()
    sessions, dates, block_settings = _check_inputs(output_dir, rules_name, source_run, root, history_start,
                                                    history_end, correction_name, method, settings, blocks, figures)
    raw_name = store.raw_source_name(source_run)
    print(
        f"correction {correction_name} ({method}): rules {rules_name}, raw source {raw_name}, root {root}; "
        f"sessions {sessions[0].date} to {sessions[-1].date}, {len(sessions)} session(s)"
    )
    position_clip = store.raw_position_clip(output_dir, rules_name, source_run, root)
    # the settings guard runs before any fit, so a mismatch stops the run with nothing written
    store.ensure_settings(output_dir, rules_name, source_run, correction_name, root, method, history_start,
                          position_clip, settings)
    raw_rows = evaluation_store.load_rows(output_dir, rules_name, raw_name, root, history_start, history_end)
    if raw_rows.empty:
        raise ValueError(f"{raw_name} holds no rows for {root} from {history_start} to {history_end}")
    print(f"fit dates: {len(dates)} ({settings['refit']}), {dates[0]} to {dates[-1]}")
    print(_sample_line(raw_rows, settings, position_clip))
    fit_started = time.perf_counter()
    table = curves.fit_all(raw_rows, dates, method, settings, position_clip)
    print(f"fitted {len(table)} curves, {settings['max_distance']} distances per fit date, "
          f"in {time.perf_counter() - fit_started:.1f} s")
    written = store.write_curves(output_dir, rules_name, source_run, correction_name, root, table)
    folder = store.correction_folder(output_dir, rules_name, source_run, correction_name)
    print(f"wrote {written} fit date file(s) under {folder}")
    status_counts = _status_counts(table)
    print("curves by status: " + ", ".join(f"{status} {count}" for status, count in status_counts.items()))
    print(_first_ok_line(table, settings["max_distance"]))
    assigned = curves.curve_for(table, raw_rows["asof_date"], raw_rows["sessions_to_expiry"])
    corrected = apply.corrected_rows(raw_rows, assigned, method, position_clip)
    # both guards run before any row file is written
    apply.check_no_look_ahead(raw_rows, assigned)
    apply.check_only_positions_changed(raw_rows, corrected, assigned)
    row_files = store.write_rows(output_dir, rules_name, source_run, correction_name, root, corrected)
    print(f"wrote {row_files} session(s) of corrected rows, {len(corrected)} rows")
    counts = scoring.correction_counts(raw_rows, corrected, apply.reasons(raw_rows, assigned, table), position_clip)
    scoring.print_correction(counts, position_clip)
    tables = {"corrected": corrected, "baseline": apply.matched_baseline(raw_rows, corrected)}
    record = {
        "name": store.source_name(source_run, correction_name), "baseline": raw_name, "method": store.METHOD,
        "args": {**store.settings_args(rules_name, source_run, correction_name, method, history_start, position_clip,
                                       settings),
                 "root": root, "history_end": trading_calendar.parse_date(history_end).isoformat()},
    }
    for block, measure_settings in zip(blocks, block_settings):
        results = scoring.score_block(output_dir, rules_name, tables, block, measure_settings, record, position_clip,
                                      figures)
        scoring.print_block(results, raw_name, measure_settings)
    print(f"done: wall time {time.perf_counter() - started:.1f} s")
    show_inventory(folder)
    return {"fit dates": len(dates), "curves": len(table), "files written": written, **status_counts,
            "row files written": row_files, **counts}
