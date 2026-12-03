"""Build the state of every raw row, fit the normal state correction once per fit date, correct the raw rows with it,
and score the corrected rows block by block against raw and against other stored corrections."""
import re
import time

import numpy as np

from correction import apply, fits, scoring, state, store, training
from correction.normal import fit as normal_fit
from datapull import show_inventory, trading_calendar
from datapull.datasets import SETTLEMENT
from evaluation import rows
from evaluation import store as evaluation_store
from evaluation.measures import SAMPLES
from rnd.pipeline import OK

# levels at which the spread of shift and stretch over the corrected rows is printed
SPREAD_LEVELS = {"lowest": 0.0, "5%": 0.05, "median": 0.5, "95%": 0.95, "highest": 1.0}


def _names_ok(rules_name, source_run, correction_name) -> bool:
    """True when the three names are lowercase letters, digits and underscores."""
    return all(isinstance(value, str) and re.fullmatch(evaluation_store.NAME_PATTERN, value)
               for value in (rules_name, source_run, correction_name))


def _raw_folder_names(source_run: str) -> list:
    """Folder names of the raw sources of source_run."""
    return [evaluation_store.source_name(source_run, source) for source in rows.SOURCES]


def _name_problems(output_dir, rules_name, source_run, correction_name, root) -> list:
    """Problems with the names and the root, and a correction folder that is a raw source's or holds curves."""
    problems = []
    names = (("rules_name", rules_name), ("source_run", source_run), ("correction_name", correction_name))
    for label, value in names:
        if not isinstance(value, str) or not re.fullmatch(evaluation_store.NAME_PATTERN, value):
            problems.append(f"{label} must be lowercase letters, digits and underscores, got {value!r}")
    if not isinstance(root, str) or root not in SETTLEMENT:
        problems.append(f"root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    if problems:
        return problems
    folder_name = store.source_name(source_run, correction_name)
    if folder_name in _raw_folder_names(source_run):
        problems.append(f"correction folder {folder_name} is the folder of a raw source; choose another correction_name")
    elif store.holds_curves(output_dir, rules_name, source_run, correction_name):
        problems.append(f"correction folder {folder_name} holds curves of a curve correction; "
                        f"choose another correction_name")
    return problems


def _compare_problems(output_dir, rules_name, source_run, correction_name, root, compare_with) -> list:
    """Problems with compare_with: not a list of names, this correction, a repeat, a raw source, no stored rows."""
    if not isinstance(compare_with, list):
        return [f"compare_with must be a list of correction names, got {compare_with!r}"]
    problems = []
    check_disk = _names_ok(rules_name, source_run, correction_name) and isinstance(root, str)
    for name in compare_with:
        if not isinstance(name, str) or not re.fullmatch(evaluation_store.NAME_PATTERN, name):
            problems.append(f"compare_with: {name!r} is not a name of lowercase letters, digits and underscores")
        elif name == correction_name:
            problems.append(f"compare_with names this correction, {name}")
        elif check_disk and store.source_name(source_run, name) in _raw_folder_names(source_run):
            problems.append(f"compare_with: {store.source_name(source_run, name)} is a raw source, not a correction")
        elif check_disk and not store.has_rows(output_dir, rules_name, source_run, name, root):
            problems.append(
                f"compare_with: {name} has no stored corrected rows for {root} under rules {rules_name}; run "
                f"scripts/run_correction.py or scripts/run_state_correction.py with CORRECTION_NAME {name} first"
            )
    repeated = sorted({repr(name) for name in compare_with if compare_with.count(name) > 1})
    if repeated:
        problems.append(f"compare_with names {', '.join(repeated)} more than once")
    return problems


def _check_inputs(output_dir, rules_name, source_run, root, history_start, history_end, correction_name, settings,
                  blocks, compare_with, figures) -> tuple:
    """Raise one ValueError listing every problem; returns the history sessions, the fit dates and each block's settings."""
    name_problems = _name_problems(output_dir, rules_name, source_run, correction_name, root)
    problems = list(name_problems)
    try:
        fits.validate_settings(settings)
        settings_ok = True
    except ValueError as error:
        problems.append(str(error).replace("\n", "\n  "))
        settings_ok = False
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
    if sessions and settings_ok:
        try:
            dates = training.fit_dates(history_start, history_end, settings["refit"], settings["first_fit_date"])
        except ValueError as error:
            problems.append(f"fit dates: {error}")
        else:
            if settings["warm_up_fits"] >= len(dates):
                problems.append(f"warm_up_fits {settings['warm_up_fits']} is not below the {len(dates)} fit date(s)")
    block_problems = scoring.block_problems(blocks, history)
    problems += block_problems
    block_settings = []
    # the raw results are read only for valid names and blocks, so each block missing on disk is named on its own
    if not name_problems and not block_problems:
        block_settings, missing_blocks = scoring.raw_block_settings(output_dir, rules_name, source_run, blocks)
        problems += missing_blocks
    problems += _compare_problems(output_dir, rules_name, source_run, correction_name, root, compare_with)
    if not isinstance(figures, bool):
        problems.append(f"figures must be True or False, got {figures!r}")
    if problems:
        raise ValueError("state correction run inputs have problems:\n  " + "\n  ".join(problems))
    return sessions, dates, block_settings


def _missing_line(raw_rows, state_table, settings: dict) -> str:
    """Rows of the training sample with each state variable missing."""
    sample = raw_rows[SAMPLES[settings["training_sample"]]].to_numpy(dtype=bool)
    counts = [f"{name} {int(state_table[name].isna().to_numpy()[sample].sum())}" for name in state.VARIABLES]
    return f"{settings['training_sample']} sample rows ({int(sample.sum())}) with a missing variable: " + ", ".join(counts)


def _coefficient_line(fit_row, settings: dict) -> str:
    """A fit's coefficients with overlap errors in brackets, both steps, and its level."""
    if fit_row["status"] not in fits.FITTED_STATUSES:
        return f"fit date {fit_row['fit_date']}: status {fit_row['status']}, no coefficients"
    parts = []
    for step in normal_fit.STEPS:
        shown = []
        for term in normal_fit.terms(step, settings):
            name = normal_fit.column(step, term)
            shown.append(f"{term} {fit_row[name]:.4f} ({fit_row[name + normal_fit.ERROR_SUFFIX]:.4f})")
        parts.append(f"{step}: " + ", ".join(shown))
    return (f"fit date {fit_row['fit_date']} ({fit_row['status']}, {fit_row['training_rows']} rows): "
            + "; ".join(parts) + f"; level {fit_row[normal_fit.LEVEL]:.4f}")


def _print_fits(table, settings: dict) -> dict:
    """Fits by status, the first ok fit date, and the coefficients at the first ok and the last fit date."""
    counts = {status: int(count) for status, count in table["status"].value_counts().items()}
    print("fits by status: " + ", ".join(f"{status} {count}" for status, count in counts.items()))
    ok = table[table["status"] == OK]
    print(f"first fit date with status ok: {ok['fit_date'].iloc[0] if not ok.empty else 'none'}")
    if not ok.empty:
        print(_coefficient_line(ok.iloc[0], settings))
    print(_coefficient_line(table.iloc[-1], settings))
    return counts


def _spread_line(params) -> str:
    """Lowest, 5%, median, 95% and highest of shift and of stretch over the corrected rows."""
    corrected = params[params["reason"] == apply.CORRECTED]
    if corrected.empty:
        return "no corrected rows, so no spread of shift and stretch"
    parts = []
    for column in ("shift", "stretch"):
        values = np.quantile(corrected[column].to_numpy(dtype=float), list(SPREAD_LEVELS.values()))
        parts.append(f"{column} " + ", ".join(f"{label} {value:.4f}" for label, value in zip(SPREAD_LEVELS, values)))
    return f"over the {len(corrected)} corrected rows: " + "; ".join(parts)


def _pairs(output_dir, rules_name: str, source_run: str, root: str, history_start, history_end, corrected,
           compare_with: list) -> dict:
    """Each compared correction's name: (its folder name, this table, its stored rows), flags kept where both correct."""
    pairs = {}
    for name in compare_with:
        other = store.load_rows(output_dir, rules_name, source_run, name, root, history_start, history_end)
        pairs[name] = (store.source_name(source_run, name), *apply.matched_pair(corrected, other))
    return pairs


def run(output_dir, rules_name: str, source_run: str, root: str, history_start, history_end, correction_name: str,
        settings: dict, blocks: list, compare_with: list, figures: bool) -> dict:
    """Build the state, fit, correct and store the raw rows, then score each block against raw and other corrections."""
    started = time.perf_counter()
    sessions, dates, block_settings = _check_inputs(output_dir, rules_name, source_run, root, history_start,
                                                    history_end, correction_name, settings, blocks, compare_with,
                                                    figures)
    raw_name = store.raw_source_name(source_run)
    print(
        f"state correction {correction_name}: rules {rules_name}, raw source {raw_name}, root {root}; "
        f"sessions {sessions[0].date} to {sessions[-1].date}, {len(sessions)} session(s)"
    )
    position_clip = store.raw_position_clip(output_dir, rules_name, source_run, root)
    # the settings guard runs before anything is built, so a mismatch stops the run with nothing written
    store.ensure_state_settings(output_dir, rules_name, source_run, correction_name, root, history_start,
                                position_clip, settings)
    raw_rows = evaluation_store.load_rows(output_dir, rules_name, raw_name, root, history_start, history_end)
    if raw_rows.empty:
        raise ValueError(f"{raw_name} holds no rows for {root} from {history_start} to {history_end}")
    state_table = state.build(raw_rows, settings)
    state_files = store.write_state(output_dir, rules_name, source_run, correction_name, root, state_table)
    print(f"wrote {state_files} session(s) of state, {len(state_table)} rows")
    print(_missing_line(raw_rows, state_table, settings))
    print(f"fit dates: {len(dates)} ({settings['refit']}), {dates[0]} to {dates[-1]}; "
          f"centre {settings['centre_variables']}, width {settings['width_variables']}")
    fit_started = time.perf_counter()
    table = fits.fit_all(raw_rows, state_table, dates, settings)
    print(f"fitted {len(table)} fit date(s) in {time.perf_counter() - fit_started:.1f} s")
    written = store.write_fits(output_dir, rules_name, source_run, correction_name, root, table)
    folder = store.correction_folder(output_dir, rules_name, source_run, correction_name)
    print(f"wrote {written} fit date file(s) under {folder}")
    fit_counts = _print_fits(table, settings)
    params = fits.row_parameters(raw_rows, state_table, table, settings)
    param_files = store.write_params(output_dir, rules_name, source_run, correction_name, root, params)
    print(f"wrote {param_files} session(s) of row parameters")
    corrected = apply.corrected_from_parameters(raw_rows, params, store.NORMAL_METHOD, position_clip)
    # both guards run before any row file is written
    apply.check_no_look_ahead(raw_rows, params)
    apply.check_only_positions_changed(raw_rows, corrected, params)
    row_files = store.write_rows(output_dir, rules_name, source_run, correction_name, root, corrected)
    print(f"wrote {row_files} session(s) of corrected rows, {len(corrected)} rows")
    counts = scoring.correction_counts(raw_rows, corrected, params["reason"], position_clip)
    scoring.print_correction(counts, position_clip)
    print(_spread_line(params))
    pairs = _pairs(output_dir, rules_name, source_run, root, history_start, history_end, corrected, compare_with)
    tables = {"corrected": corrected, "baseline": apply.matched_baseline(raw_rows, corrected)}
    record = {
        "name": store.source_name(source_run, correction_name), "baseline": raw_name, "method": store.STATE_METHOD,
        "args": {**store.state_settings_args(rules_name, source_run, correction_name, root, history_start,
                                             position_clip, settings),
                 "history_end": trading_calendar.parse_date(history_end).isoformat()},
    }
    compared = {name: folder_name for name, (folder_name, _, _) in pairs.items()}
    for block, measure_settings in zip(blocks, block_settings):
        results = scoring.score_block(output_dir, rules_name, tables, block, measure_settings, record, position_clip,
                                      figures, pairs)
        scoring.print_block(results, raw_name, measure_settings, compared)
    print(f"done: wall time {time.perf_counter() - started:.1f} s")
    show_inventory(folder)
    return {"state rows": len(state_table), "state files": state_files, "fit dates": len(dates),
            "fit files": written, **fit_counts, "param files": param_files, "row files written": row_files, **counts}
