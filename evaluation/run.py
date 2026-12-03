"""Store the closes, place each expiry's close inside its fitted and lognormal densities, then score each block."""
import collections
import numbers
import re
import time

import pandas as pd

from datapull import show_inventory, trading_calendar
from datapull.datasets import SETTLEMENT
from evaluation import closes, measures, plots, rows, sample, store
from rnd import pipeline
from rnd import store as density_store

FLAG_COUNTS = ("has_close", "passes_screen", "within_horizon", "in_extended", "in_strict")
BLOCK_METHOD = "evaluation.run.run"
SHOWN_MEASURES = ("centre", "width")


def _problem(check, *args) -> list:
    """The message of the ValueError check raises, as a one-item list; empty when it passes."""
    try:
        check(*args)
    except ValueError as error:
        return [str(error).replace("\n", "\n  ")]
    return []


def _name_problems(rules_name, source_run, root, index_symbol) -> list:
    """Problems with the rules name, the density run, the option root and the index symbol."""
    problems = []
    for label, value in (("rules_name", rules_name), ("source_run", source_run)):
        if not isinstance(value, str) or not re.fullmatch(store.NAME_PATTERN, value):
            problems.append(f"{label} must be lowercase letters, digits and underscores, got {value!r}")
    if not isinstance(root, str) or root not in SETTLEMENT:
        problems.append(f"root {root!r} has no settle type; known roots are {sorted(SETTLEMENT)}")
    if not isinstance(index_symbol, str) or not index_symbol:
        problems.append(f"index_symbol must be non-empty text, got {index_symbol!r}")
    return problems


def _is_date_text(value) -> bool:
    """True for a real calendar date written as YYYY-MM-DD."""
    if not isinstance(value, str) or re.fullmatch(sample.DATE_PATTERN, value) is None:
        return False
    return not _problem(trading_calendar.parse_date, value)


def _is_pair_of_dates(block) -> bool:
    """True for a tuple or list of two YYYY-MM-DD texts."""
    return isinstance(block, (tuple, list)) and len(block) == 2 and all(_is_date_text(day) for day in block)


def _block_problem(block, history_start, history_end) -> list:
    """Problems with one block: not a pair of dates, start after end, outside the history range, no session."""
    if not _is_pair_of_dates(block):
        return [f"block {block!r} must be a pair of 'YYYY-MM-DD' texts"]
    start, end = (trading_calendar.parse_date(day) for day in block)
    if start > end:
        return [f"block {block!r}: start is after end"]
    problems = []
    # a history range that does not parse is reported on its own, so only a readable one is compared
    if all(not _problem(trading_calendar.parse_date, day) for day in (history_start, history_end)):
        first, last = trading_calendar.parse_date(history_start), trading_calendar.parse_date(history_end)
        if start < first or end > last:
            problems.append(f"block {block!r} lies outside the history range {first} to {last}")
    try:
        if not trading_calendar.sessions_between(start, end):
            problems.append(f"block {block!r} holds no NYSE session")
    except ValueError as error:
        problems.append(f"block {block!r}: {error}")
    return problems


def _block_problems(blocks, history_start, history_end) -> list:
    """Problems with blocks: not a non-empty list, a block with a problem, a block given more than once."""
    if not isinstance(blocks, list) or not blocks:
        return [f"blocks must be a non-empty list of (start, end) pairs, got {blocks!r}"]
    problems = [problem for block in blocks for problem in _block_problem(block, history_start, history_end)]
    pairs = [tuple(trading_calendar.parse_date(day) for day in block) for block in blocks if _is_pair_of_dates(block)]
    repeated = [f"{start} to {end}" for (start, end), count in collections.Counter(pairs).items() if count > 1]
    return problems + ([f"blocks given more than once: {', '.join(repeated)}"] if repeated else [])


def _check_inputs(rules_name, source_run, root, index_symbol, history_start, history_end, rules, position_clip,
                  blocks, measure_settings, figures) -> list:
    """Raise one ValueError listing every problem with the inputs; returns the sessions of the history range."""
    problems = _name_problems(rules_name, source_run, root, index_symbol) + _problem(sample.validate_rules, rules)
    problems += _problem(measures.validate_settings, measure_settings)
    sessions = []
    try:
        sessions = trading_calendar.sessions_between(history_start, history_end)
    except ValueError as error:
        problems.append(f"HISTORY_START and HISTORY_END: {error}")
    else:
        if not sessions:
            problems.append(f"no NYSE session from HISTORY_START {history_start} to HISTORY_END {history_end}")
    if isinstance(position_clip, bool) or not isinstance(position_clip, numbers.Real) or not 0 < position_clip < 0.5:
        problems.append(f"position_clip must be a number strictly between 0 and 0.5, got {position_clip!r}")
    problems += _block_problems(blocks, history_start, history_end)
    if not isinstance(figures, bool):
        problems.append(f"figures must be True or False, got {figures!r}")
    if problems:
        raise ValueError("evaluation settings have problems:\n  " + "\n  ".join(problems))
    return sessions


def _spec_args(source_run: str, source: str, root: str, index_symbol: str, rules: dict, position_clip: float) -> dict:
    """What a row table depends on, saved with it; the history range is left out so it can move."""
    args = {"source_run": source_run, "source": source, "root": root, "index_symbol": index_symbol, **rules}
    args["excluded_sessions"] = sorted(rules["excluded_sessions"])
    args["position_clip"] = position_clip
    return args


def _flag_counts(table) -> dict:
    """Rows, status ok and each sample flag counted over one row table."""
    counts = {"rows": len(table), "ok": int((table["status"] == pipeline.OK).sum())}
    counts.update({flag: int(table[flag].sum()) for flag in FLAG_COUNTS})
    return counts


def _excluded_line(slices, rules: dict) -> str:
    """Each excluded session with its ok rows over all its rows in the history range."""
    parts = []
    for day in sorted(sample.excluded_sessions(slices, rules)):
        status = slices.loc[slices["asof_date"] == day, "status"]
        parts.append(f"{day} ok {int((status == pipeline.OK).sum())} of {len(status)}")
    return "excluded sessions: " + (", ".join(parts) or "none")


def _build_and_write(output_dir, rules_name, source_run, root, slices, stored_closes, source, rules, position_clip):
    """Build one source's row table, write it and print one line; returns its counts, flag counts and the table."""
    table = rows.build(slices, stored_closes, source, rules, position_clip)
    name = store.source_name(source_run, source)
    sessions_written = store.write_rows(output_dir, rules_name, name, root, table)
    counts = {"sessions": sessions_written, "rows": len(table), **rows.clip_counts(table, position_clip)}
    print(
        f"{source} ({name}): wrote {counts['sessions']} sessions, {counts['rows']} rows; "
        f"u past the clip {counts['clipped']}, scored rows with no log_density {counts['missing log_density']}"
    )
    return counts, _flag_counts(table), table


def _block_record(rules_name, source_run, root, index_symbol, history_start, history_end, rules, position_clip,
                  measure_settings) -> dict:
    """What every block's results depend on apart from the source and the block; saved in each _spec.json."""
    record = {
        "rules_name": rules_name, "source_run": source_run, "root": root, "index_symbol": index_symbol,
        "history_start": trading_calendar.parse_date(history_start).isoformat(),
        "history_end": trading_calendar.parse_date(history_end).isoformat(),
        **rules, "position_clip": position_clip, **measure_settings,
    }
    record["excluded_sessions"] = sorted(rules["excluded_sessions"])
    return record


def _block_rows(table, block):
    """Rows whose asof_date lies inside block, both ends included."""
    start, end = (trading_calendar.parse_date(day) for day in block)
    inside = (table["asof_date"] >= start) & (table["asof_date"] <= end)
    return table[inside].reset_index(drop=True)


def _block_results(block_rows, lognormal_rows, source: str, source_run: str, settings: dict, position_clip: float,
                   label: str) -> dict:
    """The CSV tables of one block and source by file name; raise when the block holds no group to score."""
    lines = measures.table(block_rows, settings, position_clip)
    if lines.empty:
        raise ValueError(
            f"{label} holds {len(block_rows)} rows and no group of {measures.MIN_GROUP_ROWS} or more rows in "
            f"either sample; there is nothing to score"
        )
    results = {
        store.COVERAGE_FILE: measures.coverage(block_rows), store.MEASURES_FILE: lines,
        store.BUCKETS_FILE: measures.bucket_shares(block_rows, settings),
    }
    if source == rows.FITTED:
        other_name = store.source_name(source_run, rows.LOGNORMAL)
        results[store.comparison_file(other_name)] = measures.comparison(block_rows, lognormal_rows, settings)
    return results


def _with_band(line) -> str:
    """An estimate and its band as text."""
    return f"{line['estimate']:.3f} [{line['band_low']:.3f}, {line['band_high']:.3f}]"


def _compact_table(lines, settings: dict) -> pd.DataFrame:
    """Strict sample, split all, headline distances: rows, effective and no-overlap rows, and three estimates."""
    shown_measures = (*SHOWN_MEASURES, measures.share_names(settings["tail_sizes"][0])[2])
    strict = lines[(lines["sample"] == measures.STRICT) & (lines["split"] == measures.ALL)
                   & lines["distance"].isin(settings["headline_distances"])]
    shown = []
    for distance, group in strict.groupby("distance"):
        by_measure = group.set_index("measure")
        centre = by_measure.loc["centre"]
        shown.append({
            "distance": distance, "rows": centre["rows"], "effective_rows": f"{centre['effective_rows']:.1f}",
            "no_overlap_rows": centre["no_overlap_rows"],
            **{measure: _with_band(by_measure.loc[measure]) for measure in shown_measures},
        })
    return pd.DataFrame(shown)


def _print_block(label: str, folder, block_rows, lines, settings: dict) -> None:
    """The block's folder, its compact table, headline distances with no group, and rows left out of a gap."""
    print(f"{label}: wrote {folder}")
    table = _compact_table(lines, settings)
    print(table.to_string(index=False) if not table.empty else "no strict group at a headline distance")
    shown = set(table["distance"]) if not table.empty else set()
    missing = [distance for distance in settings["headline_distances"] if distance not in shown]
    if missing:
        print(f"headline distances with no strict group, so no chart: {missing}")
    left_out = {key: count for key, count in measures.gap_rows_left_out(block_rows).items() if count}
    if left_out:
        print("rows left out of a gap measure: " + ", ".join(f"{key} {count}" for key, count in left_out.items()))


def _score_block(output_dir, built: dict, block, source: str, record: dict, settings: dict, position_clip: float,
                 figures: bool) -> None:
    """Score one block of one source, write its folder through a .part folder and print its compact table."""
    name = store.source_name(record["source_run"], source)
    start, end = (trading_calendar.parse_date(day).isoformat() for day in block)
    label = f"{source} ({name}), trade dates {start} to {end}"
    block_rows = _block_rows(built[source], block)
    results = _block_results(block_rows, _block_rows(built[rows.LOGNORMAL], block), source, record["source_run"],
                             settings, position_clip, label)
    folder = store.open_block(output_dir, record["rules_name"], name, block)
    for file_name, frame in results.items():
        store.write_table(folder, file_name, frame)
    spec = {"method": BLOCK_METHOD, "args": {**record, "source": source, "block_start": start, "block_end": end}}
    store.write_block_spec(folder, spec)
    if figures:
        plots.block_figures(results[store.MEASURES_FILE], results[store.BUCKETS_FILE], results[store.COVERAGE_FILE],
                            settings, f"{name}, trade dates {start} to {end}", folder)
    final = store.close_block(output_dir, record["rules_name"], name, block)
    _print_block(label, final, block_rows, results[store.MEASURES_FILE], settings)


def run(data_dir, output_dir, rules_name: str, source_run: str, root: str, index_symbol: str, history_start,
        history_end, rules: dict, position_clip: float, blocks: list, measure_settings: dict, figures: bool) -> dict:
    """Store missing closes, build and store both row tables, then score each block of trade dates for each source."""
    started = time.perf_counter()
    sessions = _check_inputs(rules_name, source_run, root, index_symbol, history_start, history_end, rules,
                             position_clip, blocks, measure_settings, figures)
    print(
        f"evaluation {rules_name}: density run {source_run}, root {root}, index {index_symbol}; "
        f"sessions {sessions[0].date} to {sessions[-1].date}, {len(sessions)} session(s)"
    )
    # every rules guard runs before anything is computed, so a mismatch stops the run with nothing written
    for source in rows.SOURCES:
        spec_args = _spec_args(source_run, source, root, index_symbol, rules, position_clip)
        store.ensure_rules(output_dir, rules_name, store.source_name(source_run, source), root, spec_args)
    closes.add_missing(data_dir, output_dir, root, index_symbol, history_start, history_end)
    stored_closes = closes.load(output_dir, index_symbol, history_start, history_end)
    slices = density_store.load_slices(output_dir, source_run, root, history_start, history_end,
                                       columns=rows.slice_columns())
    if slices.empty:
        raise ValueError(f"run {source_run} holds no slices rows for {root} from {history_start} to {history_end}")
    counts, built = {}, {}
    for source in rows.SOURCES:
        source_counts, flag_counts, built[source] = _build_and_write(output_dir, rules_name, source_run, root, slices,
                                                                     stored_closes, source, rules, position_clip)
        counts.update({f"{source} {label}": value for label, value in source_counts.items()})
    # the flags do not depend on the source, so the last table's counts stand for both
    counts.update(flag_counts)
    print(", ".join(f"{label} {value}" for label, value in flag_counts.items()))
    print(_excluded_line(slices, rules))
    record = _block_record(rules_name, source_run, root, index_symbol, history_start, history_end, rules,
                           position_clip, measure_settings)
    for block in blocks:
        for source in rows.SOURCES:
            _score_block(output_dir, built, block, source, record, measure_settings, position_clip, figures)
    print(f"done: wall time {time.perf_counter() - started:.1f} s")
    show_inventory(closes.folder(output_dir))
    for source in rows.SOURCES:
        show_inventory(store.source_folder(output_dir, rules_name, store.source_name(source_run, source)))
    return counts
