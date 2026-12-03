"""Score a corrected row table block by block: against the raw density on the same rows, and against other corrections."""
import re

import pandas as pd

from correction import apply, store
from datapull import trading_calendar
from evaluation import measures, plots, rows
from evaluation import store as evaluation_store
from evaluation.sample import DATE_PATTERN

# measures printed for the baseline and the corrected rows in each block's compact table
COMPACT_MEASURES = ("centre", "width", "gap_forward")
RAW_GAIN = "gain [band]"


def _is_date_text(value) -> bool:
    """True for a real calendar date written as YYYY-MM-DD."""
    if not isinstance(value, str) or re.fullmatch(DATE_PATTERN, value) is None:
        return False
    try:
        trading_calendar.parse_date(value)
    except ValueError:
        return False
    return True


def block_problems(blocks, history) -> list:
    """Problems with blocks: not pairs of date texts, start after end, outside history (first, last), repeats."""
    if not isinstance(blocks, list) or not blocks:
        return [f"blocks must be a non-empty list of (start, end) pairs, got {blocks!r}"]
    problems, seen = [], set()
    for block in blocks:
        if not (isinstance(block, (tuple, list)) and len(block) == 2 and all(_is_date_text(day) for day in block)):
            problems.append(f"block {block!r} must be a pair of 'YYYY-MM-DD' texts")
            continue
        start, end = (trading_calendar.parse_date(day) for day in block)
        if start > end:
            problems.append(f"block {block!r}: start is after end")
        elif history is not None and not (history[0] <= start and end <= history[1]):
            problems.append(f"block {block!r} lies outside the history range {history[0]} to {history[1]}")
        if (start, end) in seen:
            problems.append(f"block {block!r} is given more than once")
        seen.add((start, end))
    return problems


def raw_block_settings(output_dir, rules_name: str, source_run: str, blocks) -> tuple:
    """(measure settings of each block, problems): each block must be scored for the raw source already."""
    block_settings, problems = [], []
    # each block missing on disk is named on its own
    for block in blocks:
        try:
            block_settings.append(store.raw_measure_settings(output_dir, rules_name, source_run, block))
        except ValueError as error:
            problems.append(str(error).replace("\n", "\n  "))
    return block_settings, problems


def correction_counts(raw_rows, corrected, row_reasons, position_clip: float) -> dict:
    """Rows by reason, the corrected sample flags against the raw ones, and corrected u past the clip."""
    counts = {f"rows {reason}": int(count) for reason, count in row_reasons.value_counts().items()}
    for flag in apply.FLAG_COLUMNS:
        counts[f"corrected {flag}"] = int(corrected[flag].sum())
        counts[f"raw {flag}"] = int(raw_rows[flag].sum())
    counts["corrected u past the clip"] = rows.clip_counts(corrected, position_clip)["clipped"]
    return counts


def print_correction(counts: dict, position_clip: float) -> None:
    """Rows by reason, then the sample flags and the clip count of the corrected table."""
    by_reason = {label[len("rows "):]: count for label, count in counts.items() if label.startswith("rows ")}
    print("rows by reason: " + ", ".join(f"{reason} {count}" for reason, count in by_reason.items()))
    print(
        f"corrected rows in_strict {counts['corrected in_strict']} (raw {counts['raw in_strict']}), "
        f"in_extended {counts['corrected in_extended']} (raw {counts['raw in_extended']}); "
        f"corrected u past position_clip {position_clip} on {counts['corrected u past the clip']}"
    )


def block_rows(table, block):
    """Rows whose asof_date lies inside block, both ends included."""
    start, end = (trading_calendar.parse_date(day) for day in block)
    inside = (table["asof_date"] >= start) & (table["asof_date"] <= end)
    return table[inside].reset_index(drop=True)


def _block_results(corrected_rows, baseline_rows, settings: dict, position_clip: float, raw_name: str,
                   label: str) -> dict:
    """The CSV tables of one block by file name; raise when the block holds no group to score."""
    lines = measures.table(corrected_rows, settings, position_clip)
    if lines.empty:
        raise ValueError(
            f"{label} holds {len(corrected_rows)} rows and no group of {measures.MIN_GROUP_ROWS} or more corrected "
            f"rows in either sample; there is nothing to score"
        )
    return {
        evaluation_store.COVERAGE_FILE: measures.coverage(corrected_rows), evaluation_store.MEASURES_FILE: lines,
        evaluation_store.BUCKETS_FILE: measures.bucket_shares(corrected_rows, settings),
        store.BASELINE_FILE: measures.table(baseline_rows, settings, position_clip),
        # log density gain: corrected minus the raw density on the same rows
        evaluation_store.comparison_file(raw_name): measures.comparison(corrected_rows, baseline_rows, settings),
    }


def score_block(output_dir, rules_name: str, tables: dict, block, settings: dict, record: dict,
                position_clip: float, figures: bool, pairs=None) -> dict:
    """Score one block of the corrected rows and the matched baseline, written through a .part folder; returns the tables.

    pairs maps a compared correction's name to (its folder name, this table, its table), both from apply.matched_pair.
    """
    name, raw_name = record["name"], record["baseline"]
    start, end = (trading_calendar.parse_date(day).isoformat() for day in block)
    label = f"{name}, trade dates {start} to {end}"
    results = _block_results(block_rows(tables["corrected"], block), block_rows(tables["baseline"], block),
                             settings, position_clip, raw_name, label)
    # log density gain over another correction: this one minus the other, on the rows both correct
    for folder_name, this_table, other_table in (pairs or {}).values():
        results[evaluation_store.comparison_file(folder_name)] = measures.comparison(
            block_rows(this_table, block), block_rows(other_table, block), settings)
    folder = evaluation_store.open_block(output_dir, rules_name, name, block)
    for file_name, frame in results.items():
        evaluation_store.write_table(folder, file_name, frame)
    spec_args = {**record["args"], **settings, "source": store.CORRECTED_SOURCE, "baseline": raw_name,
                 "block_start": start, "block_end": end}
    if pairs is not None:
        spec_args["compared_with"] = list(pairs)
    evaluation_store.write_block_spec(folder, {"method": record["method"], "args": spec_args})
    if figures:
        plots.block_figures(results[evaluation_store.MEASURES_FILE], results[evaluation_store.BUCKETS_FILE],
                            results[evaluation_store.COVERAGE_FILE], settings, label, folder)
    final = evaluation_store.close_block(output_dir, rules_name, name, block)
    print(f"{label}: wrote {final}")
    return results


def _strict_lines(lines, measure: str):
    """Lines of one measure for the strict sample, split all, indexed by distance."""
    chosen = lines[(lines["sample"] == measures.STRICT) & (lines["split"] == measures.ALL) & (lines["measure"] == measure)]
    return chosen.set_index("distance")


def compact_table(results: dict, raw_name: str, distances: list, compared=None) -> pd.DataFrame:
    """Strict sample at the headline distances: rows, three measures for baseline and corrected, and each gain with its band.

    compared maps a compared correction's name to its folder name; each adds a gain column.
    """
    tables = {"baseline": results[store.BASELINE_FILE], "corrected": results[evaluation_store.MEASURES_FILE]}
    centre = _strict_lines(tables["corrected"], "centre")
    gain_files = {RAW_GAIN: evaluation_store.comparison_file(raw_name),
                  **{f"gain over {name} [band]": evaluation_store.comparison_file(folder_name)
                     for name, folder_name in (compared or {}).items()}}
    gains = {}
    for column, file_name in gain_files.items():
        comparison = results[file_name]
        gains[column] = comparison[comparison["sample"] == measures.STRICT].set_index("distance")
    shown = []
    for distance in [distance for distance in distances if distance in centre.index]:
        line = {"distance": distance, "rows": int(centre.loc[distance, "rows"])}
        for measure in COMPACT_MEASURES:
            for label, lines in tables.items():
                estimates = _strict_lines(lines, measure)["estimate"]
                line[f"{measure} {label}"] = f"{estimates[distance]:.3f}" if distance in estimates.index else ""
        for column, gain in gains.items():
            if distance in gain.index:
                band = gain.loc[distance]
                line[column] = f"{band['estimate']:.3f} [{band['band_low']:.3f}, {band['band_high']:.3f}]"
        shown.append(line)
    return pd.DataFrame(shown)


def print_block(results: dict, raw_name: str, settings: dict, compared=None) -> None:
    """The compact table of one block, and the headline distances with no strict group."""
    table = compact_table(results, raw_name, settings["headline_distances"], compared)
    print(table.to_string(index=False) if not table.empty else "no strict group at a headline distance")
    shown = set(table["distance"]) if not table.empty else set()
    missing = [distance for distance in settings["headline_distances"] if distance not in shown]
    if missing:
        print(f"headline distances with no strict group: {missing}")
