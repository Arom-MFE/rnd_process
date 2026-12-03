"""Tables and figures of several sources side by side: the raw density and its corrections, read from stored blocks.

Every table function has a twin ending in _values that returns the numbers behind the table, unrounded.
"""
import contextlib
import io
import textwrap

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from correction import density, figures, plots, report, store
from correction.methods import METHODS
from evaluation import measures
from evaluation import store as evaluation_store
from rnd import store as rnd_store

# key of the raw density in the mapping sources returns
RAW = "raw"

# measure names as stored, and the log score gain, which lives in the comparison files
CENTRE = "centre"
WIDTH = "width"
INSIDE = "share_inside_90"
GAP_FORWARD = "gap_forward"
GAP_SPOT = "gap_spot"
GAIN = "gain"
LABELS = {CENTRE: "Centre", WIDTH: "Width", INSIDE: "Inside 90%", GAP_FORWARD: "Below-forward gap",
          GAP_SPOT: "Below-spot gap", GAIN: "Log score gain"}
UNITS = {CENTRE: "unitless", WIDTH: "unitless", INSIDE: "share", GAP_FORWARD: "share", GAP_SPOT: "share",
         GAIN: "unitless"}
READINGS = {
    CENTRE: "Mean of z; above the right value the close landed higher inside the density than priced.",
    WIDTH: "Variance of z; above the right value the density was too narrow.",
    INSIDE: "Share of closes with u from 0.05 to 0.95; below the right value the tails were reached more often "
            "than priced.",
    GAP_FORWARD: "Share of closes at or below the forward minus its average priced probability; below the right "
                 "value that happened less often than priced.",
}
# the measures of each table and figure
ACCURACY_MEASURES = (CENTRE, WIDTH, INSIDE, GAP_FORWARD, GAP_SPOT)
SHORT_MEASURES = (CENTRE, WIDTH, GAP_FORWARD, GAP_SPOT)
CURVE_MEASURES = (CENTRE, WIDTH, INSIDE, GAP_FORWARD)
PAIR_MEASURES = (CENTRE, WIDTH, GAP_FORWARD)
SPLIT_MEASURES = (CENTRE, WIDTH)
SCORE_MEASURES = (CENTRE, WIDTH, GAP_FORWARD, GAP_SPOT)
SPLIT_LABELS = {measures.NO_CLOSED_DAYS: "No closed day", measures.CLOSED_DAYS_INSIDE: "Closed days inside"}
ROWS_LABEL = "Rows"
DISTANCES_LABEL = "Distances"
DISTANCE_INDEX = "Distance (trading days)"
SPLIT_INDEX = "Closed days"
SOURCE_INDEX = "Density"
BLOCK_INDEX = "Measure"
CORRECTION_INDEX = "Correction"

# the numbers behind one table cell; a cell shows a count, or an estimate with or without its band
COUNT = "count"
ESTIMATE = "estimate"
LOW = "band_low"
HIGH = "band_high"
# True when the band leaves out the right value, or 0 for a gain
MISSES = "misses"
PARTS = (COUNT, ESTIMATE, LOW, HIGH, MISSES)

# one colour and line style per source, in every figure: the raw density first, then the corrections in order
RAW_STYLE = {"color": "#0b0b0b", "linestyle": "solid"}
CORRECTION_STYLES = (
    {"color": "#2a78d6", "linestyle": "dashed"},
    {"color": "#eb6834", "linestyle": "dashdot"},
    {"color": "#1baf7a", "linestyle": "dotted"},
)
# fixed y limits per measure, so figures compare by eye; every estimate line must lie inside them, a band may not
Y_LIMITS = {CENTRE: (-0.6, 0.9), WIDTH: (0.4, 1.6), INSIDE: (0.7, 1.0), GAP_FORWARD: (-0.35, 0.2), GAIN: (-0.3, 0.3)}

# figures
ONE_PANEL_SIZE_INCHES = (10, 6.2)
FOUR_PANEL_SIZE_INCHES = (12, 9.6)
DENSITY_SIZE_INCHES = (11, 6.6)
LINE_WIDTH = 1.8
GUIDE_WIDTH = 1.0
GRID_WIDTH = 0.6
BAND_ALPHA = 0.18
BAR_WIDTH = 0.8
# bars keep the source's colour but lighter, so the dashed line on top of them stays visible
BAR_ALPHA = 0.55
LEGEND_COLUMNS = 4
TITLE_SIZE = 13
NOTE_SIZE = 9.5
# a note line holds about this many characters per inch of figure width at NOTE_SIZE
NOTE_CHARACTERS_PER_INCH = 14
TEXT_COLOR = "#0b0b0b"
GUIDE_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"
X_LABEL = "distance (trading days, log scale)"
RIGHT_LABEL = "right value"
NO_GAIN_LABEL = "0: no gain"
# the three levels marked on a density, each a thin grey line with its own style
LEVEL_STYLES = {"forward": "dashed", "spot": "dotted", "close": "solid"}

# bucket figures: one y axis for every panel of every bucket figure, holding every stored bar of both windows
# with room above the tallest for the row count
BUCKET_Y_LIMIT = 0.30
BUCKET_Y_STEP = 0.1
BUCKET_X_TICKS = (0, 0.5, 1)
BUCKET_WIDTH_INCHES = 14
BUCKET_ROW_INCHES = 1.7
# room for the title, the column titles and the x axis under the panels
BUCKET_FRAME_INCHES = 1.1
# the footer under the panels: one legend line, then the note at NOTE_SIZE
BUCKET_LEGEND_INCHES = 0.4
NOTE_LINE_INCHES = 0.17
COUNT_SIZE = 8
# where the row count sits inside a panel, in panel fractions from its lower left corner
COUNT_POSITION = (0.04, 0.95)
BUCKET_X_LABEL = "position of the close u, low outcomes on the left"
BUCKET_Y_LABEL = "Share of closes (share)"
BUCKET_NOTE = (
    "Each panel: the share of the closes in each tenth of u, all rows of the {sample} sample, with its row count n. "
    "Bars above the dashed line mean closes landed there more often than priced, so the density put too little "
    "weight there; bars below mean too much weight. Low outcomes are on the left. Rising bars mean the density sits "
    "too low, a U shape that it is too narrow, a hump that it is too wide."
)
BUCKET_ROWS_NOTE = (
    "The raw row covers every trade date of the window while each correction covers only the rows it corrects, "
    "which start after its first usable fit and leave out any row it cannot correct, so the rows differ, and the "
    "counts in the panels show by how much."
)

# tables
DECIMALS = 3
LEVEL_DECIMALS = 1
PRICE_DECIMALS = 2
MISS_COLOR = "#f6d0b5"
# a shaded cell sets its text colour with its background, so it stays readable on a dark notebook theme
MISS_SHADE = f"background-color: {MISS_COLOR}; color: {TEXT_COLOR}; font-weight: bold"
CAPTION_STYLE = [{"selector": "caption", "props": "caption-side: top; text-align: left; padding-bottom: 6px"}]

# the expiry of the density section
CASE_COLUMNS = ["Trade date", "Expiration", "Distance (trading days)", "Calendar days", "Forward", "Spot", "Close"]
PARAM_LABELS = {"shape_low": "Low-end shape a", "shape_high": "High-end shape b", "shift": "Shift",
                "stretch": "Stretch"}
FIT_DATE_COLUMN = "Fit date in force"
CHANCE_COLUMNS = {"q_forward": "Chance below the forward", "q_spot": "Chance below the spot"}
POINT_COLUMNS = {"quantile_05": "5% point", "median": "50% point", "quantile_95": "95% point"}
POSITION_COLUMN = "Position of the close"
LOG_DENSITY_COLUMN = "Log density at the close"
DENSITY_GAIN_COLUMN = "Gain over raw"


def _window_text(spec: dict) -> str:
    """The block of a source as 'start to end'."""
    return f"{spec['block_start']} to {spec['block_end']}"


def _level_text(spec: dict) -> str:
    """The confidence level of a block as percent text, e.g. 95%."""
    return f"{spec['confidence_level']:.0%}"


def _check_same_settings(entries: list) -> None:
    """Raise unless every source was scored with the same measure settings and position clip."""
    keys = [*measures.SETTING_KEYS, "position_clip"]
    first = entries[0]
    for entry in entries[1:]:
        differ = [key for key in keys if entry["spec"].get(key) != first["spec"].get(key)]
        if differ:
            raise ValueError(f"{entry['name']} and {first['name']} were scored with different settings in {differ}; "
                             f"their bands cannot sit side by side")


def _source(name: str, style: dict, results: dict, baseline=None, gain=None) -> dict:
    """One source: its name, style, block spec, measures and bucket shares, and for a correction baseline and gain."""
    return {"name": name, "style": style, "spec": results["spec"], "lines": results["measures"],
            "buckets": results["bucket_shares"], "baseline": baseline, "gain": gain}


def raw_source(output_dir, rules_name: str, source_run: str, window, name: str) -> dict:
    """The raw density's stored block for window, as a source."""
    results = evaluation_store.load_block(output_dir, rules_name, store.raw_source_name(source_run), window)
    return _source(name, RAW_STYLE, results)


def sources(output_dir, rules_name: str, source_run: str, window, raw_name: str, corrections: dict) -> dict:
    """The raw density and each correction for window, keyed by RAW and the correction names, raw first."""
    if len(corrections) > len(CORRECTION_STYLES):
        raise ValueError(f"at most {len(CORRECTION_STYLES)} corrections have a style, got {list(corrections)}")
    loaded = {RAW: raw_source(output_dir, rules_name, source_run, window, raw_name)}
    for (correction_name, name), style in zip(corrections.items(), CORRECTION_STYLES):
        results = store.load_block(output_dir, rules_name, source_run, correction_name, window)
        loaded[correction_name] = _source(name, style, results, results["baseline"], results["comparison"])
    _check_same_settings(list(loaded.values()))
    return loaded


def confidence_level(sources: dict) -> float:
    """The confidence level every band of the sources was computed at, read from the stored spec."""
    return sources[RAW]["spec"]["confidence_level"]


def heading(raw_full: dict, sources: dict, sample: str) -> str:
    """One line naming the sample, both windows, the confidence level and the position clip, all from the specs."""
    _check_same_settings([raw_full, *sources.values()])
    spec = raw_full["spec"]
    return (f"Sample {sample}. Raw accuracy: trade dates {_window_text(spec)}. Corrections and comparisons: trade "
            f"dates {_window_text(sources[RAW]['spec'])}. Every band: {_level_text(spec)} level. Position clip c: "
            f"{spec['position_clip']:g}. All read from the stored block specs.")


def _quietly(load, *args, **kwargs):
    """load(*args, **kwargs) with the line the storage loaders print kept out of the output."""
    # curves, fits and params are stored on some sessions only, so that line lists sessions with no file by design
    with contextlib.redirect_stdout(io.StringIO()):
        return load(*args, **kwargs)


def load_curves(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, window):
    """The stored curves of a curve correction with fit dates in window, (start, end)."""
    return _quietly(store.load_curves, output_dir, rules_name, source_run, correction_name, root, *window)


def load_fits(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, window):
    """The stored fits of a state correction with fit dates in window, (start, end)."""
    return _quietly(store.load_fits, output_dir, rules_name, source_run, correction_name, root, *window)


def regression_tables(output_dir, rules_name: str, source_run: str, root: str, correction_name: str, fit_date,
                      confidence_level: float) -> list:
    """report.regression_tables, with the load line of the stored fit kept out of the output."""
    return _quietly(report.regression_tables, output_dir, rules_name, source_run, root, correction_name, fit_date,
                    confidence_level)


def _corrections(sources: dict) -> list:
    """The correction sources in order."""
    return [source for key, source in sources.items() if key != RAW]


def _by_distance(chosen, label: str) -> pd.DataFrame:
    """Lines indexed by distance in order; raise on a repeated distance."""
    indexed = chosen.set_index("distance").sort_index()
    if indexed.index.has_duplicates:
        raise ValueError(f"{label}: lines repeat a distance")
    return indexed


def _lines(lines, sample: str, measure: str, label: str, split: str = measures.ALL) -> pd.DataFrame:
    """Stored lines of one sample, split and measure indexed by distance; raise when there are none."""
    chosen = lines[(lines["sample"] == sample) & (lines["split"] == split) & (lines["measure"] == measure)]
    if chosen.empty:
        raise ValueError(f"{label}: no lines for sample {sample!r}, split {split!r} and measure {measure!r}")
    return _by_distance(chosen, label)


def _gain_lines(source: dict, sample: str) -> pd.DataFrame:
    """The stored log score gain of a correction over the raw density on its rows, indexed by distance."""
    if source["gain"] is None:
        raise ValueError(f"{source['name']} holds no log score gain; only a correction does")
    chosen = source["gain"][source["gain"]["sample"] == sample]
    if chosen.empty:
        raise ValueError(f"{source['name']}: no gain lines for sample {sample!r}")
    return _by_distance(chosen, f"{source['name']} gain")


def _at(indexed, distances, label: str) -> pd.DataFrame:
    """The lines at distances, in that order; raise naming every distance with no line."""
    missing = [distance for distance in distances if distance not in indexed.index]
    if missing:
        raise ValueError(f"{label}: no line at distances {missing}")
    return indexed.loc[list(distances)]


def _count_parts(lines, sample: str, distances, label: str, split: str = measures.ALL) -> pd.DataFrame:
    """Rows scored at each distance, from the centre lines."""
    chosen = _at(_lines(lines, sample, CENTRE, label, split), distances, label)
    return pd.DataFrame({COUNT: chosen["rows"].to_numpy(dtype=float)}, index=pd.Index(distances, name=DISTANCE_INDEX))


def _band_parts(chosen, right_values, with_band: bool) -> pd.DataFrame:
    """Estimate, band and whether the band leaves out the right value; the band parts are left out unless with_band."""
    low, high = chosen["band_low"].to_numpy(dtype=float), chosen["band_high"].to_numpy(dtype=float)
    right = np.asarray(right_values, dtype=float)
    has_band = ~np.isnan(low) & ~np.isnan(high)
    parts = {ESTIMATE: chosen["estimate"].to_numpy(dtype=float)}
    if with_band:
        parts.update({LOW: low, HIGH: high})
    parts[MISSES] = has_band & ~((low <= right) & (right <= high))
    return pd.DataFrame(parts, index=pd.Index(chosen.index, name=DISTANCE_INDEX))


def _measure_parts(lines, sample: str, measure: str, distances, label: str, split: str = measures.ALL,
                   with_band: bool = True) -> pd.DataFrame:
    """The parts of one measure at each distance."""
    chosen = _at(_lines(lines, sample, measure, label, split), distances, label)
    return _band_parts(chosen, chosen["right_value"], with_band)


def _gain_parts(source: dict, sample: str, distances, with_band: bool = True) -> pd.DataFrame:
    """The parts of the log score gain at each distance; its band is judged against 0."""
    chosen = _at(_gain_lines(source, sample), distances, f"{source['name']} gain")
    return _band_parts(chosen, np.zeros(len(chosen)), with_band)


def _number(value) -> str:
    """A number with DECIMALS decimals."""
    return f"{value:.{DECIMALS}f}"


def _cell(parts) -> tuple:
    """(text, shaded) of one cell: a count, or 'estimate (low to high)', shaded when the band misses."""
    count = parts.get(COUNT, np.nan)
    if pd.notna(count):
        return str(int(count)), False
    estimate = parts.get(ESTIMATE, np.nan)
    if pd.isna(estimate):
        return "", False
    text = _number(estimate)
    low, high = parts.get(LOW, np.nan), parts.get(HIGH, np.nan)
    if pd.notna(low) and pd.notna(high):
        text += f" ({_number(low)} to {_number(high)})"
    misses = parts.get(MISSES, False)
    return text, bool(pd.notna(misses) and misses)


def _styled(values, caption: str):
    """The table of a values frame: one column per group of parts, shaded where the band misses, with a caption."""
    groups = values.columns.droplevel(-1).unique()
    texts, marks = {}, {}
    for group in groups:
        # the columns of one group by their full keys, so the columns need not be sorted
        key = group if isinstance(group, tuple) else (group,)
        columns = [column for column in values.columns if column[:-1] == key]
        group_parts = values[columns].set_axis([column[-1] for column in columns], axis=1)
        cells = [_cell(parts) for _, parts in group_parts.iterrows()]
        texts[group] = [text for text, _ in cells]
        marks[group] = [marked for _, marked in cells]
    shown = pd.DataFrame(texts, index=values.index)
    shades = pd.DataFrame(np.where(pd.DataFrame(marks, index=values.index), MISS_SHADE, ""), index=shown.index,
                          columns=shown.columns)
    return shown.style.apply(lambda _: shades, axis=None).set_caption(caption).set_table_styles(CAPTION_STYLE)


def _ordered(values, groups: list) -> pd.DataFrame:
    """values with its columns grouped as in groups, the parts of each group in PARTS order."""
    columns = [(*([group] if not isinstance(group, tuple) else group), part) for group in groups for part in PARTS]
    return values[[column for column in columns if column in values.columns]]


def _right_text(lines, measure_names) -> str:
    """Right values of the measures, read from the stored lines."""
    right = lines.groupby("measure")["right_value"].first()
    return "Right values: " + ", ".join(f"{LABELS[name]} {right[name]:g}" for name in measure_names) + "."


def _ranges_text(distances: list) -> str:
    """Distances as text with runs written as ranges, e.g. '1 to 24, 29, 34'."""
    runs, start = [], distances[0]
    for previous, current in zip(distances, [*distances[1:], None]):
        # a run ends at the last distance, or where the next one does not follow on
        if current is None or current != previous + 1:
            runs.append(str(start) if start == previous else f"{start} to {previous}")
            start = current
    return ", ".join(runs)


def _fewer_rows_note(sources: dict, sample: str, distances) -> str:
    """Every distance where a correction has fewer rows than the raw density; raise where one has more."""
    raw = _count_parts(sources[RAW]["lines"], sample, distances, sources[RAW]["name"])[COUNT]
    notes = []
    for source in _corrections(sources):
        rows = _count_parts(source["lines"], sample, distances, source["name"])[COUNT]
        more = [distance for distance in distances if rows[distance] > raw[distance]]
        if more:
            raise ValueError(f"{source['name']} has more rows than the raw density at distances {more}")
        fewer = [distance for distance in distances if rows[distance] < raw[distance]]
        if fewer:
            notes.append(f"{source['name']} at distances {_ranges_text(fewer)}")
    if not notes:
        return "No correction has fewer rows than the raw density at these distances."
    return "Fewer rows than the raw density: " + "; ".join(notes) + "."


def rows_by_window_values(window_sources: list, sample: str, distances: list) -> pd.DataFrame:
    """Rows at each distance, one column per window of trade dates."""
    return pd.concat({_window_text(source["spec"]): _count_parts(source["lines"], sample, distances, source["name"])
                      for source in window_sources}, axis=1)


def rows_by_window(window_sources: list, sample: str, distances: list):
    """Table 1.1: rows of the sample at each core distance in each window."""
    caption = (f"Rows of the {sample} sample at each core distance, by window of trade dates. A row is one expiry "
               f"seen on one trade date, scored once its close is known. No cell is shaded.")
    return _styled(rows_by_window_values(window_sources, sample, distances), caption)


def estimates_values(source: dict, sample: str, distances: list, measure_names) -> pd.DataFrame:
    """Rows, then each measure's estimate and band at each distance, for one source."""
    parts = {ROWS_LABEL: _count_parts(source["lines"], sample, distances, source["name"])}
    for measure in measure_names:
        parts[LABELS[measure]] = _measure_parts(source["lines"], sample, measure, distances, source["name"])
    return pd.concat(parts, axis=1)


def estimates(source: dict, sample: str, distances: list, measure_names):
    """Tables 3.1 and 4.1: one source, one line per distance, every measure with its band."""
    spec = source["spec"]
    caption = (f"{source['name']}, {sample} sample, trade dates {_window_text(spec)}. Each cell: the estimate on all "
               f"rows (its {_level_text(spec)} band, widened for overlapping windows). Shaded: the band does not "
               f"hold the right value. {_right_text(source['lines'], measure_names)}")
    return _styled(estimates_values(source, sample, distances, measure_names), caption)


def splits_values(source: dict, sample: str) -> pd.DataFrame:
    """Rows, centre and width at each distance with a closed-days split, one line per split."""
    lines = source["lines"]
    split_lines = lines[(lines["sample"] == sample) & lines["split"].isin(list(SPLIT_LABELS))]
    if split_lines.empty:
        raise ValueError(f"{source['name']}: no closed-days split lines in the {sample} sample")
    distances = sorted(set(split_lines["distance"].tolist()))
    frames = {}
    for split, split_label in SPLIT_LABELS.items():
        parts = {ROWS_LABEL: _count_parts(lines, sample, distances, source["name"], split)}
        for measure in SPLIT_MEASURES:
            parts[LABELS[measure]] = _measure_parts(lines, sample, measure, distances, source["name"], split)
        frames[split_label] = pd.concat(parts, axis=1)
    values = pd.concat(frames, names=[SPLIT_INDEX, DISTANCE_INDEX]).swaplevel()
    order = pd.MultiIndex.from_tuples([(distance, label) for distance in distances for label in SPLIT_LABELS.values()],
                                      names=[DISTANCE_INDEX, SPLIT_INDEX])
    return values.reindex(order)


def splits(source: dict, sample: str):
    """Table 4.3: the short distances split by whether the window holds a closed day."""
    spec = source["spec"]
    values = splits_values(source, sample)
    distances = values.index.get_level_values(0)
    caption = (f"{source['name']}, {sample} sample, trade dates {_window_text(spec)}, distances {distances.min()} to "
               f"{distances.max()}, by closed days: calendar days to expiry that are not sessions, such as weekends "
               f"and holidays. No closed day: rows with none; closed days inside: rows with one or more. Each cell: "
               f"the estimate (its {_level_text(spec)} band). Shaded: the band does not hold the right value. "
               f"{_right_text(source['lines'], SPLIT_MEASURES)}")
    return _styled(values, caption)


def short_distances_values(sources: dict, sample: str, distances: list) -> pd.DataFrame:
    """Rows, centre, width and below-forward gap of every source, then each correction's gain, at each distance."""
    parts = {(ROWS_LABEL, source["name"]): _count_parts(source["lines"], sample, distances, source["name"])
             for source in sources.values()}
    for measure in PAIR_MEASURES:
        for source in sources.values():
            parts[(LABELS[measure], source["name"])] = _measure_parts(source["lines"], sample, measure, distances,
                                                                      source["name"], with_band=False)
    for source in _corrections(sources):
        parts[(LABELS[GAIN], source["name"])] = _gain_parts(source, sample, distances)
    return pd.concat(parts, axis=1)


def short_distances(sources: dict, sample: str, distances: list):
    """Table 4.2: every short distance, all sources side by side, and each correction's gain with its band."""
    spec = sources[RAW]["spec"]
    caption = (f"Every distance from {distances[0]} to {distances[-1]}, {sample} sample, trade dates "
               f"{_window_text(spec)}. {sources[RAW]['name']}: its stored block; each correction: the rows it "
               f"corrects, so each source has its own row count. Centre, width and below-forward gap: the estimate "
               f"on all rows, shaded when its {_level_text(spec)} band does not hold the right value. Log score "
               f"gain: corrected minus raw log density at the close on the rows the correction scores, the estimate "
               f"(its band), shaded when the band leaves out 0. {_right_text(sources[RAW]['lines'], PAIR_MEASURES)} "
               f"{_fewer_rows_note(sources, sample, distances)}")
    return _styled(short_distances_values(sources, sample, distances), caption)


def raw_against_corrected_values(sources: dict, correction: str, sample: str, distances: list) -> pd.DataFrame:
    """Two lines per distance, the raw density on the correction's rows and the correction, every measure and gain."""
    source = sources[correction]
    # each side: its lines, and whether it carries the gain, which only the corrected side has
    sides = {sources[RAW]["name"]: (source["baseline"], False), source["name"]: (source["lines"], True)}
    frames = {}
    for side, (lines, with_gain) in sides.items():
        parts = {ROWS_LABEL: _count_parts(lines, sample, distances, side)}
        for measure in ACCURACY_MEASURES:
            parts[LABELS[measure]] = _measure_parts(lines, sample, measure, distances, side)
        if with_gain:
            parts[LABELS[GAIN]] = _gain_parts(source, sample, distances)
        frames[side] = pd.concat(parts, axis=1)
    values = pd.concat(frames, names=[SOURCE_INDEX, DISTANCE_INDEX]).swaplevel()
    order = pd.MultiIndex.from_tuples([(distance, side) for distance in distances for side in sides],
                                      names=[DISTANCE_INDEX, SOURCE_INDEX])
    return values.reindex(order)


def raw_against_corrected(sources: dict, correction: str, sample: str, distances: list):
    """Table c of each correction's section: the raw density on the same rows against the corrected density."""
    source = sources[correction]
    spec = source["spec"]
    caption = (f"{source['name']} against the {sources[RAW]['name'].lower()} on the same rows, {sample} sample, trade "
               f"dates {_window_text(spec)}. The {sources[RAW]['name'].lower()} here is scored on exactly the rows "
               f"the {source['name']} corrects. Each cell: the estimate on all rows (its {_level_text(spec)} band, "
               f"widened for overlapping windows). Shaded: the band does not hold the right value, or for the log "
               f"score gain leaves out 0. {_right_text(source['lines'], ACCURACY_MEASURES)}")
    return _styled(raw_against_corrected_values(sources, correction, sample, distances), caption)


def side_by_side_values(sources: dict, sample: str, distances: list) -> pd.DataFrame:
    """A rows block, then one block per measure; one column per source."""
    blocks = {ROWS_LABEL: pd.concat({source["name"]: _count_parts(source["lines"], sample, distances, source["name"])
                                     for source in sources.values()}, axis=1)}
    for measure in ACCURACY_MEASURES:
        blocks[LABELS[measure]] = pd.concat(
            {source["name"]: _measure_parts(source["lines"], sample, measure, distances, source["name"])
             for source in sources.values()}, axis=1)
    values = pd.concat(blocks, names=[BLOCK_INDEX, DISTANCE_INDEX])
    return _ordered(values, [source["name"] for source in sources.values()])


def side_by_side(sources: dict, sample: str, distances: list):
    """Table 8.1: every source side by side, a rows block first, then one block per measure."""
    spec = sources[RAW]["spec"]
    caption = (f"All sources side by side, {sample} sample, trade dates {_window_text(spec)}. "
               f"{sources[RAW]['name']}: its stored block; each correction: the rows it corrects, so each source "
               f"shows its own row count in the first block. Each cell: the estimate on all rows (its "
               f"{_level_text(spec)} band). Shaded: the band does not hold the right value. "
               f"{_right_text(sources[RAW]['lines'], ACCURACY_MEASURES)} "
               f"{_fewer_rows_note(sources, sample, distances)}")
    return _styled(side_by_side_values(sources, sample, distances), caption)


def gains_values(sources: dict, sample: str, distances: list) -> pd.DataFrame:
    """The log score gain of each correction at each distance."""
    return pd.concat({source["name"]: _gain_parts(source, sample, distances) for source in _corrections(sources)},
                     axis=1)


def gains(sources: dict, sample: str, distances: list):
    """Table 8.2: the gain of each correction over the raw density, with its band."""
    spec = sources[RAW]["spec"]
    caption = (f"Log score gain of each correction over the {sources[RAW]['name'].lower()} on the rows the "
               f"correction scores, {sample} sample, trade dates {_window_text(spec)}: corrected minus raw log "
               f"density at the close, the estimate (its {_level_text(spec)} band). Above 0 the correction put more "
               f"weight where the close landed. Shaded: the band leaves out 0.")
    return _styled(gains_values(sources, sample, distances), caption)


def _score_line(source: dict, sample: str, distances: list) -> dict:
    """The scoreboard numbers of one correction over distances."""
    line = {}
    for measure in SCORE_MEASURES:
        before = _at(_lines(source["baseline"], sample, measure, source["name"]), distances, source["name"])
        after = _at(_lines(source["lines"], sample, measure, source["name"]), distances, source["name"])
        if not np.array_equal(before["rows"].to_numpy(), after["rows"].to_numpy()):
            raise ValueError(f"{source['name']} {measure}: the baseline and the corrected lines hold different rows")
        if before["estimate"].isna().any() or after["estimate"].isna().any():
            raise ValueError(f"{source['name']} {measure}: an estimate is missing between distances "
                             f"{distances[0]} and {distances[-1]}")
        weights = after["rows"].to_numpy(dtype=float)
        miss_before = (before["estimate"] - before["right_value"]).abs().to_numpy()
        miss_after = (after["estimate"] - after["right_value"]).abs().to_numpy()
        line[(LABELS[measure], "Mean miss before", ESTIMATE)] = np.average(miss_before, weights=weights)
        line[(LABELS[measure], "Mean miss after", ESTIMATE)] = np.average(miss_after, weights=weights)
        line[(LABELS[measure], "Distances closer", COUNT)] = int((miss_after < miss_before).sum())
    gain = _at(_gain_lines(source, sample), distances, f"{source['name']} gain")
    line[(LABELS[GAIN], "Mean", ESTIMATE)] = np.average(gain["estimate"], weights=gain["rows"].to_numpy(dtype=float))
    line[(LABELS[GAIN], "Distances above 0", COUNT)] = int((gain["estimate"] > 0).sum())
    line[(LABELS[GAIN], "Band above 0", COUNT)] = int((gain["band_low"] > 0).sum())
    line[(LABELS[GAIN], "Band below 0", COUNT)] = int((gain["band_high"] < 0).sum())
    line[(DISTANCES_LABEL, "Scored", COUNT)] = len(distances)
    return line


def scoreboard_values(sources: dict, sample: str, last_distance: int) -> pd.DataFrame:
    """One line per correction: weighted mean misses before and after, distances closer, and the gain counts."""
    distances = list(range(1, last_distance + 1))
    lines = {source["name"]: _score_line(source, sample, distances) for source in _corrections(sources)}
    values = pd.DataFrame(list(lines.values()), index=pd.Index(list(lines), name=CORRECTION_INDEX))
    values.columns = pd.MultiIndex.from_tuples(values.columns)
    return values


def scoreboard(sources: dict, sample: str, last_distance: int):
    """Table 8.3: how often and by how much each correction moves the measures toward their right values."""
    spec = sources[RAW]["spec"]
    caption = (f"Scoreboard over every distance from 1 to {last_distance}, {sample} sample, trade dates "
               f"{_window_text(spec)}, one line per correction. Mean miss: the mean over the distances of "
               f"|estimate - right value|, each distance weighted by the rows the correction scores there; before "
               f"is the {sources[RAW]['name'].lower()} on those same rows, after is the corrected density. Distances "
               f"closer: distances where the corrected estimate lies strictly closer to the right value. Log score "
               f"gain: its mean over the distances, each weighted by the rows of the gain there, and the number of "
               f"distances where it lies above 0, where its {_level_text(spec)} band lies above 0 and where its band "
               f"lies below 0. No cell is shaded.")
    return _styled(scoreboard_values(sources, sample, last_distance), caption)


def _frame(size: tuple, title: str, rows: int, columns: int) -> tuple:
    """A figure with a title, a subfigure for the note and its panels; returns (figure, subfigure, flat axes)."""
    figure = Figure(figsize=size, layout="constrained")
    figure.suptitle(title, fontsize=TITLE_SIZE, color=TEXT_COLOR)
    panel = figure.subfigures()
    return figure, panel, panel.subplots(rows, columns, squeeze=False).ravel()


def _style(axes, x_label: str, y_label: str) -> None:
    """Axis labels, a light grid behind the data and no top or right frame."""
    axes.set_xlabel(x_label, color=TEXT_COLOR)
    axes.set_ylabel(y_label, color=TEXT_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _legend(figure, axes_list) -> None:
    """One legend below the panels with each label once, so it never covers the data."""
    handles, labels = [], []
    for axes in axes_list:
        for handle, label in zip(*axes.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    figure.legend(handles, labels, loc="outside lower center", ncols=min(LEGEND_COLUMNS, len(labels)), frameon=False)


def _distance_axis(axes, core_distances: list, last_distance: int) -> None:
    """Log x axis with the core distances up to last_distance as its only ticks."""
    axes.set_xscale("log")
    ticks = [distance for distance in core_distances if distance <= last_distance]
    axes.set_xticks(ticks, labels=[str(distance) for distance in ticks])
    axes.minorticks_off()


def _curve(indexed, last_distance: int, core_distances: list, label: str) -> pd.DataFrame:
    """Lines up to last_distance; raise when a core distance up to it has no line."""
    _at(indexed, [distance for distance in core_distances if distance <= last_distance], label)
    return indexed[indexed.index <= last_distance]


def _panel(axes, entries: list, kind: str, right_value: float, right_label: str, last_distance: int,
           core_distances: list, level: str) -> list:
    """Draw (name, lines, style, shaded) entries of one measure; returns where a shaded band leaves the y limits."""
    low, high = Y_LIMITS[kind]
    cut = []
    for name, chosen, style, shaded in entries:
        estimate = chosen["estimate"]
        outside = chosen.index[(estimate < low) | (estimate > high)].tolist()
        if outside:
            raise ValueError(f"the {name} line of {LABELS[kind]} leaves the y limits {Y_LIMITS[kind]} at distances "
                             f"{outside}; widen Y_LIMITS in correction/compare.py")
        if shaded:
            axes.fill_between(chosen.index, chosen["band_low"], chosen["band_high"], color=style["color"],
                              alpha=BAND_ALPHA, linewidth=0, label=f"{name}: {level} band")
            off = chosen.index[(chosen["band_low"] < low) | (chosen["band_high"] > high)].tolist()
            if off:
                cut.append(f"{name} in {LABELS[kind]} {_where_text(off)}")
        axes.plot(chosen.index, estimate, color=style["color"], linestyle=style["linestyle"], linewidth=LINE_WIDTH,
                  label=name)
    axes.axhline(right_value, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed", label=right_label)
    _distance_axis(axes, core_distances, last_distance)
    axes.set_ylim(low, high)
    axes.set_title(LABELS[kind], color=TEXT_COLOR)
    _style(axes, X_LABEL, f"{LABELS[kind]} ({UNITS[kind]})")
    return cut


def _where_text(distances: list) -> str:
    """Where a band runs off its panel: one distance, one run of distances, or the first and last of several runs."""
    if len(distances) == 1:
        return f"at distance {distances[0]}"
    runs = _ranges_text(distances)
    if "," not in runs:
        return f"at distances {runs}"
    return f"at {len(distances)} distances from {distances[0]} to {distances[-1]}"


def _set_note(figure, panel, text: str, cut: list) -> None:
    """The note under a figure's title, wrapped to its width, saying where a shaded band runs off its panel."""
    if cut:
        text += " A band runs off the panel: " + "; ".join(cut) + "."
    width = int(figure.get_size_inches()[0] * NOTE_CHARACTERS_PER_INCH)
    panel.suptitle(textwrap.fill(text, width), fontsize=NOTE_SIZE, color=TEXT_COLOR)


def _measure_entry(source: dict, lines, name: str, measure: str, sample: str, last_distance: int,
                   core_distances: list, shaded: bool) -> tuple:
    """(name, lines up to last_distance, style, shaded) of one source's measure."""
    chosen = _curve(_lines(lines, sample, measure, name), last_distance, core_distances, name)
    return name, chosen, source["style"], shaded


def _right_value(lines, sample: str, measure: str, label: str) -> float:
    """The stored right value of a measure."""
    return float(_lines(lines, sample, measure, label)["right_value"].iloc[0])


def measure_curve(source: dict, measure: str, sample: str, last_distance: int, core_distances: list) -> Figure:
    """Figures 3.1 to 3.4: one measure of one source at every distance up to last_distance, with its band."""
    spec = source["spec"]
    title = f"{LABELS[measure]} by distance: {source['name']}, trade dates {_window_text(spec)}"
    figure, panel, (axes,) = _frame(ONE_PANEL_SIZE_INCHES, title, 1, 1)
    entry = _measure_entry(source, source["lines"], source["name"], measure, sample, last_distance, core_distances,
                           True)
    right = _right_value(source["lines"], sample, measure, source["name"])
    cut = _panel(axes, [entry], measure, right, RIGHT_LABEL, last_distance, core_distances, _level_text(spec))
    note = (f"{READINGS[measure]} All rows of the {sample} sample; shaded: the {_level_text(spec)} band, widened for "
            f"overlapping windows.")
    _set_note(figure, panel, note, cut)
    _legend(figure, [axes])
    return figure


def bucket_values(rows: list, sample: str, distances: list) -> pd.DataFrame:
    """The stored share of each bucket of u and the rows behind it, per source and distance, all rows."""
    panels = []
    for source in rows:
        shares = source["buckets"]
        chosen = shares[(shares["sample"] == sample) & (shares["row_set"] == measures.ALL_ROWS)]
        for distance in distances:
            panel = chosen[chosen["distance"] == distance].sort_values("bucket")
            if panel.empty:
                raise ValueError(f"{source['name']}: no bucket shares for sample {sample!r} at distance {distance}")
            if panel["rows"].nunique() != 1:
                raise ValueError(f"{source['name']}: the buckets at distance {distance} hold different row counts")
            panels.append(panel.assign(source=source["name"])[["source", "distance", "bucket", "share", "rows"]])
    values = pd.concat(panels, ignore_index=True)
    too_tall = values[values["share"] > BUCKET_Y_LIMIT]
    if not too_tall.empty:
        raise ValueError(f"bucket shares above the y limit {BUCKET_Y_LIMIT}; raise BUCKET_Y_LIMIT in "
                         f"correction/compare.py:\n{too_tall.to_string(index=False)}")
    return values


def _bucket_rows_note(values, rows: list) -> str:
    """BUCKET_ROWS_NOTE when a correction holds fewer rows than the raw density at a distance; raise where it holds more."""
    raw = [source for source in rows if source["gain"] is None]
    if not raw:
        return ""
    counts = values.groupby(["source", "distance"])["rows"].first()
    fewer = False
    for source in rows:
        if source["gain"] is None:
            continue
        for distance in values["distance"].unique():
            difference = counts[(source["name"], distance)] - counts[(raw[0]["name"], distance)]
            if difference > 0:
                raise ValueError(f"{source['name']} has more rows than the raw density at distance {distance}")
            fewer = fewer or difference < 0
    return BUCKET_ROWS_NOTE if fewer else ""


def _bucket_panel(axes, panel, source: dict) -> None:
    """Ten bars of one source at one distance, a dashed line at an equal share, and the row count inside."""
    count = len(panel)
    # bucket b holds u from (b - 1) / count to b / count; its bar stands at the middle
    axes.bar((panel["bucket"] - 0.5) / count, panel["share"], width=BAR_WIDTH / count, color=source["style"]["color"],
             alpha=BAR_ALPHA)
    axes.axhline(1 / count, color=TEXT_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed", zorder=3)
    axes.text(*COUNT_POSITION, f"n = {int(panel['rows'].iloc[0])}", transform=axes.transAxes, ha="left", va="top",
              fontsize=COUNT_SIZE, color=TEXT_COLOR)
    axes.grid(axis="y", color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _bucket_legend(footer, rows: list, buckets: int) -> None:
    """One legend entry per source in its bar colour, then the dashed equal share."""
    handles = [Patch(facecolor=source["style"]["color"], alpha=BAR_ALPHA, label=source["name"]) for source in rows]
    handles.append(Line2D([], [], color=TEXT_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed",
                          label=f"{RIGHT_LABEL}: an equal share, 1 in {buckets}"))
    footer.legend(handles=handles, loc="upper center", ncols=len(handles), frameon=False)


def _bucket_figure(rows: list, sample: str, distances: list, title: str) -> Figure:
    """One row of panels per source and one column per distance, on one fixed y axis, with one legend and note below."""
    values = bucket_values(rows, sample, distances)
    parts = (BUCKET_NOTE.format(sample=sample), _bucket_rows_note(values, rows))
    note = textwrap.fill(" ".join(part for part in parts if part), int(BUCKET_WIDTH_INCHES * NOTE_CHARACTERS_PER_INCH))
    grid_inches = BUCKET_ROW_INCHES * len(rows) + BUCKET_FRAME_INCHES
    footer_inches = BUCKET_LEGEND_INCHES + NOTE_LINE_INCHES * (note.count("\n") + 1)
    figure = Figure(figsize=(BUCKET_WIDTH_INCHES, grid_inches + footer_inches), layout="constrained")
    figure.suptitle(title, fontsize=TITLE_SIZE, color=TEXT_COLOR)
    # the panels above, the legend and the note in a footer of their own below, so neither covers an axis label
    top, footer = figure.subfigures(2, 1, height_ratios=[grid_inches, footer_inches])
    # shared axes, so tick labels show on the left column and the bottom row only
    grid = top.subplots(len(rows), len(distances), sharex=True, sharey=True, squeeze=False)
    for row_number, source in enumerate(rows):
        for column_number, distance in enumerate(distances):
            axes = grid[row_number, column_number]
            chosen = values[(values["source"] == source["name"]) & (values["distance"] == distance)]
            _bucket_panel(axes, chosen, source)
            if row_number == 0:
                axes.set_title(f"distance {distance}", color=TEXT_COLOR)
            if column_number == 0:
                axes.set_ylabel(source["name"], color=TEXT_COLOR, fontweight="bold")
    grid[0, 0].set_xlim(0, 1)
    grid[0, 0].set_xticks(BUCKET_X_TICKS, labels=[f"{tick:g}" for tick in BUCKET_X_TICKS])
    # ticks first, as setting ticks can widen the limits; linspace ends exactly at the limit
    grid[0, 0].set_yticks(np.linspace(0, BUCKET_Y_LIMIT, round(BUCKET_Y_LIMIT / BUCKET_Y_STEP) + 1))
    grid[0, 0].set_ylim(0, BUCKET_Y_LIMIT)
    top.supxlabel(BUCKET_X_LABEL, color=TEXT_COLOR)
    top.supylabel(BUCKET_Y_LABEL, color=TEXT_COLOR)
    _bucket_legend(footer, rows, int(values["bucket"].max()))
    footer.text(0.5, 0, note, ha="center", va="bottom", fontsize=NOTE_SIZE, color=TEXT_COLOR)
    return figure


def bucket_strip(source: dict, sample: str, distances: list) -> Figure:
    """Figure 3.5: where the closes landed inside one source's density, one panel per distance."""
    title = (f"Where the closes landed inside the density: {source['name']}, trade dates "
             f"{_window_text(source['spec'])}")
    return _bucket_figure([source], sample, distances, title)


def bucket_pair(sources: dict, correction: str, sample: str, distances: list) -> Figure:
    """Part e of each correction's section: the raw density's stored block above the correction, per distance."""
    rows = [sources[RAW], sources[correction]]
    title = (f"Where the closes landed: {rows[0]['name']} and {rows[1]['name']}, trade dates "
             f"{_window_text(rows[1]['spec'])}")
    return _bucket_figure(rows, sample, distances, title)


def bucket_grid(sources: dict, sample: str, distances: list) -> Figure:
    """Figures 8.3 and 8.4: where the closes landed under every source, one row per source."""
    rows = list(sources.values())
    title = f"Where the closes landed under every source, trade dates {_window_text(rows[0]['spec'])}"
    return _bucket_figure(rows, sample, distances, title)


def correction_panels(sources: dict, correction: str, sample: str, last_distance: int, core_distances: list) -> Figure:
    """Figure d of each correction's section: three measures raw on the same rows against corrected, and the gain."""
    source, raw = sources[correction], sources[RAW]
    spec, level = source["spec"], _level_text(source["spec"])
    raw_label = f"{raw['name']} on the same rows"
    title = f"{source['name']} against the {raw['name'].lower()} on the same rows, trade dates {_window_text(spec)}"
    figure, panel, axes_list = _frame(FOUR_PANEL_SIZE_INCHES, title, 2, 2)
    cut = []
    for axes, measure in zip(axes_list, PAIR_MEASURES):
        entries = [
            _measure_entry(raw, source["baseline"], raw_label, measure, sample, last_distance, core_distances, True),
            _measure_entry(source, source["lines"], source["name"], measure, sample, last_distance, core_distances,
                           True),
        ]
        right = _right_value(source["lines"], sample, measure, source["name"])
        cut += _panel(axes, entries, measure, right, RIGHT_LABEL, last_distance, core_distances, level)
    gain = _curve(_gain_lines(source, sample), last_distance, core_distances, f"{source['name']} gain")
    cut += _panel(axes_list[3], [(source["name"], gain, source["style"], True)], GAIN, 0.0, NO_GAIN_LABEL,
                  last_distance, core_distances, level)
    note = (f"All rows of the {sample} sample; the {raw['name'].lower()} is scored on exactly the rows the "
            f"{source['name']} corrects. Shaded: the {level} bands, widened for overlapping windows. Log score gain: "
            f"corrected minus raw log density at the close.")
    _set_note(figure, panel, note, cut)
    _legend(figure, axes_list)
    return figure


def side_by_side_panels(sources: dict, sample: str, last_distance: int, core_distances: list) -> Figure:
    """Figure 8.1: four measures of every source over the distances; only the raw band is shaded."""
    spec, level = sources[RAW]["spec"], _level_text(sources[RAW]["spec"])
    title = f"All sources side by side, trade dates {_window_text(spec)}"
    figure, panel, axes_list = _frame(FOUR_PANEL_SIZE_INCHES, title, 2, 2)
    cut = []
    for axes, measure in zip(axes_list, CURVE_MEASURES):
        entries = [_measure_entry(source, source["lines"], source["name"], measure, sample, last_distance,
                                  core_distances, key == RAW) for key, source in sources.items()]
        right = _right_value(sources[RAW]["lines"], sample, measure, sources[RAW]["name"])
        cut += _panel(axes, entries, measure, right, RIGHT_LABEL, last_distance, core_distances, level)
    note = (f"All rows of the {sample} sample. {sources[RAW]['name']}: its stored block; each correction: the rows "
            f"it corrects. Shaded: the {level} band of the {sources[RAW]['name'].lower()} only.")
    _set_note(figure, panel, note, cut)
    _legend(figure, axes_list)
    return figure


def gain_curves(sources: dict, sample: str, last_distance: int, core_distances: list) -> Figure:
    """Figure 8.2: the gain of each correction over the raw density at every distance, with its band."""
    spec, level = sources[RAW]["spec"], _level_text(sources[RAW]["spec"])
    title = f"Log score gain over the {sources[RAW]['name'].lower()}, trade dates {_window_text(spec)}"
    figure, panel, (axes,) = _frame(ONE_PANEL_SIZE_INCHES, title, 1, 1)
    entries = [(source["name"], _curve(_gain_lines(source, sample), last_distance, core_distances, source["name"]),
                source["style"], True) for source in _corrections(sources)]
    cut = _panel(axes, entries, GAIN, 0.0, NO_GAIN_LABEL, last_distance, core_distances, level)
    note = (f"Corrected minus raw log density at the close, each correction on the rows it corrects, {sample} "
            f"sample; above 0 the correction put more weight where the close landed. Shaded: each {level} band, "
            f"widened for overlapping windows.")
    _set_note(figure, panel, note, cut)
    _legend(figure, [axes])
    return figure


def _one_row(frame, expiration: str, label: str):
    """The one row of frame with this expiration; raise when there is not exactly one."""
    match = frame[frame["expiration"] == expiration]
    if len(match) != 1:
        raise ValueError(f"{label}: {len(match)} stored rows with expiration {expiration}")
    return match.iloc[0]


def density_case(output_dir, rules_name: str, source_run: str, root: str, sources: dict, distance: int) -> dict:
    """The expiry of the density section, with its slice, raw row and each correction's row and parameters in force.

    It is the latest trade date in the sources' window with a strict raw row at distance, a close, and a corrected
    position under every correction.
    """
    spec = sources[RAW]["spec"]
    start, end = spec["block_start"], spec["block_end"]
    at_distance = [("sessions_to_expiry", "==", distance)]
    raw_rows = _quietly(evaluation_store.load_rows, output_dir, rules_name, store.raw_source_name(source_run), root,
                        start, end, filters=at_distance)
    keys = raw_rows.loc[raw_rows["in_strict"].astype(bool) & raw_rows["close"].notna(), ["asof_date", "expiration"]]
    corrected = {}
    for key in [key for key in sources if key != RAW]:
        corrected[key] = _quietly(store.load_rows, output_dir, rules_name, source_run, key, root, start, end,
                                  filters=at_distance)
        keys = keys.merge(corrected[key].loc[corrected[key]["u"].notna(), ["asof_date", "expiration"]])
    if keys.empty:
        raise ValueError(f"no trade date from {start} to {end} has a strict row at distance {distance} with a close "
                         f"and a corrected position under every correction")
    day = keys["asof_date"].max()
    latest = keys[keys["asof_date"] == day]
    if len(latest) != 1:
        raise ValueError(f"{day} has {len(latest)} expiries at distance {distance}")
    expiration = latest["expiration"].iloc[0]
    label = f"{root} trade date {day}, expiration {expiration}"
    slices = _quietly(rnd_store.load_slices, output_dir, source_run, root, day, day)
    case = {
        "root": root, "distance": distance, "asof_date": day, "expiration": expiration,
        "slice": _one_row(slices, expiration, f"{label}, slices"),
        "raw_row": _one_row(raw_rows[raw_rows["asof_date"] == day], expiration, f"{label}, raw rows"),
        "position_clip": spec["position_clip"], "raw": {"name": sources[RAW]["name"], "style": RAW_STYLE},
        "corrections": {},
    }
    for key, rows in corrected.items():
        found = _quietly(density.parameters_in_force, output_dir, rules_name, source_run, key, root, day, expiration)
        case["corrections"][key] = {
            "name": sources[key]["name"], "style": sources[key]["style"], **found,
            "row": _one_row(rows[rows["asof_date"] == day], expiration, f"{label}, {key} rows"),
        }
    return case


def case_values(case: dict) -> pd.DataFrame:
    """Trade date, expiration, distance, forward, spot and close of the expiry, as one line."""
    raw_row = case["raw_row"]
    values = [case["asof_date"], case["expiration"], int(raw_row["sessions_to_expiry"]), int(raw_row["calendar_days"]),
              float(raw_row["forward"]), float(raw_row["spot"]), float(raw_row["close"])]
    return pd.DataFrame([values], columns=CASE_COLUMNS, index=pd.Index([case["root"]], name="Root"))


def case_line(case: dict):
    """The expiry the density section shows: trade date, expiration, forward, spot and close."""
    caption = (f"The expiry of Figure 9.1 and Table 9.1: the latest trade date in the window with a strict row at "
               f"distance {case['distance']}, a close, and a corrected position under every correction. Forward, "
               f"spot and close in index points.")
    formats = {column: f"{{:.{PRICE_DECIMALS}f}}" for column in CASE_COLUMNS[4:]}
    return case_values(case).style.format(formats).set_caption(caption).set_table_styles(CAPTION_STYLE)


def _quantile_columns(points: dict) -> dict:
    """The 5%, 50% and 95% points of a summary by their column names."""
    return {column: points[name] for name, column in POINT_COLUMNS.items()}


def density_values(case: dict) -> pd.DataFrame:
    """One line per density: fit date and parameters in force, chances, points, and the close's position and score."""
    slice_row, raw_row, clip = case["slice"], case["raw_row"], case["position_clip"]
    strikes = plots.strike_grid(slice_row)
    raw = figures.raw_values(slice_row, raw_row)
    raw_log_density = float(np.log(rnd_store.density_from_row(slice_row, raw_row["close"])))
    raw_points = density.quantiles(strikes, rnd_store.distribution_from_row(slice_row, strikes),
                                   list(density.LEVELS.values()))
    lines = {case["raw"]["name"]: {
        FIT_DATE_COLUMN: None, **{CHANCE_COLUMNS[name]: raw[name] for name in CHANCE_COLUMNS},
        **_quantile_columns(dict(zip(density.LEVELS, (float(value) for value in raw_points)))),
        POSITION_COLUMN: float(rnd_store.distribution_from_row(slice_row, raw_row["close"])),
        LOG_DENSITY_COLUMN: raw_log_density, DENSITY_GAIN_COLUMN: np.nan,
    }}
    for correction in case["corrections"].values():
        method_name, params = correction["method"], correction["params"]
        rebuilt = figures.rebuilt_values(slice_row, raw_row, params, method_name, clip)
        points = density.summary(slice_row, params, method_name, strikes)[density.CORRECTED]
        lines[correction["name"]] = {
            FIT_DATE_COLUMN: correction["fit_date"],
            **{PARAM_LABELS[name]: value for name, value in zip(METHODS[method_name].PARAM_NAMES, params)},
            **{CHANCE_COLUMNS[name]: rebuilt[name] for name in CHANCE_COLUMNS}, **_quantile_columns(points),
            POSITION_COLUMN: rebuilt["u"], LOG_DENSITY_COLUMN: rebuilt["log_density"],
            DENSITY_GAIN_COLUMN: rebuilt["log_density"] - raw_log_density,
        }
    params = [PARAM_LABELS[name] for correction in case["corrections"].values()
              for name in METHODS[correction["method"]].PARAM_NAMES]
    columns = [FIT_DATE_COLUMN, *dict.fromkeys(params), *CHANCE_COLUMNS.values(), *POINT_COLUMNS.values(),
               POSITION_COLUMN, LOG_DENSITY_COLUMN, DENSITY_GAIN_COLUMN]
    return pd.DataFrame.from_dict(lines, orient="index")[columns].rename_axis(SOURCE_INDEX)


def density_table(case: dict):
    """Table 9.1: one line per density of the expiry."""
    values = density_values(case)
    formats = {column: f"{{:.{DECIMALS}f}}" for column in values.columns}
    formats.update({column: f"{{:.{LEVEL_DECIMALS}f}}" for column in POINT_COLUMNS.values()})
    formats[FIT_DATE_COLUMN] = str
    caption = (f"One line per density of the expiry above. Fit date in force and parameters: what the correction "
               f"applied on the trade date. Chances: the density's probability of the index ending at or below the "
               f"forward and the spot. Points: the 5%, 50% and 95% points of the density in index points, read off "
               f"a grid of {len(plots.strike_grid(case['slice']))} strikes. Position of the close: the density's "
               f"probability at or below the close; a correction applies its curve to the raw position kept at least "
               f"c from 0 and 1, as the stored rows do. Log density at the close: per index point; gain over raw: "
               f"corrected minus raw.")
    return values.style.format(formats, na_rep="").set_caption(caption).set_table_styles(CAPTION_STYLE)


def density_curves(case: dict) -> Figure:
    """Figure 9.1: the raw density and each corrected density against the index level, with forward, spot and close."""
    slice_row, raw_row = case["slice"], case["raw_row"]
    strikes = plots.strike_grid(slice_row)
    title = (f"Raw and corrected densities: {case['root']} trade date {case['asof_date']}, expiration "
             f"{case['expiration']}, {case['distance']} trading days")
    figure, panel, (axes,) = _frame(DENSITY_SIZE_INCHES, title, 1, 1)
    curves = {case["raw"]["name"]: (rnd_store.density_from_row(slice_row, strikes), case["raw"]["style"])}
    for correction in case["corrections"].values():
        curves[correction["name"]] = (density.corrected_density(slice_row, correction["params"], correction["method"],
                                                                strikes), correction["style"])
    for name, (values, style) in curves.items():
        axes.plot(strikes, values, color=style["color"], linestyle=style["linestyle"], linewidth=LINE_WIDTH, label=name)
    levels = {"forward": float(raw_row["forward"]), "spot": float(raw_row["spot"]), "close": float(raw_row["close"])}
    for name, level in levels.items():
        axes.axvline(level, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle=LEVEL_STYLES[name],
                     label=f"{name} {level:.{PRICE_DECIMALS}f}")
    axes.set_ylim(bottom=0)
    _style(axes, "index level (index points)", "Density (per index point)")
    _set_note(figure, panel, "Each corrected density is the raw density times the correction's density at the raw "
                             "position, with the parameters in force on the trade date.", [])
    _legend(figure, [axes])
    return figure
