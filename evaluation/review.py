"""Readable tables and figures of one block's stored results: frames in, a pandas Styler or a matplotlib Figure out."""
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from evaluation import store
from evaluation.measures import (
    ALL, ALL_ROWS, CLOSED_DAYS_INSIDE, GAPS, NO_CLOSED_DAYS, NO_OVERLAP_ROWS, PERCENT, SPLITS, share_names,
)

# measure names, so callers never type one
CENTRE = "centre"
WIDTH = "width"
SECOND_MOMENT = "second_moment"
GAP_FORWARD = "gap_forward"
BUCKET_CHI_SQUARE = "bucket_chi_square"
LARGEST_GAP = "largest_gap"
SHARE_INSIDE = "share_inside"
SHARE_INSIDE_PREFIX = "share_inside_"
CLOSED_SPLITS = (NO_CLOSED_DAYS, CLOSED_DAYS_INSIDE)
MISS_MEASURES = (CENTRE, WIDTH, GAP_FORWARD)

# figures
CURVE_SIZE_INCHES = (11.5, 6.2)
GRID_SIZE_INCHES = (10, 7.5)
BUCKET_SIZE_INCHES = (11, 5.5)
LINE_WIDTH = 1.6
GUIDE_WIDTH = 1.1
RANGE_WIDTH = 1.0
GRID_WIDTH = 0.6
CELL_EDGE_WIDTH = 1.5
MARKER_SIZE = 6
BAND_ALPHA = 0.25
BAR_WIDTH = 0.8
# room above the tallest bar, so bars never touch the panel title
BAR_HEADROOM = 1.3
LEGEND_COLUMNS = 3
# curve legends have long entries, so they take two columns to stay inside the figure
CURVE_LEGEND_COLUMNS = 2
TITLE_SIZE = 13
SUBTITLE_SIZE = 9.5
CELL_TEXT_SIZE = 8.5
ESTIMATE_COLOR = "#2a78d6"
NO_OVERLAP_COLOR = "#0b0b0b"
OTHER_COLOR = "#eb6834"
GUIDE_COLOR = "#52514e"
RELIABLE_COLOR = "#8a3ffc"
GRID_COLOR = "#e4e3df"
TEXT_COLOR = "#0b0b0b"
IN_COLOR = "#cfe3f7"
OUT_COLOR = "#f6b98f"
NO_TEST_COLOR = "#e4e3df"
CELL_EDGE_COLOR = "#ffffff"
# y limits per curve; whatever leaves them is cut by the axes
Y_LIMITS = {CENTRE: (-0.5, 1.5), WIDTH: (0.0, 2.0), SHARE_INSIDE: (0.6, 1.0), GAP_FORWARD: (-0.5, 0.3)}
COMPARISON_LIMITS = (-1.0, 1.0)

# tables
DECIMALS = 3
MARK = " *"
MISS_COLOR = "#f6d0b5"
SMALLER_COLOR = "#cfe3f7"
# a marked cell sets its text colour with its background, so it stays readable on a dark notebook theme
MARKED_STYLE = "background-color: {background}; color: {text}; font-weight: bold"
MISS_SHADE = MARKED_STYLE.format(background=MISS_COLOR, text=TEXT_COLOR)
SMALLER_SHADE = MARKED_STYLE.format(background=SMALLER_COLOR, text=TEXT_COLOR)
CAPTION_STYLE = [{"selector": "caption", "props": "caption-side: top; text-align: left; padding-bottom: 6px"}]
OVERVIEW_COLUMNS = ["median calendar days", "rows in the sample", "effective rows", "non-overlapping rows",
                    "number of starts", "rows past the position clip"]
COMPARISON_COLUMNS = ["mean difference [band]", "test value (range)", "across starts: mean (lowest to highest)"]

# texts
X_LABEL = "trading days to expiry (log scale)"
CURVE_TEXTS = {
    CENTRE: {
        "title": "Centre of the odds by distance to expiry",
        "subtitle": "mean of z; 0 is right; above 0, closes landed higher inside the odds than priced",
        "y_label": "mean of z",
    },
    WIDTH: {
        "title": "Width of the odds by distance to expiry",
        "subtitle": "spread of z; 1 is right; below 1 the density was too wide, above 1 too narrow",
        "y_label": "variance of z",
    },
    SHARE_INSIDE: {
        "title": "Share of closes inside the central band of the odds",
        "subtitle": "{right_value:g} is right; below it, closes reached the tails more often than priced",
        "y_label": "share of rows",
    },
    GAP_FORWARD: {
        "title": "Up or down against the forward",
        "subtitle": "share of closes at or below the forward minus its priced chance; 0 is right; below 0, the index "
                    "ended above its forward more often than priced",
        "y_label": "realized minus priced",
    },
}
LABEL_ESTIMATE = "all rows: estimate"
LABEL_BAND = "all rows: {level} band, widened for overlapping windows"
LABEL_NO_OVERLAP = "non-overlapping rows"
LABEL_RANGE = "range across starts"
LABEL_OTHER = "{name}, all rows: estimate"
LABEL_RIGHT = "right value"
LABEL_RELIABLE = "median calendar days above {days} from distance {distance}"
COMPARISON_TITLE = "Fitted density against the lognormal baseline"
COMPARISON_SUBTITLE = "above 0 the fitted density put more weight on what happened"
COMPARISON_Y_LABEL = "mean log-density difference"
LABEL_DIFFERENCE = "all rows: mean difference"
LABEL_NO_DIFFERENCE = "no difference"
GRID_TITLE = "Exact tests on non-overlapping rows"
GRID_SUBTITLE = ("in: the value lies inside the range that holds it {level} of the time when the odds are right; "
                 "out: it does not")
GRID_X_LABEL = "trading days to expiry"
GRID_Y_LABEL = "measure"
IN_WORD, OUT_WORD, NO_TEST_WORD = "in", "out", "no test"
BUCKET_TITLE = "Where closes landed inside the odds, {distance} trading days out"
BUCKET_SUBTITLE = ("flat bars are right; a U shape means the density was too narrow, a hump too wide, a slope means "
                   "the centre is off")
BUCKET_X_LABEL = "bucket of u, {buckets} equal buckets from 0 to 1"
BUCKET_Y_LABEL = "share of rows"
BUCKET_PANELS = {
    ALL_ROWS: "all rows: {rows} rows, {effective_rows} effective",
    NO_OVERLAP_ROWS: "non-overlapping rows: {rows} rows",
}
LABEL_BARS = "share of rows in the bucket"
LABEL_EQUAL = "equal share, 1 in {buckets}"


def _number(value) -> str:
    """A number as text with DECIMALS decimals."""
    return f"{value:.{DECIMALS}f}"


def _count(value) -> str:
    """A count as a whole number."""
    return str(int(value))


def _percent(level: float) -> str:
    """A confidence level as percent text, e.g. 0.95 as 95%."""
    return f"{level * PERCENT:g}%"


def _values(values) -> list:
    """Distinct values as plain Python values, sorted."""
    return sorted(set(pd.Series(values).tolist()))


def _check_asked(asked: list, stored: list, label: str) -> None:
    """Raise when an asked value is not stored, listing what is."""
    missing = [value for value in asked if value not in stored]
    if missing:
        raise ValueError(f"no lines for {label} {missing}; available {label}s: {stored}")


def _sample_lines(lines, sample: str, split: str) -> pd.DataFrame:
    """Lines of one sample and one split; raise when there are none."""
    chosen = lines[(lines["sample"] == sample) & (lines["split"] == split)]
    if chosen.empty:
        stored = sorted(set(zip(lines["sample"], lines["split"])))
        raise ValueError(f"no lines for sample {sample!r} and split {split!r}; available (sample, split): {stored}")
    return chosen


def _by_key(lines, columns: list) -> pd.DataFrame:
    """Lines indexed by columns; raise on a repeated key."""
    indexed = lines.set_index(columns)
    if indexed.index.has_duplicates:
        raise ValueError(f"lines repeat a key of {columns}; pass the lines of one block and one source")
    return indexed


def _line(indexed, key: tuple):
    """The line of one key, or None when there is none."""
    return indexed.loc[key] if key in indexed.index else None


def _grid(keys: list, columns: list, lookup, cell, index) -> tuple:
    """Text and mark frames with one row per key and one column per name; cell(line) gives (text, marked)."""
    texts = {column: [] for column in columns}
    marks = {column: [] for column in columns}
    for key in keys:
        for column in columns:
            line = lookup(key, column)
            text, marked = ("", False) if line is None else cell(line)
            texts[column].append(text)
            marks[column].append(marked)
    return pd.DataFrame(texts, index=index), pd.DataFrame(marks, index=index)


def _styled(texts, marks, caption: str, shade: str):
    """texts as a Styler with a caption; cells where marks is True get shade and end with MARK."""
    shown = texts.where(~marks, texts + MARK)
    shades = pd.DataFrame(np.where(marks, shade, ""), index=marks.index, columns=marks.columns)
    return shown.style.apply(lambda _: shades, axis=None).set_caption(caption).set_table_styles(CAPTION_STYLE)


def _unmarked(texts, caption: str):
    """texts as a Styler with a caption and no marked cell."""
    return _styled(texts, pd.DataFrame(False, index=texts.index, columns=texts.columns), caption, MISS_SHADE)


def _right_values(lines, names: list) -> str:
    """Each measure with its right value as text, e.g. 'centre 0, width 1'."""
    right = lines.groupby("measure")["right_value"].first()
    return ", ".join(f"{name} {right[name]:g}" for name in names if name in right.index and pd.notna(right[name]))


def _share_measures(tail_sizes: list) -> list:
    """Low, high and inside share names of every tail size, in table order."""
    return [name for size in tail_sizes for name in share_names(size)]


def band_measures(tail_sizes: list) -> list:
    """Measures of the all-rows table: centre, width, second_moment, the shares, gap_forward, gap_spot."""
    return [CENTRE, WIDTH, SECOND_MOMENT, *_share_measures(tail_sizes), *GAPS]


def test_measures(tail_sizes: list) -> list:
    """Measures of the tables on non-overlapping rows: every measure with a test."""
    return [CENTRE, WIDTH, *_share_measures(tail_sizes), *GAPS, BUCKET_CHI_SQUARE, LARGEST_GAP]


def inside_measure(tail_sizes: list) -> str:
    """The share_inside measure of the first tail size."""
    return share_names(tail_sizes[0])[2]


def split_measures(tail_sizes: list) -> list:
    """Measures of the closed-days table: centre, width, the first share_inside and gap_forward."""
    return [CENTRE, WIDTH, inside_measure(tail_sizes), GAP_FORWARD]


def heading(spec: dict, other_spec: dict, sample: str) -> str:
    """One line naming block, sample, both sources and confidence level; raise if the specs differ beyond the source."""
    differ = sorted(key for key in (set(spec) | set(other_spec)) - {"source"} if spec.get(key) != other_spec.get(key))
    if differ:
        raise ValueError(f"the two blocks were scored with different settings in {differ}; run "
                         f"scripts/run_evaluation.py so both sources hold the same block")
    names = [f"{store.source_name(one['source_run'], one['source'])} ({one['source']})" for one in (spec, other_spec)]
    return (f"block {spec['block_start']} to {spec['block_end']}, sample {sample}, sources {names[0]} and {names[1]}, "
            f"confidence level {_percent(spec['confidence_level'])}")


def overview(coverage, lines, sample: str, distances: list):
    """Table 1: what the block holds at each headline distance, from coverage and the centre lines."""
    centre = _sample_lines(lines, sample, ALL)
    centre = _by_key(centre[centre["measure"] == CENTRE], ["distance"])
    days = _by_key(coverage, ["distance"])["median_calendar_days"]
    _check_asked(distances, _values(centre.index), "distance")
    _check_asked(distances, _values(days.index), "distance")
    cells = []
    for distance in distances:
        line = centre.loc[distance]
        cells.append([_number(days[distance]), _count(line["rows"]), _number(line["effective_rows"]),
                      _count(line["no_overlap_rows"]), _count(line["starts"]), _count(line["clipped_rows"])])
    texts = pd.DataFrame(cells, index=pd.Index(distances, name="distance"), columns=OVERVIEW_COLUMNS)
    caption = (
        f"What the {sample} sample holds at each headline distance in trading days. Median calendar days: over every "
        f"row of the block at that distance. Rows in the sample: rows scored. Effective rows: rows divided by the "
        f"overlap of their windows. Non-overlapping rows: rows kept from the first start. Number of starts: first "
        f"rows from which such a set is taken. Rows past the position clip: rows whose u lay within the clip of 0 or "
        f"1. No cell is marked."
    )
    return _unmarked(texts, caption)


def _estimate_cell(line) -> tuple:
    """'estimate [band low, band high]', marked when the band misses the right value; a plain number without a band."""
    if pd.isna(line["estimate"]):
        return "", False
    if pd.isna(line["band_low"]) or pd.isna(line["band_high"]):
        return _number(line["estimate"]), False
    text = f"{_number(line['estimate'])} [{_number(line['band_low'])}, {_number(line['band_high'])}]"
    return text, not line["band_low"] <= line["right_value"] <= line["band_high"]


def _test_cell(line) -> tuple:
    """'value (range low to range high)', marked when the value is outside its range; blank where there is no test."""
    if pd.isna(line["inside_range"]):
        return "", False
    text = f"{_number(line['no_overlap_value'])} ({_number(line['range_low'])} to {_number(line['range_high'])})"
    return text, not bool(line["inside_range"])


def _starts_cell(line) -> tuple:
    """'mean (lowest to highest)' of the no-overlap value across starts; never marked."""
    if pd.isna(line["mean"]):
        return "", False
    return f"{_number(line['mean'])} ({_number(line['lowest'])} to {_number(line['highest'])})", False


def _by_distance(lines, sample: str, distances: list, measures: list, cell) -> tuple:
    """Text and mark frames of split all, one row per distance and one column per measure."""
    chosen = _sample_lines(lines, sample, ALL)
    _check_asked(distances, _values(chosen["distance"]), "distance")
    _check_asked(measures, _values(chosen["measure"]), "measure")
    indexed = _by_key(chosen, ["distance", "measure"])
    return _grid(distances, measures, lambda distance, measure: _line(indexed, (distance, measure)), cell,
                 pd.Index(distances, name="distance"))


def estimates(lines, sample: str, distances: list, measures: list, confidence_level: float):
    """Table 2: estimate and band of each measure on all rows, bands widened for overlapping windows."""
    texts, marks = _by_distance(lines, sample, distances, measures, _estimate_cell)
    caption = (
        f"The {sample} sample at each distance: all rows, bands widened for overlapping windows. Each cell: "
        f"estimate [the {_percent(confidence_level)} band]; {SECOND_MOMENT} has no band. * and shading: the band does "
        f"not hold the right value. Right values: {_right_values(lines, measures)}."
    )
    return _styled(texts, marks, caption, MISS_SHADE)


def tests(lines, sample: str, distances: list, measures: list, confidence_level: float):
    """Table 3: value and range of each test on non-overlapping rows, first start."""
    texts, marks = _by_distance(lines, sample, distances, measures, _test_cell)
    caption = (
        f"The {sample} sample, non-overlapping rows, taken from the first start. Each cell: value (the range that "
        f"holds it {_percent(confidence_level)} of the time when the odds are right). * and shading: the value is "
        f"outside its range. Blank: no test, as there is no value or no range."
    )
    return _styled(texts, marks, caption, MISS_SHADE)


def across_starts(lines, sample: str, distances: list, measures: list):
    """Table 4: mean, lowest and highest no-overlap value across starts."""
    texts, _ = _by_distance(lines, sample, distances, measures, _starts_cell)
    caption = (
        f"The {sample} sample, non-overlapping rows, from every start. Each cell: mean (lowest to highest) of the "
        f"value across starts; the number of starts at each distance is in the overview. No cell is marked."
    )
    return _unmarked(texts, caption)


def splits(lines, sample: str, measures: list, confidence_level: float):
    """Table 5: estimate and band at each distance that has closed-days splits, all and both splits."""
    every = _sample_lines(lines, sample, ALL)
    _check_asked(measures, _values(every["measure"]), "measure")
    in_sample = lines[lines["sample"] == sample]
    closed = in_sample[in_sample["split"].isin(CLOSED_SPLITS)]
    if closed.empty:
        raise ValueError(f"no closed-days split lines in the {sample} sample; available splits: "
                         f"{_values(in_sample['split'])}")
    keys = [(distance, split) for distance in _values(closed["distance"]) for split in SPLITS]
    indexed = _by_key(in_sample, ["distance", "split", "measure"])
    texts, marks = _grid(keys, measures, lambda key, measure: _line(indexed, (*key, measure)), _estimate_cell,
                         pd.MultiIndex.from_tuples(keys, names=["distance", "split"]))
    caption = (
        f"The {sample} sample, all rows at each distance, by closed days: calendar days to expiry that are not "
        f"sessions, such as weekends and holidays. {NO_CLOSED_DAYS}: rows with none; {CLOSED_DAYS_INSIDE}: rows with "
        f"one or more; {ALL}: every row. Each cell: estimate [the {_percent(confidence_level)} band]. * and shading: "
        f"the band does not hold the right value. Right values: {_right_values(lines, measures)}."
    )
    return _styled(texts, marks, caption, MISS_SHADE)


def _range_label(lowest: int, highest: int) -> str:
    """A range of distances as text, e.g. '2 to 5', or '1' when it holds one distance."""
    return str(lowest) if lowest == highest else f"{lowest} to {highest}"


def _ranges(edges: list, last_distance: int) -> list:
    """(label, lowest, highest) of each range: each edge ends one, and one more runs on to last_distance."""
    if (not isinstance(edges, list) or not edges
            or any(isinstance(edge, bool) or not isinstance(edge, int) or edge < 1 for edge in edges)
            or any(later <= earlier for earlier, later in zip(edges, edges[1:]))):
        raise ValueError(f"edges must be a non-empty list of rising ints of at least 1, got {edges!r}")
    ranges, lowest = [], 1
    for edge in edges:
        ranges.append((_range_label(lowest, edge), lowest, edge))
        lowest = edge + 1
    if last_distance >= lowest:
        ranges.append((_range_label(lowest, last_distance), lowest, last_distance))
    return ranges


def _misses(lines, sample: str, measure: str) -> pd.DataFrame:
    """Absolute distance of the estimate from its right value, and whether the band holds it, by distance."""
    chosen = _sample_lines(lines, sample, ALL)
    _check_asked([measure], _values(chosen["measure"]), "measure")
    chosen = _by_key(chosen[chosen["measure"] == measure], ["distance"]).sort_index()
    holds = (chosen["band_low"] <= chosen["right_value"]) & (chosen["right_value"] <= chosen["band_high"])
    return pd.DataFrame({"miss": (chosen["estimate"] - chosen["right_value"]).abs(), "holds": holds})


def _paired_misses(lines, other_lines, sample: str, measure: str) -> tuple:
    """The misses of both sources; raise when their distances differ."""
    this, other = _misses(lines, sample, measure), _misses(other_lines, sample, measure)
    if not this.index.equals(other.index):
        only = sorted(set(this.index.tolist()) ^ set(other.index.tolist()))
        raise ValueError(f"{measure}: the two sources have lines at different distances; in one only: {only}")
    return this, other


def _range_cells(this, other, lowest: int, highest: int, names: tuple) -> dict:
    """(text, marked) of both mean misses, both shares of bands that hold and the distances, over one range."""
    inside = (this.index >= lowest) & (this.index <= highest)
    columns = [f"miss, {names[0]}", f"miss, {names[1]}", f"band holds, {names[0]}", f"band holds, {names[1]}"]
    if not inside.any():
        return {**{column: ("", False) for column in columns}, "distances": (_count(0), False)}
    misses = (this["miss"][inside].mean(), other["miss"][inside].mean())
    holds = (this["holds"][inside].mean(), other["holds"][inside].mean())
    return {
        columns[0]: (_number(misses[0]), misses[0] <= misses[1]),
        columns[1]: (_number(misses[1]), misses[1] <= misses[0]),
        columns[2]: (_number(holds[0]), False),
        columns[3]: (_number(holds[1]), False),
        "distances": (_count(inside.sum()), False),
    }


def _past_remark(ranges: list, reliable_line) -> str:
    """The caption's remark that the last range lies past the reliable limit; empty when it does not."""
    if reliable_line is None or reliable_line[0] is None:
        return ""
    distance, days = reliable_line
    label, lowest, _ = ranges[-1]
    if lowest < distance:
        return ""
    return (f" The last range, {label}, lies past the reliable limit: from distance {distance} the median calendar "
            f"days lie above {days}.")


def miss_by_distance_range(lines, other_lines, sample: str, edges: list, names: tuple, confidence_level: float,
                           reliable_line):
    """Table 6: mean miss and share of bands that hold, by range of distances; reliable_line is (distance, days)."""
    paired = {measure: _paired_misses(lines, other_lines, sample, measure) for measure in MISS_MEASURES}
    ranges = _ranges(edges, max(int(this.index.max()) for this, _ in paired.values()))
    cells = []
    for _, lowest, highest in ranges:
        row = {}
        for measure, (this, other) in paired.items():
            row.update({(measure, column): cell
                        for column, cell in _range_cells(this, other, lowest, highest, names).items()})
        cells.append(row)
    index = pd.Index([label for label, _, _ in ranges], name="trading days to expiry")
    columns = pd.MultiIndex.from_tuples(list(cells[0]))
    texts = pd.DataFrame([[text for text, _ in row.values()] for row in cells], index=index, columns=columns)
    marks = pd.DataFrame([[marked for _, marked in row.values()] for row in cells], index=index, columns=columns)
    past = _past_remark(ranges, reliable_line)
    caption = (
        f"The {sample} sample, all rows, every distance with a line. Miss: mean absolute distance of the estimate from "
        f"its right value ({_right_values(lines, list(MISS_MEASURES))}) over the distances in the range. Band holds: "
        f"share of those distances whose {_percent(confidence_level)} band holds the right value. Distances: how many "
        f"distances the range holds. * and shading: the smaller miss of the two sources, both on a tie.{past} "
        f"Neighbouring distances share closes, so the table is one picture and not separate confirmations."
    )
    return _styled(texts, marks, caption, SMALLER_SHADE)


def _comparison_lines(comparison, sample: str) -> pd.DataFrame:
    """The comparison lines of one sample indexed by distance; raise when there are none."""
    if comparison is None:
        raise ValueError("no comparison given; it is stored with the fitted source only, so pass that source's")
    chosen = comparison[comparison["sample"] == sample]
    if chosen.empty:
        raise ValueError(f"no comparison lines for sample {sample!r}; available samples: "
                         f"{_values(comparison['sample'])}")
    return _by_key(chosen, ["distance"]).sort_index()


def _comparison_cells(line) -> dict:
    """The three cells of one comparison line, each as (text, marked)."""
    band = f"{_number(line['estimate'])} [{_number(line['band_low'])}, {_number(line['band_high'])}]"
    test = ("", False)
    if not pd.isna(line["inside_range"]):
        test = (f"{_number(line['test_value'])} ({_number(line['range_low'])} to {_number(line['range_high'])})",
                not bool(line["inside_range"]))
    band_cell = (band, not line["band_low"] <= 0 <= line["band_high"])
    return dict(zip(COMPARISON_COLUMNS, (band_cell, test, _starts_cell(line))))


def comparison(comparison, sample: str, distances: list, confidence_level: float):
    """Table 7: fitted minus lognormal log density at the close, with band, test and spread across starts."""
    chosen = _comparison_lines(comparison, sample)
    _check_asked(distances, _values(chosen.index), "distance")
    cells = {distance: _comparison_cells(chosen.loc[distance]) for distance in distances}
    texts, marks = _grid(distances, COMPARISON_COLUMNS, lambda distance, column: cells[distance][column],
                         lambda cell: cell, pd.Index(distances, name="distance"))
    caption = (
        f"The {sample} sample, fitted minus lognormal log density at the close, by distance; above 0 the fitted "
        f"density put more weight on what happened. Mean difference [the {_percent(confidence_level)} band] on all "
        f"rows, bands widened for overlapping windows. Test value (range): t test on non-overlapping rows, first "
        f"start; blank where there is no test. Across starts: mean (lowest to highest) of the mean difference on "
        f"non-overlapping rows. * and shading: the band leaves out 0, or the test value lies outside its range."
    )
    return _styled(texts, marks, caption, MISS_SHADE)


def _frame(size: tuple, title: str, subtitle: str, columns: int) -> tuple:
    """A figure with a title, a one-line subtitle and columns axes side by side sharing y; returns figure and axes."""
    figure = Figure(figsize=size, layout="constrained")
    figure.suptitle(title, fontsize=TITLE_SIZE, color=TEXT_COLOR)
    panel = figure.subfigures()
    panel.suptitle(subtitle, fontsize=SUBTITLE_SIZE, color=TEXT_COLOR)
    return figure, panel.subplots(1, columns, sharey=True, squeeze=False)[0]


def _style(axes, x_label: str, y_label: str) -> None:
    """Axis labels, a light grid behind the data and no top or right frame."""
    axes.set_xlabel(x_label, color=TEXT_COLOR)
    axes.set_ylabel(y_label, color=TEXT_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _legend(figure, handles: list, columns: int, title=None) -> None:
    """One legend below the axes, so it never covers the data."""
    figure.legend(handles=handles, loc="outside lower center", ncols=columns, frameon=False, title=title)


def _distance_axis(axes, headline_distances: list, max_distance: int) -> None:
    """Log x axis with the headline distances up to max_distance as its only ticks."""
    axes.set_xscale("log")
    ticks = [distance for distance in headline_distances if distance <= max_distance]
    axes.set_xticks(ticks, labels=[str(distance) for distance in ticks])
    axes.minorticks_off()


def _up_to(chosen, max_distance: int, headline_distances: list, label: str) -> pd.DataFrame:
    """Lines up to max_distance in distance order; raise when there are none or a headline distance is missing."""
    shown = chosen[chosen["distance"] <= max_distance].sort_values("distance")
    if shown.empty:
        raise ValueError(f"no {label} lines up to distance {max_distance}; the first is at {chosen['distance'].min()}")
    headline = [distance for distance in headline_distances if distance <= max_distance]
    _check_asked(headline, _values(shown["distance"]), "distance")
    return shown


def _curve_lines(lines, sample: str, measure: str, max_distance: int, headline_distances: list) -> pd.DataFrame:
    """Lines of one measure, split all, up to max_distance, in distance order."""
    chosen = _sample_lines(lines, sample, ALL)
    _check_asked([measure], _values(chosen["measure"]), "measure")
    return _up_to(chosen[chosen["measure"] == measure], max_distance, headline_distances, measure)


def _curve_kind(measure: str, lines) -> str:
    """The key of CURVE_TEXTS and Y_LIMITS for a measure; raise for a measure with no curve."""
    kind = SHARE_INSIDE if measure.startswith(SHARE_INSIDE_PREFIX) else measure
    if kind not in CURVE_TEXTS:
        shares = [name for name in _values(lines["measure"]) if name.startswith(SHARE_INSIDE_PREFIX)]
        raise ValueError(f"no curve for measure {measure!r}; curves exist for {[CENTRE, WIDTH, *shares, GAP_FORWARD]}")
    return kind


def _no_overlap_marks(axes, headline, with_range: bool) -> None:
    """Markers at the no-overlap values of the headline distances, with bars across starts when with_range."""
    if with_range:
        axes.vlines(headline["distance"], headline["lowest"], headline["highest"], color=NO_OVERLAP_COLOR,
                    linewidth=RANGE_WIDTH, label=LABEL_RANGE)
    axes.plot(headline["distance"], headline["no_overlap_value"], "D", color=NO_OVERLAP_COLOR, linestyle="none",
              markersize=MARKER_SIZE, label=LABEL_NO_OVERLAP)


def _reliable_guide(axes, reliable_line, max_distance: int) -> None:
    """Dotted vertical line where the median calendar days first pass the limit; reliable_line is (distance, days)."""
    if reliable_line is None or reliable_line[0] is None or reliable_line[0] > max_distance:
        return
    distance, days = reliable_line
    axes.axvline(distance, color=RELIABLE_COLOR, linewidth=GUIDE_WIDTH, linestyle="dotted",
                 label=LABEL_RELIABLE.format(days=days, distance=distance))


def curve(lines, other_lines, measure: str, sample: str, max_distance: int, headline_distances: list, reliable_line,
          confidence_level: float, names: tuple) -> Figure:
    """Figure 8: one measure against every distance up to max_distance; reliable_line is (distance, days) or None."""
    kind = _curve_kind(measure, lines)
    this = _curve_lines(lines, sample, measure, max_distance, headline_distances)
    other = _curve_lines(other_lines, sample, measure, max_distance, headline_distances)
    texts = CURVE_TEXTS[kind]
    right_value = this["right_value"].iloc[0]
    figure, (axes,) = _frame(CURVE_SIZE_INCHES, texts["title"], texts["subtitle"].format(right_value=right_value), 1)
    axes.fill_between(this["distance"], this["band_low"], this["band_high"], color=ESTIMATE_COLOR, alpha=BAND_ALPHA,
                      linewidth=0, label=LABEL_BAND.format(level=_percent(confidence_level)))
    axes.plot(this["distance"], this["estimate"], color=ESTIMATE_COLOR, linewidth=LINE_WIDTH, label=LABEL_ESTIMATE)
    _no_overlap_marks(axes, this[this["distance"].isin(headline_distances)], with_range=True)
    axes.plot(other["distance"], other["estimate"], color=OTHER_COLOR, linewidth=LINE_WIDTH, linestyle="dotted",
              label=LABEL_OTHER.format(name=names[1]))
    axes.axhline(right_value, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed", label=LABEL_RIGHT)
    _reliable_guide(axes, reliable_line, max_distance)
    _distance_axis(axes, headline_distances, max_distance)
    axes.set_ylim(*Y_LIMITS[kind])
    _style(axes, X_LABEL, texts["y_label"])
    _legend(figure, axes.get_legend_handles_labels()[0], CURVE_LEGEND_COLUMNS, title=f"{names[0]}, {sample} sample")
    return figure


def _verdict_cell(line) -> tuple:
    """(code, text) of one grid cell: 0 with 'no test', or 1 (in) or 2 (out) with the no-overlap value."""
    if line is None or pd.isna(line["inside_range"]):
        return 0, NO_TEST_WORD
    inside = bool(line["inside_range"])
    return (1 if inside else 2), f"{_number(line['no_overlap_value'])}\n{IN_WORD if inside else OUT_WORD}"


def _verdicts(lines, sample: str, distances: list, measures: list) -> tuple:
    """The measures with a test at one or more distances, and the (code, text) of each of their cells."""
    chosen = _sample_lines(lines, sample, ALL)
    _check_asked(distances, _values(chosen["distance"]), "distance")
    _check_asked(measures, _values(chosen["measure"]), "measure")
    indexed = _by_key(chosen, ["distance", "measure"])
    cells = {measure: [_verdict_cell(_line(indexed, (distance, measure))) for distance in distances]
             for measure in measures}
    tested = [measure for measure, row in cells.items() if any(code for code, _ in row)]
    return tested, [cells[measure] for measure in tested]


def verdict_grid(lines, sample: str, distances: list, measures: list, confidence_level: float) -> Figure:
    """Figure 9: in or out for every test on non-overlapping rows, one row per measure, one column per distance."""
    names, cells = _verdicts(lines, sample, distances, measures)
    if not names:
        raise ValueError(f"no test in the {sample} sample at distances {distances} for measures {measures}")
    figure, (axes,) = _frame(GRID_SIZE_INCHES, GRID_TITLE, GRID_SUBTITLE.format(level=_percent(confidence_level)), 1)
    codes = np.array([[code for code, _ in row] for row in cells])
    axes.pcolormesh(codes, cmap=ListedColormap([NO_TEST_COLOR, IN_COLOR, OUT_COLOR]), vmin=-0.5, vmax=2.5,
                    edgecolors=CELL_EDGE_COLOR, linewidth=CELL_EDGE_WIDTH)
    for row_number, row in enumerate(cells):
        for column_number, (_, text) in enumerate(row):
            axes.text(column_number + 0.5, row_number + 0.5, text, ha="center", va="center", fontsize=CELL_TEXT_SIZE,
                      color=TEXT_COLOR)
    axes.set_xticks(np.arange(len(distances)) + 0.5, labels=[str(distance) for distance in distances])
    axes.set_yticks(np.arange(len(names)) + 0.5, labels=names)
    axes.invert_yaxis()
    axes.tick_params(length=0)
    axes.spines[:].set_visible(False)
    axes.set_xlabel(GRID_X_LABEL, color=TEXT_COLOR)
    axes.set_ylabel(GRID_Y_LABEL, color=TEXT_COLOR)
    _legend(figure, [Patch(facecolor=color, label=word) for color, word in
                     ((IN_COLOR, IN_WORD), (OUT_COLOR, OUT_WORD), (NO_TEST_COLOR, NO_TEST_WORD))], LEGEND_COLUMNS)
    return figure


def _bucket_lines(bucket_shares, sample: str, distance: int) -> pd.DataFrame:
    """Bucket shares of one sample and distance; raise when there are none."""
    in_sample = bucket_shares[bucket_shares["sample"] == sample]
    if in_sample.empty:
        raise ValueError(f"no bucket shares for sample {sample!r}; available samples: "
                         f"{_values(bucket_shares['sample'])}")
    _check_asked([distance], _values(in_sample["distance"]), "distance")
    return in_sample[in_sample["distance"] == distance]


def buckets(bucket_shares, lines, sample: str, distance: int) -> Figure:
    """Figure 10: share of closes in each bucket of u at one distance, all rows and non-overlapping rows."""
    chosen = _bucket_lines(bucket_shares, sample, distance)
    centre = _sample_lines(lines, sample, ALL)
    centre = _by_key(centre[centre["measure"] == CENTRE], ["distance"])
    _check_asked([distance], _values(centre.index), "distance")
    count = int(chosen["bucket"].max())
    figure, panels = _frame(BUCKET_SIZE_INCHES, BUCKET_TITLE.format(distance=distance), BUCKET_SUBTITLE, 2)
    for axes, (row_set, panel_title) in zip(panels, BUCKET_PANELS.items()):
        shares = chosen[chosen["row_set"] == row_set]
        axes.bar(shares["bucket"], shares["share"], width=BAR_WIDTH, color=ESTIMATE_COLOR, label=LABEL_BARS)
        axes.axhline(1 / count, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed",
                     label=LABEL_EQUAL.format(buckets=count))
        axes.set_xticks(shares["bucket"])
        effective_rows = _number(centre.loc[distance, "effective_rows"])
        axes.set_title(panel_title.format(rows=_count(shares["rows"].iloc[0]), effective_rows=effective_rows),
                       color=TEXT_COLOR)
        _style(axes, BUCKET_X_LABEL.format(buckets=count), BUCKET_Y_LABEL)
    panels[0].set_ylim(0, BAR_HEADROOM * max(chosen["share"].max(), 1 / count))
    _legend(figure, panels[0].get_legend_handles_labels()[0], LEGEND_COLUMNS)
    return figure


def comparison_curve(comparison, sample: str, max_distance: int, headline_distances: list, confidence_level: float,
                     names: tuple) -> Figure:
    """Figure 11: mean log-density difference against distance, with its band and the no-overlap values."""
    chosen = _up_to(_comparison_lines(comparison, sample).reset_index(), max_distance, headline_distances, "comparison")
    figure, (axes,) = _frame(CURVE_SIZE_INCHES, COMPARISON_TITLE, COMPARISON_SUBTITLE, 1)
    axes.fill_between(chosen["distance"], chosen["band_low"], chosen["band_high"], color=ESTIMATE_COLOR,
                      alpha=BAND_ALPHA, linewidth=0, label=LABEL_BAND.format(level=_percent(confidence_level)))
    axes.plot(chosen["distance"], chosen["estimate"], color=ESTIMATE_COLOR, linewidth=LINE_WIDTH,
              label=LABEL_DIFFERENCE)
    _no_overlap_marks(axes, chosen[chosen["distance"].isin(headline_distances)], with_range=False)
    axes.axhline(0, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed", label=LABEL_NO_DIFFERENCE)
    _distance_axis(axes, headline_distances, max_distance)
    axes.set_ylim(*COMPARISON_LIMITS)
    _style(axes, X_LABEL, COMPARISON_Y_LABEL)
    _legend(figure, axes.get_legend_handles_labels()[0], CURVE_LEGEND_COLUMNS,
            title=f"{names[0]} minus {names[1]}, {sample} sample")
    return figure
