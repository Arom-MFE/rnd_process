"""The report figures as PNG files at print size: Times type, no titles, lines told apart in grayscale.

Each builder returns a matplotlib Figure and must run inside matplotlib.rc_context(STYLE); write_all builds and saves
them all under <output_dir>/report/figures. Numbers come from the stored results through correction.compare.
"""
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from correction import compare
from correction import density as correction_density
from correction import plots as correction_plots
from evaluation import measures
from rnd import pipeline
from rnd import plots as rnd_plots
from rnd import review as rnd_review
from rnd import store as rnd_store

REPORT_FOLDER = "report"
FIGURES_FOLDER = "figures"

# print size: full-width figures span the text block, the others are narrower
DPI = 300
FULL_WIDTH_INCHES = 6.5
NARROW_WIDTH_INCHES = 5.0
SMILE_HEIGHT_INCHES = 2.7
GRID_HEIGHT_INCHES = 4.4
DENSITY_HEIGHT_INCHES = 3.3
BUCKET_HEIGHT_INCHES = 3.5
FONT_SIZE = 9
TAG_SIZE = 10
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE, "figure.labelsize": FONT_SIZE, "savefig.dpi": DPI,
}

# lines and marks at print size
LINE_WIDTH = 1.2
GUIDE_WIDTH = 0.8
GRID_WIDTH = 0.4
BAND_ALPHA = 0.2
LIGHT_BAND_ALPHA = 0.08
MID_SIZE = 2.0
QUOTE_ALPHA = 0.6
LEGEND_ALPHA = 0.9
TEXT_COLOR = compare.TEXT_COLOR
GUIDE_COLOR = compare.GUIDE_COLOR
GRID_COLOR = compare.GRID_COLOR
# the raw density, then the corrections in order, in the notebook colors; dashed is kept for the right value
SOURCE_LINE_STYLES = ("solid", "dashdot", "dotted", (0, (5, 1.5, 1, 1.5, 1, 1.5)))
RIGHT_STYLE = "dashed"
# vertical lines at levels of the index, each with a dash pattern no density uses
LEVEL_STYLES = {"Forward": (0, (5, 2.5)), "Spot": (0, (1, 2.5)), "Close at expiry": (0, (9, 2, 2, 2))}

# labels, American spelling, each with its unit
DISTANCE_LABEL = "Distance to expiry (trading days)"
MEASURE_LABELS = {
    compare.CENTRE: "Center (unitless)", compare.WIDTH: "Width (unitless)",
    compare.INSIDE: "Share inside 90% (unitless)", compare.GAP_FORWARD: "Below-forward gap (unitless)",
    compare.GAIN: "Log score gain over raw (unitless)",
}
RIGHT_LABEL = "Correct value"
NO_GAIN_LABEL = "No gain"
INDEX_LEVEL_LABEL = "Index level at expiry (index points)"
DENSITY_LABEL = "Density (per index point)"

# legend places, chosen where each panel has no data
RAW_LEGEND_PLACE = "upper left"
SOURCES_LEGEND_PLACE = "upper left"
GUIDES_LEGEND_PLACE = "lower left"
GAIN_LEGEND_PLACE = "upper left"
# the panels of Figure 3 are short, so its legends have tighter rows and sit nearer the corner
COMPACT_LEGEND = {"labelspacing": 0.3, "borderaxespad": 0.25}
SMILE_LEGEND_PLACE = "upper right"
DENSITY_LEGEND_PLACE = "upper left"
EXAMPLE_LEGEND_PLACE = "upper left"

# bucket figure: panels in a grid, the cell after the last panel holds the legend
BUCKET_GRID = (2, 4)
BUCKET_Y_STEP = 0.1
COUNT_POSITION = (0.96, 0.95)


def _style(axes, x_label: str, y_label: str) -> None:
    """Axis labels, a light grid behind the data and no top or right frame."""
    axes.set_xlabel(x_label, color=TEXT_COLOR)
    axes.set_ylabel(y_label, color=TEXT_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _tag(axes, number: int, text: str = "") -> None:
    """The tag (a), (b), ... of a panel just above its top-left corner, so it never sits on the data."""
    tag = f"({chr(ord('a') + number)}) {text}".strip()
    axes.text(0, 1.03, tag, transform=axes.transAxes, ha="left", va="bottom", fontsize=TAG_SIZE, color=TEXT_COLOR)


def _legend(axes, place: str, handles=None, backed: bool = True, compact: bool = False) -> None:
    """A legend inside the panel, on a light backing unless that would hide part of a band."""
    keywords = {"handles": handles} if handles is not None else {}
    if compact:
        keywords.update(COMPACT_LEGEND)
    axes.legend(loc=place, frameon=backed, framealpha=LEGEND_ALPHA, edgecolor="none", **keywords)


def _line(style: dict) -> dict:
    """Plot keywords of a source style."""
    return {"color": style["color"], "linestyle": style["linestyle"], "linewidth": LINE_WIDTH}


def _source_styles(sources: dict) -> dict:
    """Each source's notebook color with its report line style, by source key."""
    if len(sources) > len(SOURCE_LINE_STYLES):
        raise ValueError(f"at most {len(SOURCE_LINE_STYLES)} sources have a line style, got {list(sources)}")
    return {key: {"color": source["style"]["color"], "linestyle": line_style}
            for (key, source), line_style in zip(sources.items(), SOURCE_LINE_STYLES)}


def _level_text(source: dict) -> str:
    """The confidence level of a source's bands as percent text, e.g. 95%."""
    return f"{source['spec']['confidence_level']:.0%}"


def _right_value(source: dict, sample: str, measure: str) -> float:
    """The stored right value of a measure; raise unless the lines hold exactly one."""
    lines = source["lines"]
    chosen = lines[(lines["sample"] == sample) & (lines["split"] == measures.ALL) & (lines["measure"] == measure)]
    values = chosen["right_value"].unique()
    if len(values) != 1:
        raise ValueError(f"{source['name']} {measure}: expected one stored right value, got {list(values)}")
    return float(values[0])


def _distance_axis(axes, core_distances: list, last_distance: int) -> None:
    """Log x axis with the core distances up to last_distance as its only ticks."""
    axes.set_xscale("log")
    ticks = [distance for distance in core_distances if distance <= last_distance]
    axes.set_xticks(ticks, labels=[str(distance) for distance in ticks])
    axes.minorticks_off()


def _measure_panel(axes, entries: list, measure: str, right_value: float, right_label: str, core_distances: list,
                   last_distance: int, label: str) -> None:
    """Draw (name, values, style, band alpha, band label) entries of one measure on the fixed y limits of compare.

    Raise when an estimate leaves the limits; print where a shaded band runs past them.
    """
    low, high = compare.Y_LIMITS[measure]
    for name, values, style, band_alpha, band_label in entries:
        estimate = values[compare.ESTIMATE]
        outside = values.index[(estimate < low) | (estimate > high)].tolist()
        if outside:
            raise ValueError(f"{label}: the {name} line leaves the y limits {(low, high)} at distances {outside}")
        if band_alpha:
            axes.fill_between(values.index, values[compare.LOW], values[compare.HIGH], color=style["color"],
                              alpha=band_alpha, linewidth=0, label=band_label)
            cut = values.index[(values[compare.LOW] < low) | (values[compare.HIGH] > high)].tolist()
            if cut:
                where = f"distance {cut[0]}" if len(cut) == 1 else f"{len(cut)} distances from {cut[0]} to {cut[-1]}"
                print(f"{label}: the {name} band runs past the panel at {where}")
        axes.plot(values.index, estimate, label=name, **_line(style))
    axes.axhline(right_value, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle=RIGHT_STYLE, label=right_label)
    axes.set_ylim(low, high)
    _distance_axis(axes, core_distances, last_distance)
    _style(axes, DISTANCE_LABEL, MEASURE_LABELS[measure])


def _vol_percent(total_variance, tau_years):
    """Implied vol in percent from total variance and time to expiry in years."""
    # implied vol = sqrt(w / tau)
    return rnd_plots.PERCENT * np.sqrt(total_variance / tau_years)


def _smile_panel(axes, row, used) -> None:
    """Implied vol of each used quote from bid to ask, its mid, and the fitted curve over the quoted range."""
    tau = row["tau_years"]
    axes.vlines(used["k"], _vol_percent(used["w_bid"], tau), _vol_percent(used["w_ask"], tau),
                color=rnd_plots.QUOTE_COLOR, linewidth=GUIDE_WIDTH, alpha=QUOTE_ALPHA, label="Bid to ask")
    axes.plot(used["k"], _vol_percent(used["w_mid"], tau), linestyle="none", marker="o", markersize=MID_SIZE,
              color=rnd_plots.QUOTE_COLOR, label="Mid")
    curve, params = rnd_store.curve_from_row(row)
    k = np.linspace(row["k_min"], row["k_max"], rnd_plots.SMILE_POINTS)
    axes.plot(k, _vol_percent(curve.total_variance(params, k)[0], tau), color=rnd_plots.FIT_COLOR,
              linewidth=LINE_WIDTH, label=f"Fitted {row['smile'].upper()} curve")
    _style(axes, "Log-moneyness k (unitless)", "Implied volatility (percent)")
    _legend(axes, SMILE_LEGEND_PLACE)


def _density_panel(axes, row) -> None:
    """The density with lines up to it at the forward and at its stored 5%, 50% and 95% points."""
    strikes = correction_plots.strike_grid(row)
    forward = row["forward"]
    axes.plot(strikes, rnd_store.density_from_row(row, strikes), color=rnd_plots.QUOTE_COLOR, linewidth=LINE_WIDTH,
              label="Density")
    # each line stops at the density, which leaves the corner above the left tail free for the legend
    levels = [("Forward", [forward], rnd_plots.FIT_COLOR, "dashed"),
              ("50% point", [forward * row["q50"]], GUIDE_COLOR, "dotted"),
              ("5% and 95% points", [forward * row["q05"], forward * row["q95"]], GUIDE_COLOR, "dashdot")]
    for label, strikes_at, color, line_style in levels:
        axes.vlines(strikes_at, 0, rnd_store.density_from_row(row, np.array(strikes_at)), color=color,
                    linewidth=GUIDE_WIDTH, linestyle=line_style, label=label)
    axes.set_ylim(bottom=0)
    axes.ticklabel_format(axis="y", style="plain")
    _style(axes, INDEX_LEVEL_LABEL, DENSITY_LABEL)
    _legend(axes, DENSITY_LEGEND_PLACE)


def smile_and_density(output_dir, source_run: str, root: str, case: dict) -> Figure:
    """Figure 1: the smile of the example expiry against its quotes, and its raw density."""
    row = case["slice"]
    day = case["asof_date"]
    points = rnd_review.quietly(rnd_store.load_points, output_dir, source_run, root, day, day)
    used = points[(points["expiration"] == row["expiration"]) & (points["status"] == pipeline.USED)]
    if used.empty:
        raise ValueError(f"no used quote stored for trade date {day}, expiration {row['expiration']}")
    figure = Figure(figsize=(FULL_WIDTH_INCHES, SMILE_HEIGHT_INCHES), layout="constrained")
    smile_axes, density_axes = figure.subplots(1, 2)
    _smile_panel(smile_axes, row, used)
    _density_panel(density_axes, row)
    for number, axes in enumerate((smile_axes, density_axes)):
        _tag(axes, number)
    return figure


def raw_accuracy_by_distance(raw_full: dict, sample: str, core_distances: list, last_distance: int) -> Figure:
    """Figure 2: four measures of the raw density at every distance, each with its stored band and right value."""
    distances = list(range(1, last_distance + 1))
    values = compare.estimates_values(raw_full, sample, distances, compare.CURVE_MEASURES)
    style = {"color": raw_full["style"]["color"], "linestyle": SOURCE_LINE_STYLES[0]}
    figure = Figure(figsize=(FULL_WIDTH_INCHES, GRID_HEIGHT_INCHES), layout="constrained")
    panels = figure.subplots(2, 2).ravel()
    for number, (axes, measure) in enumerate(zip(panels, compare.CURVE_MEASURES)):
        entry = (raw_full["name"], values[compare.LABELS[measure]], style, BAND_ALPHA, f"{_level_text(raw_full)} band")
        _measure_panel(axes, [entry], measure, _right_value(raw_full, sample, measure), RIGHT_LABEL, core_distances,
                       last_distance, f"raw accuracy panel ({chr(ord('a') + number)})")
        _tag(axes, number)
    _legend(panels[0], RAW_LEGEND_PLACE)
    return figure


def corrections_by_distance(sources: dict, sample: str, core_distances: list, last_distance: int) -> Figure:
    """Figure 3: three measures of every source at every distance, then each correction's gain over raw."""
    distances = list(range(1, last_distance + 1))
    styles = _source_styles(sources)
    raw = sources[compare.RAW]
    level = _level_text(raw)
    lines = {key: compare.estimates_values(source, sample, distances, compare.PAIR_MEASURES)
             for key, source in sources.items()}
    figure = Figure(figsize=(FULL_WIDTH_INCHES, GRID_HEIGHT_INCHES), layout="constrained")
    panels = figure.subplots(2, 2).ravel()
    for number, (axes, measure) in enumerate(zip(panels, compare.PAIR_MEASURES)):
        # only the raw band is shaded, so four bands never pile up
        entries = [(source["name"], lines[key][compare.LABELS[measure]], styles[key],
                    BAND_ALPHA if key == compare.RAW else 0, f"{raw['name']}: {level} band")
                   for key, source in sources.items()]
        _measure_panel(axes, entries, measure, _right_value(raw, sample, measure), RIGHT_LABEL, core_distances,
                       last_distance, f"corrections panel ({chr(ord('a') + number)})")
        _tag(axes, number)
    gains = compare.gains_values(sources, sample, distances)
    gain_axes = panels[len(compare.PAIR_MEASURES)]
    entries = [(source["name"], gains[source["name"]], styles[key], LIGHT_BAND_ALPHA, None)
               for key, source in sources.items() if key != compare.RAW]
    _measure_panel(gain_axes, entries, compare.GAIN, 0.0, NO_GAIN_LABEL, core_distances, last_distance,
                   f"corrections panel ({chr(ord('a') + len(compare.PAIR_MEASURES))})")
    _tag(gain_axes, len(compare.PAIR_MEASURES))
    # one legend would cover the lines, so its entries go to the free corners of three panels
    handles = dict(zip(*reversed(panels[0].get_legend_handles_labels())))
    _legend(panels[0], SOURCES_LEGEND_PLACE, [handles[source["name"]] for source in sources.values()], backed=False,
            compact=True)
    _legend(panels[1], GUIDES_LEGEND_PLACE, [handles[f"{raw['name']}: {level} band"], handles[RIGHT_LABEL]],
            backed=False, compact=True)
    gain_handles = dict(zip(*reversed(gain_axes.get_legend_handles_labels())))
    band = Patch(facecolor=GUIDE_COLOR, alpha=BAND_ALPHA, label=f"{level} band of each gain")
    _legend(gain_axes, GAIN_LEGEND_PLACE, [band, gain_handles[NO_GAIN_LABEL]], compact=True)
    return figure


def density_example(sources: dict, case: dict) -> Figure:
    """Figure 4: the raw and the three corrected densities of the example expiry, with forward, spot and close."""
    styles = _source_styles(sources)
    row, raw_row = case["slice"], case["raw_row"]
    strikes = correction_plots.strike_grid(row)
    figure = Figure(figsize=(NARROW_WIDTH_INCHES, DENSITY_HEIGHT_INCHES), layout="constrained")
    axes = figure.subplots()
    axes.plot(strikes, rnd_store.density_from_row(row, strikes), label=case["raw"]["name"],
              **_line(styles[compare.RAW]))
    for key, correction in case["corrections"].items():
        values = correction_density.corrected_density(row, correction["params"], correction["method"], strikes)
        axes.plot(strikes, values, label=correction["name"], **_line(styles[key]))
    levels = {"Forward": raw_row["forward"], "Spot": raw_row["spot"], "Close at expiry": raw_row["close"]}
    for name, level in levels.items():
        axes.axvline(level, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle=LEVEL_STYLES[name], label=name)
    axes.set_ylim(bottom=0)
    axes.ticklabel_format(axis="y", style="plain")
    _style(axes, INDEX_LEVEL_LABEL, DENSITY_LABEL)
    _legend(axes, EXAMPLE_LEGEND_PLACE)
    return figure


def buckets_raw(raw_full: dict, sample: str, distances: list) -> Figure:
    """Figure 5: the share of closes in each equal bucket of u, one small panel per distance, raw density."""
    rows, columns = BUCKET_GRID
    if len(distances) >= rows * columns:
        raise ValueError(f"{len(distances)} distances leave no cell of the {rows} by {columns} grid for the legend")
    values = compare.bucket_values([raw_full], sample, distances)
    count = int(values["bucket"].max())
    color = raw_full["style"]["color"]
    figure = Figure(figsize=(FULL_WIDTH_INCHES, BUCKET_HEIGHT_INCHES), layout="constrained")
    cells = figure.subplots(rows, columns, sharex=True, sharey=True).ravel()
    for number, (axes, distance) in enumerate(zip(cells, distances)):
        panel = values[values["distance"] == distance]
        # bucket b holds u from (b - 1) / count to b / count; its bar stands at the middle
        axes.bar((panel["bucket"] - 0.5) / count, panel["share"], width=compare.BAR_WIDTH / count, color=color,
                 alpha=compare.BAR_ALPHA)
        axes.axhline(1 / count, color=TEXT_COLOR, linewidth=GUIDE_WIDTH, linestyle=RIGHT_STYLE, zorder=3)
        axes.text(*COUNT_POSITION, f"n = {int(panel['rows'].iloc[0])}", transform=axes.transAxes, ha="right",
                  va="top", color=TEXT_COLOR)
        axes.grid(axis="y", color=GRID_COLOR, linewidth=GRID_WIDTH)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
        # every panel shows its own x ticks, as the top row has panels with no panel below them
        axes.tick_params(labelbottom=True)
        unit = "trading day" if distance == 1 else "trading days"
        _tag(axes, number, f"{distance} {unit}")
    legend_axes = cells[len(distances)]
    legend_axes.axis("off")
    for axes in cells[len(distances) + 1:]:
        axes.set_visible(False)
    handles = [Patch(facecolor=color, alpha=compare.BAR_ALPHA, label=f"{raw_full['name']}"),
               Line2D([], [], color=TEXT_COLOR, linewidth=GUIDE_WIDTH, linestyle=RIGHT_STYLE,
                      label=f"{RIGHT_LABEL}: {1 / count:.2f}")]
    legend_axes.legend(handles=handles, loc="center", frameon=False)
    cells[0].set_xlim(0, 1)
    cells[0].set_xticks(compare.BUCKET_X_TICKS, labels=[f"{tick:g}" for tick in compare.BUCKET_X_TICKS])
    # ticks first, as setting ticks can widen the limits; linspace ends exactly at the limit
    cells[0].set_yticks(np.linspace(0, compare.BUCKET_Y_LIMIT, round(compare.BUCKET_Y_LIMIT / BUCKET_Y_STEP) + 1))
    cells[0].set_ylim(0, compare.BUCKET_Y_LIMIT)
    figure.supxlabel("Position of the close u (unitless)", color=TEXT_COLOR)
    figure.supylabel("Share of closes (unitless)", color=TEXT_COLOR)
    return figure


def build_all(output_dir, source_run: str, root: str, raw_full: dict, sources: dict, case: dict, sample: str,
              core_distances: list, last_distance: int) -> dict:
    """Every report figure by file name; call inside matplotlib.rc_context(STYLE)."""
    return {
        "smile_and_density": smile_and_density(output_dir, source_run, root, case),
        "raw_accuracy_by_distance": raw_accuracy_by_distance(raw_full, sample, core_distances, last_distance),
        "corrections_by_distance": corrections_by_distance(sources, sample, core_distances, last_distance),
        "density_example": density_example(sources, case),
        "buckets_raw": buckets_raw(raw_full, sample, core_distances),
    }


def write_all(output_dir, source_run: str, root: str, raw_full: dict, sources: dict, case: dict, sample: str,
              core_distances: list, last_distance: int) -> None:
    """Build every figure and save it as <output_dir>/report/figures/<name>.png, replacing any stored one."""
    folder = Path(output_dir) / REPORT_FOLDER / FIGURES_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    # tick labels are made when a figure is drawn, so building and saving both run inside the style
    with matplotlib.rc_context(STYLE):
        built = build_all(output_dir, source_run, root, raw_full, sources, case, sample, core_distances, last_distance)
        for name, figure in built.items():
            file_path = folder / f"{name}.png"
            figure.savefig(file_path, dpi=DPI)
            print(f"wrote {file_path}: {figure.get_size_inches()[0]:g} in wide at {DPI} dpi")
