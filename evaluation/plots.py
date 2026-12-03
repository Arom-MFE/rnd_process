"""Figures of one block's results: a measure against distance, and the shares of u in equal buckets."""
from pathlib import Path

import matplotlib

# Agg draws to files only, so figures work with no display
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evaluation import measures  # noqa: E402

FIGURE_SIZE_INCHES = (9, 5.2)
DPI = 120
LINE_WIDTH = 1.6
GUIDE_WIDTH = 1.1
GRID_WIDTH = 0.6
MARKER_SIZE = 5
BAND_ALPHA = 0.25
BAR_WIDTH = 0.8
# room above the tallest bar, so the legend never covers a bar
BAR_HEADROOM = 1.3
ESTIMATE_COLOR = "#2a78d6"
RELIABLE_COLOR = "#eb6834"
GUIDE_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"
TEXT_COLOR = "#0b0b0b"
# y limits per curve; a band that leaves them is cut by the axes
Y_LIMITS = {"centre": (-1.0, 1.0), "width": (0.0, 2.0), "share_inside": (0.6, 1.0), "gap_forward": (-0.3, 0.3)}
CURVE_FILES = {
    "centre": "centre_by_distance.png", "width": "width_by_distance.png",
    "share_inside": "band_share_by_distance.png", "gap_forward": "gap_forward_by_distance.png",
}
BUCKET_FILE = "buckets_h{distance:03d}.png"
FIGURES_FOLDER = "figures"


def _style(axes, x_label: str, y_label: str) -> None:
    """Axis labels, a light grid behind the data and no top or right frame."""
    axes.set_xlabel(x_label, color=TEXT_COLOR)
    axes.set_ylabel(y_label, color=TEXT_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _save(figure, file_path) -> None:
    """Lay out figure and save it as file_path, making its folder if needed."""
    figure.tight_layout()
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file_path, dpi=DPI)


def _guides(axes, right_value: float, reliable_line) -> None:
    """Dashed line at the right value, and a dotted line where the median calendar days first pass the limit."""
    axes.axhline(right_value, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="--",
                 label=f"right value {right_value:g}")
    if reliable_line is not None:
        distance, days = reliable_line
        axes.axvline(distance, color=RELIABLE_COLOR, linewidth=GUIDE_WIDTH, linestyle=":",
                     label=f"median calendar days above {days} from distance {distance}")


def curve_by_distance(lines, y_limits: tuple, headline_distances: list, reliable_line, title: str, file_path) -> None:
    """One measure's estimate and band against distance on a log axis; reliable_line is (distance, days) or None."""
    if lines.empty:
        raise ValueError(f"no lines to draw for {file_path}")
    measure, right_value = lines["measure"].iloc[0], lines["right_value"].iloc[0]
    headline = lines[lines["distance"].isin(headline_distances)]
    figure, axes = plt.subplots(figsize=FIGURE_SIZE_INCHES)
    try:
        axes.fill_between(lines["distance"], lines["band_low"], lines["band_high"], color=ESTIMATE_COLOR,
                          alpha=BAND_ALPHA, linewidth=0, label="band")
        axes.plot(lines["distance"], lines["estimate"], color=ESTIMATE_COLOR, linewidth=LINE_WIDTH, label="estimate")
        axes.plot(headline["distance"], headline["estimate"], "o", color=ESTIMATE_COLOR, markersize=MARKER_SIZE,
                  label="headline distances")
        _guides(axes, right_value, reliable_line)
        axes.set_xscale("log")
        axes.set_xticks(headline_distances, labels=[str(distance) for distance in headline_distances])
        axes.minorticks_off()
        axes.set_ylim(*y_limits)
        _style(axes, "distance, trading days to expiry (log scale)", measure)
        axes.set_title(title, color=TEXT_COLOR)
        axes.legend(frameon=False)
        _save(figure, file_path)
    finally:
        plt.close(figure)


def bucket_chart(shares, effective_rows: float, title: str, file_path) -> None:
    """Bars of the share of rows in each bucket of u, with a dashed line at the equal share."""
    buckets = len(shares)
    figure, axes = plt.subplots(figsize=FIGURE_SIZE_INCHES)
    try:
        axes.bar(shares["bucket"], shares["share"], width=BAR_WIDTH, color=ESTIMATE_COLOR, label="share of rows")
        axes.axhline(1 / buckets, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="--",
                     label=f"equal share, 1 in {buckets}")
        axes.set_xticks(shares["bucket"])
        axes.set_ylim(0, BAR_HEADROOM * max(shares["share"].max(), 1 / buckets))
        _style(axes, f"bucket of u, {buckets} equal buckets from 0 to 1", "share of rows")
        axes.set_title(f"{title}\nrows {shares['rows'].iloc[0]}, effective rows {effective_rows:.1f}",
                       color=TEXT_COLOR)
        axes.legend(frameon=False)
        _save(figure, file_path)
    finally:
        plt.close(figure)


def reliable_distance(coverage, calendar_days: int):
    """The first distance whose median calendar days lie above calendar_days, or None."""
    above = coverage.loc[coverage["median_calendar_days"] > calendar_days, "distance"]
    return int(above.min()) if not above.empty else None


def block_figures(lines, shares, coverage, settings: dict, title: str, folder) -> None:
    """The four curves of the strict sample, split all, and one bucket chart per headline distance with a group."""
    strict = lines[(lines["sample"] == measures.STRICT) & (lines["split"] == measures.ALL)]
    figures = Path(folder) / FIGURES_FOLDER
    days = settings["reliable_calendar_days"]
    distance = reliable_distance(coverage, days)
    reliable_line = None if distance is None else (distance, days)
    curves = {"centre": "centre", "width": "width", "gap_forward": "gap_forward",
              "share_inside": measures.share_names(settings["tail_sizes"][0])[2]}
    for kind, measure in curves.items():
        curve_by_distance(strict[strict["measure"] == measure], Y_LIMITS[kind], settings["headline_distances"],
                          reliable_line, f"{title}\n{measure}, strict sample, split all", figures / CURVE_FILES[kind])
    centre = strict[strict["measure"] == "centre"].set_index("distance")
    chosen = shares[(shares["sample"] == measures.STRICT) & (shares["row_set"] == measures.ALL_ROWS)]
    for distance, chart in chosen.groupby("distance"):
        bucket_chart(chart, centre.loc[distance, "effective_rows"], f"{title}\nstrict sample, distance {distance}",
                     figures / BUCKET_FILE.format(distance=distance))
