"""One figure per chosen expiry: the curve in force, and the raw against the corrected density."""
from pathlib import Path

import matplotlib

# Agg draws to files only, so figures work with no display
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from correction import density  # noqa: E402
from correction.methods import METHODS  # noqa: E402
from rnd.plots import DENSITY_POINTS, DENSITY_RANGE  # noqa: E402
from rnd.store import density_from_row  # noqa: E402

FIGURE_SIZE_INCHES = (13, 6.6)
DPI = 120
# the strikes of the density panel the density run draws, so its figures and these cover the same range
GRID_POINTS = DENSITY_POINTS
CURVE_POINTS = 400
# the curve panel stops short of 0 and 1, where a shape below 1 sends the curve to infinity
POSITION_LOW = 0.005
POSITION_HIGH = 0.995
LINE_WIDTH = 1.6
GUIDE_WIDTH = 1.1
GRID_WIDTH = 0.6
LEGEND_FONT_SIZE = 8.5
# the density legend sits below its axes, so no line crosses its text and it covers no curve
DENSITY_LEGEND_ANCHOR = (0.5, -0.13)
DENSITY_LEGEND_COLUMNS = 2
RAW_COLOR = "#2a78d6"
CORRECTED_COLOR = "#eb6834"
GUIDE_COLOR = "#52514e"
CLOSE_COLOR = "#0b0b0b"
GRID_COLOR = "#e4e3df"
TEXT_COLOR = "#0b0b0b"
RAW_STYLE = "-"
CORRECTED_STYLE = "--"
CURVE_STYLE = "-"
NO_CORRECTION_STYLE = "--"
FORWARD_STYLE = "-."
CLOSE_STYLE = ":"
LINE_STYLES = {density.RAW: (RAW_COLOR, RAW_STYLE), density.CORRECTED: (CORRECTED_COLOR, CORRECTED_STYLE)}
NO_CORRECTION_TEXT = "no correction"
CURVE_TEXT = "curve"
POSITION_AXIS_TEXT = "raw position u, the raw chance of ending at or below the strike"
CURVE_AXIS_TEXT = "density of the curve"
STRIKE_AXIS_TEXT = "index level"
DENSITY_AXIS_TEXT = "density per index point"
DENSITY_PANEL_TEXT = "raw and corrected density"


def strike_grid(slice_row) -> np.ndarray:
    """GRID_POINTS strikes over DENSITY_RANGE times the log range from q01 to q99, as the density run's panel."""
    k = np.linspace(DENSITY_RANGE * np.log(slice_row["q01"]), DENSITY_RANGE * np.log(slice_row["q99"]), GRID_POINTS)
    return slice_row["forward"] * np.exp(k)


def _style(axes, x_label: str, y_label: str) -> None:
    """Axis labels, a light grid behind the data and no top or right frame."""
    axes.set_xlabel(x_label, color=TEXT_COLOR)
    axes.set_ylabel(y_label, color=TEXT_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _has_close(row) -> bool:
    """True when the row holds the close of its expiration."""
    return bool(np.isfinite(row["close"]))


def _curve_title(curve_row, method_name: str) -> str:
    """Fit date, pool of distances and training rows of the curve; then its parameters."""
    shapes = ", ".join(f"{name} {curve_row[name]:.3f}" for name in METHODS[method_name].PARAM_NAMES)
    return (
        f"curve of fit date {curve_row['fit_date']}, pool of distances {int(curve_row['pool_low'])} to "
        f"{int(curve_row['pool_high'])}, {int(curve_row['training_rows']):,} training rows\n{shapes}"
    )


def _curve_panel(axes, curve_row, params, method_name: str, raw_row) -> None:
    """The curve against the raw position, a dashed line at 1 for no correction, and the raw position of the close."""
    positions = np.linspace(POSITION_LOW, POSITION_HIGH, CURVE_POINTS)
    axes.plot(positions, METHODS[method_name].density(positions, params), color=CORRECTED_COLOR, linewidth=LINE_WIDTH,
              linestyle=CURVE_STYLE, label=CURVE_TEXT)
    axes.axhline(1, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle=NO_CORRECTION_STYLE, label=NO_CORRECTION_TEXT)
    if _has_close(raw_row):
        axes.axvline(raw_row["u"], color=CLOSE_COLOR, linewidth=GUIDE_WIDTH, linestyle=CLOSE_STYLE,
                     label=f"raw position of the close {raw_row['u']:.3f}")
    axes.set_xlim(0, 1)
    axes.set_ylim(bottom=0)
    _style(axes, POSITION_AXIS_TEXT, CURVE_AXIS_TEXT)
    axes.set_title(_curve_title(curve_row, method_name), color=TEXT_COLOR)
    axes.legend(frameon=False, fontsize=LEGEND_FONT_SIZE)


def _summary_text(side: str, numbers: dict) -> str:
    """Legend text of one density: its median, 5% and 95% quantiles, and its chance below the forward."""
    return (
        f"{side}: median {numbers['median']:.1f}, 5% {numbers['quantile_05']:.1f}, 95% {numbers['quantile_95']:.1f}\n"
        f"chance below the forward {numbers['below_forward']:.3f}"
    )


def _density_panel(axes, slice_row, params, method_name: str, raw_row, summary: dict) -> None:
    """Raw and corrected density against strike, with lines at the forward and at the close."""
    strikes = strike_grid(slice_row)
    values = {
        density.RAW: density_from_row(slice_row, strikes),
        density.CORRECTED: density.corrected_density(slice_row, params, method_name, strikes),
    }
    for side, curve in values.items():
        color, style = LINE_STYLES[side]
        axes.plot(strikes, curve, color=color, linewidth=LINE_WIDTH, linestyle=style,
                  label=_summary_text(side, summary[side]))
    forward = slice_row["forward"]
    axes.axvline(forward, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle=FORWARD_STYLE, label=f"forward {forward:.1f}")
    if _has_close(raw_row):
        axes.axvline(raw_row["close"], color=CLOSE_COLOR, linewidth=GUIDE_WIDTH, linestyle=CLOSE_STYLE,
                     label=f"close {raw_row['close']:.2f}")
    axes.set_ylim(bottom=0)
    _style(axes, STRIKE_AXIS_TEXT, DENSITY_AXIS_TEXT)
    axes.set_title(DENSITY_PANEL_TEXT, color=TEXT_COLOR)
    axes.legend(frameon=False, fontsize=LEGEND_FONT_SIZE, loc="upper center", bbox_to_anchor=DENSITY_LEGEND_ANCHOR,
                ncol=DENSITY_LEGEND_COLUMNS)


def _title(slice_row, raw_row, folder_name: str) -> str:
    """Root, snapshot, expiration and distance; then the correction's folder name."""
    return (
        f"{slice_row['root']} {slice_row['asof_date']} {slice_row['asof_time_et']} ET, expiration "
        f"{slice_row['expiration']}, distance in trading days {raw_row['sessions_to_expiry']}, "
        f"calendar days {raw_row['calendar_days']}\ncorrection {folder_name}"
    )


def density_figure(slice_row, raw_row, curve_row, method_name: str, summary: dict, folder_name: str,
                   file_path) -> None:
    """Draw the curve and the raw against the corrected density side by side and save it as file_path."""
    params = density.curve_params(curve_row, method_name)
    figure, (curve_axes, density_axes) = plt.subplots(1, 2, figsize=FIGURE_SIZE_INCHES)
    try:
        _curve_panel(curve_axes, curve_row, params, method_name, raw_row)
        _density_panel(density_axes, slice_row, params, method_name, raw_row, summary)
        figure.suptitle(_title(slice_row, raw_row, folder_name), color=TEXT_COLOR)
        figure.tight_layout()
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=DPI)
    finally:
        plt.close(figure)
