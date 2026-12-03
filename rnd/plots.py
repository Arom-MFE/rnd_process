"""One figure per fitted expiry: the smile against the quotes, and the density with its forward and quantiles."""
from pathlib import Path

import matplotlib

# Agg draws to files only, so figures work with no display
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from datapull import trading_calendar  # noqa: E402
from rnd import pipeline, store  # noqa: E402

FIGURE_SIZE_INCHES = (13, 5.2)
DPI = 120
SMILE_POINTS = 400
DENSITY_POINTS = 600
# the density panel spans DENSITY_RANGE times the log range from q01 to q99
DENSITY_RANGE = 1.5
PERCENT = 100
BAR_WIDTH = 0.8
BAR_ALPHA = 0.5
MID_SIZE = 2.5
LINE_WIDTH = 1.6
GUIDE_WIDTH = 1.1
GRID_WIDTH = 0.6
QUOTE_COLOR = "#2a78d6"
FIT_COLOR = "#eb6834"
GUIDE_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"
TEXT_COLOR = "#0b0b0b"


def _vol_pct(total_variance, tau_years):
    """Implied vol in percent from total variance."""
    return PERCENT * np.sqrt(total_variance / tau_years)


def _style(axes, x_label: str, y_label: str) -> None:
    """Axis labels, a light grid behind the data and no top or right frame."""
    axes.set_xlabel(x_label, color=TEXT_COLOR)
    axes.set_ylabel(y_label, color=TEXT_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _smile_panel(axes, row, points) -> None:
    """Bid to ask bars and mids of the used points against k, with the fitted curve over the quoted range."""
    used = points[(points["expiration"] == row["expiration"]) & (points["status"] == pipeline.USED)]
    tau = row["tau_years"]
    axes.vlines(
        used["k"], _vol_pct(used["w_bid"], tau), _vol_pct(used["w_ask"], tau),
        color=QUOTE_COLOR, linewidth=BAR_WIDTH, alpha=BAR_ALPHA, label="bid to ask",
    )
    axes.plot(used["k"], _vol_pct(used["w_mid"], tau), "o", color=QUOTE_COLOR, markersize=MID_SIZE, label="mid")
    curve, params = store.curve_from_row(row)
    k = np.linspace(row["k_min"], row["k_max"], SMILE_POINTS)
    w, _, _ = curve.total_variance(params, k)
    axes.plot(k, _vol_pct(w, tau), color=FIT_COLOR, linewidth=LINE_WIDTH, label=f"{row['smile']} fit")
    _style(axes, "k = ln(K/F)", "implied vol, percent")
    axes.legend(frameon=False)


def _density_panel(axes, row) -> None:
    """Density over the central range with lines at the forward, the median and the 5% and 95% quantiles."""
    forward = row["forward"]
    k = np.linspace(DENSITY_RANGE * np.log(row["q01"]), DENSITY_RANGE * np.log(row["q99"]), DENSITY_POINTS)
    strike = forward * np.exp(k)
    axes.plot(strike, store.density_from_row(row, strike), color=QUOTE_COLOR, linewidth=LINE_WIDTH, label="density")
    axes.axvline(forward, color=FIT_COLOR, linewidth=GUIDE_WIDTH, label=f"forward {forward:.1f}")
    axes.axvline(forward * row["q50"], color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle=":", label="median")
    axes.axvline(forward * row["q05"], color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="--", label="5% and 95%")
    axes.axvline(forward * row["q95"], color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="--")
    axes.set_ylim(bottom=0)
    _style(axes, "index level", "density per index point")
    axes.legend(frameon=False)


def _title(row) -> str:
    """Root, snapshot, expiration and days to expiry; then the fit errors."""
    days = row["tau_years"] * trading_calendar.DAYS_PER_YEAR
    return (
        f"{row['root']} {row['asof_date']} {row['asof_time_et']} ET, expiration {row['expiration']}, "
        f"{days:.1f} days to expiry\n"
        f"inside the spread {row['share_inside_spread']:.0%} of points, "
        f"rms vol error {row['rms_vol_error_pct']:.2f} vol points, variance gap {row['variance_gap_pct']:+.2f}%"
    )


def expiry_figure(slices_row, points, file_path) -> None:
    """Draw one expiry with status ok as two panels side by side and save it as file_path."""
    figure, (smile_axes, density_axes) = plt.subplots(1, 2, figsize=FIGURE_SIZE_INCHES)
    try:
        _smile_panel(smile_axes, slices_row, points)
        _density_panel(density_axes, slices_row)
        figure.suptitle(_title(slices_row), color=TEXT_COLOR)
        figure.tight_layout()
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=DPI)
    finally:
        plt.close(figure)
