"""Report figure: the two corrections in force for one expiry, and its density before and after each of them.

Set what you want below and run this file. It reads the stored results, shows the figure and saves it as a PNG file;
nothing else stored changes.
"""
import contextlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from correction import density as correction_density
from correction.methods import METHODS
from evaluation import rows
from evaluation import store as evaluation_store
from rnd import store

REPO = Path(__file__).resolve().parent

# which expiry
RULES_NAME = "rules_v1"
RUN_NAME = "svi_v2"
ROOT = "SPXW"
TRADE_DATE = "2026-10-28"
EXPIRATION = "2026-11-27"

# the corrections drawn: stored name, label, color, line style
CORRECTIONS = [
    ("beta_v1", "Beta curve", "#2a78d6", "dashdot"),
    ("calendar_v1", "Calendar regression", "#eb6834", (0, (1, 1))),
]
RAW_LABEL = "Raw density"
NO_CORRECTION_LABEL = "No correction"
FORWARD_LABEL = "Forward"
CLOSE_LABEL = "Close at expiry"

# size and type
FIGURE_SIZE_INCHES = (6.5, 2.7)        # text width of the report, then height
FONT = "Times New Roman"
FONT_SIZE = 9

# colors and lines
RAW_COLOR = "#0b0b0b"
GUIDE_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"
LINE_WIDTH = 1.2
GUIDE_WIDTH = 0.8
GRID_WIDTH = 0.4
FORWARD_STYLE = "dashed"
CLOSE_STYLE = (0, (9, 2, 2, 2))

# correction panel: positions drawn, kept short of 0 and 1 where a beta curve can run to infinity
LOWEST_POSITION = 0.005
HIGHEST_POSITION = 0.995
# density panel: index levels drawn, as shares of the forward
LOWEST_LEVEL = 0.86
HIGHEST_LEVEL = 1.09
GRID_POINTS = 2000

# output: the figure is always shown; SAVE_AS None skips the file
SAVE_AS = REPO / "outputs" / "report" / "figures" / "3.5.png"
DPI = 600                              # saved file: 6.5 in wide gives 3,900 pixels
SCREEN_DPI = 200                       # sharpness of the figure shown on screen
OUTPUT_DIR = REPO / "outputs"


def quietly(load, *args):
    """load(*args) without the line the storage loaders print about sessions with no file."""
    with contextlib.redirect_stdout(io.StringIO()):
        return load(*args)


def load_expiry():
    """The stored slices row of the expiry and the index close on its expiry date."""
    slices = quietly(store.load_slices, OUTPUT_DIR, RUN_NAME, ROOT, TRADE_DATE, TRADE_DATE)
    raw_name = evaluation_store.source_name(RUN_NAME, rows.FITTED)
    scored = quietly(evaluation_store.load_rows, OUTPUT_DIR, RULES_NAME, raw_name, ROOT, TRADE_DATE, TRADE_DATE)
    chosen, outcome = slices[slices["expiration"] == EXPIRATION], scored[scored["expiration"] == EXPIRATION]
    if len(chosen) != 1 or len(outcome) != 1:
        raise ValueError(f"expected one stored expiry {EXPIRATION} on {TRADE_DATE}, found {len(chosen)} slices "
                         f"and {len(outcome)} scored rows")
    return chosen.iloc[0], float(outcome.iloc[0]["close"])


def load_corrections() -> list:
    """Each correction's label, line style, method and the parameters in force for the expiry."""
    loaded = []
    for name, label, color, line_style in CORRECTIONS:
        in_force = quietly(correction_density.parameters_in_force, OUTPUT_DIR, RULES_NAME, RUN_NAME, name, ROOT,
                           TRADE_DATE, EXPIRATION)
        print(f"{label}: fit date {in_force['fit_date']}, parameters {np.round(in_force['params'], 4).tolist()}")
        loaded.append({"label": label, "method": in_force["method"], "params": in_force["params"],
                       "line": {"color": color, "linestyle": line_style, "linewidth": LINE_WIDTH}})
    return loaded


def style(axes, x_label: str, y_label: str, tag: str) -> None:
    """Axis labels, a light grid behind the data, no top or right frame, and the panel tag above the corner."""
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.grid(color=GRID_COLOR, linewidth=GRID_WIDTH)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_title(tag, loc="left")


def draw_corrections(axes, corrections: list) -> None:
    """Each correction function against the raw position, with the line at one that leaves a density unchanged."""
    positions = np.linspace(LOWEST_POSITION, HIGHEST_POSITION, GRID_POINTS)
    for correction in corrections:
        values = METHODS[correction["method"]].density(positions, correction["params"])
        axes.plot(positions, values, label=correction["label"], **correction["line"])
    axes.axhline(1, color=GUIDE_COLOR, linewidth=GUIDE_WIDTH, linestyle="dashed", label=NO_CORRECTION_LABEL)
    axes.set_xlim(0, 1)
    axes.set_ylim(bottom=0)
    style(axes, "Position u (unitless)", "Correction function c(u) (unitless)", "(a)")
    axes.legend(loc="lower right", frameon=False)


def draw_densities(axes, row, close: float, corrections: list) -> None:
    """The raw density and each corrected density, with lines up to the raw density at the forward and the close."""
    forward = row["forward"]
    levels = np.linspace(LOWEST_LEVEL * forward, HIGHEST_LEVEL * forward, GRID_POINTS)
    axes.plot(levels, store.density_from_row(row, levels), color=RAW_COLOR, linewidth=LINE_WIDTH, label=RAW_LABEL)
    for correction in corrections:
        # corrected density = raw density times the correction function at the raw position
        values = correction_density.corrected_density(row, correction["params"], correction["method"], levels)
        axes.plot(levels, values, **correction["line"])
    marks = [(FORWARD_LABEL, forward, FORWARD_STYLE), (CLOSE_LABEL, close, CLOSE_STYLE)]
    for label, level, line_style in marks:
        # each line stops at the raw density, which keeps the corner above the left tail free for the legend
        axes.vlines(level, 0, store.density_from_row(row, np.array([level])), color=GUIDE_COLOR,
                    linewidth=GUIDE_WIDTH, linestyle=line_style, label=label)
    axes.set_xlim(levels[0], levels[-1])
    axes.set_ylim(bottom=0)
    axes.ticklabel_format(axis="y", style="plain")
    axes.locator_params(axis="y", nbins=4)
    style(axes, "Index level at expiry (index points)", "Density (per index point)", "(b)")
    axes.legend(loc="upper left", frameon=False)


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT, "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE,
    })
    row, close = load_expiry()
    corrections = load_corrections()
    figure, (correction_axes, density_axes) = plt.subplots(
        1, 2, figsize=FIGURE_SIZE_INCHES, dpi=SCREEN_DPI, layout="constrained")
    draw_corrections(correction_axes, corrections)
    draw_densities(density_axes, row, close, corrections)
    if SAVE_AS is not None:
        Path(SAVE_AS).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(SAVE_AS, dpi=DPI)
        print(f"saved {SAVE_AS}")
    plt.show()