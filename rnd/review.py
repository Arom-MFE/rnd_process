"""Readable tables and figures of the stored density run: frames in, a pandas Styler or a matplotlib Figure out.

quietly runs a store load for the notebook with the line it prints kept out of the output.
"""
import contextlib
import io
import itertools
import math
import numbers
import textwrap

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from datapull import trading_calendar
from rnd import forward, pipeline, plots, store

# the row table columns joined to the slices: distance, spot, close and the stored chances
KEY = ["asof_date", "expiration"]
ROW_COLUMNS = [*KEY, "sessions_to_expiry", "spot", "close", "q_forward", "q_spot"]
DISTANCE_ASKED = "distance_asked"
STATUS_TEXTS = {
    pipeline.OK: "fitted: a curve and a density",
    forward.TOO_FEW_PAIRS: "too few strikes with a usable call and put to find the forward",
    forward.DISCOUNT_NOT_POSITIVE: "the parity line gave no positive discount",
    pipeline.TOO_FEW_POINTS: "too few usable out-of-the-money points on one side",
    pipeline.FIT_NOT_CONVERGED: "the solver stopped before the fit converged",
}

# figures
PATH_SIZE_INCHES = (12, 5.4)
EXPIRY_SIZE_INCHES = (13, 6.6)
CORE_SIZE_INCHES = (13, 7.4)
OVERLAY_SIZE_INCHES = (13, 6.4)
SMILES_SIZE_INCHES = (12, 6.8)
CORE_COLUMNS = 4
TITLE_SIZE = 13
PANEL_TITLE_SIZE = 10
NOTE_SIZE = 9.5
# a note line holds about this many characters per inch of figure width at NOTE_SIZE
NOTE_CHARACTERS_PER_INCH = 14
LEGEND_COLUMNS = 5
THIN_WIDTH = 1.0
BAND_ALPHA = 0.18
YEARS_PER_TICK = 1
AXIS_TICKS = 4
# the blue of rnd/plots.py mixed with white and with black, so short expiries are light and long ones dark
RAMP = LinearSegmentedColormap.from_list("sessions", ["#b4d0f1", plots.QUOTE_COLOR, "#133660"])
RAMP_TICKS = (1, 2, 5, 10, 20, 50, 100, 200)
# Figure 4.2: densities up to this many sessions are far taller, so they get a panel of their own
SHORT_PANEL_SESSIONS = 10
# line styles within a panel of Figure 4.2, so no two densities differ by shade alone
LINE_STYLES = ("solid", "dashed", "dashdot", (0, (1, 1)))
# colour and line style of the levels marked on a density
LEVEL_STYLES = {
    "forward": (plots.FIT_COLOR, "solid"),
    "spot": (plots.GUIDE_COLOR, "dashdot"),
    "close at expiry": (plots.TEXT_COLOR, "dashed"),
}

# tables
CAPTION_STYLE = [{"selector": "caption", "props": "caption-side: top; text-align: left; padding-bottom: 6px"}]
COUNT = "{:.0f}"
LEVEL = "{:.2f}"
SHARE = "{:.3f}"
VOL = "{:.2f}"
ALL_YEARS = "All"
# one line of Table 3.1 per quantity: label, slices or row table column, format
EXPIRY_LINES = [
    ("Trade date", "asof_date", "{}"),
    ("Expiration", "expiration", "{}"),
    ("Sessions to expiry", "sessions_to_expiry", COUNT),
    ("Calendar days to expiry", "calendar_days", COUNT),
    ("Forward (index points)", "forward", LEVEL),
    ("Discount factor", "discount", "{:.5f}"),
    ("Points used", "points_used", COUNT),
    ("At-the-money vol (percent)", "atm_vol_pct", VOL),
    ("SVI a", "a", "{:.5f}"),
    ("SVI b", "b", "{:.5f}"),
    ("SVI rho", "rho", "{:.3f}"),
    ("SVI m", "m", "{:.4f}"),
    ("SVI s", "s", "{:.4f}"),
    ("Rms vol error (vol points)", "rms_vol_error_pct", VOL),
    ("Share inside bid to ask", "share_inside_spread", SHARE),
    ("Variance gap (percent)", "variance_gap_pct", "{:+.2f}"),
    ("Lowest butterfly value g", "g_min", "{:.2e}"),
    ("Mass", "mass", "{:.6f}"),
    ("Mean over forward", "mean_over_forward", "{:.6f}"),
    ("Valid", "valid", None),
]
QUANTILES = {"q05": "5% point", "q50": "50% point", "q95": "95% point"}


def _yes_no(value) -> str:
    """A flag as yes or no."""
    return "yes" if bool(value) else "no"


def _styled(values, formats: dict, caption: str):
    """values as a Styler with column formats, blanks for missing values and a caption on top."""
    return values.style.format(formats, na_rep="").set_caption(caption).set_table_styles(CAPTION_STYLE)


def quietly(load, *args, **kwargs):
    """load(*args, **kwargs) with the line the storage loaders print kept out of the output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return load(*args, **kwargs)


def _check_distance(distance) -> None:
    """Raise unless distance is an int of at least 1."""
    if isinstance(distance, bool) or not isinstance(distance, numbers.Integral) or distance < 1:
        raise ValueError(f"a distance must be an int of at least 1 session, got {distance!r}")


def _check_distances(distances) -> None:
    """Raise unless distances is a non-empty list of ints of at least 1."""
    if not isinstance(distances, list) or not distances:
        raise ValueError(f"distances must be a non-empty list of ints, got {distances!r}")
    for distance in distances:
        _check_distance(distance)


def _joined(slices, rows) -> pd.DataFrame:
    """slices with sessions to expiry, spot, close and stored chances from the row table; raise on an unmatched key."""
    for label, frame in (("slices", slices), ("row table", rows)):
        repeated = int(frame.duplicated(KEY).sum())
        if repeated:
            raise ValueError(f"the {label} repeats {repeated} (asof_date, expiration) keys; pass one run and source")
    joined = slices.merge(rows[ROW_COLUMNS], on=KEY, how="outer", indicator=True)
    sides = joined["_merge"].value_counts()
    if sides["left_only"] or sides["right_only"]:
        raise ValueError(
            f"{sides['left_only']} slices rows have no row in the row table and {sides['right_only']} rows have no "
            f"slices row; load both over the same trade dates, the rows of the source built from this run"
        )
    return joined.drop(columns="_merge").sort_values(KEY, ignore_index=True)


def _fitted(frame) -> pd.DataFrame:
    """The expiries with status ok, the only ones with a curve and a density."""
    return frame[frame["status"] == pipeline.OK]


def _on_session(joined, session) -> pd.DataFrame:
    """The expiries of one trade date; raise when none is stored."""
    day = trading_calendar.parse_date(session)
    chosen = joined[joined["asof_date"] == day]
    if chosen.empty:
        raise ValueError(f"no stored expiry on {day}; the frames hold {joined['asof_date'].min()} to "
                         f"{joined['asof_date'].max()}")
    return chosen


def _nearest(fitted, distance: int) -> pd.DataFrame:
    """On each trade date, the fitted expiry nearest distance sessions, the shorter one on a tie."""
    _check_distance(distance)
    gap = (fitted["sessions_to_expiry"] - distance).abs()
    ordered = fitted.assign(gap=gap).sort_values(["asof_date", "gap", "sessions_to_expiry"], kind="stable")
    return ordered.groupby("asof_date").head(1).drop(columns="gap").assign(**{DISTANCE_ASKED: distance})


def _at_distances(slices, rows, session, distances: list) -> pd.DataFrame:
    """One fitted expiry of the trade date per distance asked, in the order asked."""
    _check_distances(distances)
    fitted = _fitted(_on_session(_joined(slices, rows), session))
    if fitted.empty:
        raise ValueError(f"no fitted expiry on {trading_calendar.parse_date(session)}")
    return pd.concat([_nearest(fitted, distance) for distance in distances], ignore_index=True)


def _one_expiry(slices, rows, session, distance: int) -> pd.Series:
    """The fitted expiry of the trade date nearest distance sessions."""
    return _at_distances(slices, rows, session, [distance]).iloc[0]


def _distance_label(row) -> str:
    """'21 sessions', or '104 sessions (nearest to 126)' when no expiry lies at the distance asked."""
    used, asked = int(row["sessions_to_expiry"]), int(row[DISTANCE_ASKED])
    text = f"{used} session" if used == 1 else f"{used} sessions"
    return text if used == asked else f"{text} (nearest to {asked})"


def _replaced_text(chosen) -> str:
    """Every distance asked with no expiry at exactly that distance, with the distance used instead."""
    replaced = chosen[chosen["sessions_to_expiry"] != chosen[DISTANCE_ASKED]]
    if replaced.empty:
        return "Every distance asked has an expiry at exactly that distance."
    pairs = ", ".join(f"{asked} by {used}"
                      for asked, used in zip(replaced[DISTANCE_ASKED], replaced["sessions_to_expiry"]))
    return f"No expiry lies at exactly the distance asked, so the nearest is used: {pairs} sessions."


def _strike_grid(row) -> np.ndarray:
    """Strikes of a density panel, as in rnd/plots.py: DENSITY_RANGE times the log range from q01 to q99."""
    k = np.linspace(plots.DENSITY_RANGE * np.log(row["q01"]), plots.DENSITY_RANGE * np.log(row["q99"]),
                    plots.DENSITY_POINTS)
    return row["forward"] * np.exp(k)


def _session_text(row) -> str:
    """Root, trade date and snapshot time of a row."""
    return f"{row['root']} trade date {row['asof_date']} {row['asof_time_et']} ET"


def _frame(size: tuple, title: str, rows: int, columns: int) -> tuple:
    """A figure with a title, a subfigure for the note and its panels; returns (figure, subfigure, flat axes)."""
    figure = Figure(figsize=size, layout="constrained")
    figure.suptitle(title, fontsize=TITLE_SIZE, color=plots.TEXT_COLOR)
    panel = figure.subfigures()
    return figure, panel, panel.subplots(rows, columns, squeeze=False).ravel()


def _set_note(figure, panel, text: str) -> None:
    """The note under a figure's title, wrapped to its width."""
    width = int(figure.get_size_inches()[0] * NOTE_CHARACTERS_PER_INCH)
    panel.suptitle(textwrap.fill(text, width), fontsize=NOTE_SIZE, color=plots.TEXT_COLOR)


def _legend(figure, axes_list) -> None:
    """One legend below the panels with each label once, so it never covers the data."""
    handles, labels = [], []
    for axes in axes_list:
        for handle, label in zip(*axes.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    figure.legend(handles, labels, loc="outside lower center", ncols=min(LEGEND_COLUMNS, len(labels)), frameon=False)


def _date_axis(axes) -> None:
    """Trade dates on the x axis, one tick per year."""
    axes.xaxis.set_major_locator(YearLocator(YEARS_PER_TICK))
    axes.xaxis.set_major_formatter(DateFormatter("%Y"))


def _level_lines(axes, row) -> None:
    """Vertical lines at the forward, the spot and, once it is known, the close at expiry."""
    levels = {"forward": row["forward"], "spot": row["spot"], "close at expiry": row["close"]}
    for name, level in levels.items():
        if pd.notna(level):
            color, style = LEVEL_STYLES[name]
            axes.axvline(level, color=color, linewidth=plots.GUIDE_WIDTH, linestyle=style, label=name)


def _year_line(part) -> dict:
    """Sessions and expiries of a group of slices rows, then validity and fit quality over its fitted expiries."""
    fitted = _fitted(part)
    return {
        "Sessions": part["asof_date"].nunique(),
        "Expiries": len(part),
        "Fitted": len(fitted),
        "Share valid": fitted["valid"].mean(),
        "Median points used": fitted["points_used"].astype(float).median(),
        "Median rms vol error (vol points)": fitted["rms_vol_error_pct"].median(),
        "Median share inside bid to ask": fitted["share_inside_spread"].median(),
    }


def store_by_year(slices):
    """Table 1.1: sessions, expiries and fit quality by calendar year of the trade date, and over all years."""
    years = pd.to_datetime(slices["asof_date"]).dt.year
    lines = {str(year): _year_line(part) for year, part in slices.groupby(years)}
    lines[ALL_YEARS] = _year_line(slices)
    values = pd.DataFrame.from_dict(lines, orient="index").rename_axis("Year")
    formats = {"Sessions": COUNT, "Expiries": COUNT, "Fitted": COUNT, "Share valid": SHARE,
               "Median points used": "{:.1f}", "Median rms vol error (vol points)": VOL,
               "Median share inside bid to ask": SHARE}
    caption = (
        f"Stored results of the density run for {', '.join(slices['root'].unique())}, trade dates "
        f"{slices['asof_date'].min()} to {slices['asof_date'].max()}, by calendar year of the trade date. Sessions: "
        f"trade dates stored. Expiries: "
        f"one per expiration on each trade date. Fitted: status ok. Share valid and the three medians are taken over "
        f"fitted expiries. Valid: the density passed all three checks. Points used: out-of-the-money quotes in the "
        f"fit. Rms vol error: root mean square gap between fitted and mid implied vol at those points. Share inside "
        f"bid to ask: share of those points where the fitted curve lies from the bid to the ask."
    )
    return _styled(values, formats, caption)


def status_counts(slices):
    """Table 1.2: stored expiries by status, with what each status means."""
    counts = slices["status"].value_counts()
    unknown = sorted(set(counts.index) - set(STATUS_TEXTS))
    if unknown:
        raise ValueError(f"statuses {unknown} have no text in STATUS_TEXTS of rnd/review.py")
    values = pd.DataFrame({
        "Expiries": counts, "Share of expiries": counts / len(slices),
        "What it means": [STATUS_TEXTS[status] for status in counts.index],
    }).rename_axis("Status")
    caption = (f"Every stored expiry of trade dates {slices['asof_date'].min()} to {slices['asof_date'].max()} by "
               f"the status of its fit, {len(slices)} expiries in all. Only status ok has a density.")
    return _styled(values, {"Expiries": COUNT, "Share of expiries": "{:.4f}"}, caption)


def _paths(slices, rows, distance: int) -> pd.DataFrame:
    """On every trade date the fitted expiry nearest distance, with the trade date as a timestamp for the x axis."""
    chosen = _nearest(_fitted(_joined(slices, rows)), distance)
    return chosen.assign(trade_date=pd.to_datetime(chosen["asof_date"]))


def _path_note(chosen, distance: int) -> str:
    """Trade dates in the path, how often the expiry lies at exactly distance, and how many are not valid."""
    gap = (chosen["sessions_to_expiry"] - distance).abs()
    return (f"On each of {len(chosen)} trade dates, the fitted expiry nearest {distance} sessions to expiry, the "
            f"shorter one on a tie: exactly {distance} sessions on {int((gap == 0).sum())} dates, otherwise at most "
            f"{int(gap.max())} sessions away. {int((~chosen['valid']).sum())} of the expiries drawn are not valid.")


def atm_vol_path(slices, rows, distance: int) -> Figure:
    """Figure 2.1: at-the-money implied vol of the expiry nearest distance sessions, on every trade date."""
    chosen = _paths(slices, rows, distance)
    root = ", ".join(chosen["root"].unique())
    figure, panel, (axes,) = _frame(PATH_SIZE_INCHES, f"At-the-money implied vol through time: {root}, expiry "
                                                      f"nearest {distance} sessions", 1, 1)
    axes.plot(chosen["trade_date"], chosen["atm_vol_pct"], color=plots.QUOTE_COLOR, linewidth=THIN_WIDTH,
              label="at-the-money implied vol of the fitted curve")
    _date_axis(axes)
    plots._style(axes, "trade date", "implied vol at k = 0 (percent)")
    _set_note(figure, panel, _path_note(chosen, distance))
    _legend(figure, [axes])
    return figure


def range_path(slices, rows, distance: int) -> Figure:
    """Figure 2.2: the 5%, 50% and 95% points of the density nearest distance sessions as returns from the forward."""
    chosen = _paths(slices, rows, distance)
    root = ", ".join(chosen["root"].unique())
    low, middle, high = ((chosen[name] - 1) * plots.PERCENT for name in QUANTILES)
    figure, panel, (axes,) = _frame(PATH_SIZE_INCHES, f"Priced range of the index through time: {root}, expiry "
                                                      f"nearest {distance} sessions", 1, 1)
    dates = chosen["trade_date"]
    axes.fill_between(dates, low, high, color=plots.QUOTE_COLOR, alpha=BAND_ALPHA, linewidth=0,
                      label="from the 5% to the 95% point")
    axes.plot(dates, low, color=plots.QUOTE_COLOR, linewidth=THIN_WIDTH, linestyle="dashed", label="5% point")
    axes.plot(dates, middle, color=plots.FIT_COLOR, linewidth=THIN_WIDTH, label="50% point")
    axes.plot(dates, high, color=plots.QUOTE_COLOR, linewidth=THIN_WIDTH, label="95% point")
    axes.axhline(0, color=plots.GUIDE_COLOR, linewidth=plots.GUIDE_WIDTH, linestyle="dotted", label="the forward")
    _date_axis(axes)
    plots._style(axes, "trade date", "return from the forward, K / F - 1 (percent)")
    _set_note(figure, panel, f"Each point K / F - 1 is read off the stored density at the level where its "
                             f"distribution first reaches 5%, 50% or 95%. {_path_note(chosen, distance)}")
    _legend(figure, [axes])
    return figure


def expiry_table(slices, rows, session, distance: int):
    """Table 3.1: every stored number of the fitted expiry nearest distance sessions, one line per quantity."""
    row = _one_expiry(slices, rows, session, distance)
    labels = [label for label, _, _ in EXPIRY_LINES]
    values = pd.DataFrame({"Value": [row[column] for _, column, _ in EXPIRY_LINES]},
                          index=pd.Index(labels, name="Quantity"), dtype=object)
    styler = values.style
    for label, _, text_format in EXPIRY_LINES:
        styler = styler.format(text_format or _yes_no, subset=pd.IndexSlice[[label], :])
    caption = (
        f"{_session_text(row)}, the fitted expiry nearest {distance} sessions: {_distance_label(row)}. Sessions to "
        f"expiry come from the row table, every other number from the stored slices row. Variance gap: log-contract "
        f"variance over the used strikes from the fitted curve against the quote mids. Lowest butterfly value: the "
        f"smallest g on the check grid; the density is negative where g is. Mass and mean over forward: the "
        f"integral and the mean over the forward of the density on that grid."
    )
    return styler.set_caption(caption).set_table_styles(CAPTION_STYLE)


def _session_points(points, row) -> pd.DataFrame:
    """The stored points of the row's trade date and expiration; raise when it has none."""
    chosen = points[(points["asof_date"] == row["asof_date"]) & (points["expiration"] == row["expiration"])]
    if chosen.empty:
        raise ValueError(f"the points frame holds no point of {row['asof_date']}, expiration {row['expiration']}; "
                         f"load the points of that trade date")
    return chosen


def expiry_figure(slices, rows, points, session, distance: int) -> Figure:
    """Figure 3.1: the smile against the quotes and the density, the two panels of the density run's figure."""
    row = _one_expiry(slices, rows, session, distance)
    title = (f"{_session_text(row)}, expiration {row['expiration']}: {_distance_label(row)}, "
             f"{int(row['calendar_days'])} calendar days")
    figure, panel, (smile_axes, density_axes) = _frame(EXPIRY_SIZE_INCHES, title, 1, 2)
    plots._smile_panel(smile_axes, row, _session_points(points, row))
    plots._density_panel(density_axes, row)
    # the panels of rnd/plots.py draw their legends inside; here one legend goes below both
    for axes in (smile_axes, density_axes):
        axes.get_legend().remove()
    smile_axes.set_title("implied vol against log-moneyness", fontsize=PANEL_TITLE_SIZE, color=plots.TEXT_COLOR)
    density_axes.set_title("risk-neutral density of the index at expiry", fontsize=PANEL_TITLE_SIZE,
                           color=plots.TEXT_COLOR)
    _set_note(figure, panel, (
        f"Left: implied vol of each used out-of-the-money quote from bid to ask, its mid, and the fitted curve over "
        f"the quoted range; {row['share_inside_spread']:.0%} of fits lie inside bid to ask, rms vol error "
        f"{row['rms_vol_error_pct']:.2f} vol points. Right: the density over {plots.DENSITY_RANGE:g} times the log "
        f"range from its 1% to its 99% point, with the forward, the median and the 5% and 95% points."
    ))
    _legend(figure, [smile_axes, density_axes])
    return figure


def core_table(slices, rows, session, distances: list):
    """Table 4.1: one line per distance asked: the expiry used, its points, chances and fit."""
    chosen = _at_distances(slices, rows, session, distances)
    values = pd.DataFrame({
        "Distance used (sessions)": chosen["sessions_to_expiry"].to_numpy(),
        "Expiration": chosen["expiration"].to_numpy(),
        "Calendar days": chosen["calendar_days"].to_numpy(),
        "Forward": chosen["forward"].to_numpy(),
        "At-the-money vol (percent)": chosen["atm_vol_pct"].to_numpy(),
        **{label: (chosen[name] * chosen["forward"]).to_numpy() for name, label in QUANTILES.items()},
        "Chance below the forward": chosen["q_forward"].to_numpy(),
        "Chance below the spot": chosen["q_spot"].to_numpy(),
        "Rms vol error (vol points)": chosen["rms_vol_error_pct"].to_numpy(),
        "Valid": chosen["valid"].to_numpy(),
    }, index=pd.Index(chosen[DISTANCE_ASKED].to_numpy(), name="Distance asked (sessions)"))
    formats = {"Distance used (sessions)": COUNT, "Calendar days": COUNT, "Forward": LEVEL,
               "At-the-money vol (percent)": VOL, **{label: LEVEL for label in QUANTILES.values()},
               "Chance below the forward": SHARE, "Chance below the spot": SHARE, "Rms vol error (vol points)": VOL,
               "Valid": _yes_no}
    first = chosen.iloc[0]
    caption = (
        f"{_session_text(first)}, spot {first['spot']:.2f}: the fitted expiry at each distance asked, or the nearest "
        f"one, the shorter on a tie. Distances in sessions to expiry from the row table. Forward and the 5%, 50% "
        f"and 95% points in index points; each point is the stored point over the forward times the forward. "
        f"Chances: the density's probability of the index ending at or below the forward and the spot, as stored "
        f"in the row table."
    )
    return _styled(values, formats, caption)


def core_densities(slices, rows, session, distances: list) -> Figure:
    """Figure 4.1: one panel per distance asked: the density against the index level, with forward, spot and close."""
    chosen = _at_distances(slices, rows, session, distances)
    first = chosen.iloc[0]
    figure, panel, panels = _frame(CORE_SIZE_INCHES, f"Densities at the core distances: {_session_text(first)}",
                                   math.ceil(len(chosen) / CORE_COLUMNS), CORE_COLUMNS)
    for axes, (_, row) in zip(panels, chosen.iterrows()):
        strikes = _strike_grid(row)
        axes.plot(strikes, store.density_from_row(row, strikes), color=plots.QUOTE_COLOR,
                  linewidth=plots.LINE_WIDTH, label="density")
        _level_lines(axes, row)
        axes.set_ylim(bottom=0)
        axes.xaxis.set_major_locator(MaxNLocator(AXIS_TICKS))
        axes.set_title(f"{_distance_label(row)}: {row['expiration']}", fontsize=PANEL_TITLE_SIZE,
                       color=plots.TEXT_COLOR)
        plots._style(axes, "", "")
    for axes in panels[len(chosen):]:
        axes.set_visible(False)
    panel.supxlabel("index level at expiry (index points)", color=plots.TEXT_COLOR)
    panel.supylabel("density (per index point)", color=plots.TEXT_COLOR)
    _set_note(figure, panel, (
        f"Each panel: the density of the fitted expiry at the distance, over {plots.DENSITY_RANGE:g} times the log "
        f"range from its 1% to its 99% point; each has its own axes. Spot: the index close on the trade date. Close "
        f"at expiry: drawn where the expiry has closed. {_replaced_text(chosen)}"
    ))
    _legend(figure, panels[:len(chosen)])
    return figure


def _overlay_panel(axes, group, norm, title: str, label_forward: bool) -> None:
    """Densities of one group of expiries against the return from the forward, each with its shade and line style."""
    for style, (_, row) in zip(itertools.cycle(LINE_STYLES), group.iterrows()):
        strikes = _strike_grid(row)
        # density per percentage point of return = density per index point * F / 100
        per_point = store.density_from_row(row, strikes) * row["forward"] / plots.PERCENT
        axes.plot((strikes / row["forward"] - 1) * plots.PERCENT, per_point, linewidth=plots.LINE_WIDTH,
                  linestyle=style, color=RAMP(norm(row["sessions_to_expiry"])),
                  label=f"{_distance_label(row)}: {row['expiration']}")
    color, style = LEVEL_STYLES["forward"]
    axes.axvline(0, color=color, linewidth=plots.GUIDE_WIDTH, linestyle=style,
                 label="forward" if label_forward else None)
    axes.set_ylim(bottom=0)
    axes.set_title(title, fontsize=PANEL_TITLE_SIZE, color=plots.TEXT_COLOR)
    plots._style(axes, "return from the forward, K / F - 1 (percent)", "density (per percentage point of return)")


def core_overlay(slices, rows, session, distances: list) -> Figure:
    """Figure 4.2: the densities at the distances asked against the return from the forward, short and long apart."""
    chosen = _at_distances(slices, rows, session, distances)
    first = chosen.iloc[0]
    norm = LogNorm(chosen["sessions_to_expiry"].min(), chosen["sessions_to_expiry"].max())
    short = chosen["sessions_to_expiry"] <= SHORT_PANEL_SESSIONS
    groups = {f"up to {SHORT_PANEL_SESSIONS} sessions": chosen[short],
              f"more than {SHORT_PANEL_SESSIONS} sessions": chosen[~short]}
    groups = {title: group for title, group in groups.items() if not group.empty}
    figure, panel, panels = _frame(OVERLAY_SIZE_INCHES, f"Densities at the core distances against the return from "
                                                        f"the forward: {_session_text(first)}", 1, len(groups))
    for number, (axes, (title, group)) in enumerate(zip(panels, groups.items())):
        # only the last panel labels the forward, so the legend lists it after every density
        _overlay_panel(axes, group, norm, title, label_forward=number == len(groups) - 1)
    _set_note(figure, panel, (
        f"Each density is redrawn against the return from its own forward, so every curve has area 1; short expiries "
        f"light, long ones dark. The densities up to {SHORT_PANEL_SESSIONS} sessions are far taller than the rest, "
        f"so they have a panel of their own; each panel has its own axes. {_replaced_text(chosen)}"
    ))
    _legend(figure, panels)
    return figure


def smiles(slices, rows, session) -> Figure:
    """Figure 5.1: the fitted implied-vol curve of every fitted expiry of the trade date, each over its quoted range."""
    fitted = _fitted(_on_session(_joined(slices, rows), session))
    if fitted.empty:
        raise ValueError(f"no fitted expiry on {trading_calendar.parse_date(session)}")
    first = fitted.iloc[0]
    norm = LogNorm(fitted["sessions_to_expiry"].min(), fitted["sessions_to_expiry"].max())
    figure, panel, (axes,) = _frame(SMILES_SIZE_INCHES, f"Fitted implied-vol curves of every expiry: "
                                                        f"{_session_text(first)}", 1, 1)
    for _, row in fitted.iterrows():
        curve, params = store.curve_from_row(row)
        k = np.linspace(row["k_min"], row["k_max"], plots.SMILE_POINTS)
        axes.plot(k, plots._vol_pct(curve.total_variance(params, k)[0], row["tau_years"]), linewidth=THIN_WIDTH,
                  color=RAMP(norm(row["sessions_to_expiry"])))
    axes.axvline(0, color=plots.GUIDE_COLOR, linewidth=plots.GUIDE_WIDTH, linestyle="dotted",
                 label="k = 0: the forward")
    bar = panel.colorbar(ScalarMappable(norm=norm, cmap=RAMP), ax=axes)
    ticks = [tick for tick in RAMP_TICKS if norm.vmin <= tick <= norm.vmax]
    bar.set_ticks(ticks, labels=[str(tick) for tick in ticks])
    bar.minorticks_off()
    bar.set_label("sessions to expiry (log scale)", color=plots.TEXT_COLOR)
    plots._style(axes, "k = ln(K / F)", "implied vol (percent)")
    _set_note(figure, panel, (
        f"{len(fitted)} fitted expiries; each curve is drawn only from its lowest to its highest used strike, short "
        f"expiries light and long ones dark."
    ))
    _legend(figure, [axes])
    return figure


def session_table(slices, rows, session):
    """Table 5.1: one line per stored expiry of the trade date."""
    chosen = _on_session(_joined(slices, rows), session)
    values = pd.DataFrame({
        "Sessions to expiry": chosen["sessions_to_expiry"].to_numpy(),
        "Forward": chosen["forward"].to_numpy(),
        "At-the-money vol (percent)": chosen["atm_vol_pct"].to_numpy(),
        "Points used": chosen["points_used"].astype(float).to_numpy(),
        "Rms vol error (vol points)": chosen["rms_vol_error_pct"].to_numpy(),
        "Share inside bid to ask": chosen["share_inside_spread"].to_numpy(),
        "Valid": chosen["valid"].to_numpy(),
    }, index=pd.Index(chosen["expiration"].to_numpy(), name="Expiration"))
    formats = {"Sessions to expiry": COUNT, "Forward": LEVEL, "At-the-money vol (percent)": VOL,
               "Points used": COUNT, "Rms vol error (vol points)": VOL, "Share inside bid to ask": SHARE,
               "Valid": _yes_no}
    first = chosen.iloc[0]
    caption = (f"{_session_text(first)}: every stored expiry, {len(chosen)} in all, {len(_fitted(chosen))} fitted and "
               f"{int(chosen['valid'].sum())} valid. Forward in index points. Blank: the expiry has no fit.")
    return _styled(values, formats, caption)


def move_chances(slices, rows, session, distance: int, move: float):
    """Table 6.1: priced chances of a move of the index from the spot, and of ending at or below the forward."""
    if isinstance(move, bool) or not isinstance(move, numbers.Real) or not 0 < move < 1:
        raise ValueError(f"move must be a fraction strictly between 0 and 1, got {move!r}")
    row = _one_expiry(slices, rows, session, distance)
    low, high = row["spot"] * (1 - move), row["spot"] * (1 + move)
    below_low, below_high, below_forward = (float(store.distribution_from_row(row, level))
                                            for level in (low, high, row["forward"]))
    move_text = f"{move * plots.PERCENT:g}%"
    values = pd.DataFrame({
        "From (index points)": [np.nan, low, high, np.nan],
        "To (index points)": [low, high, np.nan, row["forward"]],
        "Chance": [below_low, below_high - below_low, 1 - below_high, below_forward],
    }, index=pd.Index([f"Down {move_text} or more from the spot", f"Within {move_text} of the spot",
                       f"Up {move_text} or more from the spot", "At or below the forward"], name="Event"))
    caption = (
        f"{_session_text(row)}, expiration {row['expiration']}, {_distance_label(row)}: chances read off the "
        f"density's distribution Q, the chance between two levels being Q(high) minus Q(low). Spot: the index close "
        f"on the trade date, {row['spot']:.2f}; forward {row['forward']:.2f}."
    )
    return _styled(values, {"From (index points)": LEVEL, "To (index points)": LEVEL, "Chance": SHARE}, caption)
