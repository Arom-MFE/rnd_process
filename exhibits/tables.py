"""The report tables as CSV files of unrounded numbers, read from the stored results through correction.compare.

Each table function returns a DataFrame; write_all writes them all under <output_dir>/report/tables.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from correction import compare, report, state
from correction import store as correction_store
from correction.methods import METHODS
from correction.normal import fit as normal_fit
from datapull import trading_calendar
from evaluation import store as evaluation_store
from rnd import pipeline
from rnd import review as rnd_review
from rnd import store as rnd_store

REPORT_FOLDER = "report"
TABLES_FOLDER = "tables"

# column keys of the measures by their stored names, in American spelling
MEASURE_KEYS = {compare.CENTRE: "center", compare.WIDTH: "width", compare.INSIDE: "inside_90",
                compare.GAP_FORWARD: "below_forward_gap", compare.GAP_SPOT: "below_spot_gap",
                compare.GAIN: "log_score_gain"}
LABEL_KEYS = {**{compare.LABELS[name]: key for name, key in MEASURE_KEYS.items()},
              compare.ROWS_LABEL: "rows", compare.DISTANCES_LABEL: "distances"}
# parts of a compare values frame kept as columns; the misses flag is left out
PART_KEYS = {compare.ESTIMATE: "estimate", compare.LOW: "band_low", compare.HIGH: "band_high"}
INDEX_KEYS = {compare.DISTANCE_INDEX: "distance", compare.SPLIT_INDEX: "closed_days"}

# the beta shapes and the regression terms, in plain words
SHAPE_TERMS = {"shape_low": "low-end shape a", "shape_high": "high-end shape b"}
REGRESSION_PARTS = {step: name.lower() for step, name in report.REGRESSION_NAMES.items()}
CURVE_METHOD = "beta"
REGRESSION_METHOD = "normal"
FITS_COLUMNS = ["correction", "fit_date", "part", "term", "distance", "estimate", "standard_error",
                "classic_standard_error", "z", "p_value", "interval_low", "interval_high", "training_mean",
                "training_rows", "training_trade_dates", "pool_low", "pool_high", "status"]

# columns of the example expiry, renamed from the compare tables
EXAMPLE_KEYS = {
    "Root": "root", compare.CASE_COLUMNS[0]: "trade_date", compare.CASE_COLUMNS[1]: "expiration",
    compare.CASE_COLUMNS[2]: "distance", compare.CASE_COLUMNS[3]: "calendar_days", compare.CASE_COLUMNS[4]: "forward",
    compare.CASE_COLUMNS[5]: "spot", compare.CASE_COLUMNS[6]: "close", compare.SOURCE_INDEX: "density",
    compare.FIT_DATE_COLUMN: "fit_date_in_force", **{label: name for name, label in compare.PARAM_LABELS.items()},
    compare.CHANCE_COLUMNS["q_forward"]: "chance_below_forward", compare.CHANCE_COLUMNS["q_spot"]: "chance_below_spot",
    compare.POINT_COLUMNS["quantile_05"]: "point_05", compare.POINT_COLUMNS["median"]: "point_50",
    compare.POINT_COLUMNS["quantile_95"]: "point_95", compare.POSITION_COLUMN: "position_of_close",
    compare.LOG_DENSITY_COLUMN: "log_density_at_close", compare.DENSITY_GAIN_COLUMN: "gain_over_raw",
}


def _snake(text: str) -> str:
    """Display text as a lowercase column key with underscores."""
    return text.lower().replace(" ", "_")


def _renamed(frame, keys: dict, label: str) -> pd.DataFrame:
    """frame with every column renamed by keys; raise naming any column that has no key."""
    unknown = [column for column in frame.columns if column not in keys]
    if unknown:
        raise ValueError(f"{label}: columns {unknown} have no key in exhibits/tables.py")
    return frame.rename(columns=keys)


def _flat(values) -> pd.DataFrame:
    """A compare values frame with (measure, part) columns as one column per part: rows, <key>_estimate and its band."""
    columns = {}
    for label, part in values.columns:
        if part == compare.COUNT:
            columns[(label, part)] = LABEL_KEYS[label]
        elif part in PART_KEYS:
            columns[(label, part)] = f"{LABEL_KEYS[label]}_{PART_KEYS[part]}"
    flat = values[list(columns)]
    flat.columns = list(columns.values())
    # compare keeps counts as floats; a missing count fails here
    return flat.astype({"rows": "int64"}) if "rows" in flat else flat


def _window(source: dict) -> dict:
    """The block of trade dates of a source, from its stored spec."""
    return {"window_start": source["spec"]["block_start"], "window_end": source["spec"]["block_end"]}


def _framed(flat, leading: dict) -> pd.DataFrame:
    """flat with its index as columns and the leading columns in front, in order."""
    framed = flat.reset_index().rename(columns=INDEX_KEYS)
    for position, (name, value) in enumerate(leading.items()):
        framed.insert(position, name, value)
    return framed


def _corrections(sources: dict) -> dict:
    """The correction sources by correction name, in order."""
    return {key: source for key, source in sources.items() if key != compare.RAW}


def example_case(output_dir, rules_name: str, source_run: str, root: str, sources: dict, sample: str, distance: int,
                 trade_date: str, expiration: str) -> dict:
    """compare.density_case at distance; raise unless it is the expiry asked, with a row in sample and a close."""
    case = compare.density_case(output_dir, rules_name, source_run, root, sources, distance)
    raw_row = case["raw_row"]
    found = (case["asof_date"], trading_calendar.parse_date(case["expiration"]), int(raw_row["sessions_to_expiry"]))
    asked = (trading_calendar.parse_date(trade_date), trading_calendar.parse_date(expiration), distance)
    if found != asked:
        raise ValueError(f"the example expiry asked is trade date {asked[0]}, expiration {asked[1]}, {distance} "
                         f"trading days, but the stored one is trade date {found[0]}, expiration {found[1]}, "
                         f"{found[2]} trading days")
    if not (bool(raw_row[f"in_{sample}"]) and np.isfinite(raw_row["close"])):
        raise ValueError(f"trade date {asked[0]}, expiration {asked[1]} has no {sample} row with a close")
    return case


def sample_table(output_dir, rules_name: str, source_run: str, root: str, window_sources: list, sample: str,
                 distances: list) -> pd.DataFrame:
    """Sessions, expiries by status, valid expiries and sample rows in each window, then sample rows per distance."""
    lines = []
    for source in window_sources:
        window = _window(source)
        block = (window["window_start"], window["window_end"])
        slices = rnd_review.quietly(rnd_store.load_slices, output_dir, source_run, root, *block,
                                    columns=["asof_date", "status", "valid"])
        coverage = evaluation_store.load_block(output_dir, rules_name, correction_store.raw_source_name(source_run),
                                               block)["coverage"]
        fitted = slices[slices["status"] == pipeline.OK]
        lines.append({"quantity": "sessions", **window, "count": slices["asof_date"].nunique()})
        lines.append({"quantity": "expiries", "status": "all", **window, "count": len(slices)})
        for status, count in slices["status"].value_counts().items():
            lines.append({"quantity": "expiries", "status": status, **window, "count": int(count)})
        lines.append({"quantity": "valid expiries", "status": pipeline.OK, **window,
                      "count": int(fitted["valid"].astype(bool).sum())})
        lines.append({"quantity": f"{sample} rows", **window, "count": int(coverage[f"in_{sample}"].sum())})
    for source in window_sources:
        rows = compare.rows_by_window_values([source], sample, distances).droplevel(0, axis=1)[compare.COUNT]
        for distance, count in rows.items():
            lines.append({"quantity": f"{sample} rows", "distance": distance, **_window(source), "count": int(count)})
    table = pd.DataFrame(lines, columns=["quantity", "status", "distance", "window_start", "window_end", "count"])
    return table.astype({"distance": "Int64"})


def estimates_table(source: dict, sample: str, distances: list) -> pd.DataFrame:
    """Rows and every accuracy measure with its band at each distance, for one source."""
    values = compare.estimates_values(source, sample, distances, compare.ACCURACY_MEASURES)
    return _framed(_flat(values), {"source": source["name"], **_window(source)})


def closed_days_table(window_sources: list, sample: str) -> pd.DataFrame:
    """Rows, center and width at each distance split by closed days, for each window."""
    frames = [_framed(_flat(compare.splits_values(source, sample)), {"source": source["name"], **_window(source)})
              for source in window_sources]
    return pd.concat(frames, ignore_index=True)


def side_by_side_table(sources: dict, sample: str, distances: list) -> pd.DataFrame:
    """Every source on its own rows, each with its own row count, every accuracy measure with its band."""
    return pd.concat([estimates_table(source, sample, distances) for source in sources.values()], ignore_index=True)


def raw_matched_table(sources: dict, sample: str, distances: list) -> pd.DataFrame:
    """For each correction, the raw density scored on exactly the rows that correction scores."""
    raw_name = sources[compare.RAW]["name"]
    frames = []
    for key, source in _corrections(sources).items():
        values = compare.raw_against_corrected_values(sources, key, sample, distances)
        raw_side = values.xs(raw_name, level=compare.SOURCE_INDEX)
        # the gain belongs to the corrected side only
        raw_side = raw_side.drop(columns=compare.LABELS[compare.GAIN], level=0)
        leading = {"correction": source["name"], "source": f"{raw_name} on the same rows", **_window(source)}
        frames.append(_framed(_flat(raw_side), leading))
    return pd.concat(frames, ignore_index=True)


def _stored_gains(stored, sample: str, distances: list, label: str) -> pd.DataFrame:
    """Gain lines of one sample at distances; raise naming any distance with no line."""
    chosen = stored[stored["sample"] == sample].set_index("distance")
    missing = [distance for distance in distances if distance not in chosen.index]
    if missing:
        raise ValueError(f"{label}: no gain line at distances {missing}")
    return chosen.loc[list(distances)]


def gains_table(output_dir, rules_name: str, source_run: str, sources: dict, sample: str,
                distances: list) -> pd.DataFrame:
    """Log score gain of each correction over the raw density, then over each other correction where stored."""
    raw_name = sources[compare.RAW]["name"]
    over_raw = compare.gains_values(sources, sample, distances)
    frames = []
    for key, source in _corrections(sources).items():
        stored = _stored_gains(source["gain"], sample, distances, f"{source['name']} over {raw_name}")
        parts = over_raw[source["name"]]
        frames.append(pd.DataFrame({
            "correction": source["name"], "against": raw_name, **_window(source), "distance": distances,
            "rows": stored["rows"].to_numpy(), **{name: parts[part].to_numpy() for part, name in PART_KEYS.items()},
        }))
    for key, source in _corrections(sources).items():
        window = _window(source)
        folder = evaluation_store.block_folder(output_dir, rules_name, correction_store.source_name(source_run, key),
                                               (window["window_start"], window["window_end"]))
        # the spec names every correction this one was scored against: this one minus the other on shared rows
        for other in source["spec"].get("compared_with", []):
            if other not in sources:
                raise ValueError(f"{source['name']} is compared with {other}, which is not among the sources")
            file_path = folder / evaluation_store.comparison_file(correction_store.source_name(source_run, other))
            label = f"{source['name']} over {sources[other]['name']}"
            stored = _stored_gains(pd.read_csv(file_path), sample, distances, label)
            frames.append(pd.DataFrame({
                "correction": source["name"], "against": sources[other]["name"], **window, "distance": distances,
                "rows": stored["rows"].to_numpy(),
                **{name: stored[part].to_numpy() for part, name in PART_KEYS.items()},
            }))
    return pd.concat(frames, ignore_index=True)


def scoreboard_table(sources: dict, sample: str, last_distance: int) -> pd.DataFrame:
    """compare's scoreboard over distances 1 to last_distance, one line per correction."""
    values = compare.scoreboard_values(sources, sample, last_distance)
    values.columns = [f"{LABEL_KEYS[label]}_{_snake(stat)}" for label, stat, _ in values.columns]
    leading = {**_window(sources[compare.RAW]), "first_distance": 1, "last_distance": last_distance}
    table = values.reset_index().rename(columns={compare.CORRECTION_INDEX: "correction"})
    for position, (name, value) in enumerate(leading.items(), start=1):
        table.insert(position, name, value)
    return table


def _curve_lines(output_dir, rules_name: str, source_run: str, root: str, key: str, source: dict, window,
                 distances: list, fit_date) -> list:
    """The shapes of a curve correction at distances on one fit date, one line per shape and distance."""
    curves = compare.load_curves(output_dir, rules_name, source_run, key, root, window)
    day = curves["fit_date"].max() if fit_date == report.LATEST else trading_calendar.parse_date(fit_date)
    on_day = curves[curves["fit_date"] == day].set_index("distance")
    missing = [distance for distance in distances if distance not in on_day.index]
    if missing:
        raise ValueError(f"{source['name']}: no curve on fit date {day} at distances {missing}")
    lines = []
    for distance in distances:
        curve = on_day.loc[distance]
        for name in METHODS[source["spec"]["method"]].PARAM_NAMES:
            lines.append({
                "correction": source["name"], "fit_date": day, "part": "beta shape", "term": SHAPE_TERMS[name],
                "distance": distance, "estimate": curve[name], "training_rows": int(curve["training_rows"]),
                "pool_low": int(curve["pool_low"]), "pool_high": int(curve["pool_high"]), "status": curve["status"],
            })
    return lines


def _regression_lines(output_dir, rules_name: str, source_run: str, root: str, key: str, source: dict, fit_date,
                      confidence_level: float) -> list:
    """Every coefficient of both regressions of one stored fit, with R squared, root mean squared error and level."""
    # the private pieces behind report.regression_tables, whose tables give the interval as rounded text only
    settings, fit_row, _ = rnd_review.quietly(report._stored_fit, output_dir, rules_name, source_run, root, key,
                                              fit_date, confidence_level)
    level = f"{confidence_level:.0%}"
    lines = []
    for step in normal_fit.STEPS:
        summary = report._step_summary(fit_row, step, settings, confidence_level)
        common = {"correction": source["name"], "fit_date": fit_row["fit_date"], "part": REGRESSION_PARTS[step],
                  "training_rows": int(summary["rows"]), "training_trade_dates": int(fit_row["training_trade_dates"]),
                  "status": fit_row["status"]}
        for _, term_row in summary["frame"].iterrows():
            term = term_row["term"]
            lines.append({
                **common, "term": report.term_label(step, term), "estimate": term_row["coef"],
                "standard_error": term_row["std err"], "classic_standard_error": term_row["classic err"],
                "z": term_row["z"], "p_value": term_row["p"], "interval_low": term_row[f"low {level}"],
                "interval_high": term_row[f"high {level}"],
                "training_mean": fit_row[normal_fit.mean_column(term)] if term in state.CENTRED else np.nan,
            })
        kind = "centered" if summary["has_constant"] else "uncentered"
        lines.append({**common, "term": f"R squared ({kind})", "estimate": summary["r_squared"]})
        lines.append({**common, "term": "root mean squared error", "estimate": summary["rmse"]})
        if step == normal_fit.WIDTH:
            lines.append({**common, "term": "level", "estimate": float(fit_row[normal_fit.LEVEL])})
    return lines


def fits_table(output_dir, rules_name: str, source_run: str, root: str, sources: dict, curve_window,
               distances: list, fit_date) -> pd.DataFrame:
    """The fitted numbers of each correction on its latest fit date: beta shapes, or both regressions."""
    confidence_level = compare.confidence_level(sources)
    lines = []
    for key, source in _corrections(sources).items():
        method = source["spec"]["method"]
        if method == CURVE_METHOD:
            lines += _curve_lines(output_dir, rules_name, source_run, root, key, source, curve_window, distances,
                                  fit_date)
        elif method == REGRESSION_METHOD:
            lines += _regression_lines(output_dir, rules_name, source_run, root, key, source, fit_date,
                                       confidence_level)
        else:
            raise ValueError(f"{source['name']}: no fits table for method {method!r}")
    table = pd.DataFrame(lines, columns=FITS_COLUMNS)
    return table.astype({"distance": "Int64", "training_rows": "Int64", "training_trade_dates": "Int64",
                         "pool_low": "Int64", "pool_high": "Int64"})


def example_table(case: dict) -> pd.DataFrame:
    """One line per density of the example expiry, the expiry's numbers and its five curve numbers on every line."""
    expiry = _renamed(compare.case_values(case).reset_index(), EXAMPLE_KEYS, "case_values")
    curve, params = rnd_store.curve_from_row(case["slice"])
    for name, value in zip(curve.PARAM_NAMES, params):
        expiry[f"{case['slice']['smile']}_{name}"] = value
    densities = _renamed(compare.density_values(case).reset_index(), EXAMPLE_KEYS, "density_values")
    return expiry.merge(densities, how="cross")


def write_all(output_dir, rules_name: str, source_run: str, root: str, raw_full: dict, sources: dict, case: dict,
              sample: str, core_distances: list, short_distances: list, score_last_distance: int,
              fit_date) -> None:
    """Write every table as <output_dir>/report/tables/<name>.csv, replacing any stored one."""
    raw_compare = sources[compare.RAW]
    raw_window = (raw_full["spec"]["block_start"], raw_full["spec"]["block_end"])
    tables = {
        "sample": sample_table(output_dir, rules_name, source_run, root, [raw_full, raw_compare], sample,
                               core_distances),
        "raw_core": estimates_table(raw_full, sample, core_distances),
        "raw_short": estimates_table(raw_full, sample, short_distances),
        "closed_days": closed_days_table([raw_full, raw_compare], sample),
        "side_by_side": side_by_side_table(sources, sample, core_distances),
        "raw_matched": raw_matched_table(sources, sample, core_distances),
        "gains": gains_table(output_dir, rules_name, source_run, sources, sample, core_distances),
        "scoreboard": scoreboard_table(sources, sample, score_last_distance),
        "fits": fits_table(output_dir, rules_name, source_run, root, sources, raw_window, core_distances, fit_date),
        "example": example_table(case),
    }
    folder = Path(output_dir) / REPORT_FOLDER / TABLES_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        file_path = folder / f"{name}.csv"
        table.to_csv(file_path, index=False)
        print(f"wrote {file_path}: {len(table)} rows, {len(table.columns)} columns")
