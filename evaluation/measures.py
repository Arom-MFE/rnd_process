"""How accurate the densities of a block of rows were: bands on all rows, tests on rows that do not overlap."""
import collections
import math
import numbers

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri

from evaluation import windows
from rnd import pipeline

SETTING_KEYS = (
    "headline_distances", "tail_sizes", "confidence_level", "closed_days_split_up_to", "min_expected_per_bucket",
    "max_buckets", "chart_buckets", "reliable_calendar_days",
)
SAMPLES = {"strict": "in_strict", "extended": "in_extended"}
STRICT = "strict"
ALL = "all"
NO_CLOSED_DAYS = "no_closed_days"
CLOSED_DAYS_INSIDE = "closed_days_inside"
SPLITS = (ALL, NO_CLOSED_DAYS, CLOSED_DAYS_INSIDE)
ALL_ROWS = "all"
NO_OVERLAP_ROWS = "no_overlap"
ROW_SETS = (ALL_ROWS, NO_OVERLAP_ROWS)
MIN_GROUP_ROWS = 2
PERCENT = 100
# a tail size counts as a whole percent when size * PERCENT lies this close to a whole number
WHOLE_PERCENT_TOLERANCE = 1e-9
# each gap: the flag that the close ended at or below the level, and the priced chance of that
GAPS = {"gap_forward": ("below_forward", "q_forward"), "gap_spot": ("below_spot", "q_spot")}
COMPARISON_KEYS = ["asof_date", "expiration"]
LISTED_DAYS = 10

FLAG_COLUMNS = ["has_close", "passes_screen", "session_excluded", "within_horizon", "in_extended", "in_strict"]
COVERAGE_COLUMNS = ["distance", "rows", "ok", *FLAG_COLUMNS, "median_calendar_days"]
TABLE_COLUMNS = [
    "sample", "split", "distance", "measure", "right_value", "rows", "overlap", "effective_rows", "clipped_rows",
    "estimate", "band_low", "band_high", "band_degrees", "no_overlap_rows", "no_overlap_value", "range_low",
    "range_high", "inside_range", "starts", "lowest", "mean", "highest", "buckets",
]
BUCKET_COLUMNS = ["sample", "distance", "row_set", "rows", "bucket", "share"]
COMPARISON_COLUMNS = [
    "sample", "distance", "rows", "rows_left_out", "overlap", "effective_rows", "estimate", "band_low", "band_high",
    "no_overlap_rows", "no_overlap_value", "test_value", "range_low", "range_high", "inside_range", "starts",
    "lowest", "mean", "highest",
]
NO_BAND = {"estimate": np.nan, "band_low": np.nan, "band_high": np.nan, "band_degrees": np.nan}
NO_RANGE = {"range_low": np.nan, "range_high": np.nan}


def _is_int(value) -> bool:
    """True for an int; bools are refused."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value) -> bool:
    """True for a finite real number; bools are refused."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _repeated(values) -> list:
    """Values given more than once, as text."""
    return sorted(text for text, count in collections.Counter(values).items() if count > 1)


def _distance_problems(distances) -> list:
    """Problems with headline_distances: not a non-empty list, an entry that is not an int above 0, a repeat."""
    if not isinstance(distances, list) or not distances:
        return [f"headline_distances must be a non-empty list of ints above 0, got {distances!r}"]
    problems = [f"headline distance {value!r} is not an int above 0" for value in distances
                if not _is_int(value) or value <= 0]
    repeated = _repeated(map(repr, distances))
    return problems + ([f"headline distances given more than once: {', '.join(repeated)}"] if repeated else [])


def _is_whole_percent(size) -> bool:
    """True when size in percent lies within WHOLE_PERCENT_TOLERANCE of a whole number."""
    return abs(size * PERCENT - round(size * PERCENT)) <= WHOLE_PERCENT_TOLERANCE


def _tail_problems(sizes) -> list:
    """Problems with tail_sizes: not a non-empty list, a size outside (0, 0.5) or not a whole percent, a repeat."""
    if not isinstance(sizes, list) or not sizes:
        return [f"tail_sizes must be a non-empty list of numbers strictly between 0 and 0.5, got {sizes!r}"]
    problems = []
    for size in sizes:
        if not _is_number(size) or not 0 < size < 0.5:
            problems.append(f"tail size {size!r} is not a number strictly between 0 and 0.5")
        elif not _is_whole_percent(size):
            problems.append(f"tail size {size!r} is not a whole percent, so it cannot be named with two digits")
    named = [str(round(size * PERCENT)) for size in sizes if _is_number(size)]
    repeated = _repeated(named)
    return problems + ([f"tail sizes given more than once, in percent: {', '.join(repeated)}"] if repeated else [])


def _scalar_problems(settings: dict) -> list:
    """Problems with the six single-number settings."""
    rules = {
        "confidence_level": (lambda v: _is_number(v) and 0 < v < 1, "a number strictly between 0 and 1"),
        "closed_days_split_up_to": (lambda v: _is_int(v) and v >= 0, "an int of at least 0"),
        "min_expected_per_bucket": (lambda v: _is_number(v) and v > 0, "a number above 0"),
        "max_buckets": (lambda v: _is_int(v) and v >= 2 and v % 2 == 0, "an even int of at least 2"),
        "chart_buckets": (lambda v: _is_int(v) and v >= 2, "an int of at least 2"),
        "reliable_calendar_days": (lambda v: _is_int(v) and v > 0, "an int above 0"),
    }
    return [f"{key} must be {wanted}, got {settings[key]!r}" for key, (passes, wanted) in rules.items()
            if key in settings and not passes(settings[key])]


def validate_settings(settings) -> None:
    """Raise one ValueError listing every problem with the measure settings."""
    if not isinstance(settings, dict):
        kind = type(settings).__name__
        raise ValueError(f"measure settings must be a dict with keys {list(SETTING_KEYS)}, got {kind}")
    problems = []
    missing = [key for key in SETTING_KEYS if key not in settings]
    unknown = [key for key in settings if key not in SETTING_KEYS]
    if missing:
        problems.append(f"missing keys {missing}")
    if unknown:
        problems.append(f"unknown keys {unknown}")
    if "headline_distances" in settings:
        problems += _distance_problems(settings["headline_distances"])
    if "tail_sizes" in settings:
        problems += _tail_problems(settings["tail_sizes"])
    problems += _scalar_problems(settings)
    if problems:
        raise ValueError("measure settings have problems:\n  " + "\n  ".join(problems))


def share_names(tail_size: float) -> tuple:
    """Names of the low, high and inside shares of one tail size, e.g. share_low_05, share_high_05, share_inside_90."""
    percent = round(tail_size * PERCENT)
    return f"share_low_{percent:02d}", f"share_high_{percent:02d}", f"share_inside_{PERCENT - 2 * percent:02d}"


def _quantiles(confidence_level: float) -> dict:
    """The confidence level, its two tail probabilities lo and hi, and the normal quantile z_hi."""
    lo = (1 - confidence_level) / 2
    return {"level": confidence_level, "lo": lo, "hi": 1 - lo, "z_hi": ndtri(1 - lo)}


def _split_rows(rows, split: str, split_up_to: int):
    """The rows of one split: all rows, or the rows up to split_up_to with or without closed days."""
    if split == ALL:
        return rows
    short = rows[rows["sessions_to_expiry"] <= split_up_to]
    if split == NO_CLOSED_DAYS:
        return short[short["closed_days"] == 0]
    return short[short["closed_days"] > 0]


def _sorted_group(group, label: str):
    """group sorted by asof_session_index; raise on a repeated index or a missing u or z."""
    group = group.sort_values("asof_session_index", kind="stable")
    repeated = group["asof_session_index"].duplicated(keep=False)
    if repeated.any():
        days = ", ".join(str(day) for day in group.loc[repeated, "asof_date"].iloc[:LISTED_DAYS])
        raise ValueError(f"{label}: {int(repeated.sum())} rows share an asof_session_index, on {days}")
    missing = group["u"].isna() | group["z"].isna()
    if missing.any():
        raise ValueError(f"{label}: {int(missing.sum())} rows have no u or no z")
    return group


def _groups(rows, settings: dict, splits: tuple):
    """(sample, split, distance, rows sorted by asof_session_index) of every group of at least MIN_GROUP_ROWS rows."""
    for sample, flag in SAMPLES.items():
        chosen = rows[rows[flag]]
        for split in splits:
            split_rows = _split_rows(chosen, split, settings["closed_days_split_up_to"])
            for distance, group in split_rows.groupby("sessions_to_expiry", sort=True):
                if len(group) >= MIN_GROUP_ROWS:
                    label = f"sample {sample}, split {split}, distance {distance}"
                    yield sample, split, int(distance), _sorted_group(group, label)


def _window(session_index, distance: int) -> dict:
    """Overlap numbers of a set of rows, and the kept positions of every start; the first start comes first."""
    kept = [windows.non_overlapping(session_index, distance, int(start))
            for start in windows.start_positions(session_index, distance)]
    return {"numbers": windows.overlap_numbers(session_index, distance), "kept": kept}


def _sum_of_squares(values) -> float:
    """Sum of squared distances from the mean."""
    return float(((values - values.mean()) ** 2).sum())


def _mean_band(values, numbers_of_rows: dict, quantiles: dict) -> tuple:
    """(mean, band low, band high, degrees): t band on the mean, widened for overlapping rows."""
    rows, overlap = numbers_of_rows["rows"], numbers_of_rows["overlap"]
    estimate = values.mean()
    spread = _sum_of_squares(values) / (rows - overlap)
    degrees = numbers_of_rows["effective_rows"] - 1
    half = stats.t.ppf(quantiles["hi"], degrees) * np.sqrt(spread * overlap / rows)
    return estimate, estimate - half, estimate + half, degrees


def _centre(z, window: dict, quantiles: dict) -> dict:
    """Mean of z: t band, and a normal range on the no-overlap mean."""
    estimate, low, high, degrees = _mean_band(z, window["numbers"], quantiles)
    half = quantiles["z_hi"] / np.sqrt(len(window["kept"][0]))
    return {
        "estimate": estimate, "band_low": low, "band_high": high, "band_degrees": degrees,
        "values": [z[kept].mean() for kept in window["kept"]], "range_low": -half, "range_high": half,
    }


def _no_overlap_width(values) -> float:
    """Sum of squares over m - 1 of rows that do not overlap; missing below two rows."""
    return _sum_of_squares(values) / (values.size - 1) if values.size > 1 else np.nan


def _width(z, window: dict, quantiles: dict) -> dict:
    """Spread of z: chi-square band with width_degrees, and a chi-square range on the no-overlap value."""
    numbers_of_rows = window["numbers"]
    estimate = _sum_of_squares(z) / (numbers_of_rows["rows"] - numbers_of_rows["overlap"])
    degrees = numbers_of_rows["width_degrees"]
    range_degrees = len(window["kept"][0]) - 1
    no_range = range_degrees < 1
    return {
        "estimate": estimate, "band_degrees": degrees,
        "band_low": degrees * estimate / stats.chi2.ppf(quantiles["hi"], degrees),
        "band_high": degrees * estimate / stats.chi2.ppf(quantiles["lo"], degrees),
        "values": [_no_overlap_width(z[kept]) for kept in window["kept"]],
        "range_low": np.nan if no_range else stats.chi2.ppf(quantiles["lo"], range_degrees) / range_degrees,
        "range_high": np.nan if no_range else stats.chi2.ppf(quantiles["hi"], range_degrees) / range_degrees,
    }


def _second_moment(z, window: dict) -> dict:
    """Mean of z squared; no band and no range."""
    values = [(z[kept] ** 2).mean() for kept in window["kept"]]
    return {**NO_BAND, **NO_RANGE, "estimate": (z**2).mean(), "values": values}


def _wilson(share: float, effective_rows: float, z_hi: float) -> tuple:
    """Wilson interval of a share, with effective_rows in place of the row count."""
    scale = 1 + z_hi**2 / effective_rows
    centre = (share + z_hi**2 / (2 * effective_rows)) / scale
    half = z_hi * np.sqrt(share * (1 - share) / effective_rows + z_hi**2 / (4 * effective_rows**2)) / scale
    return centre - half, centre + half


def _share(indicator, right_value: float, window: dict, quantiles: dict) -> dict:
    """Share of rows where indicator is 1: Wilson band, and a binomial range on the no-overlap share."""
    estimate = indicator.mean()
    low, high = _wilson(estimate, window["numbers"]["effective_rows"], quantiles["z_hi"])
    count = len(window["kept"][0])
    return {
        "estimate": estimate, "band_low": low, "band_high": high, "band_degrees": np.nan,
        "values": [indicator[kept].mean() for kept in window["kept"]],
        "range_low": stats.binom.ppf(quantiles["lo"], count, right_value) / count,
        "range_high": stats.binom.ppf(quantiles["hi"], count, right_value) / count,
    }


def _gap(y, chance, window: dict, quantiles: dict) -> dict:
    """Mean of below minus its priced chance: t band, and a normal range from the chances of the no-overlap rows."""
    estimate, low, high, degrees = _mean_band(y, window["numbers"], quantiles)
    first = window["kept"][0]
    half = quantiles["z_hi"] * np.sqrt((chance[first] * (1 - chance[first])).sum()) / first.size
    return {
        "estimate": estimate, "band_low": low, "band_high": high, "band_degrees": degrees,
        "values": [y[kept].mean() for kept in window["kept"]], "range_low": -half, "range_high": half,
    }


def _bucket_count(rows: int, settings: dict) -> int:
    """M: the largest even whole number at most max_buckets and at most rows / min_expected_per_bucket."""
    largest = min(settings["max_buckets"], math.floor(rows / settings["min_expected_per_bucket"]))
    return largest - largest % 2


def bucket_counts(u, buckets: int) -> np.ndarray:
    """Rows in each of buckets equal buckets of u; the last bucket also takes u = 1."""
    position = np.minimum(np.floor(u * buckets), buckets - 1).astype(np.int64)
    return np.bincount(position, minlength=buckets)


def _chi_square(u, buckets: int) -> float:
    """Chi-square of the bucket counts of u against equal counts."""
    expected = u.size / buckets
    return float(((bucket_counts(u, buckets) - expected) ** 2 / expected).sum())


def _bucket_chi_square(u, window: dict, settings: dict, quantiles: dict) -> dict:
    """Chi-square of no-overlap u over M buckets; every start uses the first start's M; missing when M is below 2."""
    buckets = _bucket_count(len(window["kept"][0]), settings)
    if buckets < 2:
        return {**NO_BAND, **NO_RANGE, "values": [np.nan] * len(window["kept"]), "buckets": np.nan}
    return {
        **NO_BAND, "values": [_chi_square(u[kept], buckets) for kept in window["kept"]],
        "range_low": 0.0, "range_high": stats.chi2.ppf(quantiles["level"], buckets - 1), "buckets": buckets,
    }


def _largest_distance(u) -> float:
    """Largest distance between the empirical distribution of u and the uniform one."""
    ordered = np.sort(u)
    position = np.arange(1, ordered.size + 1)
    return float(max((position / ordered.size - ordered).max(), (ordered - (position - 1) / ordered.size).max()))


def _largest_gap(u, window: dict, quantiles: dict) -> dict:
    """Largest gap of no-overlap u from uniform, with a Kolmogorov range."""
    return {
        **NO_BAND, "values": [_largest_distance(u[kept]) for kept in window["kept"]],
        "range_low": 0.0, "range_high": stats.kstwo.ppf(quantiles["level"], len(window["kept"][0])),
    }


def _across_starts(values: list) -> dict:
    """Lowest, mean and highest no-overlap value over the starts that have one; missing when none has."""
    present = np.array([value for value in values if not np.isnan(value)])
    if present.size == 0:
        return {"lowest": np.nan, "mean": np.nan, "highest": np.nan}
    return {"lowest": present.min(), "mean": present.mean(), "highest": present.max()}


def _inside(value: float, low: float, high: float):
    """True when value lies in [low, high]; missing when any of the three is missing."""
    if np.isnan(value) or np.isnan(low) or np.isnan(high):
        return pd.NA
    return bool(low <= value <= high)


def _line(measure: str, right_value: float, window: dict, clipped_rows: int, result: dict) -> dict:
    """One line of the measures table, without sample, split and distance."""
    numbers_of_rows = window["numbers"]
    value = result["values"][0]
    return {
        "measure": measure, "right_value": right_value, "rows": numbers_of_rows["rows"],
        "overlap": numbers_of_rows["overlap"], "effective_rows": numbers_of_rows["effective_rows"],
        "clipped_rows": clipped_rows, "estimate": result["estimate"], "band_low": result["band_low"],
        "band_high": result["band_high"], "band_degrees": result["band_degrees"],
        "no_overlap_rows": len(window["kept"][0]), "no_overlap_value": value, "range_low": result["range_low"],
        "range_high": result["range_high"], "inside_range": _inside(value, result["range_low"], result["range_high"]),
        "starts": len(window["kept"]), **_across_starts(result["values"]), "buckets": result.get("buckets", np.nan),
    }


def _share_results(u, window: dict, tail_sizes: list, quantiles: dict) -> list:
    """(measure, right value, window, result) of the low, high and inside shares of every tail size."""
    results = []
    for size in tail_sizes:
        low_name, high_name, inside_name = share_names(size)
        for name, indicator, right_value in (
            (low_name, u < size, size),
            (high_name, u > 1 - size, size),
            (inside_name, (u >= size) & (u <= 1 - size), 1 - 2 * size),
        ):
            results.append((name, right_value, window, _share(indicator.astype(float), right_value, window, quantiles)))
    return results


def _gap_results(group, distance: int, window: dict, quantiles: dict) -> list:
    """(measure, right value, window, result) of each gap, on the rows where its y is present."""
    session_index = group["asof_session_index"].to_numpy()
    results = []
    for name, (below_column, chance_column) in GAPS.items():
        chance = group[chance_column].to_numpy(dtype=float)
        y = group[below_column].to_numpy(dtype=float, na_value=np.nan) - chance
        used = ~np.isnan(y)
        if used.sum() < MIN_GROUP_ROWS:
            continue
        used_window = window if used.all() else _window(session_index[used], distance)
        results.append((name, 0.0, used_window, _gap(y[used], chance[used], used_window, quantiles)))
    return results


def _group_lines(group, distance: int, settings: dict, position_clip: float, quantiles: dict) -> list:
    """Every measure's line for one group, in table order."""
    window = _window(group["asof_session_index"].to_numpy(), distance)
    z, u = group["z"].to_numpy(dtype=float), group["u"].to_numpy(dtype=float)
    clipped_rows = int(((u < position_clip) | (u > 1 - position_clip)).sum())
    results = [
        ("centre", 0.0, window, _centre(z, window, quantiles)),
        ("width", 1.0, window, _width(z, window, quantiles)),
        ("second_moment", 1.0, window, _second_moment(z, window)),
        *_share_results(u, window, settings["tail_sizes"], quantiles),
        *_gap_results(group, distance, window, quantiles),
        ("bucket_chi_square", np.nan, window, _bucket_chi_square(u, window, settings, quantiles)),
        ("largest_gap", np.nan, window, _largest_gap(u, window, quantiles)),
    ]
    return [_line(name, right_value, used, clipped_rows, result) for name, right_value, used, result in results]


def _typed(frame) -> pd.DataFrame:
    """inside_range as nullable bool, and buckets as nullable int when the frame has it."""
    frame = frame.assign(inside_range=frame["inside_range"].astype("boolean"))
    if "buckets" in frame:
        frame = frame.assign(buckets=frame["buckets"].astype("Int64"))
    return frame


def coverage(rows) -> pd.DataFrame:
    """One line per sessions_to_expiry over every row: rows, ok, each flag, and the median calendar days."""
    grouped = rows.assign(ok=rows["status"] == pipeline.OK).groupby("sessions_to_expiry", sort=True)
    counts = grouped[["ok", *FLAG_COLUMNS]].sum()
    counts.insert(0, "rows", grouped.size())
    counts["median_calendar_days"] = grouped["calendar_days"].median()
    return counts.rename_axis("distance").reset_index()[COVERAGE_COLUMNS]


def table(rows, settings: dict, position_clip: float) -> pd.DataFrame:
    """One line per sample, split, distance and measure, for every group of at least MIN_GROUP_ROWS rows."""
    quantiles = _quantiles(settings["confidence_level"])
    lines = []
    for sample, split, distance, group in _groups(rows, settings, SPLITS):
        for line in _group_lines(group, distance, settings, position_clip, quantiles):
            lines.append({"sample": sample, "split": split, "distance": distance, **line})
    return _typed(pd.DataFrame(lines, columns=TABLE_COLUMNS))


def bucket_shares(rows, settings: dict) -> pd.DataFrame:
    """Share of rows in each of chart_buckets equal buckets of u, at the headline distances, split all."""
    headline = rows[rows["sessions_to_expiry"].isin(settings["headline_distances"])]
    buckets = settings["chart_buckets"]
    lines = []
    for sample, _, distance, group in _groups(headline, settings, (ALL,)):
        u = group["u"].to_numpy(dtype=float)
        first = windows.non_overlapping(group["asof_session_index"].to_numpy(), distance, 0)
        for row_set, values in zip(ROW_SETS, (u, u[first])):
            for bucket, count in enumerate(bucket_counts(values, buckets), start=1):
                lines.append({"sample": sample, "distance": distance, "row_set": row_set, "rows": values.size,
                              "bucket": bucket, "share": count / values.size})
    return pd.DataFrame(lines, columns=BUCKET_COLUMNS)


def gap_rows_left_out(rows) -> dict:
    """Rows of each sample left out of each gap measure because below or its priced chance is missing."""
    counts = {}
    for sample, flag in SAMPLES.items():
        chosen = rows[rows[flag]]
        for name, (below_column, chance_column) in GAPS.items():
            counts[f"{sample} {name}"] = int((chosen[below_column].isna() | chosen[chance_column].isna()).sum())
    return counts


def _check_same_keys(rows, other_rows) -> None:
    """Raise unless both tables hold the same keys and the same sample flags in the same order."""
    if len(rows) != len(other_rows):
        raise ValueError(f"the two tables hold {len(rows)} and {len(other_rows)} rows; they must hold the same keys")
    for column in [*COMPARISON_KEYS, *SAMPLES.values()]:
        differ = rows[column].to_numpy() != other_rows[column].to_numpy()
        if differ.any():
            raise ValueError(f"the two tables differ in {column} on {int(differ.sum())} rows; they cannot be compared")


def _comparison_line(difference, session_index, distance: int, quantiles: dict) -> dict:
    """Band on the mean log-density difference, and a t test on the no-overlap rows."""
    window = _window(session_index, distance)
    estimate, low, high, _ = _mean_band(difference, window["numbers"], quantiles)
    first = window["kept"][0]
    values = [difference[kept].mean() for kept in window["kept"]]
    defined = first.size > 1
    test_value = values[0] / np.sqrt(_no_overlap_width(difference[first]) / first.size) if defined else np.nan
    half = stats.t.ppf(quantiles["hi"], first.size - 1) if defined else np.nan
    numbers_of_rows = window["numbers"]
    return {
        "rows": numbers_of_rows["rows"], "overlap": numbers_of_rows["overlap"],
        "effective_rows": numbers_of_rows["effective_rows"], "estimate": estimate, "band_low": low,
        "band_high": high, "no_overlap_rows": first.size, "no_overlap_value": values[0], "test_value": test_value,
        "range_low": -half, "range_high": half, "inside_range": _inside(test_value, -half, half),
        "starts": len(window["kept"]), **_across_starts(values),
    }


def comparison(rows, other_rows, settings: dict) -> pd.DataFrame:
    """log_density of rows minus that of other_rows, per sample and distance, split all; both tables share keys."""
    _check_same_keys(rows, other_rows)
    quantiles = _quantiles(settings["confidence_level"])
    joined = rows.assign(difference=rows["log_density"].to_numpy(dtype=float)
                         - other_rows["log_density"].to_numpy(dtype=float))
    lines = []
    for sample, _, distance, group in _groups(joined, settings, (ALL,)):
        difference = group["difference"].to_numpy()
        used = ~np.isnan(difference)
        if used.sum() < MIN_GROUP_ROWS:
            continue
        line = _comparison_line(difference[used], group["asof_session_index"].to_numpy()[used], distance, quantiles)
        lines.append({"sample": sample, "distance": distance, "rows_left_out": int((~used).sum()), **line})
    return _typed(pd.DataFrame(lines, columns=COMPARISON_COLUMNS))
