"""One SPX close per session, taken from the stored option and index files and kept under <output_dir>/closes."""
from pathlib import Path

import numpy as np
import pandas as pd

from datapull import storage, trading_calendar

CLOSES_FOLDER = "closes"
ASSET = "index"
NAME = "close"
METHOD = "evaluation.closes.add_missing"
CLOSE_COLUMNS = ["symbol", "asof_date", "close", "close_timestamp", "source"]

OPTION_ASSET = "options"
OPTION_DATASET = "greeks_eod"
OPTION_PRICE = "underlying_price_th"
OPTION_TIME = "underlying_timestamp_th"
INDEX_ASSET = "index"
INDEX_DATASET = "eod"
INDEX_PRICE = "close"
INDEX_TIME = "last_trade"
# index points by which the option file's close and the index file's close may differ
CLOSE_TOLERANCE = 0.01


def folder(output_dir) -> Path:
    """<output_dir>/closes, the storage data_dir of the closes."""
    return Path(output_dir) / CLOSES_FOLDER


def _spec(option_root: str) -> dict:
    """Where a close is taken from; saved as _spec.json with the closes."""
    return {"method": METHOD, "args": {
        "option_root": option_root, "option_dataset": OPTION_DATASET, "index_dataset": INDEX_DATASET,
        "option_column": OPTION_PRICE, "index_column": INDEX_PRICE, "close_tolerance": CLOSE_TOLERANCE,
    }}


def _option_source(option_root: str) -> str:
    """The source text of a close taken from the option file, e.g. options/SPXW/greeks_eod."""
    return f"{OPTION_ASSET}/{option_root}/{OPTION_DATASET}"


def _index_source(index_symbol: str) -> str:
    """The source text of a close taken from the index file, e.g. index/SPX/eod."""
    return f"{INDEX_ASSET}/{index_symbol}/{INDEX_DATASET}"


def _by_year(days: list) -> list:
    """Days grouped by calendar year, each group in date order."""
    years = {}
    for day in days:
        years.setdefault(day.year, []).append(day)
    return list(years.values())


def _summary(data_dir, asset: str, symbol: str, dataset: str, price_column: str, time_column: str, days: list):
    """Rows, distinct prices and times, and the first price and time per stored session; None when days is empty."""
    if not days:
        return None
    frame = storage.load(data_dir, asset, symbol, dataset, days[0], days[-1],
                         columns=["asof_date", price_column, time_column])
    grouped = frame.groupby("asof_date")
    return pd.DataFrame({
        "rows": grouped.size(),
        "prices": grouped[price_column].nunique(dropna=False),
        "times": grouped[time_column].nunique(dropna=False),
        "price": grouped[price_column].first(),
        "time": grouped[time_column].first(),
    })


def _check_price_and_time(label: str, price, time) -> None:
    """Raise unless price is finite and above 0 and time is a timezone-aware timestamp."""
    if not (np.isfinite(price) and price > 0):
        raise ValueError(f"{label}: close {price!r} is not a finite number above 0")
    if pd.isna(time) or time.tzinfo is None:
        raise ValueError(f"{label}: close time {time!r} is missing or has no time zone")


def _option_close(summary, day, option_root: str) -> tuple:
    """(price, time) of a session's option file; it must hold one distinct underlying price and one time."""
    label = f"{_option_source(option_root)} {day}"
    if day not in summary.index:
        raise ValueError(f"{label}: the file holds no rows")
    row = summary.loc[day]
    if row["prices"] != 1 or row["times"] != 1:
        raise ValueError(
            f"{label}: {OPTION_PRICE} has {row['prices']} distinct values and {OPTION_TIME} {row['times']}; "
            f"expected one of each"
        )
    _check_price_and_time(label, row["price"], row["time"])
    return row["price"], row["time"]


def _index_close(summary, day, index_symbol: str) -> tuple:
    """(close, last_trade) of a session's index file; it must hold exactly one row."""
    label = f"{_index_source(index_symbol)} {day}"
    if day not in summary.index:
        raise ValueError(f"{label}: the file holds no rows")
    row = summary.loc[day]
    if row["rows"] != 1:
        raise ValueError(f"{label}: the file holds {row['rows']} rows; expected one")
    _check_price_and_time(label, row["price"], row["time"])
    return row["price"], row["time"]


def _chosen(day, option, index, option_root: str, index_symbol: str):
    """(close, close_timestamp, source) of a session, or None when neither file exists; both must agree if both exist."""
    if option is not None and index is not None:
        gap = abs(option[0] - index[0])
        if not gap <= CLOSE_TOLERANCE:
            raise ValueError(
                f"{day}: {_option_source(option_root)} close {option[0]} and {_index_source(index_symbol)} "
                f"close {index[0]} differ by {gap}, more than {CLOSE_TOLERANCE} index points"
            )
    if option is not None:
        return option[0], option[1], _option_source(option_root)
    if index is not None:
        return index[0], index[1], _index_source(index_symbol)
    return None


def _year_closes(data_dir, option_root: str, index_symbol: str, days: list) -> list:
    """(day, chosen close or None) for each day of one calendar year."""
    option_days = [day for day in days if storage.has(data_dir, OPTION_ASSET, option_root, OPTION_DATASET, day)]
    index_days = [day for day in days if storage.has(data_dir, INDEX_ASSET, index_symbol, INDEX_DATASET, day)]
    # greeks_eod is large, so only the three columns of this year's span are read
    options = _summary(data_dir, OPTION_ASSET, option_root, OPTION_DATASET, OPTION_PRICE, OPTION_TIME, option_days)
    indexes = _summary(data_dir, INDEX_ASSET, index_symbol, INDEX_DATASET, INDEX_PRICE, INDEX_TIME, index_days)
    results = []
    for day in days:
        option = _option_close(options, day, option_root) if day in option_days else None
        index = _index_close(indexes, day, index_symbol) if day in index_days else None
        results.append((day, _chosen(day, option, index, option_root, index_symbol)))
    return results


def _close_frame(index_symbol: str, day, close: float, close_timestamp, source: str) -> pd.DataFrame:
    """One session's close as the one-row frame that is stored."""
    return pd.DataFrame({
        "symbol": pd.Series([index_symbol], dtype="str"),
        "asof_date": pd.Series([day], dtype="object"),
        "close": pd.Series([close], dtype="float64"),
        "close_timestamp": pd.Series([close_timestamp]).dt.tz_convert(trading_calendar.EASTERN),
        "source": pd.Series([source], dtype="str"),
    })[CLOSE_COLUMNS]


def add_missing(data_dir, output_dir, option_root: str, index_symbol: str, start, end) -> dict:
    """Store a close for every session from start to end that has none yet; returns the counts it prints."""
    storage.ensure_spec(folder(output_dir), ASSET, index_symbol, NAME, _spec(option_root))
    sessions = [session.date for session in trading_calendar.sessions_between(start, end)]
    to_add = [day for day in sessions if not storage.has(folder(output_dir), ASSET, index_symbol, NAME, day)]
    counts = {"sessions": len(sessions), "already stored": len(sessions) - len(to_add),
              "added from options": 0, "added from index": 0}
    without = []
    for days in _by_year(to_add):
        for day, chosen in _year_closes(data_dir, option_root, index_symbol, days):
            if chosen is None:
                without.append(day)
                continue
            frame = _close_frame(index_symbol, day, *chosen)
            storage.write(folder(output_dir), frame, ASSET, index_symbol, NAME, day, overwrite=False)
            counts["added from index" if chosen[2] == _index_source(index_symbol) else "added from options"] += 1
    counts["without a close"] = len(without)
    listed = ": " + ", ".join(day.isoformat() for day in without) if without else ""
    print(f"closes {index_symbol} {start} to {end}: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + listed)
    return counts


def load(output_dir, index_symbol: str, start, end) -> pd.Series:
    """Stored closes from start to end as a Series named close, indexed by asof_date (datetime.date)."""
    stored = storage.load(folder(output_dir), ASSET, index_symbol, NAME, start, end, columns=["asof_date", "close"])
    dates = pd.Index(stored["asof_date"], dtype="object", name="asof_date")
    if not dates.is_unique:
        raise ValueError(f"closes of {index_symbol} hold more than one row on {sorted(set(dates[dates.duplicated()]))}")
    return pd.Series(stored["close"].to_numpy(dtype=float), index=dates, name="close")
