"""File paths, Parquet writes and reads, the manifest and the record of what is stored."""
import csv
import json
from pathlib import Path

import pandas as pd

from datapull.trading_calendar import EASTERN, parse_date, sessions_between

DATA_SUFFIX = ".parquet"
PARQUET_COMPRESSION = "zstd"
MISSING_LISTED = 10

MANIFEST_FILE = "manifest.csv"
MANIFEST_COLUMNS = [
    "asset", "symbol", "name", "date", "mode", "status", "rows",
    "expiries", "file", "pulled_at_utc", "seconds", "message",
]
STATUSES = ("ok", "empty", "error")
SPEC_FILE = "_spec.json"
SPEC_KEYS = {"method", "args"}
PART_SUFFIX = ".part"
BYTES_PER_MB = 1_000_000
INVENTORY_COLUMNS = ["asset", "symbol", "name", "first_date", "last_date", "files", "mb"]


def _folder(data_dir, asset: str, symbol: str, name: str) -> Path:
    """data/<asset>/<symbol>/<name>."""
    return Path(data_dir) / asset / symbol / name


def _part_path(final: Path) -> Path:
    """The temporary name a file is written under before it is renamed into place."""
    return final.with_name(final.name + PART_SUFFIX)


def path(data_dir, asset: str, symbol: str, name: str, date) -> Path:
    """data/<asset>/<symbol>/<name>/<YYYY>/<YYYY-MM-DD>.parquet."""
    day = parse_date(date)
    return _folder(data_dir, asset, symbol, name) / f"{day.year:04d}" / f"{day.isoformat()}{DATA_SUFFIX}"


def has(data_dir, asset: str, symbol: str, name: str, date) -> bool:
    """True if the final file exists; a leftover .part file does not count."""
    return path(data_dir, asset, symbol, name, date).is_file()


def write(data_dir, df: pd.DataFrame, asset: str, symbol: str, name: str, date, overwrite: bool = False) -> Path:
    """Write one session's frame as Parquet through a .part file and return the final path."""
    final = path(data_dir, asset, symbol, name, date)
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} already exists; pass overwrite=True to replace it")
    final.parent.mkdir(parents=True, exist_ok=True)
    part = _part_path(final)
    df.to_parquet(part, engine="pyarrow", compression=PARQUET_COMPRESSION, index=False)
    # the rename is the commit: a reader sees either no file or the complete one
    part.replace(final)
    return final


def _missing_note(sessions: list, missing: list) -> str:
    """How many of the range's sessions have no file, listing the first few."""
    note = f"{len(sessions)} sessions, {len(missing)} with no file"
    if missing:
        note += ": " + ", ".join(day.isoformat() for day in missing[:MISSING_LISTED])
        if len(missing) > MISSING_LISTED:
            note += f" and {len(missing) - MISSING_LISTED} more"
    return note


def load(data_dir, asset: str, symbol: str, name: str, start, end, columns=None, filters=None) -> pd.DataFrame:
    """Every stored session from start to end in date order; columns and filters go to read_parquet."""
    sessions = sessions_between(start, end)
    stored = [s.date for s in sessions if has(data_dir, asset, symbol, name, s.date)]
    missing = [s.date for s in sessions if s.date not in stored]
    # sessions with no file are reported, never skipped silently
    print(f"load {asset}/{symbol}/{name} {start} to {end}: {_missing_note(sessions, missing)}")
    frames = [
        pd.read_parquet(path(data_dir, asset, symbol, name, day), engine="pyarrow", columns=columns, filters=filters)
        for day in stored
    ]
    if not frames:
        return pd.DataFrame(columns=columns or [])
    return pd.concat(frames, ignore_index=True)


def _spec_text(spec: dict) -> str:
    """A spec as JSON with sorted keys."""
    return json.dumps(spec, sort_keys=True, indent=2)


def ensure_spec(data_dir, asset: str, symbol: str, name: str, spec: dict) -> None:
    """Save spec as _spec.json on first use; raise if the stored one differs."""
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"spec must be a dict with exactly the keys {sorted(SPEC_KEYS)}, got {spec!r}")
    # round trip through JSON so tuples and lists compare the same way they are stored
    requested = json.loads(_spec_text(spec))
    folder = _folder(data_dir, asset, symbol, name)
    spec_file = folder / SPEC_FILE
    if not spec_file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = _part_path(spec_file)
        part.write_text(_spec_text(requested) + "\n")
        part.replace(spec_file)
        return
    stored = json.loads(spec_file.read_text())
    if stored != requested:
        raise ValueError(
            f"settings differ from the ones {folder} was written with.\n"
            f"stored:    {json.dumps(stored, sort_keys=True)}\n"
            f"requested: {json.dumps(requested, sort_keys=True)}\n"
            f"use a new name for these settings, or remove {folder} to start over."
        )


def read_spec(data_dir, asset: str, symbol: str, name: str) -> dict:
    """The spec ensure_spec saved as _spec.json; raise if there is none."""
    spec_file = _folder(data_dir, asset, symbol, name) / SPEC_FILE
    if not spec_file.is_file():
        raise FileNotFoundError(f"{spec_file} does not exist: nothing has been stored under {spec_file.parent}")
    return json.loads(spec_file.read_text())


def _check_manifest_columns(columns: list, manifest_file: Path) -> None:
    """Raise if the manifest header is not MANIFEST_COLUMNS."""
    if list(columns) != MANIFEST_COLUMNS:
        raise ValueError(f"{manifest_file} has columns {list(columns)}, expected {MANIFEST_COLUMNS}")


def append_manifest(data_dir, row: dict) -> None:
    """Append one pull attempt to data/manifest.csv, writing the header the first time."""
    missing = [key for key in MANIFEST_COLUMNS if key not in row]
    unknown = [key for key in row if key not in MANIFEST_COLUMNS]
    if missing or unknown:
        raise ValueError(f"manifest row has missing keys {missing} and unknown keys {unknown}")
    if row["status"] not in STATUSES:
        raise ValueError(f"manifest status must be one of {STATUSES}, got {row['status']!r}")
    # dates always land as YYYY-MM-DD so known_empty can match them
    row = {**row, "date": parse_date(row["date"]).isoformat()}
    manifest_file = Path(data_dir) / MANIFEST_FILE
    is_new = not manifest_file.exists() or manifest_file.stat().st_size == 0
    if not is_new:
        with manifest_file.open(newline="") as handle:
            _check_manifest_columns(next(csv.reader(handle)), manifest_file)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with manifest_file.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def known_empty(data_dir) -> set[tuple[str, str, str, str]]:
    """(asset, symbol, name, date) keys whose latest attempt was empty and made after that day; date is YYYY-MM-DD."""
    manifest_file = Path(data_dir) / MANIFEST_FILE
    if not manifest_file.exists():
        return set()
    # read everything as text so symbols and dates come back exactly as written
    manifest = pd.read_csv(manifest_file, dtype=str, keep_default_na=False)
    _check_manifest_columns(manifest.columns, manifest_file)
    keys = ["asset", "symbol", "name", "date"]
    # rows are appended in time order, so the last row per key is the latest attempt
    latest = manifest.drop_duplicates(subset=keys, keep="last")
    pulled_et = pd.to_datetime(latest["pulled_at_utc"], utc=True, format="ISO8601").dt.tz_convert(EASTERN)
    # an empty result on the session's own day may only mean the vendor had not published it yet
    final = (latest["status"] == "empty") & (pulled_et.dt.strftime("%Y-%m-%d") > latest["date"])
    return set(latest.loc[final, keys].itertuples(index=False, name=None))


def inventory(data_dir) -> pd.DataFrame:
    """One row per asset, symbol and name: first and last date, number of files and size in MB."""
    # the pattern matches only <YYYY>/<date>.parquet, so .part files and _spec.json are left out
    files = sorted(Path(data_dir).glob(f"*/*/*/*/*{DATA_SUFFIX}"))
    records = [
        {
            "asset": file.parts[-5],
            "symbol": file.parts[-4],
            "name": file.parts[-3],
            "date": file.stem,
            "bytes": file.stat().st_size,
        }
        for file in files
    ]
    if not records:
        return pd.DataFrame(columns=INVENTORY_COLUMNS)
    table = (
        pd.DataFrame(records)
        .groupby(["asset", "symbol", "name"], as_index=False)
        .agg(first_date=("date", "min"), last_date=("date", "max"), files=("date", "size"), bytes=("bytes", "sum"))
    )
    table["mb"] = (table["bytes"] / BYTES_PER_MB).round(3)
    return table[INVENTORY_COLUMNS]
