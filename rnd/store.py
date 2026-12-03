"""Store and read the slices and points frames of a run, and rebuild a density from a stored slices row."""
import re
from pathlib import Path

import numpy as np

from datapull import storage
from rnd import density, pipeline

RESULTS_FOLDER = "rnd"
ASSET = "options"
SLICES = "slices"
POINTS = "points"
METHOD = "rnd.pipeline.run_session"
RUN_NAME_PATTERN = r"[a-z0-9_]+"


def run_folder(output_dir, run_name: str) -> Path:
    """<output_dir>/rnd/<run_name>; run_name is lowercase letters, digits and underscores."""
    if not isinstance(run_name, str) or not re.fullmatch(RUN_NAME_PATTERN, run_name):
        raise ValueError(f"run name must be lowercase letters, digits and underscores, got {run_name!r}")
    return Path(output_dir) / RESULTS_FOLDER / run_name


def ensure_settings(output_dir, run_name: str, root: str, settings: dict) -> None:
    """Save the settings with both tables on first use; raise if they differ from the stored ones."""
    spec = {"method": METHOD, "args": settings}
    for name in (SLICES, POINTS):
        storage.ensure_spec(run_folder(output_dir, run_name), ASSET, root, name, spec)


def has_session(output_dir, run_name: str, root: str, session_date) -> bool:
    """True when the session's slices file exists, which means the session is stored in full."""
    return storage.has(run_folder(output_dir, run_name), ASSET, root, SLICES, session_date)


def write_session(output_dir, run_name: str, root: str, session_date, slices, points, overwrite: bool) -> None:
    """Write points first and slices last, so a slices file is only ever there for a complete session."""
    folder = run_folder(output_dir, run_name)
    complete = has_session(output_dir, run_name, root, session_date)
    if not complete and storage.has(folder, ASSET, root, POINTS, session_date):
        # points without slices can only come from a run that stopped between the two writes
        leftover = storage.path(folder, ASSET, root, POINTS, session_date)
        print(f"replacing {leftover}: points stored without slices, from a run that stopped mid-write")
    storage.write(folder, points, ASSET, root, POINTS, session_date, overwrite=overwrite or not complete)
    storage.write(folder, slices, ASSET, root, SLICES, session_date, overwrite=overwrite)


def load_slices(output_dir, run_name: str, root: str, start, end, columns=None, filters=None):
    """Stored slices rows from start to end in date order; columns and filters go to read_parquet."""
    return storage.load(run_folder(output_dir, run_name), ASSET, root, SLICES, start, end, columns, filters)


def load_points(output_dir, run_name: str, root: str, start, end, columns=None, filters=None):
    """Stored points rows from start to end in date order; columns and filters go to read_parquet."""
    return storage.load(run_folder(output_dir, run_name), ASSET, root, POINTS, start, end, columns, filters)


def curve_from_row(row):
    """The curve module and its parameters in PARAM_NAMES order from one slices row with status ok."""
    if row["status"] != pipeline.OK:
        raise ValueError(f"{row['expiration']} has status {row['status']!r}, so it has no fitted curve")
    if row["smile"] not in pipeline.SMILES:
        raise ValueError(f"smile {row['smile']!r} is not one of {list(pipeline.SMILES)}")
    curve = pipeline.SMILES[row["smile"]]
    params = np.array([row[name] for name in curve.PARAM_NAMES], dtype=float)
    return curve, params


def density_from_row(row, strike):
    """Risk-neutral density per index point at strike, from one slices row."""
    curve, params = curve_from_row(row)
    return density.pdf(strike, row["forward"], curve, params)


def distribution_from_row(row, strike):
    """Risk-neutral probability of ending at or below strike, from one slices row."""
    curve, params = curve_from_row(row)
    return density.cdf(strike, row["forward"], curve, params)
