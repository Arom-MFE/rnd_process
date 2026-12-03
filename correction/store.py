"""Store and read a correction's curves, corrected rows and block results, beside the evaluation sources."""
from pathlib import Path

import pandas as pd

from datapull import storage, trading_calendar
from evaluation import measures, rows
from evaluation import store as evaluation_store

ASSET = "options"
NAME = "curves"
METHOD = "correction.run.run"
# the kind of source a corrected block's spec names; evaluation.store.load_block reads this key
CORRECTED_SOURCE = "corrected"
BASELINE_FILE = "baseline_measures.csv"
# the folder and suffix rnd/run.py gives the density run's figures, so both share one layout
FIGURES_FOLDER = "figures"
FIGURE_SUFFIX = ".png"
# the state correction: its two tables, the run that writes them, and the method name its spec saves
STATE_NAME = "state"
FITS_NAME = "fits"
PARAMS_NAME = "params"
STATE_METHOD = "correction.run_state.run"
NORMAL_METHOD = "normal"


def source_name(source_run: str, correction_name: str) -> str:
    """The folder name of a correction: the density run, an underscore, the correction name."""
    return f"{source_run}_{correction_name}"


def raw_source_name(source_run: str) -> str:
    """The folder name of the raw source a correction starts from: the fitted density of source_run."""
    return evaluation_store.source_name(source_run, rows.FITTED)


def correction_folder(output_dir, rules_name: str, source_run: str, correction_name: str) -> Path:
    """<output_dir>/evaluation/<rules_name>/<source_run>_<correction_name>."""
    return evaluation_store.source_folder(output_dir, rules_name, source_name(source_run, correction_name))


def figure_path(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, asof_date,
                expiration) -> Path:
    """<correction folder>/figures/<root>/<trade date>/<expiration>.png, the layout of the density run's figures."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    day, expiry = (trading_calendar.parse_date(value).isoformat() for value in (asof_date, expiration))
    return folder / FIGURES_FOLDER / root / day / f"{expiry}{FIGURE_SUFFIX}"


def raw_position_clip(output_dir, rules_name: str, source_run: str, root: str) -> float:
    """position_clip saved in the rules spec of the raw source, the fitted density of source_run."""
    raw_name = raw_source_name(source_run)
    folder = evaluation_store.source_folder(output_dir, rules_name, raw_name)
    try:
        spec = storage.read_spec(folder, evaluation_store.ASSET, root, evaluation_store.NAME)
    except FileNotFoundError as error:
        raise ValueError(
            f"no row table of raw source {raw_name} for {root} under rules {rules_name}: {error}; "
            f"run scripts/run_evaluation.py with RULES_NAME {rules_name} and SOURCE_RUN {source_run} first"
        ) from error
    args = spec["args"]
    if spec["method"] != evaluation_store.METHOD or args.get("source") != rows.FITTED:
        raise ValueError(f"the rows spec of {raw_name} is not a fitted row table: {spec!r}")
    return args["position_clip"]


def settings_args(rules_name: str, source_run: str, correction_name: str, method: str, history_start,
                  position_clip: float, settings: dict) -> dict:
    """What the curves and corrected rows depend on, saved with them."""
    # history_end is left out: a later end only adds fit dates and changes no earlier curve
    return {
        "rules_name": rules_name, "source_run": source_run, "correction_name": correction_name, "method": method,
        "history_start": trading_calendar.parse_date(history_start).isoformat(), "position_clip": position_clip,
        **settings,
    }


def ensure_settings(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, method: str,
                    history_start, position_clip: float, settings: dict) -> None:
    """Save the settings with the curves and the corrected rows on first use; raise if they differ from the stored ones."""
    args = settings_args(rules_name, source_run, correction_name, method, history_start, position_clip, settings)
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    for name in (NAME, evaluation_store.NAME):
        storage.ensure_spec(folder, ASSET, root, name, {"method": METHOD, "args": args})


def write_curves(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, curves) -> int:
    """Write one file per fit_date, replacing any stored one; returns the number of files written."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    written = 0
    for day, fit_date_curves in curves.groupby("fit_date", sort=False):
        storage.write(folder, fit_date_curves.reset_index(drop=True), ASSET, root, NAME, day, overwrite=True)
        written += 1
    return written


def load_curves(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, start, end,
                columns=None, filters=None):
    """Stored curves with fit_date from start to end in date order; columns and filters go to read_parquet."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    return storage.load(folder, ASSET, root, NAME, start, end, columns, filters)


def write_rows(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, table) -> int:
    """Write the corrected rows, one file per asof_date, replacing any stored one; returns the sessions written."""
    return evaluation_store.write_rows(output_dir, rules_name, source_name(source_run, correction_name), root, table)


def load_rows(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, start, end,
              columns=None, filters=None):
    """Stored corrected rows from start to end in date order; columns and filters go to read_parquet."""
    name = source_name(source_run, correction_name)
    return evaluation_store.load_rows(output_dir, rules_name, name, root, start, end, columns, filters)


def raw_measure_settings(output_dir, rules_name: str, source_run: str, block) -> dict:
    """The measure settings stored with the raw source's results for block, validated."""
    # load_block raises, naming the block and scripts/run_evaluation.py, when the raw block is not on disk
    spec = evaluation_store.load_block(output_dir, rules_name, raw_source_name(source_run), block)["spec"]
    settings = {key: spec[key] for key in measures.SETTING_KEYS}
    measures.validate_settings(settings)
    return settings


def _read_table(file_path) -> pd.DataFrame:
    """One results CSV with the column types evaluation.store gives its own results tables."""
    frame = pd.read_csv(file_path)
    return frame.astype({column: kind for column, kind in evaluation_store.READ_TYPES.items() if column in frame})


def load_block(output_dir, rules_name: str, source_run: str, correction_name: str, block) -> dict:
    """A corrected block's results: spec, coverage, measures, bucket_shares, comparison and baseline."""
    name = source_name(source_run, correction_name)
    results = evaluation_store.load_block(output_dir, rules_name, name, block)
    folder = evaluation_store.block_folder(output_dir, rules_name, name, block)
    comparison_file = folder / evaluation_store.comparison_file(raw_source_name(source_run))
    if not comparison_file.is_file():
        raise ValueError(f"{folder} holds no comparison against the raw source: {comparison_file} does not exist")
    return {**results, "comparison": _read_table(comparison_file), "baseline": _read_table(folder / BASELINE_FILE)}


def state_settings_args(rules_name: str, source_run: str, correction_name: str, root: str, history_start,
                        position_clip: float, settings: dict) -> dict:
    """What the state and the fits depend on: the args settings_args gives, with the normal method, and the root."""
    args = settings_args(rules_name, source_run, correction_name, NORMAL_METHOD, history_start, position_clip, settings)
    return {**args, "root": root}


def ensure_state_settings(output_dir, rules_name: str, source_run: str, correction_name: str, root: str,
                          history_start, position_clip: float, settings: dict) -> None:
    """Save the settings with the state, fits, row parameters and rows on first use; raise if they differ from the stored."""
    args = state_settings_args(rules_name, source_run, correction_name, root, history_start, position_clip, settings)
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    for name in (STATE_NAME, FITS_NAME, PARAMS_NAME, evaluation_store.NAME):
        storage.ensure_spec(folder, ASSET, root, name, {"method": STATE_METHOD, "args": args})


def read_state_settings(output_dir, rules_name: str, source_run: str, correction_name: str, root: str) -> dict:
    """The args saved with the fits of a state correction; raise when it has none."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    try:
        spec = storage.read_spec(folder, ASSET, root, FITS_NAME)
    except FileNotFoundError as error:
        raise ValueError(
            f"no stored fits of {source_name(source_run, correction_name)} for {root} under rules {rules_name}: "
            f"{error}; run scripts/run_state_correction.py with these names first"
        ) from error
    if spec["method"] != STATE_METHOD:
        raise ValueError(f"the fits spec of {folder} was not written by {STATE_METHOD}: {spec!r}")
    return spec["args"]


def holds_curves(output_dir, rules_name: str, source_run: str, correction_name: str) -> bool:
    """True when the correction folder holds a curves folder for any root."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    return any(path.is_dir() for path in (folder / ASSET).glob(f"*/{NAME}"))


def _write_by_day(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, name: str, table,
                  day_column: str) -> int:
    """Write one file per value of day_column, replacing any stored one; returns the number of files written."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    written = 0
    for day, day_rows in table.groupby(day_column, sort=False):
        storage.write(folder, day_rows.reset_index(drop=True), ASSET, root, name, day, overwrite=True)
        written += 1
    return written


def write_state(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, state) -> int:
    """Write the state, one file per asof_date, replacing any stored one; returns the sessions written."""
    return _write_by_day(output_dir, rules_name, source_run, correction_name, root, STATE_NAME, state, "asof_date")


def load_state(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, start, end,
               columns=None, filters=None):
    """Stored state rows from start to end in date order; columns and filters go to read_parquet."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    return storage.load(folder, ASSET, root, STATE_NAME, start, end, columns, filters)


def write_fits(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, fits) -> int:
    """Write the fits, one file per fit_date, replacing any stored one; returns the number of files written."""
    return _write_by_day(output_dir, rules_name, source_run, correction_name, root, FITS_NAME, fits, "fit_date")


def load_fits(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, start, end,
              columns=None, filters=None):
    """Stored fits with fit_date from start to end in date order; columns and filters go to read_parquet."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    return storage.load(folder, ASSET, root, FITS_NAME, start, end, columns, filters)


def last_fit_date(output_dir, rules_name: str, source_run: str, correction_name: str, root: str):
    """The latest stored fit date of a state correction, from the inventory of its folder."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    inventory = storage.inventory(folder)
    stored = inventory[(inventory["asset"] == ASSET) & (inventory["symbol"] == root) & (inventory["name"] == FITS_NAME)]
    if stored.empty:
        raise ValueError(f"{folder} holds no stored fits for {root}; run scripts/run_state_correction.py first")
    return trading_calendar.parse_date(stored["last_date"].iloc[0])


def write_params(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, params) -> int:
    """Write the row parameters, one file per asof_date, replacing any stored one; returns the sessions written."""
    return _write_by_day(output_dir, rules_name, source_run, correction_name, root, PARAMS_NAME, params, "asof_date")


def load_params(output_dir, rules_name: str, source_run: str, correction_name: str, root: str, start, end,
                columns=None, filters=None):
    """Stored row parameters from start to end in date order; columns and filters go to read_parquet."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    return storage.load(folder, ASSET, root, PARAMS_NAME, start, end, columns, filters)


def holds_state_or_fits(output_dir, rules_name: str, source_run: str, correction_name: str) -> bool:
    """True when the correction folder holds a state or a fits folder for any root."""
    folder = correction_folder(output_dir, rules_name, source_run, correction_name)
    return any(path.is_dir() for name in (STATE_NAME, FITS_NAME) for path in (folder / ASSET).glob(f"*/{name}"))


def has_rows(output_dir, rules_name: str, source_run: str, correction_name: str, root: str) -> bool:
    """True when the correction folder holds stored corrected rows for root."""
    inventory = storage.inventory(correction_folder(output_dir, rules_name, source_run, correction_name))
    stored = (inventory["asset"] == ASSET) & (inventory["symbol"] == root) & (inventory["name"] == evaluation_store.NAME)
    return bool(stored.any())
