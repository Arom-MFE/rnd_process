"""Store and read the row tables, one Parquet file per session, and write and read each block's results."""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from datapull import storage, trading_calendar
from evaluation import rows

EVALUATION_FOLDER = "evaluation"
ASSET = "options"
NAME = "rows"
METHOD = "evaluation.rows.build"
NAME_PATTERN = r"[a-z0-9_]+"
LOGNORMAL_SUFFIX = "_lognormal"
RESULTS_FOLDER = "results"
PART_SUFFIX = ".part"
OLD_SUFFIX = ".old"
SPEC_FILE = "_spec.json"
COVERAGE_FILE = "coverage.csv"
MEASURES_FILE = "measures.csv"
BUCKETS_FILE = "bucket_shares.csv"
COMPARISON_PREFIX = "against_"
CSV_SUFFIX = ".csv"
# CSV gives these columns back as object and float, so they are typed again on reading
READ_TYPES = {"inside_range": "boolean", "buckets": "Int64"}


def source_name(source_run: str, source: str) -> str:
    """The folder name of a source: the density run for fitted, the run plus _lognormal for lognormal."""
    if source == rows.FITTED:
        return source_run
    if source == rows.LOGNORMAL:
        return source_run + LOGNORMAL_SUFFIX
    raise ValueError(f"source must be one of {rows.SOURCES}, got {source!r}")


def source_folder(output_dir, rules_name: str, source_name: str) -> Path:
    """<output_dir>/evaluation/<rules_name>/<source_name>; both names are lowercase letters, digits and underscores."""
    for label, value in (("rules name", rules_name), ("source name", source_name)):
        if not isinstance(value, str) or not re.fullmatch(NAME_PATTERN, value):
            raise ValueError(f"{label} must be lowercase letters, digits and underscores, got {value!r}")
    return Path(output_dir) / EVALUATION_FOLDER / rules_name / source_name


def ensure_rules(output_dir, rules_name: str, source_name: str, root: str, spec_args: dict) -> None:
    """Save the rules with the source's rows on first use; raise if they differ from the stored ones."""
    spec = {"method": METHOD, "args": spec_args}
    storage.ensure_spec(source_folder(output_dir, rules_name, source_name), ASSET, root, NAME, spec)


def write_rows(output_dir, rules_name: str, source_name: str, root: str, table) -> int:
    """Write one file per asof_date, replacing any stored one; returns the number of sessions written."""
    folder = source_folder(output_dir, rules_name, source_name)
    written = 0
    for day, session_rows in table.groupby("asof_date", sort=False):
        storage.write(folder, session_rows.reset_index(drop=True), ASSET, root, NAME, day, overwrite=True)
        written += 1
    return written


def load_rows(output_dir, rules_name: str, source_name: str, root: str, start, end, columns=None, filters=None):
    """Stored rows from start to end in date order; columns and filters go to read_parquet."""
    folder = source_folder(output_dir, rules_name, source_name)
    return storage.load(folder, ASSET, root, NAME, start, end, columns, filters)


def block_folder(output_dir, rules_name: str, source_name: str, block) -> Path:
    """<source_folder>/results/<start>_<end>, both dates of the block as YYYY-MM-DD."""
    start, end = (trading_calendar.parse_date(day).isoformat() for day in block)
    return source_folder(output_dir, rules_name, source_name) / RESULTS_FOLDER / f"{start}_{end}"


def _part_folder(final: Path) -> Path:
    """The folder a block is written into before it is renamed into place."""
    return final.with_name(final.name + PART_SUFFIX)


def _check_removable(folder: Path, results_folder: Path) -> None:
    """Raise unless folder is a real folder directly inside results_folder."""
    if folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != results_folder.resolve():
        raise ValueError(f"refusing to remove {folder}: only a folder directly inside {results_folder} may be removed")


def _remove_folder(folder: Path, results_folder: Path) -> None:
    """Remove folder and everything in it; raise unless it is a real folder directly inside results_folder."""
    _check_removable(folder, results_folder)
    shutil.rmtree(folder)


def _remove_leftover(folder: Path, results_folder: Path, reason: str) -> None:
    """Remove a folder left by a stopped run: the guard first, then a printed line with reason, then the removal."""
    _check_removable(folder, results_folder)
    print(f"removing {folder}: {reason}")
    shutil.rmtree(folder)


def open_block(output_dir, rules_name: str, source_name: str, block) -> Path:
    """Make an empty .part folder for a block, removing one left by a stopped run; returns it."""
    final = block_folder(output_dir, rules_name, source_name, block)
    part = _part_folder(final)
    if part.exists():
        _remove_leftover(part, source_folder(output_dir, rules_name, source_name) / RESULTS_FOLDER,
                         "left by a run that stopped before the block was complete")
    part.mkdir(parents=True)
    return part


def close_block(output_dir, rules_name: str, source_name: str, block) -> Path:
    """Replace the block folder by its complete .part folder; returns the block folder."""
    final = block_folder(output_dir, rules_name, source_name, block)
    part = _part_folder(final)
    old = final.with_name(final.name + OLD_SUFFIX)
    results_folder = source_folder(output_dir, rules_name, source_name) / RESULTS_FOLDER
    if not part.is_dir():
        raise ValueError(f"{part} does not exist; open_block must come before close_block")
    if old.exists():
        _remove_leftover(old, results_folder, "left by a run that stopped while replacing the block")
    replacing = final.exists()
    if replacing:
        _check_removable(final, results_folder)
        final.rename(old)
    # a reader sees the old block or the new one, never a half-written one; it is missing only between the two renames
    part.rename(final)
    if replacing:
        _remove_folder(old, results_folder)
    return final


def comparison_file(other_name: str) -> str:
    """File name of a block's comparison against the source other_name."""
    return f"{COMPARISON_PREFIX}{other_name}{CSV_SUFFIX}"


def _read_table(file_path) -> pd.DataFrame:
    """One results CSV with inside_range as nullable bool and buckets as nullable int where present."""
    frame = pd.read_csv(file_path)
    return frame.astype({column: kind for column, kind in READ_TYPES.items() if column in frame})


def _comparison(folder: Path, args: dict):
    """The fitted source's comparison against its lognormal source, or None when the folder has none."""
    if args["source"] != rows.FITTED:
        return None
    file_path = folder / comparison_file(source_name(args["source_run"], rows.LOGNORMAL))
    return _read_table(file_path) if file_path.is_file() else None


def load_block(output_dir, rules_name: str, source_name: str, block) -> dict:
    """One block's results: spec (the args of _spec.json), coverage, measures, bucket_shares and comparison or None."""
    folder = block_folder(output_dir, rules_name, source_name, block)
    if not folder.is_dir():
        raise ValueError(
            f"no results for block {block!r} of {source_name}: {folder} does not exist; add the block to BLOCKS in "
            f"scripts/run_evaluation.py and run it"
        )
    args = json.loads((folder / SPEC_FILE).read_text())["args"]
    return {
        "spec": args, "coverage": _read_table(folder / COVERAGE_FILE),
        "measures": _read_table(folder / MEASURES_FILE), "bucket_shares": _read_table(folder / BUCKETS_FILE),
        "comparison": _comparison(folder, args),
    }


def write_table(folder, file_name: str, frame) -> None:
    """Write frame as CSV with no index; floats keep their full precision."""
    frame.to_csv(Path(folder) / file_name, index=False)


def write_block_spec(folder, spec: dict) -> None:
    """Write the record of what a block's results depend on as _spec.json, with sorted keys."""
    (Path(folder) / SPEC_FILE).write_text(json.dumps(spec, sort_keys=True, indent=2) + "\n")
