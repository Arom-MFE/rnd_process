"""Fit one curve per fit date and trading-day distance to where past closes landed inside the raw densities,
correct the raw rows with them, and score the corrected rows block by block against the raw density on the same rows.

Set what you want below and run this file. It reads the row tables and block results of scripts/run_evaluation.py
and writes the curves, the corrected rows and each block's results under
outputs/evaluation/<RULES_NAME>/<SOURCE_RUN>_<CORRECTION_NAME>/ again on every run.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from correction.run import run  # noqa: E402

# what to fit
RULES_NAME = "rules_v1"
SOURCE_RUN = "svi_v2"                  # density run whose fitted row table trains the curves
ROOT = "SPXW"
HISTORY_START = "2017-05-01"
HISTORY_END = "2026-11-27"

# correction settings, saved with the curves; changing one means a new CORRECTION_NAME
CORRECTION_NAME = "beta_v1"
METHOD = "beta"
TRAINING_SAMPLE = "strict"             # "strict" or "extended"
REFIT = "monthly"                      # "monthly" or "once"
FIRST_FIT_DATE = "2017-05-01"          # with "once": the single fit date
MAX_DISTANCE = 252                     # trading days
POOL_FROM_DISTANCE = 21                # past this distance, nearby distances train the curve too
POOL_SHARE = 0.10                      # share of the distance pooled on each side
MIN_TRAINING_WINDOWS = 8
MIN_TRAINING_ROWS = 50

# blocks to score, by trade date; each must already be scored for the raw source by scripts/run_evaluation.py
BLOCKS = [("2022-01-03", "2026-11-27"), ("2017-05-01", "2026-11-27")]

# figures of each block's results
FIGURES = True

# behaviour
OUTPUT_DIR = REPO / "outputs"

if __name__ == "__main__":
    run(output_dir=OUTPUT_DIR, rules_name=RULES_NAME, source_run=SOURCE_RUN, root=ROOT, history_start=HISTORY_START,
        history_end=HISTORY_END, correction_name=CORRECTION_NAME, method=METHOD,
        settings={
            "training_sample": TRAINING_SAMPLE,
            "refit": REFIT,
            "first_fit_date": FIRST_FIT_DATE,
            "max_distance": MAX_DISTANCE,
            "pool_from_distance": POOL_FROM_DISTANCE,
            "pool_share": POOL_SHARE,
            "min_training_windows": MIN_TRAINING_WINDOWS,
            "min_training_rows": MIN_TRAINING_ROWS,
        },
        blocks=BLOCKS, figures=FIGURES)
