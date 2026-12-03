"""Build the state of every raw row (distance, closed days, skew, recent vol and move), fit the normal state
correction z = shift + stretch * shock once per fit date, all distances pooled, on expiries closed before the fit date,
correct the raw rows with it, and score the corrected rows block by block against the raw density on the same rows and
against other stored corrections on the rows both correct.

Set what you want below and run this file. It reads the row tables and block results of scripts/run_evaluation.py and
the corrected rows of each correction in COMPARE_WITH, and writes the state, the fits, the row parameters, the
corrected rows and each block's results under outputs/evaluation/<RULES_NAME>/<SOURCE_RUN>_<CORRECTION_NAME>/ again
on every run.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from correction.run_state import run  # noqa: E402

# what to fit
RULES_NAME = "rules_v1"
SOURCE_RUN = "svi_v2"                  # density run whose fitted row table trains the fits
ROOT = "SPXW"
HISTORY_START = "2017-05-01"
HISTORY_END = "2026-11-27"

# correction settings, saved with the state and the fits; changing one means a new CORRECTION_NAME
CORRECTION_NAME = "state_v1"
CENTRE_VARIABLES = ["skew", "vol", "move"]                   # the constant is always included
WIDTH_VARIABLES = ["log_distance", "closed", "vol", "move"]  # the level is always included
TRAINING_SAMPLE = "strict"             # "strict" or "extended"
REFIT = "monthly"                      # "monthly" or "once"
FIRST_FIT_DATE = "2017-05-01"          # with "once": the single fit date
WARM_UP_FITS = 12                      # the first fit dates, fitted but not marked ok
MIN_TRAINING_ROWS = 50
VOL_REFERENCE_DISTANCE = 21            # trading days
MOVE_SESSIONS = 5                      # trading days
SESSIONS_PER_YEAR = 252                # the unit of the centre coefficients

# blocks to score, by trade date; each must already be scored for the raw source by scripts/run_evaluation.py
BLOCKS = [("2022-01-03", "2026-11-27"), ("2017-05-01", "2026-11-27")]

# stored corrections to compare with, on the rows both correct
COMPARE_WITH = ["beta_v1", "calendar_v1"]

# figures of each block's results
FIGURES = True

# behaviour
OUTPUT_DIR = REPO / "outputs"

if __name__ == "__main__":
    run(output_dir=OUTPUT_DIR, rules_name=RULES_NAME, source_run=SOURCE_RUN, root=ROOT, history_start=HISTORY_START,
        history_end=HISTORY_END, correction_name=CORRECTION_NAME,
        settings={
            "centre_variables": CENTRE_VARIABLES,
            "width_variables": WIDTH_VARIABLES,
            "training_sample": TRAINING_SAMPLE,
            "refit": REFIT,
            "first_fit_date": FIRST_FIT_DATE,
            "warm_up_fits": WARM_UP_FITS,
            "min_training_rows": MIN_TRAINING_ROWS,
            "vol_reference_distance": VOL_REFERENCE_DISTANCE,
            "move_sessions": MOVE_SESSIONS,
            "sessions_per_year": SESSIONS_PER_YEAR,
        },
        blocks=BLOCKS, compare_with=COMPARE_WITH, figures=FIGURES)
