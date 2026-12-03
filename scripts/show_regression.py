"""Print the regression tables of one fit of a state correction: from the stored fits, or a trial fit with other lists.

Set what you want below and run this file. It reads the fits, the state and the settings of
scripts/run_state_correction.py and writes nothing; a trial refits in memory as of FIT_DATE.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from correction.report import show  # noqa: E402

# which correction
RULES_NAME = "rules_v1"
SOURCE_RUN = "svi_v2"
ROOT = "SPXW"
CORRECTION_NAME = "state_v1"

# what to show
FIT_DATE = "latest"                    # "latest" or "YYYY-MM-DD"
STEPS = ["centre", "width"]
CONFIDENCE_LEVEL = 0.95

# trial: refit in memory as of FIT_DATE with these lists; read only when TRIAL is True
TRIAL = False
CENTRE_VARIABLES = ["skew", "vol", "move"]
WIDTH_VARIABLES = ["log_distance", "closed", "vol", "move"]

# behaviour
OUTPUT_DIR = REPO / "outputs"

if __name__ == "__main__":
    print(show(output_dir=OUTPUT_DIR, rules_name=RULES_NAME, source_run=SOURCE_RUN, root=ROOT,
               correction_name=CORRECTION_NAME, fit_date=FIT_DATE, steps=STEPS, confidence_level=CONFIDENCE_LEVEL,
               trial=TRIAL, centre_variables=CENTRE_VARIABLES, width_variables=WIDTH_VARIABLES))
