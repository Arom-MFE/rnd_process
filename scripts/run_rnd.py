"""Fit risk-neutral densities from the stored option quotes into outputs/rnd/.

Set what you want below and run this file. Sessions already stored under RUN_NAME are skipped.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rnd.run import run  # noqa: E402

# what to run
RUN_NAME = "svi_v2"
ROOTS = ["SPXW"]
START = "2017-05-01"
END = "2026-11-27"
EXPIRATIONS = "*"                # or a list of "YYYY-MM-DD"; a list is a trial and never writes the store
FIGURES = False

# method settings, saved with the run; changing one means a new RUN_NAME
MIN_BID = 0.05                   # index points
MAX_QUOTE_AGE_SECONDS = 300
FORWARD_PAIRS = 10               # put-call pairs nearest the money that set the forward
MIN_POINTS_PER_SIDE = 5
SMILE = "svi"
FIT_OBJECTIVE = "vol"            # "price" exists but does not converge on many expiries yet
BUTTERFLY_PENALTY = 1e6

# behaviour
OVERWRITE = False
DATA_DIR = REPO / "data"
OUTPUT_DIR = REPO / "outputs"

if __name__ == "__main__":
    run(data_dir=DATA_DIR, output_dir=OUTPUT_DIR, run_name=RUN_NAME, roots=ROOTS, start=START, end=END,
        settings={
            "min_bid": MIN_BID, "max_quote_age_seconds": MAX_QUOTE_AGE_SECONDS, "forward_pairs": FORWARD_PAIRS,
            "min_points_per_side": MIN_POINTS_PER_SIDE, "smile": SMILE, "fit_objective": FIT_OBJECTIVE,
            "butterfly_penalty": BUTTERFLY_PENALTY,
        },
        expirations=EXPIRATIONS, figures=FIGURES, overwrite=OVERWRITE)
