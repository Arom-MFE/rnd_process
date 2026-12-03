"""Draw the raw and the corrected density of chosen stored expiries, one figure per (trade date, expiration).

Set what you want below and run this file. It reads the slices of scripts/run_rnd.py and the curves and rows of
scripts/run_correction.py, changes nothing stored, and writes each figure as
outputs/evaluation/<RULES_NAME>/<SOURCE_RUN>_<CORRECTION_NAME>/figures/<ROOT>/<trade date>/<expiration>.png.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from correction.figures import draw  # noqa: E402

# which correction
RULES_NAME = "rules_v1"
SOURCE_RUN = "svi_v2"                  # density run the correction starts from
CORRECTION_NAME = "beta_v1"
ROOT = "SPXW"

# expiries to draw, as (trade date, expiration)
EXPIRIES = [
    ("2026-11-25", "2026-11-27"),      # latest strict row at distance 1
    ("2026-11-19", "2026-11-27"),      # latest strict row at distance 5
    ("2026-10-28", "2026-11-27"),      # latest strict row at distance 21
    ("2026-08-24", "2026-11-20"),      # latest strict row at distance 63
    ("2026-11-27", "2026-12-29"),      # last stored trade date, distance 21; not closed yet
]

# behaviour
OUTPUT_DIR = REPO / "outputs"

if __name__ == "__main__":
    draw(output_dir=OUTPUT_DIR, rules_name=RULES_NAME, source_run=SOURCE_RUN, correction_name=CORRECTION_NAME,
         root=ROOT, expiries=EXPIRIES)
