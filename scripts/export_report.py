"""Export the figures and tables of the written report from the stored results.

Set what you want below and run this file. It reads the stored densities, rows, block results, curves and fits,
changes nothing stored, and writes the figures to outputs/report/figures/ and the tables to outputs/report/tables/,
replacing the files of an earlier run.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from correction import compare  # noqa: E402
from exhibits import figures, tables  # noqa: E402

# which results
RULES_NAME = "rules_v1"
SOURCE_RUN = "svi_v2"                  # density run
ROOT = "SPXW"
SAMPLE = "strict"

# windows of trade dates, both stored blocks
RAW_WINDOW = ("2017-05-01", "2026-11-27")        # accuracy of the raw density
COMPARE_WINDOW = ("2022-01-03", "2026-11-27")    # every correction and every comparison

# distances, in trading days
CORE_DISTANCES = [1, 5, 10, 21, 42, 63, 126]
SHORT_DISTANCES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
LAST_DISTANCE = 126                    # last distance of every curve
SCORE_LAST_DISTANCE = 124              # last distance of the scoreboard

# the example expiry; the run stops if it is not the stored one
EXAMPLE_TRADE_DATE = "2026-10-28"
EXAMPLE_DISTANCE = 21
EXAMPLE_EXPIRATION = "2026-11-27"

# the raw density and the corrections, with their display names
RAW_NAME = "Raw density"
CORRECTIONS = {"beta_v1": "Beta curve", "calendar_v1": "Calendar regression", "state_v1": "State regression"}
FIT_DATE = "latest"                    # fit date of the fits table: "latest" or "YYYY-MM-DD"

# behavior
OUTPUT_DIR = REPO / "outputs"

if __name__ == "__main__":
    raw_full = compare.raw_source(OUTPUT_DIR, RULES_NAME, SOURCE_RUN, RAW_WINDOW, RAW_NAME)
    sources = compare.sources(OUTPUT_DIR, RULES_NAME, SOURCE_RUN, COMPARE_WINDOW, RAW_NAME, CORRECTIONS)
    case = tables.example_case(OUTPUT_DIR, RULES_NAME, SOURCE_RUN, ROOT, sources, SAMPLE, EXAMPLE_DISTANCE,
                               EXAMPLE_TRADE_DATE, EXAMPLE_EXPIRATION)
    figures.write_all(output_dir=OUTPUT_DIR, source_run=SOURCE_RUN, root=ROOT, raw_full=raw_full, sources=sources,
                      case=case, sample=SAMPLE, core_distances=CORE_DISTANCES, last_distance=LAST_DISTANCE)
    tables.write_all(output_dir=OUTPUT_DIR, rules_name=RULES_NAME, source_run=SOURCE_RUN, root=ROOT,
                     raw_full=raw_full, sources=sources, case=case, sample=SAMPLE, core_distances=CORE_DISTANCES,
                     short_distances=SHORT_DISTANCES, score_last_distance=SCORE_LAST_DISTANCE, fit_date=FIT_DATE)
