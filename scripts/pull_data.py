"""Pull option and index data from ThetaData into data/.

Set what you want below and run this file. Anything already stored is skipped.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from datapull import run, show_inventory  # noqa: E402

# which days
# MODE "current": the latest completed session
# MODE "history": every session from START to END
# MODE "update": every session from START to the latest completed session; END is ignored
MODE = "history"
START = "2022-01-03"           # history and update
END = "2026-11-27"

# shared ranges
OPTION_ROOTS = ["SPXW"]   # SPXW settles PM, SPX settles AM
INDEX_SYMBOLS = ["SPX", "VIX"]
MAX_DTE = 730                    # calendar days; changing it means new pull names

# what to pull: one entry per folder
PULLS = [
    # at-time quotes come back with every listed expiry; max_dte is enforced after the call
    {"on": False, "name": "quote", "method": "option_at_time_quote", "symbols": OPTION_ROOTS,
     "args": {"expiration": "*", "time_of_day": "close", "max_dte": MAX_DTE}},
    {"on": False, "name": "greeks_eod", "method": "option_history_greeks_eod", "symbols": OPTION_ROOTS,
     "args": {"expiration": "*", "max_dte": MAX_DTE}},
    # reported about 06:30 ET; reflects the previous session
    {"on": False, "name": "open_interest", "method": "option_history_open_interest", "symbols": OPTION_ROOTS,
     "args": {"expiration": "*", "max_dte": MAX_DTE}},
    {"on": True, "name": "eod", "method": "index_history_eod", "symbols": INDEX_SYMBOLS, "args": {}},
    # intraday bars for the intraday variance profile
    {"on": False, "name": "bars_5m", "method": "index_history_ohlc", "symbols": ["SPX"],
     "args": {"interval": "5m", "start_time": "open", "end_time": "close"}},
]

# behaviour
OVERWRITE = False                # True: pull again even if the file exists
RETRY_EMPTY = False              # True: retry past sessions that came back empty
WORKERS = 4                      # tasks pulled at once; 1 runs them one by one
DATA_DIR = REPO / "data"

if __name__ == "__main__":
    run(mode=MODE, start=START, end=END, pulls=PULLS, data_dir=DATA_DIR,
        overwrite=OVERWRITE, retry_empty=RETRY_EMPTY, workers=WORKERS)
    show_inventory(DATA_DIR)
