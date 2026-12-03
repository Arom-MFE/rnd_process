"""Load one session of stored option quotes and mark each quote usable or not."""
import numpy as np

from datapull import storage, trading_calendar

QUOTE_COLUMNS = ["root", "settle", "asof_date", "asof_time_et", "expiration", "strike", "right", "timestamp", "bid", "ask"]
RIGHTS = ("CALL", "PUT")
OK = "ok"
NO_QUOTE = "no quote"
BID_BELOW_MINIMUM = "bid below minimum"
ASK_NOT_ABOVE_BID = "ask not above bid"
STALE = "stale"
CONTRACT_KEY = ["expiration", "strike", "right"]


def snapshot_time(quotes):
    """The file's asof_date and asof_time_et as one timezone-aware Eastern datetime."""
    dates = quotes["asof_date"].unique()
    times = quotes["asof_time_et"].unique()
    if len(dates) != 1 or len(times) != 1:
        raise ValueError(f"quotes must hold one asof_date and one asof_time_et, got {list(dates)} and {list(times)}")
    return trading_calendar.asof_timestamp(dates[0], times[0])


def _check_inputs(quotes, root, session_date) -> None:
    """Raise on values that would otherwise slip through marking as ok."""
    # a missing bid or ask is marked "no quote" by mark instead
    missing = [column for column in ("timestamp", "strike") if quotes[column].isna().any()]
    if missing:
        raise ValueError(f"{root} {session_date} quotes have missing values in {missing}")
    unknown_rights = sorted(set(quotes["right"]) - set(RIGHTS))
    if unknown_rights:
        raise ValueError(f"{root} {session_date} quotes have rights {unknown_rights}; expected {RIGHTS}")


def _no_quote(quotes):
    """True where the bid or the ask is missing."""
    return quotes["bid"].isna() | quotes["ask"].isna()


def load_session(data_dir, root, session_date):
    """One session's quotes for root, with quote_age_seconds against the snapshot time."""
    quotes = storage.load(data_dir, "options", root, "quote", session_date, session_date, columns=QUOTE_COLUMNS)
    if quotes.empty:
        raise ValueError(f"no quote file stored for {root} on {session_date}")
    _check_inputs(quotes, root, session_date)
    no_quote_count = int(_no_quote(quotes).sum())
    if no_quote_count:
        # these rows stay in the session and are never used
        print(f'{root} {session_date}: {no_quote_count} of {len(quotes)} quotes have no bid or ask, marked "{NO_QUOTE}"')
    asof = snapshot_time(quotes)
    quotes["quote_age_seconds"] = (asof - quotes["timestamp"]).dt.total_seconds()
    return quotes


def mark(quotes, min_bid, max_quote_age_seconds):
    """Add a status per quote, first match wins; sorted by expiration, strike, right."""
    status = np.select(
        [
            _no_quote(quotes),
            quotes["bid"] < min_bid,
            quotes["ask"] <= quotes["bid"],
            quotes["quote_age_seconds"] > max_quote_age_seconds,
        ],
        [NO_QUOTE, BID_BELOW_MINIMUM, ASK_NOT_ABOVE_BID, STALE],
        default=OK,
    )
    marked = quotes.assign(status=status).sort_values(CONTRACT_KEY, kind="stable", ignore_index=True)
    duplicated = marked.duplicated(CONTRACT_KEY, keep=False)
    if duplicated.any():
        listed = marked.loc[duplicated, CONTRACT_KEY].drop_duplicates().head(10).to_dict("records")
        raise ValueError(f"{duplicated.sum()} quotes share an (expiration, strike, right), first ones: {listed}")
    return marked
