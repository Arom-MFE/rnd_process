"""Forward and discount factor of one expiry from put-call parity, with no rate or dividend data."""
import numpy as np

OK = "ok"
TOO_FEW_PAIRS = "too few put-call pairs"
DISCOUNT_NOT_POSITIVE = "discount not positive"


def put_call_pairs(chain):
    """Strikes where the call and the put are both ok, sorted by strike, with both bids and asks."""
    ok = chain[chain["status"] == OK]
    calls = ok[ok["right"] == "CALL"].set_index("strike")[["bid", "ask"]].add_prefix("call_")
    puts = ok[ok["right"] == "PUT"].set_index("strike")[["bid", "ask"]].add_prefix("put_")
    return calls.join(puts, how="inner").sort_index().reset_index()


def forward_and_discount(strike, call_bid, call_ask, put_bid, put_ask, forward_pairs):
    """Returns (forward, discount, parity_rmse in index points, status) for one expiry."""
    strike = np.asarray(strike, dtype=float)
    if len(strike) < forward_pairs:
        return np.nan, np.nan, np.nan, TOO_FEW_PAIRS
    call_bid, call_ask = np.asarray(call_bid, dtype=float), np.asarray(call_ask, dtype=float)
    put_bid, put_ask = np.asarray(put_bid, dtype=float), np.asarray(put_ask, dtype=float)
    gap = (call_bid + call_ask) / 2 - (put_bid + put_ask) / 2
    spread = (call_ask - call_bid) + (put_ask - put_bid)
    # put-call parity: gap = D*F - D*K, weighted least squares with weights 1/spread^2
    design = np.column_stack([np.ones_like(strike), strike]) / spread[:, None]
    (intercept, slope), *_ = np.linalg.lstsq(design, gap / spread, rcond=None)
    discount = -slope
    parity_rmse = np.sqrt(np.mean((gap - (intercept + slope * strike)) ** 2))
    if discount <= 0:
        return np.nan, discount, parity_rmse, DISCOUNT_NOT_POSITIVE
    # the pairs nearest the money carry the least spread noise in K + gap/D
    nearest = np.argsort(np.abs(gap), kind="stable")[:forward_pairs]
    forward = np.median(strike[nearest] + gap[nearest] / discount)
    return forward, discount, parity_rmse, OK
