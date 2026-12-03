"""Black prices normalized by D*F, and total variance implied by such a price."""
import numpy as np
from scipy.special import ndtr

BISECTION_STEPS = 80
# bracket for sqrt(w)
ROOT_W_LOW = 1e-8
ROOT_W_HIGH = 5.0


def normalized_price(k, w, is_call):
    """Black price divided by D*F at log-moneyness k = ln(K/F) and total variance w."""
    root_w = np.sqrt(w)
    d1 = -k / root_w + root_w / 2
    d2 = d1 - root_w
    call = ndtr(d1) - np.exp(k) * ndtr(d2)
    put = np.exp(k) * ndtr(-d2) - ndtr(-d1)
    return np.where(is_call, call, put)


def implied_total_variance(price, k, is_call):
    """Total variance w whose normalized Black price equals price; NaN where no w in the bracket fits."""
    price, k, is_call = np.broadcast_arrays(np.asarray(price, dtype=float), np.asarray(k, dtype=float), is_call)
    low = np.full(price.shape, ROOT_W_LOW)
    high = np.full(price.shape, ROOT_W_HIGH)
    ceiling = np.where(is_call, 1.0, np.exp(k))
    price_low = normalized_price(k, low**2, is_call)
    price_high = normalized_price(k, high**2, is_call)
    solvable = (price > price_low) & (price < np.minimum(ceiling, price_high))
    # the price rises with sqrt(w), so each step keeps the half that brackets it
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        above = normalized_price(k, middle**2, is_call) > price
        high = np.where(above, middle, high)
        low = np.where(above, low, middle)
    root_w = (low + high) / 2
    return np.where(solvable, root_w**2, np.nan)
