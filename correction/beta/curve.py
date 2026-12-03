"""The two-number beta curve on (0, 1): log density, density, distribution, log likelihood and mean."""
import math

import numpy as np
from scipy.special import betainc, betaln, xlog1py, xlogy

PARAM_NAMES = ("shape_low", "shape_high")


def _shapes(params) -> tuple:
    """(shape_low, shape_high) from params in PARAM_NAMES order; raise unless both are finite and above 0."""
    values = np.asarray(params, dtype=float)
    if values.shape != (len(PARAM_NAMES),):
        raise ValueError(f"params must hold {len(PARAM_NAMES)} numbers in the order {PARAM_NAMES}, got {params!r}")
    shape_low, shape_high = (float(value) for value in values)
    if not all(math.isfinite(value) and value > 0 for value in (shape_low, shape_high)):
        raise ValueError(f"{PARAM_NAMES} must both be finite and above 0, got {params!r}")
    return shape_low, shape_high


def _positions(u) -> np.ndarray:
    """u as a float array; raise unless every value lies in [0, 1]."""
    values = np.asarray(u, dtype=float)
    outside = ~((values >= 0) & (values <= 1))
    if outside.any():
        raise ValueError(f"{int(outside.sum())} positions are missing or lie outside [0, 1]")
    return values


def log_density(u, params):
    """Log of the beta density at u: (a - 1) ln(u) + (b - 1) ln(1 - u) - ln B(a, b)."""
    shape_low, shape_high = _shapes(params)
    u = _positions(u)
    return xlogy(shape_low - 1, u) + xlog1py(shape_high - 1, -u) - betaln(shape_low, shape_high)


def density(u, params):
    """Beta density at u."""
    return np.exp(log_density(u, params))


def distribution(u, params):
    """Chance of a position at or below u: the regularized incomplete beta function I_u(a, b)."""
    shape_low, shape_high = _shapes(params)
    return betainc(shape_low, shape_high, _positions(u))


def log_likelihood(positions, params) -> float:
    """Sum of the log density over positions."""
    return float(np.sum(log_density(positions, params)))


def mean(params) -> float:
    """Mean position of the curve: shape_low / (shape_low + shape_high)."""
    shape_low, shape_high = _shapes(params)
    return shape_low / (shape_low + shape_high)
