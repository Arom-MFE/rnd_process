"""The normal curve on (0, 1): a raw position u is moved to ndtr((z - shift) / stretch), z = ndtri(u)."""
import numpy as np
from scipy.special import ndtr, ndtri

PARAM_NAMES = ("shift", "stretch")


def _parameters(params) -> tuple:
    """(shift, stretch) as float arrays from params in PARAM_NAMES order; raise on a missing value or a bad stretch."""
    if len(params) != len(PARAM_NAMES):
        raise ValueError(f"params must hold {len(PARAM_NAMES)} values in the order {PARAM_NAMES}, got {params!r}")
    shift, stretch = (np.asarray(value, dtype=float) for value in params)
    if not np.isfinite(shift).all():
        raise ValueError(f"shift is missing or not finite on {int((~np.isfinite(shift)).sum())} value(s)")
    bad = ~(np.isfinite(stretch) & (stretch > 0))
    if bad.any():
        raise ValueError(f"stretch must be finite and above 0; {int(bad.sum())} value(s) are not")
    return shift, stretch


def _positions(u, open_interval: bool) -> np.ndarray:
    """u as a float array; raise unless every value lies in [0, 1], or in (0, 1) when open_interval is True."""
    values = np.asarray(u, dtype=float)
    inside = (values > 0) & (values < 1) if open_interval else (values >= 0) & (values <= 1)
    if not inside.all():
        span = "(0, 1)" if open_interval else "[0, 1]"
        raise ValueError(f"{int((~inside).sum())} positions are missing or lie outside {span}")
    return values


def log_density(u, params):
    """Log of the curve's density at u: -ln(stretch) - (z - shift)^2 / (2 stretch^2) + z^2 / 2."""
    shift, stretch = _parameters(params)
    z = ndtri(_positions(u, open_interval=True))
    return -np.log(stretch) - (z - shift) ** 2 / (2 * stretch**2) + z**2 / 2


def density(u, params):
    """The curve's density at u."""
    return np.exp(log_density(u, params))


def distribution(u, params):
    """Chance of a corrected position at or below the one of u: ndtr((z - shift) / stretch)."""
    shift, stretch = _parameters(params)
    return ndtr((ndtri(_positions(u, open_interval=False)) - shift) / stretch)


def mean(params):
    """Mean position under the curve: ndtr(shift / sqrt(1 + stretch^2))."""
    shift, stretch = _parameters(params)
    return ndtr(shift / np.sqrt(1 + stretch**2))
