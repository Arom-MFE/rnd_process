"""Where an outcome falls inside a density: probability at or below a strike, log density there, and its normal score."""
import numbers

import numpy as np
from scipy.special import ndtr, ndtri

from rnd import density


def atm_total_variance(curve, params):
    """Total variance w at k = 0 for each column of params, shape (parameters, n) in curve.PARAM_NAMES order."""
    return curve.total_variance(params, 0.0)[0]


def fitted(strike, forward, curve, params):
    """(probability at or below strike, log density per index point) of the fitted curve; params shape (parameters, n)."""
    probability = density.cdf(strike, forward, curve, params)
    pdf = np.asarray(density.pdf(strike, forward, curve, params), dtype=float)
    positive = pdf > 0
    # the log is taken only where the density is positive; elsewhere it stays missing
    log_density = np.full(pdf.shape, np.nan)
    log_density[positive] = np.log(pdf[positive])
    return probability, log_density


def lognormal(strike, forward, total_variance):
    """(probability at or below strike, log density per index point) of a lognormal with mean forward and total variance w0."""
    strike, forward, total_variance = (np.asarray(values, dtype=float) for values in (strike, forward, total_variance))
    bad = ~(np.isfinite(total_variance) & (total_variance > 0))
    if bad.any():
        raise ValueError(f"total variance must be finite and above 0; {int(bad.sum())} value(s) are not")
    y = (np.log(strike / forward) + total_variance / 2) / np.sqrt(total_variance)
    log_density = -np.log(strike * np.sqrt(2 * np.pi * total_variance)) - y**2 / 2
    return ndtr(y), log_density


def normal_score(probability, clip):
    """Inverse standard normal of probability clipped to [clip, 1 - clip]; clip lies strictly between 0 and 0.5."""
    if isinstance(clip, bool) or not isinstance(clip, numbers.Real) or not 0 < clip < 0.5:
        raise ValueError(f"clip must be a number strictly between 0 and 0.5, got {clip!r}")
    return ndtri(np.clip(np.asarray(probability, dtype=float), clip, 1 - clip))
