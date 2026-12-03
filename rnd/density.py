"""Risk-neutral density and distribution in closed form from a total-variance curve w(k)."""
import numpy as np
from scipy.special import ndtr


def g(k, w, w1, w2):
    """Butterfly function (Gatheral and Jacquier 2014, eq. 2.1); the density is non-negative where g >= 0."""
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 1 / 4) + w2 / 2


def _curve_at(strike, forward, curve, params):
    """k, w, w', w'' and d2 at each strike."""
    k = np.log(np.asarray(strike, dtype=float) / forward)
    w, w1, w2 = curve.total_variance(params, k)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    return k, w, w1, w2, d2


def pdf(strike, forward, curve, params):
    """Risk-neutral density per index point at strike."""
    k, w, w1, w2, d2 = _curve_at(strike, forward, curve, params)
    # q(K) = g(k) / (K sqrt(2 pi w)) exp(-d2^2/2)
    return g(k, w, w1, w2) / (np.asarray(strike, dtype=float) * np.sqrt(2 * np.pi * w)) * np.exp(-(d2**2) / 2)


def cdf(strike, forward, curve, params):
    """Risk-neutral probability of ending at or below strike."""
    k, w, w1, w2, d2 = _curve_at(strike, forward, curve, params)
    phi_d2 = np.exp(-(d2**2) / 2) / np.sqrt(2 * np.pi)
    # Q(K) = N(-d2) + phi(d2) w'(k) / (2 sqrt(w))
    return ndtr(-d2) + phi_d2 * w1 / (2 * np.sqrt(w))
