"""Raw SVI total-variance curve: w(k) with its derivatives, and a fit to one expiry's points."""
import itertools

import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize

from rnd import black, density

PARAM_NAMES = ("a", "b", "rho", "m", "s")

SLOPE_CAP = 2.0 - 1e-4
SLOPE_FLOOR = 1e-6
W_MIN_FLOOR = 1e-8
S_BOUNDS = (1e-3, 3.0)
M_MARGIN = 1.0
# k from -3 to 3, dense near the money
PENALTY_GRID = np.sinh(np.linspace(-np.arcsinh(30), np.arcsinh(30), 601)) / 10
PENALTY_STEPS = (1e-4, 1e-2, 1.0)
SOLVER_TOLERANCE = 1e-10
SOLVER_MAX_EVALUATIONS = 5000
NELDER_MEAD_OPTIONS = {"xatol": 1e-8, "fatol": 1e-16, "maxiter": 4000}
OBJECTIVES = ("vol", "price")
# before each solve: x = clip(x, low * (1 + CLIP_LOW_SCALE) + CLIP_LOW_SHIFT, high - CLIP_HIGH_SHIFT)
CLIP_LOW_SCALE = 1e-6
CLIP_LOW_SHIFT = 1e-12
CLIP_HIGH_SHIFT = 1e-9


def total_variance(params, k):
    """Raw SVI w(k), w'(k) and w''(k) (Gatheral and Jacquier 2014, eq. 3.1); params in PARAM_NAMES order."""
    a, b, rho, m, s = params
    shifted = np.asarray(k, dtype=float) - m
    r = np.sqrt(shifted**2 + s**2)
    w = a + b * (rho * shifted + r)
    w1 = b * (rho + shifted / r)
    w2 = b * s**2 / r**3
    return w, w1, w2


def _start_weights(w_mid, objective):
    """Weights of the start-value search: 1/w_mid for vol, ones for price, divided by their mean."""
    weights = 1 / w_mid if objective == "vol" else np.ones_like(w_mid)
    return weights / weights.mean()


def _linear_layer(k, w_mid, weights, m, s):
    """Best (a, u, v) for fixed (m, s) and its weighted squared error (Zeliade two-layer)."""
    y = (k - m) / s
    z = np.sqrt(y**2 + 1)
    # w = a + u*(z + y)/2 + v*(z - y)/2 is linear in (a, u, v), u and v being s times the wing slopes
    design = np.column_stack([np.ones_like(k), (z + y) / 2, (z - y) / 2])
    root_weights = np.sqrt(weights)
    scaled_design = design * root_weights[:, None]
    scaled_target = w_mid * root_weights
    coefficients, *_ = np.linalg.lstsq(scaled_design, scaled_target, rcond=None)
    slope_limit = SLOPE_CAP * s
    _, u, v = coefficients
    if not (0 <= u <= slope_limit and 0 <= v <= slope_limit):
        bounds = ([-np.inf, 0.0, 0.0], [np.inf, slope_limit, slope_limit])
        coefficients = lsq_linear(scaled_design, scaled_target, bounds=bounds, method="bvls").x
    loss = np.sum(weights * (design @ coefficients - w_mid) ** 2)
    return coefficients, loss


def _start_values(k, w_mid, weights):
    """Raw SVI (a, b, rho, m, s) from a Nelder-Mead search over (m, log s), best of six starts."""
    k_min, k_max = k.min(), k.max()
    span = k_max - k_min
    bounds = [(k_min, k_max), (np.log(S_BOUNDS[0]), np.log(S_BOUNDS[1]))]
    low, high = np.array(bounds).T

    def loss(x):
        return _linear_layer(k, w_mid, weights, x[0], np.exp(x[1]))[1]

    best = None
    for m0, s0 in itertools.product((k_min + 0.5 * span, 0.0, k_max - 0.1 * span), (0.05 * span, 0.3 * span)):
        # Nelder-Mead clips a start into its bounds anyway; doing it here avoids its warning
        x0 = np.clip([m0, np.log(s0)], low, high)
        result = minimize(loss, x0, method="Nelder-Mead", bounds=bounds, options=NELDER_MEAD_OPTIONS)
        if best is None or result.fun < best.fun:
            best = result
    m, s = best.x[0], np.exp(best.x[1])
    (a, u, v), _ = _linear_layer(k, w_mid, weights, m, s)
    b = (u + v) / (2 * s)
    rho = (u - v) / (u + v) if u + v != 0 else 0.0
    return a, b, rho, m, s


def _to_x(a, b, rho, m, s):
    """Raw SVI as the fit variables (w_min, right slope, left slope, m, log s)."""
    w_min = a + b * s * np.sqrt(max(1 - rho**2, 0.0))
    return np.array([w_min, b * (1 + rho), b * (1 - rho), m, np.log(s)])


def _to_params(x):
    """Fit variables (w_min, right slope, left slope, m, log s) as raw SVI in PARAM_NAMES order."""
    w_min, right, left, m, log_s = x
    s = np.exp(log_s)
    b = (right + left) / 2
    rho = (right - left) / (right + left)
    a = w_min - s * np.sqrt(right * left)
    return np.array([a, b, rho, m, s])


def _bounds(k_min, k_max):
    """Lower and upper bounds of the fit variables."""
    low = np.array([W_MIN_FLOOR, SLOPE_FLOOR, SLOPE_FLOOR, k_min - M_MARGIN, np.log(S_BOUNDS[0])])
    high = np.array([np.inf, SLOPE_CAP, SLOPE_CAP, k_max + M_MARGIN, np.log(S_BOUNDS[1])])
    return low, high


def _residuals(x, k, w_mid, objective, penalty, price, is_call):
    """Data misfit of each point, then the butterfly penalty on PENALTY_GRID."""
    params = _to_params(x)
    w, _, _ = total_variance(params, k)
    if objective == "vol":
        data = (np.sqrt(w) - np.sqrt(w_mid)) / np.sqrt(np.mean(w_mid)) / np.sqrt(len(k))
    else:
        model_price = black.normalized_price(k, w, is_call)
        data = (model_price - price) / np.sqrt(np.mean(price**2)) / np.sqrt(len(k))
    grid_w, grid_w1, grid_w2 = total_variance(params, PENALTY_GRID)
    butterfly = density.g(PENALTY_GRID, grid_w, grid_w1, grid_w2)
    # only negative g is penalized: that is where the density would be negative
    return np.concatenate([data, np.sqrt(penalty / len(PENALTY_GRID)) * np.minimum(butterfly, 0)])


def fit(k, w_mid, objective, butterfly_penalty, price, is_call):
    """Raw SVI fit to one expiry's points; returns (params in PARAM_NAMES order, converged)."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    k, w_mid, price = (np.asarray(values, dtype=float) for values in (k, w_mid, price))
    is_call = np.asarray(is_call, dtype=bool)
    x = _to_x(*_start_values(k, w_mid, _start_weights(w_mid, objective)))
    low, high = _bounds(k.min(), k.max())
    # the penalty grows in steps so the early solves settle the data fit first
    for step in PENALTY_STEPS:
        x = np.clip(x, low * (1 + CLIP_LOW_SCALE) + CLIP_LOW_SHIFT, high - CLIP_HIGH_SHIFT)
        result = least_squares(
            _residuals, x, bounds=(low, high), x_scale="jac",
            xtol=SOLVER_TOLERANCE, ftol=SOLVER_TOLERANCE, gtol=SOLVER_TOLERANCE, max_nfev=SOLVER_MAX_EVALUATIONS,
            args=(k, w_mid, objective, butterfly_penalty * step, price, is_call),
        )
        x = result.x
    return _to_params(x), bool(result.status > 0)
