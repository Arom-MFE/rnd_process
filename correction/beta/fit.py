"""Maximum likelihood fit of the beta curve to positions in (0, 1); ok only where both first-order conditions hold."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, polygamma, psi

from correction.beta import curve
from rnd.pipeline import FIT_NOT_CONVERGED, OK

# largest miss of either first-order condition that still counts as converged
CONDITION_TOLERANCE = 1e-8
SOLVER_GRADIENT_TOLERANCE = 1e-12
MAX_ITERATIONS = 200
NEWTON_MAX_STEPS = 20
MIN_POSITIONS = 2


def _check_positions(positions) -> np.ndarray:
    """positions as a float array; raise unless there are at least MIN_POSITIONS, all finite and inside (0, 1)."""
    values = np.asarray(positions, dtype=float).ravel()
    if values.size < MIN_POSITIONS:
        raise ValueError(f"a fit needs at least {MIN_POSITIONS} positions, got {values.size}")
    outside = ~((values > 0) & (values < 1))
    if outside.any():
        raise ValueError(f"{int(outside.sum())} positions are missing or lie outside the open interval (0, 1)")
    return values


def start_values(positions) -> np.ndarray:
    """Moment start (shape_low, shape_high) = (m kappa, (1 - m) kappa), kappa = m (1 - m) / v - 1; (1, 1) if unusable."""
    values = _check_positions(positions)
    m, v = values.mean(), values.var()
    if v == 0:
        return np.array([1.0, 1.0])
    kappa = m * (1 - m) / v - 1
    if not np.isfinite(kappa) or kappa <= 0:
        return np.array([1.0, 1.0])
    return np.array([m * kappa, (1 - m) * kappa])


def _misses(shapes, mean_log: float, mean_log_rest: float) -> np.ndarray:
    """The two first-order conditions: psi(a) - psi(a + b) - A and psi(b) - psi(a + b) - C."""
    shape_low, shape_high = shapes
    both = psi(shape_low + shape_high)
    return np.array([psi(shape_low) - both - mean_log, psi(shape_high) - both - mean_log_rest])


def _largest_miss(shapes, mean_log: float, mean_log_rest: float) -> float:
    """Larger absolute value of the two first-order conditions; NaN when either is not finite."""
    misses = np.abs(_misses(shapes, mean_log, mean_log_rest))
    return float(misses.max()) if np.isfinite(misses).all() else np.nan


def _negative_mean_log_likelihood(x, mean_log: float, mean_log_rest: float) -> tuple:
    """Minus the mean log likelihood at x = (ln shape_low, ln shape_high), with its gradient in x."""
    shape_low, shape_high = np.exp(x)
    value = (shape_low - 1) * mean_log + (shape_high - 1) * mean_log_rest - betaln(shape_low, shape_high)
    # gradient of the mean log likelihood in ln shape is shape times (A or C minus the psi terms)
    gradient = -np.array([shape_low, shape_high]) * _misses((shape_low, shape_high), mean_log, mean_log_rest)
    return -value, -gradient


def _solve(start, mean_log: float, mean_log_rest: float) -> np.ndarray:
    """(shape_low, shape_high) from BFGS on the mean log likelihood in log shapes, started at start."""
    result = minimize(
        _negative_mean_log_likelihood, np.log(start), args=(mean_log, mean_log_rest), method="BFGS", jac=True,
        options={"gtol": SOLVER_GRADIENT_TOLERANCE, "maxiter": MAX_ITERATIONS},
    )
    return np.exp(result.x)


def _finish(shapes, mean_log: float, mean_log_rest: float) -> np.ndarray:
    """Newton steps on the two conditions; a step is kept only if both shapes stay above 0 and the larger miss falls."""
    shapes = np.asarray(shapes, dtype=float)
    miss = _largest_miss(shapes, mean_log, mean_log_rest)
    for _ in range(NEWTON_MAX_STEPS):
        if not np.isfinite(miss):
            break
        both = polygamma(1, shapes.sum())
        # derivatives of the two conditions in (shape_low, shape_high), from the trigamma function
        slopes = np.array([[polygamma(1, shapes[0]) - both, -both], [-both, polygamma(1, shapes[1]) - both]])
        step = np.linalg.solve(slopes, -_misses(shapes, mean_log, mean_log_rest))
        candidate = shapes + step
        if not (candidate > 0).all():
            break
        candidate_miss = _largest_miss(candidate, mean_log, mean_log_rest)
        if not candidate_miss < miss:
            break
        shapes, miss = candidate, candidate_miss
    return shapes


def fit(positions) -> tuple:
    """(params in PARAM_NAMES order, total log likelihood, status); log likelihood is NaN unless the status is ok."""
    values = _check_positions(positions)
    mean_log, mean_log_rest = np.log(values).mean(), np.log1p(-values).mean()
    shapes = _finish(_solve(start_values(values), mean_log, mean_log_rest), mean_log, mean_log_rest)
    # the solver's own flag is not used: the status comes from the conditions at the result
    if not _largest_miss(shapes, mean_log, mean_log_rest) <= CONDITION_TOLERANCE:
        return shapes, np.nan, FIT_NOT_CONVERGED
    return shapes, curve.log_likelihood(values, shapes), OK
