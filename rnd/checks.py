"""Error and validity checks of one fitted expiry, and the calendar check between neighbouring expiries."""
import numpy as np

from rnd import black, density

CHECK_K_LOW = -6.0
CHECK_K_HIGH = 4.0
CHECK_POINTS = 200001
CALENDAR_POINTS = 201
VALID_G_MIN = -1e-4
VALID_MASS_TOLERANCE = 1e-4
VALID_MEAN_TOLERANCE = 1e-4
QUANTILE_LEVELS = {"q01": 0.01, "q05": 0.05, "q50": 0.50, "q95": 0.95, "q99": 0.99}
PERCENT = 100


def _fit_errors(w_fit, w_bid, w_mid, w_ask, tau_years):
    """Vol errors of the fit against the mids in percent, and the share of fits inside bid to ask."""
    vol_error_pct = (np.sqrt(w_fit / tau_years) - np.sqrt(w_mid / tau_years)) * PERCENT
    return {
        "rms_vol_error_pct": np.sqrt(np.mean(vol_error_pct**2)),
        "max_vol_error_pct": np.max(np.abs(vol_error_pct)),
        "share_inside_spread": np.mean((w_bid <= w_fit) & (w_fit <= w_ask)),
    }


def _variance_gap_pct(strike, is_call, mid, w_fit, forward, discount):
    """Log-contract variance over the used strikes from fitted prices against quote mids, in percent."""
    order = np.argsort(strike, kind="stable")
    strike, is_call, mid, w_fit = strike[order], is_call[order], mid[order], w_fit[order]
    model_price = black.normalized_price(np.log(strike / forward), w_fit, is_call)
    # log-contract variance = 2 * integral of undiscounted out-of-the-money price / K^2 dK
    fitted = 2 * np.trapezoid(model_price * forward / strike**2, strike)
    quoted = (2 / discount) * np.trapezoid(mid / strike**2, strike)
    return PERCENT * (fitted / quoted - 1)


def _grid_checks(curve, params, forward):
    """g_min, mass, mean over forward and the quantiles as K/F on the check grid, trapezoid in K."""
    k = np.linspace(CHECK_K_LOW, CHECK_K_HIGH, CHECK_POINTS)
    strike = forward * np.exp(k)
    w, w1, w2 = curve.total_variance(params, k)
    pdf = density.pdf(strike, forward, curve, params)
    cdf = density.cdf(strike, forward, curve, params)
    results = {
        "g_min": np.min(density.g(k, w, w1, w2)),
        "mass": np.trapezoid(pdf, strike),
        "mean_over_forward": np.trapezoid(strike * pdf, strike) / forward,
    }
    for name, level in QUANTILE_LEVELS.items():
        index = np.searchsorted(cdf, level)
        if index == len(strike):
            raise ValueError(f"the distribution never reaches {level} on the check grid up to k = {CHECK_K_HIGH}")
        results[name] = strike[index] / forward
    return results


def _svi_shape(curve, params):
    """Lowest total variance and the two wing slopes of a raw SVI curve."""
    named = dict(zip(curve.PARAM_NAMES, params))
    a, b, rho, s = named["a"], named["b"], named["rho"], named["s"]
    return {"w_min": a + b * s * np.sqrt(1 - rho**2), "slope_left": b * (1 - rho), "slope_right": b * (1 + rho)}


def _is_valid(results):
    """True when the density is non-negative, integrates to one and has the forward as its mean, within tolerance."""
    return bool(
        results["g_min"] >= VALID_G_MIN
        and abs(results["mass"] - 1) <= VALID_MASS_TOLERANCE
        and abs(results["mean_over_forward"] - 1) <= VALID_MEAN_TOLERANCE
    )


def slice_checks(curve, params, forward, discount, tau_years, strike, is_call, mid, w_bid, w_mid, w_ask):
    """Checks of one fitted expiry over its used points (arrays, one entry per point); returns a dict."""
    strike, mid, w_bid, w_mid, w_ask = (np.asarray(values, dtype=float) for values in (strike, mid, w_bid, w_mid, w_ask))
    is_call = np.asarray(is_call, dtype=bool)
    w_fit, _, _ = curve.total_variance(params, np.log(strike / forward))
    atm_w, _, _ = curve.total_variance(params, 0.0)
    results = {"atm_vol_pct": np.sqrt(atm_w / tau_years) * PERCENT}
    results.update(_fit_errors(w_fit, w_bid, w_mid, w_ask, tau_years))
    results["variance_gap_pct"] = _variance_gap_pct(strike, is_call, mid, w_fit, forward, discount)
    results.update(_grid_checks(curve, params, forward))
    results.update(_svi_shape(curve, params))
    results["mass_below_quotes"] = density.cdf(strike.min(), forward, curve, params)
    results["mass_above_quotes"] = 1 - density.cdf(strike.max(), forward, curve, params)
    results["valid"] = _is_valid(results)
    return {name: value if name == "valid" else float(value) for name, value in results.items()}


def calendar_gap(curve, params, k_min, k_max, previous_params, previous_k_min, previous_k_max):
    """Smallest w(this) - w(previous) over the k range both expiries quote; NaN when the ranges do not overlap."""
    low, high = max(k_min, previous_k_min), min(k_max, previous_k_max)
    if low > high:
        return np.nan
    k = np.linspace(low, high, CALENDAR_POINTS)
    this_w, _, _ = curve.total_variance(params, k)
    previous_w, _, _ = curve.total_variance(previous_params, k)
    return float(np.min(this_w - previous_w))
