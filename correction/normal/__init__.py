"""The normal state correction: z = shift + stretch * shock, with shift and stretch set by the state of each row.

The curve's functions are reached through correction.methods.METHODS; correction.normal.fit holds the pooled fit.
"""
from correction.normal.curve import PARAM_NAMES, density, distribution, log_density, mean

__all__ = ["PARAM_NAMES", "log_density", "density", "distribution", "mean"]
