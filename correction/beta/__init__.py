"""The beta curve on (0, 1) and its maximum likelihood fit, reached through correction.methods.METHODS."""
from correction.beta.curve import PARAM_NAMES, density, distribution, log_density, mean
from correction.beta.fit import fit

__all__ = ["PARAM_NAMES", "fit", "log_density", "density", "distribution", "mean"]
