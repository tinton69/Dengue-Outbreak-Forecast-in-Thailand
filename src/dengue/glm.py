"""Negative binomial regression with lagged cases, month and (optionally) climate."""
import warnings

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

from .config import QUANTILES
from .features import table


def fit_negbin(X, target, rounds=4):
    """Alternate between the coefficients and the dispersion (alpha) by likelihood."""
    alpha = 0.1
    for _ in range(rounds):
        fitted = sm.GLM(target, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit(
            maxiter=200)
        mu = fitted.fittedvalues.to_numpy()

        def minus_log_likelihood(log_alpha):
            size = np.exp(-log_alpha)
            return -nbinom.logpmf(target.to_numpy(), size, size / (size + mu)).sum()

        alpha = float(np.exp(minimize_scalar(minus_log_likelihood, bounds=(-9, 3),
                                             method="bounded").x))
    return fitted, alpha


class NegBin:
    def __init__(self, climate=None):
        self.climate = climate
        self.name = "negbin" if climate is None else "negbin_climate"

    def forecast(self, y, origin, horizon):
        X, target, now = table(y, origin, horizon, self.climate)
        # Scale with training-window statistics only.
        centre, spread = X.mean(), X.std().replace(0, 1)
        X = sm.add_constant((X - centre) / spread, has_constant="add")
        now = sm.add_constant((now - centre) / spread, has_constant="add")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted, alpha = fit_negbin(X, target)
        mu = float(fitted.predict(now).iloc[0])
        size = 1 / alpha
        return nbinom.ppf(QUANTILES, size, size / (size + mu))
