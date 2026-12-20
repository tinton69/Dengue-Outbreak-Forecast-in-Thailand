"""LightGBM quantile regression, one model per horizon and quantile.

The models predict the change in log cases from the origin month, because trees
cannot predict values outside the range they were trained on.
"""
import itertools

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .config import QUANTILES
from .features import table

GRID = [dict(zip(("num_leaves", "min_child_samples", "n_estimators"), values))
        for values in itertools.product((3, 7), (5, 15), (50, 150, 300))]
FIXED = dict(objective="quantile", learning_rate=0.03, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, random_state=0, n_jobs=1, deterministic=True,
             force_col_wise=True, verbose=-1)
VALIDATION_MONTHS = 36


def fit_predict(X, change, rows, quantile, params):
    model = LGBMRegressor(alpha=quantile, **FIXED, **params)
    return model.fit(X, change).predict(rows)


def pinball(truth, prediction, quantile):
    error = truth - prediction
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


class Boosting:
    """Settings are re-tuned once per origin year, on data before that year."""

    def __init__(self, climate=None):
        self.climate = climate
        self.name = "lgbm" if climate is None else "lgbm_climate"
        self.params = {}

    def data(self, y, origin, horizon):
        X, target, now = table(y, origin, horizon, self.climate,
                               rolling=True, month="cyclic")
        change = np.log1p(target) - X["cases_lag0"]
        return X, change, now

    def tune(self, y, origin, horizon):
        end = pd.Timestamp(origin.year - 1, 12, 1)
        X, change, _ = self.data(y, end, horizon)
        split = end - pd.DateOffset(months=VALIDATION_MONTHS)
        train = X.index + pd.DateOffset(months=horizon) <= split  # targets known at split
        test = X.index >= split
        losses = [sum(pinball(change[test], fit_predict(X[train], change[train], X[test],
                                                        q, params), q)
                      for q in QUANTILES)
                  for params in GRID]
        return GRID[int(np.argmin(losses))]

    def forecast(self, y, origin, horizon):
        key = (origin.year, horizon)
        if key not in self.params:
            self.params[key] = self.tune(y, origin, horizon)
        X, change, now = self.data(y, origin, horizon)
        predicted = [fit_predict(X, change, now, q, self.params[key])[0] for q in QUANTILES]
        logs = np.sort(predicted) + now["cases_lag0"].iloc[0]  # sorting stops crossing
        return np.maximum(np.expm1(logs), 0)
