"""Baseline forecasters.

Every model has forecast(y, origin, horizon) -> 5 quantiles (see config.QUANTILES).
`y` is a monthly national series; only values up to and including `origin` are used.
Models work on log1p(cases) because outbreaks vary by an order of magnitude.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .config import HORIZONS, QUANTILES

VALIDATION_MONTHS = 36


class _Naive:
    """A point forecast with intervals from that rule's own past errors."""

    def point(self, history, horizon):
        raise NotImplementedError

    def errors(self, logs, horizon):
        raise NotImplementedError

    def forecast(self, y, origin, horizon):
        history = np.log1p(y.loc[:origin])
        errors = self.errors(history, horizon).dropna().to_numpy()
        # Mirror the errors so the median forecast is the naive rule itself.
        spread = np.quantile(np.concatenate([errors, -errors]), QUANTILES)
        return np.maximum(np.expm1(self.point(history, horizon) + spread), 0)


class SeasonalNaive(_Naive):
    name = "seasonal_naive"

    def point(self, history, horizon):
        return history.iloc[-12 + horizon - 1]

    def errors(self, logs, horizon):
        return logs - logs.shift(12)


class LastValue(_Naive):
    name = "last_value"

    def point(self, history, horizon):
        return history.iloc[-1]

    def errors(self, logs, horizon):
        return logs - logs.shift(horizon)


CANDIDATES = [((p, d, q), (P, D, Q, 12))
              for p in (0, 1, 2) for d in (0, 1) for q in (0, 1)
              for P in (0, 1) for D in (0, 1) for Q in (0, 1)]


def _fit(logs, order, seasonal):
    trend = "c" if order[1] == 0 and seasonal[1] == 0 else "n"
    model = SARIMAX(logs, order=order, seasonal_order=seasonal, trend=trend)
    return model.fit(disp=False, maxiter=200)


def select_order(logs):
    """Pick the order that forecast the last 36 months of `logs` best.

    AIC cannot compare different amounts of differencing, so each candidate is
    estimated without the last 36 months and then judged on forecasting them.
    """
    split = len(logs) - VALIDATION_MONTHS
    best, best_error = None, np.inf
    for order, seasonal in CANDIDATES:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = _fit(logs.iloc[:split], order, seasonal)
                errors = []
                for end in range(split, len(logs) - max(HORIZONS) + 1):
                    path = fitted.apply(logs.iloc[:end]).forecast(max(HORIZONS))
                    errors += [abs(path.iloc[h - 1] - logs.iloc[end + h - 1])
                               for h in HORIZONS]
        except (np.linalg.LinAlgError, ValueError):
            continue
        error = np.mean(errors)
        if error < best_error:
            best, best_error = (order, seasonal), error
    return best


class Sarima:
    """SARIMA on log cases; the order is re-chosen once per origin year."""
    name = "sarima"

    def __init__(self):
        self.orders = {}
        self._fits = {}

    def order_for(self, y, origin):
        if origin.year not in self.orders:
            past = np.log1p(y.loc[:pd.Timestamp(origin.year - 1, 12, 1)])
            self.orders[origin.year] = select_order(past)
        return self.orders[origin.year]

    def forecast(self, y, origin, horizon):
        if origin not in self._fits:
            order, seasonal = self.order_for(y, origin)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._fits[origin] = _fit(np.log1p(y.loc[:origin]), order, seasonal)
        prediction = self._fits[origin].get_forecast(horizon)
        mean = prediction.predicted_mean.iloc[-1]
        sd = prediction.se_mean.iloc[-1]
        return np.maximum(np.expm1(mean + sd * norm.ppf(QUANTILES)), 0)
