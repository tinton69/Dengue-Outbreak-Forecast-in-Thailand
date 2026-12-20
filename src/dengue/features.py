"""Predictor tables for the regression models.

Each row is a forecast origin s. Its predictors use only months up to s, and its
target is the case count at s + horizon.
"""
import numpy as np
import pandas as pd

CLIMATE_LAGS = range(4)


def climate_lags(climate):
    return pd.DataFrame({f"{column}_lag{lag}": climate[column].shift(lag)
                         for column in climate.columns for lag in CLIMATE_LAGS})


def table(y, origin, horizon, climate=None, rolling=False, month="dummies"):
    """Return (training rows, their targets, the row to forecast from).

    Cases and climate are cut at `origin` first, so later values cannot leak in.
    """
    y = y.loc[:origin]
    logs = np.log1p(y)
    X = pd.DataFrame({f"cases_lag{lag}": logs.shift(lag) for lag in (0, 1, 2)})
    X["same_month_last_year"] = logs.shift(12 - horizon)
    target_month = (y.index + pd.DateOffset(months=horizon)).month
    if month == "dummies":
        for m in range(2, 13):
            X[f"month_{m}"] = (target_month == m).astype(float)
    else:
        X["month_sin"] = np.sin(2 * np.pi * target_month / 12)
        X["month_cos"] = np.cos(2 * np.pi * target_month / 12)
    if rolling:
        for window in (3, 6, 12):
            X[f"mean_{window}"] = logs.rolling(window).mean()
    if climate is not None:
        X = X.join(climate_lags(climate.loc[:origin]))
    target = y.shift(-horizon)  # unknown (NaN) for the last `horizon` origins
    known = X.notna().all(axis=1) & target.notna()
    now = X.loc[[origin]]
    if now.isna().any(axis=None):
        raise ValueError(f"predictors missing at origin {origin:%Y-%m}")
    return X[known], target[known], now
