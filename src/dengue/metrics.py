"""Forecast scores. Quantile arrays have columns (0.05, 0.25, 0.5, 0.75, 0.95)."""
import numpy as np


def interval_score(y, lower, upper, alpha):
    """Width plus a 2/alpha penalty for each unit the truth falls outside."""
    return ((upper - lower)
            + (2 / alpha) * np.maximum(lower - y, 0)
            + (2 / alpha) * np.maximum(y - upper, 0))


def wis(y, q):
    """Weighted interval score with the 50% and 90% intervals (lower is better)."""
    low90, low50, median, high50, high90 = q.T
    total = (0.5 * np.abs(y - median)
             + 0.25 * interval_score(y, low50, high50, 0.5)
             + 0.05 * interval_score(y, low90, high90, 0.1))
    return total / 2.5


def coverage(y, lower, upper):
    return float(np.mean((y >= lower) & (y <= upper)))


def summarise(frame):
    """Scores for one set of forecasts with columns y, q05, q25, q50, q75, q95."""
    y = frame["y"].to_numpy(float)
    q = frame[["q05", "q25", "q50", "q75", "q95"]].to_numpy(float)
    error = y - q[:, 2]
    return {"n": len(y),
            "MAE": np.mean(np.abs(error)),
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "WIS": np.mean(wis(y, q)),
            "cov50": coverage(y, q[:, 1], q[:, 3]),
            "cov90": coverage(y, q[:, 0], q[:, 4])}
