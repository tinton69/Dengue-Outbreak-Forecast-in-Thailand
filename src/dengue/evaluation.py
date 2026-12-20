"""Rolling-origin (expanding window) evaluation shared by every model."""
import os
from concurrent.futures import ProcessPoolExecutor

# One numerical thread per worker process; otherwise the workers fight for cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from .config import FIRST_TARGET, HORIZONS
from .metrics import summarise, wis

COLUMNS = ["q05", "q25", "q50", "q75", "q95"]


def targets(y):
    """The months that every model is scored on, identical across models."""
    return y.loc[FIRST_TARGET:].index


def _one_year(job):
    model_class, y, pairs = job
    model = model_class()
    records = []
    for origin, target, horizon in pairs:
        quantiles = model.forecast(y, origin, horizon)
        records.append({"model": model.name, "horizon": horizon, "origin": origin,
                        "target": target, "y": y[target],
                        **dict(zip(COLUMNS, quantiles))})
    return records


def run(model_classes, y, workers=max(1, min(8, (os.cpu_count() or 2) - 2))):
    """Forecast every target at every horizon; origin = target - horizon."""
    pairs = [(t - pd.DateOffset(months=h), t, h) for h in HORIZONS for t in targets(y)]
    by_year = {}
    for pair in pairs:
        by_year.setdefault(pair[0].year, []).append(pair)
    jobs = [(m, y, chunk) for m in model_classes for chunk in by_year.values()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for chunk in pool.map(_one_year, jobs) for r in chunk]
    return (pd.DataFrame(records)
            .sort_values(["model", "horizon", "target"]).reset_index(drop=True))


def ensemble(forecasts, members, name="ensemble"):
    """Equal-weight average of the members' quantiles, month by month."""
    keys = ["horizon", "origin", "target", "y"]
    part = forecasts[forecasts.model.isin(members)]
    counts = part.groupby(keys).model.nunique()
    if not (counts == len(members)).all():
        raise ValueError("every member must forecast every month")
    mean = part.groupby(keys, as_index=False)[COLUMNS].mean()
    return mean.assign(model=name)[["model", *keys, *COLUMNS]]


def score_table(forecasts, extra=()):
    keys = ["horizon", "model", *extra]
    rows = [{**dict(zip(keys, values)), **summarise(group)}
            for values, group in forecasts.groupby(keys)]
    return pd.DataFrame(rows)


def versus_reference(forecasts, reference="seasonal_naive", draws=5000, seed=0):
    """WIS ratio against the reference with a 90% interval from resampling years.

    Months within a year are strongly related, so whole years are resampled.
    A ratio below 1 is better than the reference.
    """
    scored = forecasts.assign(
        wis=wis(forecasts["y"].to_numpy(float), forecasts[COLUMNS].to_numpy(float)),
        year=forecasts["target"].dt.year)
    rng = np.random.default_rng(seed)
    out = []
    for horizon, group in scored.groupby("horizon"):
        totals = group.pivot_table(index="year", columns="model", values="wis", aggfunc="sum")
        picks = rng.integers(0, len(totals), (draws, len(totals)))
        for model in totals.columns.drop(reference):
            a, b = totals[model].to_numpy(), totals[reference].to_numpy()
            ratios = a[picks].sum(1) / b[picks].sum(1)
            low, high = np.quantile(ratios, [0.05, 0.95])
            out.append({"horizon": horizon, "model": model,
                        "wis_ratio": a.sum() / b.sum(), "low90": low, "high90": high,
                        "years_better": int((a < b).sum()), "years": len(totals)})
    return pd.DataFrame(out)
