import numpy as np
import pandas as pd

from dengue.baselines import LastValue, SeasonalNaive


def series(values):
    return pd.Series(values, index=pd.date_range("2003-01-01", periods=len(values), freq="MS"),
                     dtype=float)


def test_seasonal_naive_uses_same_month_last_year():
    y = series(list(range(1, 37)))
    origin = y.index[-1]                      # Dec 2005
    q = SeasonalNaive().forecast(y, origin, horizon=3)
    assert np.isclose(q[2], y[pd.Timestamp("2005-03-01")])


def test_last_value_uses_the_origin_and_quantiles_are_ordered():
    y = series([10, 30, 20, 50, 40] * 8)
    q = LastValue().forecast(y, y.index[-1], horizon=1)
    assert np.isclose(q[2], 40)
    assert np.all(np.diff(q) >= 0)


def test_forecast_never_reads_past_the_origin():
    y = series(list(range(1, 61)))
    changed = y.copy()
    changed.iloc[40:] = 10_000                # everything after the origin
    origin = y.index[39]
    for model in (SeasonalNaive(), LastValue()):
        assert np.allclose(model.forecast(y, origin, 3), model.forecast(changed, origin, 3))
