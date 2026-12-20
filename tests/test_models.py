import numpy as np
import pandas as pd
import pytest

from dengue import evaluation
from dengue.features import table
from dengue.gbm import Boosting
from dengue.glm import NegBin


def fake_data(months=132):
    index = pd.date_range("2002-01-01", periods=months, freq="MS")
    rng = np.random.default_rng(1)
    season = np.sin(2 * np.pi * index.month / 12)
    y = pd.Series(rng.poisson(np.exp(7 + season + rng.normal(0, 0.2, months))),
                  index=index, dtype=float)
    climate = pd.DataFrame(rng.normal(size=(months, 3)), index=index,
                           columns=["rain_mm", "temp_c", "humidity_pct"])
    return y, climate


def test_table_lines_up_targets_and_predictors():
    y, _ = fake_data()
    origin = y.index[60]
    X, target, now = table(y, origin, 3)
    row = X.index[-1]
    assert row == y.index[57]                              # its target is the origin month
    assert target[row] == y[origin]
    assert np.isclose(X.loc[row, "same_month_last_year"], np.log1p(y[y.index[48]]))
    assert now.index[0] == origin


@pytest.mark.parametrize("model_class", [NegBin, Boosting])
def test_regression_models_cannot_see_the_future(model_class):
    y, climate = fake_data()
    origin = y.index[100]
    later_y, later_climate = y.copy(), climate.copy()
    later_y.iloc[101:] = 1e6
    later_climate.iloc[101:] = 1e6
    before = model_class(climate=climate).forecast(y, origin, 3)
    after = model_class(climate=later_climate).forecast(later_y, origin, 3)
    assert np.allclose(before, after)
    assert np.all(np.diff(before) >= 0)


def test_ensemble_averages_quantiles():
    frame = pd.DataFrame([{"model": m, "horizon": 1, "origin": 0, "target": 1, "y": 5.0,
                           "q05": v, "q25": v, "q50": v, "q75": v, "q95": v}
                          for m, v in (("a", 2.0), ("b", 4.0))])
    assert evaluation.ensemble(frame, ["a", "b"]).q50.tolist() == [3.0]
