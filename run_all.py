"""Rerun the whole study:  python run_all.py

Downloads anything missing, rebuilds the monthly tables, backtests every model,
writes tables and figures to results/ and re-executes the notebooks.
"""
import subprocess
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from dengue import build_dataset, evaluation, plots  # noqa: E402
from dengue.baselines import LastValue, Sarima, SeasonalNaive  # noqa: E402
from dengue.config import HORIZONS, PROCESSED, RESULTS  # noqa: E402
from dengue.gbm import Boosting  # noqa: E402
from dengue.glm import NegBin  # noqa: E402

# Fixed before looking at any score: every model that is not a naive rule.
ENSEMBLE = ["sarima", "negbin", "negbin_climate", "lgbm", "lgbm_climate"]
CLIMATE_PAIRS = [("negbin_climate", "negbin"), ("lgbm_climate", "lgbm")]


def backtest():
    y = build_dataset.load_national()
    climate = pd.read_csv(PROCESSED / "climate_monthly.csv",
                          index_col="month", parse_dates=True).asfreq("MS")
    models = [SeasonalNaive, LastValue, Sarima,
              NegBin, partial(NegBin, climate=climate),
              Boosting, partial(Boosting, climate=climate)]
    forecasts = evaluation.run(models, y)
    return pd.concat([forecasts, evaluation.ensemble(forecasts, ENSEMBLE)],
                     ignore_index=True)


def write_results(forecasts):
    RESULTS.mkdir(exist_ok=True)
    scores = evaluation.score_table(forecasts)
    by_year = evaluation.score_table(
        forecasts.assign(year=forecasts.target.dt.year), extra=("year",))
    tables = {
        "forecasts": forecasts,
        "scores": scores,
        "scores_by_year": by_year,
        "versus_seasonal_naive": evaluation.versus_reference(forecasts),
        "versus_sarima": evaluation.versus_reference(forecasts, reference="sarima"),
        "climate_effect": pd.concat([
            evaluation.versus_reference(forecasts[forecasts.model.isin(pair)],
                                        reference=pair[1])
            for pair in CLIMATE_PAIRS], ignore_index=True),
    }
    for name, frame in tables.items():
        frame.to_csv(RESULTS / f"{name}.csv", index=False)
    for horizon in HORIZONS:
        plots.forecast_plot(forecasts, horizon, RESULTS / f"forecasts_h{horizon}.png")
    plots.coverage_plot(scores, RESULTS / "coverage.png")
    for name in ("scores", "versus_seasonal_naive", "versus_sarima", "climate_effect"):
        print(f"\n{name}\n{tables[name].round(3).to_string(index=False)}")


def main():
    for script in ("download_cases.py", "download_climate.py"):
        subprocess.run([sys.executable, str(ROOT / "data" / script)], check=True)
    build_dataset.main()
    write_results(backtest())
    for notebook in ("story.ipynb", "report.ipynb"):
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                        "--execute", "--inplace", str(ROOT / "notebooks" / notebook)],
                       check=True)


if __name__ == "__main__":
    main()
