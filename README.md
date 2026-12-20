# Forecasting dengue in Thailand

**Question:** how well can national monthly dengue cases be forecast 1 and 3 months
ahead, and does climate add anything beyond past case counts?

## Answer in brief

- All regression and time-series models beat the seasonal naive baseline by a wide
  margin, at both horizons.
- The best models beat SARIMA only slightly: negative binomial with climate at
  1 month (7% lower WIS), the ensemble at 3 months (7% lower).
- **Climate helped little, and not consistently.** It made a small difference for one
  model at 1 month and for the other at 3 months.
- LightGBM did no better than SARIMA.
- All prediction intervals are too narrow.

The full write-up is in [`notebooks/report.ipynb`](notebooks/report.ipynb), and a shorter
story with charts is in [`notebooks/story.ipynb`](notebooks/story.ipynb).

## Run it

Needs Python 3.12 and an internet connection. From this folder, in PowerShell:

```powershell
py -3.12 -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt; .\.venv\Scripts\python.exe run_all.py
```

The first run downloads the data (climate takes about 8 minutes because of rate
limits). Tests: `.\.venv\Scripts\python.exe -m pytest tests`.

## Data

| Data | Source | Licence |
|---|---|---|
| Cases by province and month, 2003-2024 | [Thailand Ministry of Public Health surveillance tables](http://doe1.moph.go.th/surdata/) (DF code 66, DHF 26, DSS 27) | none stated on the pages used; raw files are not redistributed here |
| Cross-check | [OpenDengue V1.4](https://opendengue.org/data.html) | site says CC BY 4.0, the paper says CC BY-SA; treat as uncertain |
| Daily climate | [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api) (modelled reanalysis, not station measurements) | CC BY 4.0 |
| Province boundaries | [geoBoundaries](https://www.geoboundaries.org/) THA ADM1, from OpenStreetMap | ODbL 1.0 |

### Why not OpenDengue alone

For 2003-2024, OpenDengue V1.4's Thai province counts are **dengue fever only**. They
equal the Ministry's code 66 table (all years except 2012 and 2022) and leave out
haemorrhagic fever and dengue shock syndrome. This study adds the three Ministry
tables together. `results/data_validation.txt` has the year-by-year comparison.
No values are filled in, smoothed or estimated.

## Method

- **Rolling origin, expanding window.** Each forecast uses only data up to its origin
  month, including climate. No future weather.
- Every model is scored on the same 156 months (2012-01 to 2024-12), so the first
  model is trained on about 9 years.
- Settings and scaling are chosen inside the training window.
- **Scores:** MAE, RMSE, weighted interval score (WIS, from the median and the 50% and
  90% intervals) and coverage.

| Model | What it does |
|---|---|
| Seasonal naive | Same month last year; intervals from that rule's past errors |
| Last value | The latest month; intervals likewise |
| SARIMA | On log(1 + cases); order re-chosen yearly by forecasting the previous 36 months |
| Negative binomial GLM | Cases in the last 3 months, same month last year, month of year; optionally rain, temperature and humidity at lags 0-3 months |
| LightGBM | The same plus 3, 6 and 12 month means, month as sine and cosine; quantile loss; one model per horizon; settings re-tuned yearly |
| Ensemble | Average of the quantiles of SARIMA, both GLMs and both LightGBMs (members fixed before seeing scores) |

## Results

| Months ahead | Model | MAE | RMSE | WIS | 50% coverage | 90% coverage | WIS vs SARIMA |
|---|---|---|---|---|---|---|---|
| 1 | Neg. binomial + climate | 1093 | 1841 | **725** | 40% | 76% | 0.93 |
| 1 | Ensemble | 1145 | 1913 | 748 | 43% | 81% | 0.96 |
| 1 | Neg. binomial | 1155 | 1923 | 767 | 46% | 78% | 0.98 |
| 1 | SARIMA | 1209 | 1975 | 782 | 44% | 81% | 1.00 |
| 1 | LightGBM + climate | 1292 | 2091 | 869 | 38% | 76% | 1.11 |
| 1 | LightGBM | 1384 | 2284 | 893 | 38% | 74% | 1.14 |
| 1 | Last value | 2169 | 3408 | 1399 | 48% | 87% | 1.79 |
| 1 | Seasonal naive | 5827 | 7897 | 3768 | 26% | 68% | 4.82 |
| 3 | Ensemble | 2422 | 3813 | **1635** | 44% | 73% | 0.93 |
| 3 | Neg. binomial | 2428 | 3820 | 1661 | 42% | 75% | 0.95 |
| 3 | Neg. binomial + climate | 2480 | 3846 | 1706 | 35% | 70% | 0.97 |
| 3 | SARIMA | 2616 | 4108 | 1757 | 40% | 76% | 1.00 |
| 3 | LightGBM + climate | 2483 | 3699 | 1770 | 31% | 71% | 1.01 |
| 3 | LightGBM | 2957 | 4580 | 1971 | 35% | 71% | 1.12 |
| 3 | Last value | 5162 | 7394 | 3510 | 51% | 85% | 2.00 |
| 3 | Seasonal naive | 5827 | 7897 | 3789 | 24% | 67% | 2.16 |

**Against seasonal naive:** every model is better at 1 month. At 3 months every model
except last value is clearly better; last value's difference is not clear (ratio 0.93,
90% range 0.71 to 1.17).

### Does climate help?

WIS with climate divided by WIS without (below 1 means climate helped). The range
comes from resampling whole years.

| Model | Months ahead | Ratio | 90% range | Years better |
|---|---|---|---|---|
| Neg. binomial | 1 | 0.95 | 0.90 to 1.00 | 11 of 13 |
| Neg. binomial | 3 | 1.03 | 0.97 to 1.10 | 7 of 13 |
| LightGBM | 1 | 0.97 | 0.91 to 1.05 | 7 of 13 |
| LightGBM | 3 | 0.90 | 0.84 to 0.99 | 9 of 13 |

Two of four comparisons favour climate, narrowly, and they do not agree between
models. LightGBM's gain at 3 months only brings it level with SARIMA, which uses no
climate. This is weak evidence of a small benefit at most.

### Large outbreak years (WIS)

| Year | Months ahead | Seasonal naive | SARIMA | Neg. bin. + climate | Ensemble |
|---|---|---|---|---|---|
| 2013 | 1 | 5639 | 1071 | 1184 | 1176 |
| 2015 | 1 | 5825 | 1710 | 1529 | 1624 |
| 2019 | 1 | 2100 | 899 | 865 | 958 |
| 2023 | 1 | 5639 | 1546 | 1455 | 1509 |
| 2013 | 3 | 5802 | 2488 | 2486 | 2331 |
| 2015 | 3 | 5841 | 3684 | 2999 | 3046 |
| 2019 | 3 | 2103 | 1650 | 1320 | 1588 |
| 2023 | 3 | 5657 | 3127 | 3277 | 3276 |

Every year and every model: `results/scores_by_year.csv`.

## Figures

![1 month ahead](results/forecasts_h1.png)
![3 months ahead](results/forecasts_h3.png)
![Coverage](results/coverage.png)

## Limitations

- **Reporting delay is ignored.** The latest month is assumed complete when the
  forecast is made, using final revised figures. Real-time accuracy would be worse.
- **Few epidemic cycles.** 13 test years with a handful of large outbreaks, so small
  differences between models are uncertain, and the resampling ranges are rough.
- **Many comparisons.** With this many, a narrow result can easily arise by chance.
- **Climate is modelled data**, sampled at 8 points to stay within the free API limit
  (each weighted by the number of nearby provinces), then averaged nationally. Local
  weather effects may be lost in a national average.
- **Intervals are too narrow.** The regression intervals ignore uncertainty in the
  fitted coefficients, among other things.
- **2020-2021** were affected by the COVID-19 pandemic.
- **Surveillance changes** (diagnosis and classification practice) may affect the
  series over 20 years.

## Not done

A seasonal SIR transmission model (an optional extension) was not built.

## Layout

`data/` download scripts · `src/dengue/` code · `tests/` · `notebooks/` ·
`results/` tables and figures
