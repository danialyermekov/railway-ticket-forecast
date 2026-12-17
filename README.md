# Railway Ticket Demand Forecasting

**English** · [Русский](README.ru.md)

## Overview

A research project on forecasting railway ticket demand with data from KTZ (Kazakhstan Temir Zholy), done during my Data Science internship at JSC "Passenger Transportation". The work covers exploratory analysis, feature engineering, feature selection, gradient boosting models compared against naive forecasts on future dates, and error analysis.

On all three horizons (3, 10 and 30 days ahead) CatBoost reduces WAPE by about **21–22%** relative to the best naive forecast on the same test period.

## Problem statement

For a given date, train, and origin–destination station pair, estimate `KOLPM`, the number of seats sold **on one specific future day** 3, 10 or 30 days ahead. These are three separate direct forecasting tasks; the target is not the total sales over the next 3, 10 or 30 days. A possible use is estimating demand per route when planning services.

## Data

The source table contains departure date, train, origin and destination stations, seats sold and returned, and distance: **6,157,334 rows** of daily aggregates from January 2023 onwards ([EDA](notebooks/eda.ipynb)). Demand is sparse at this granularity: 61.9% of rows have fewer than 5 seats sold. Sales peak in summer and around New Year, and are higher on Fridays and weekends.

![Average daily ticket sales by month, quarter and day of week](docs/img/eda_seasonality.png)

Additional data: station names and coordinates, the Kazakhstan holiday calendar, school holidays, and historical weather from Open-Meteo. After station filtering, joins and target construction, each horizon has roughly **2–3 million rows**.

**The KTZ source data, row-level predictions and trained models are not included in this repository.** All figures below are taken from saved notebook outputs.

## Validation strategy

The modelling experiments use a sequential `train/validation/test` split: early dates for training, the next three months for Optuna tuning and feature selection, and the latest dates for the final evaluation. The final model is refit on train + validation. Random shuffling would let the model see data from the future relative to the date being checked.

| Horizon | Train | Validation | Test | Test rows |
| --- | --- | --- | --- | ---: |
| 3 days | before 2025-09-28 | 2025-09-28 to 2025-12-28 | from 2025-12-28 | 164,437 |
| 10 days | before 2025-09-21 | 2025-09-21 to 2025-12-21 | from 2025-12-21 | 217,228 |
| 30 days | before 2025-09-01 | 2025-09-01 to 2025-12-01 | from 2025-12-01 | 188,862 |

The [feature engineering notebook](notebooks/feature_engineering.ipynb) belongs to a later iteration with a two-part `train/test` split at 1 February 2026; the metrics below do not refer to that split.

The main metric is **WAPE** (sum of absolute errors divided by the sum of actual sales); **MAE** in seats is reported as well. Naive reference forecasts: values lagged by 1, 7, 14 and 30 days, and moving averages over 7, 14 and 30 days.

## Feature engineering

- Past sales per train and station pair: lags, differences, rolling means and standard deviations, historical mean and max.
- Calendar: day of week, season, weekends, Kazakhstan public holidays, Nauryz and New Year periods, school holidays, and distance to the nearest holiday.
- Route geography and city attributes: population bands, megacity routes, whether a city has an airport.
- Historical weather at origin and destination: temperature, precipitation, snow, wind, and derived indicators (extreme cold, storms, accumulated snow, temperature anomalies).
- Train and station identifiers, target-encoded in the feature engineering notebook.

All 118 features are built in the [feature engineering notebook](notebooks/feature_engineering.ipynb). Coordinates and weather are fetched with [src/utils](src/utils/).

## Modelling

I compared **CatBoost** and **LightGBM**, all 118 features versus a selected subset, and training on a log-transformed target. Hyperparameters were tuned on the validation period with **Optuna** ([src/tuning](src/tuning/)). Features were selected with CatBoost's `RecursiveByShapValues` ([notebook](notebooks/feature_selection.ipynb), [src/selection](src/selection/)), which kept 55, 42 and 71 features for the 3, 10 and 30-day horizons ([configs](configs/)).

## Results

Improvement is the WAPE reduction relative to the best naive forecast on the same test set.

| Horizon | Model | WAPE | MAE, seats | Best naive forecast: WAPE | WAPE reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 days | CatBoost, selected features, log target ¹ | 0.360 | 7.45 | 14-day mean: 0.454 | 20.7% |
| 10 days | CatBoost, selected features | 0.384 | 7.74 | 30-day mean: 0.493 | 22.1% |
| 30 days | CatBoost, selected features, log target | 0.400 | 8.15 | 30-day mean: 0.508 | 21.3% |

¹ For the 3-day horizon the summary is a hand-filled table without saved output in the notebook. The best run with saved output is CatBoost on selected features without the log target: WAPE 0.368, MAE 7.62 (18.9% reduction). LightGBM reached 0.371 on the same features. The summary also lists a variant with categorical features (WAPE 0.319, MAE 6.26), but its code and output are not in the notebook, so it is not used here.

Full comparisons: [3 days](notebooks/modeling_3days.ipynb), [10 days](notebooks/modeling_10days.ipynb), [30 days](notebooks/modeling_30days.ipynb).

## Error analysis

![Error analysis for the 10-day model](docs/img/error_analysis_10d.png)

*10-day model on the test period (labels in Russian).*

- The median absolute error is 2 seats against a mean of 7.7: most observations are small and well predicted, while large misses concentrate on high-demand observations (actual 100+ seats) and peak dates.
- The model underforecasts more often than it overforecasts: 56.5% of test observations for 10 days, 55.4% for 30 days.
- A few busy routes dominate the total error; Shymkent → Almaty 2 is the largest contributor on both the 10 and 30-day horizons.

These findings describe the test samples and do not show that particular calendar or weather features *cause* changes in sales.

The notebooks also contain SHAP plots, but they were computed on the full 118-column test frame for models trained on the selected features, so their feature labels do not match the models. They need to be recomputed on `X_test[best_features]` before they can be used for interpretation; each notebook has a note about this.

## Project structure

```text
notebooks/
  eda.ipynb                   exploratory analysis of the raw table
  feature_engineering.ipynb   station names, coordinates, weather, all features, targets
  feature_selection.ipynb     RecursiveByShapValues for each horizon
  modeling_{3,10,30}days.ipynb  baselines, CatBoost/LightGBM, tuning, error analysis
src/
  experiments/    loading prepared splits, naive baselines, error analysis
  features/       joining station names
  metrics/        WAPE
  preprocessing/  time-based train/validation/test split
  selection/      feature selection
  tuning/         Optuna for CatBoost and LightGBM
  utils/          station geocoding and historical weather
configs/          selected feature lists per horizon
models/metadata/  the 118 feature names after preprocessing
docs/img/         figures used in this README
```

## Reproducibility and limitations

Dependencies are in `pyproject.toml` and `uv.lock`. `uv sync` installs them together with the `src` packages, which the notebooks import (`from experiments...`, `from tuning...`). Read the notebooks in order: **EDA → feature engineering → feature selection → 3/10/30-day modelling**. A rerun needs the private KTZ data in `data/` at the paths used in the notebooks.

The metrics come from a time-based holdout (**temporal holdout**); there was no validation on new operational data. The saved notebooks belong to different iterations of data preparation and splitting. Before any practical use, the dataset versions would need to be reconciled, feature availability at forecast time checked, and the SHAP analysis redone on the correct columns.
