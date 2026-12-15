# Railway Ticket Demand Forecasting

**English** · [Русский](README.ru.md)

## Overview

A research project on forecasting railway ticket demand with data from KTZ (Kazakhstan Temir Zholy), done during my Data Science internship at JSC "Passenger Transportation". The work centres on feature engineering, comparing simple forecasts with machine learning models, testing on future dates, and error analysis. This repository documents the experiments; it is not a production forecasting service.

## Problem statement

For a given date, train, and origin–destination station pair, estimate `KOLPM`, the number of seats sold **on one specific future day** 3, 10 or 30 days ahead. These are three separate direct forecasting tasks; the target is not the total sales over the next 3, 10 or 30 days. A possible use is estimating demand per route when planning services.

## Data

The source table contains departure date, train, origin and destination stations, seats sold and returned, and distance. The saved [EDA](notebooks/eda.ipynb) output shows **6,157,334 rows** of aggregated raw observations. After station filtering, joining additional data, and building targets, the sample size depends on the horizon and experiment version: roughly **2–3 million rows per horizon**.

Additional data: station names and coordinates, the calendar, and historical weather from Open-Meteo. **The KTZ source data is not included in this repository.** Row-level forecast tables and trained artifacts are not part of this public version either, so the metrics below come from saved notebook outputs and were not recomputed for this README.

## Validation strategy

The main published experiments for the 3, 10 and 30-day horizons use a sequential `train/validation/test` split: early dates for training, the following ones for tuning and feature selection, and the latest for the final evaluation. Random shuffling would give the model data from the future relative to the date being checked. In the [3-day experiment](notebooks/modeling_3days.ipynb) the test set starts on **28 December 2025** and has **164,437 observations**; the [10-day](notebooks/modeling_10days.ipynb) and [30-day](notebooks/modeling_30days.ipynb) experiments use other time boundaries. A later [feature engineering iteration](notebooks/feature_engineering.ipynb) explored a two-part `train/test` split at 1 February 2026; the WAPE and MAE below do not refer to that newer split.

The main metric is **WAPE** (sum of absolute errors divided by the sum of actual sales); **MAE** in seats is reported as well. The simple reference forecasts are values lagged by 1, 7, 14 and 30 days and moving averages over 7, 14 and 30 days.

## Feature engineering

- Past sales per train and station pair: lags, differences, rolling means and standard deviations.
- Calendar: day of week, season, weekends, Kazakhstan public holidays, school holidays, and proximity to holidays.
- Route geography and city attributes, including whether a city has an airport.
- Historical weather at origin and destination: temperature, precipitation, snow, wind, and derived indicators.
- Train and station categories, encoded as categorical features in the main experiments.

The feature code lives in the [notebook](notebooks/feature_engineering.ipynb) and the [src/features](src/features/) modules.

## Modelling and experiments

I compared **CatBoost** and **LightGBM**, all features versus a selected subset, and training on a log-transformed target. Hyperparameters were tuned on the validation period with **Optuna**. Feature selection was explored with CatBoost's `RecursiveByShapValues`; **SHAP** was used to describe feature contributions in the trained models. These contributions show associations inside the model, not causal effects on sales.

Code and saved results are in the [modelling notebooks](notebooks/), the [feature selection notebook](notebooks/feature_selection.ipynb), and the [src/tuning](src/tuning/) and [src/selection](src/selection/) modules.

## Results

Variants from the main summary tables of the notebooks. Improvement is the WAPE reduction relative to the best simple forecast on the same test set. Figures are taken **from the experiment reports in the notebooks**; the models were not retrained.

| Horizon | Model in the main comparison | WAPE | MAE, seats | Best simple forecast: WAPE | WAPE reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 days | CatBoost, selected features, log target | 0.360 | 7.45 | 14-day mean: 0.454 | 20.7% |
| 10 days | CatBoost, selected features | 0.384 | ≈7.75 | 30-day mean: 0.493 | 22.1% |
| 30 days | CatBoost, selected features, log target | 0.400 | 8.15 | 30-day mean: 0.508 | 21.3% |

## Error analysis and interpretation

Breaking errors down by actual demand, time, route and error direction shows that large absolute misses concentrate on high-demand observations and peak dates. In the saved summaries for all three horizons, underforecasts make up about **55–57%** of observations, and a few routes contribute noticeably to the total error. These findings describe the test samples and do not prove that particular calendar or weather features *cause* changes in sales. SHAP plots help check which features the model uses but do not establish causality either.

## Project structure

```text
notebooks/          EDA, feature engineering, selection, modelling and error analysis
src/features/       feature construction
src/preprocessing/  time-based split and transformations
src/experiments/    baselines and error analysis
src/selection/      feature selection
src/tuning/         Optuna tuning
src/metrics/        WAPE
src/data_loader/    reading local source data
src/utils/          coordinates and historical weather
configs/            saved feature lists
models/metadata/    feature names for the three horizons
```

## Reproducibility and limitations

Dependencies are listed in `pyproject.toml` and `uv.lock`; install them locally with `uv sync`. Read the research in this order: **EDA → feature engineering → feature selection → 3/10/30-day modelling**. The KTZ source data, trained models and fitted preprocessing artifacts are not part of the public version. The repository keeps the research code, feature configs, notebooks and aggregated results. A full rerun needs the private data and the dataset versions used in the experiments. Some cells refer to local paths, and the current loader reads only the last 500 rows of the source table.

The WAPE and MAE above were measured on time-based holdout samples (**temporal holdout**). There was no production validation on new operational data. The saved notebooks belong to different iterations of data preparation and splitting; before any practical use, the dataset versions would need to be reconciled, feature availability at forecast time checked, and the split boundaries verified for each horizon.
