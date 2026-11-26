# Forecasting the next 24 hours of PM2.5 at Indian monitoring stations

## Forecast question

At 06:00 IST, for example, a station issues a forecast using hourly observations through the interval stamped 05:00. The target averages the next 24 hourly PM2.5 readings, from 06:00 through the following 05:00. A second output estimates whether this average will exceed 90 µg/m³. This threshold represents a PM2.5-only alert. An official AQI would require other pollutant sub-indices.

## Data and spatial coverage

The corrected dataset summary records 2,589,083 raw CPCB station-hours and 306,723 eligible forecasts from 107 stations in 26 cities. Each forecast has 91 engineered inputs. Issuing at midnight alone yields 76,645 eligible rows. Adding 06:00, 12:00 and 18:00 covers the daily cycle across the available years and keeps training practical. Consecutive forecasts share 18 target hours, so their errors are correlated. Stations with poor coverage contribute fewer eligible cases.

| Source | Alignment and quality |
|---|---|
| CPCB observations, Kaggle India air-quality compilation v12 (CC0) | Join by station ID and hourly timestamp in IST. PM2.5 is measured in µg/m³. CO uses mg/m³. Each station is aligned to a complete hourly clock before computing lags. |
| Open-Meteo historical ERA5 (CC BY 4.0, Copernicus/ECMWF) | Match each city centre to an ERA5 grid cell and align hourly local timestamps. Stations in one city share the grid weather. Reanalysis records can be published after the issue time, making this a retrospective weather proxy. |
| Diwali dates | Known calendar dates supply a festival-relative feature. A calendar effect alone cannot identify an emissions source. |

## Preprocessing and leakage audit

| Feature or label | Decision at issue time |
|---|---|
| Station PM2.5 and co-pollutant history | Lags and rolling summaries end at the previous completed hour. Impossible negative concentrations become missing. The sixth identical consecutive PM reading triggers masking from that hour onward. A missing clock-hour resets the run. |
| Sudden jumps and suspect units | Retain abrupt jumps since a pollution episode can begin sharply. Flag unusual station-to-network median ratios for inspection. Automatic unit conversion could distort genuine local differences. |
| Missingness and neighbour inputs | Include counts of available readings. Other stations contribute past observations in the same city, excluding the station being predicted. Sensor outages can remove the hardest cases from evaluation. |
| Weather, calendar and location | Use historical weather through the last completed hour, known calendar dates and static location. Target-window weather appears only in the separately labelled oracle experiment. |
| AQI, future PM2.5 and climatology | Exclude official AQI and its category. Future PM2.5 supplies only the verification target. A fitted station/month target average serves only as a seasonal baseline. |

Eligibility requires at least 18 measured target hours and 12 measured hours of recent PM2.5 history. Target values are never filled. The imputation study compares short forward fill, a seven-day same-hour strategy, and leaving gaps for training-period median imputation. It measures reconstruction error and coverage on masked training values, then chooses a strategy by validation XGBoost RMSE. Linear interpolation is a future-aware reference.

## Validation and benchmarks

| Period | Eligible issues | Role |
|---|---:|---|
| Through September 2018 | 108,714 | Fit candidate pipelines |
| October 2018 through June 2019 | 74,133 | Select parameters, boosting rounds and alert thresholds |
| July 2019 through the end of coverage | 123,876 | Evaluate the final train-plus-validation fit |

The split excludes 424 issues whose target windows cross a boundary. Separate test tables cover stations represented in the final fit and stations first encountered during testing. Even a new station must supply local history to issue a forecast. The historical test period had already been inspected before this revision.

Compare Decision Tree, Random Forest, AdaBoost.R2, Gradient Boosting and XGBoost on the same rows against persistence and seasonal climatology. For each regressor, fit the imputer, scaler and optional 95%-variance PCA on the fitting partition. Use paired hyperparameters to isolate the PCA change. Compare direct classifiers with alerts obtained by thresholding the regression forecasts. Direct classifiers mostly inherit regression parameters. The preset UI forecast uses the median of the five ordinary regressors.

## Three analyses and demonstration

| Analysis | Question and evidence |
|---|---|
| A. Feature ablation | How much does test error change when a feature group is removed and the model is refit? Compare each model against its own full-feature run on the same fitting rows. The oracle weather experiment measures sensitivity to access to future weather. |
| E. Error analysis | Compare MAE and signed bias by severity, station, season and issue hour. Negative bias during severe episodes means the forecast understates the measured concentration. |
| F. Interpretability | Shuffle related features jointly and measure the increase in MAE. Compare all five models and inspect partial-dependence curves for weather and pollutant history. Correlated inputs limit causal interpretation. |
| Streamlit replay | Choose a historical station and issue time, compare model outputs, toggle PCA and inspect verification observations. The benchmark tab separates known and new stations. |

<!-- corrected-results -->
## Corrected run findings

XGBoost had the lowest validation RMSE among the five original-feature regressors (33.06 µg/m³). On historical test issues its MAE was 14.67, compared with 17.14 for persistence. Its RMSE was 27.58 µg/m³ and R² was 0.838.

For the highest 5% of observed test targets, XGBoost had MAE 68.91 µg/m³ and signed bias -57.54 µg/m³ (forecast minus observed).

The UI's fixed median of five had MAE 14.79 µg/m³.

At 89 known stations, XGBoost recorded MAE 15.10 µg/m³ across 111,432 issues.

At 18 new stations, XGBoost recorded MAE 10.88 µg/m³ across 12,444 issues.

PCA retained 48 components at the 95% variance target. Test MAE fell for 0 of the 5 paired models.

| model | threshold | precision | recall | F1 | PR_AUC |
|---|---|---|---|---|---|
| XGBoost regressor > threshold | 94.000 | 0.869 | 0.851 | 0.860 | 0.941 |
| XGBoost classifier (direct) | 0.380 | 0.820 | 0.899 | 0.858 | 0.942 |

Thresholds were selected on validation. PR_AUC here denotes average precision.

For XGBoost, the highest MAE among group-removal fits came from removing All pollutant information (change +13.93 µg/m³).

Ablations use the same fitting rows across feature configurations within each model. AdaBoost.R2 and Gradient Boosting use a fixed 50% subsample of train plus validation; the other three models use all fitting rows. Ablation changes are relative to each model's corresponding full-feature ablation fit.

For the same model, jointly shuffling PM2.5 history produced the largest mean permutation change in MAE (+36.61 µg/m³). The ablation refits the model, while shuffling keeps it fixed.

The final XGBoost regression fit took 9.0 seconds on the recorded training machine. Batched prediction took 0.002 seconds per 1,000 rows.

Training run 2026-11-21T22:49:45.822958+00:00. [Full results](RESULTS_TABLES.md)
