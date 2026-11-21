> **LEGACY DOCUMENT — NOT UPDATED RESULTS.** This document describes the original pre-fix pipeline and its old models. Causal QC and climatology-input removal changed the dataset/model inputs. Retraining and regenerating results are pending. Read [../HANDOFF.md](../HANDOFF.md) and the current README first. Do not use the numbers or old leakage claims below for the corrected submission.

# Predicting Air Quality — project report and rubric map

Every number below was produced by the scripts in `src/` and can be re-generated. Full tables are in `RESULTS_TABLES.md`, the raw tables in `outputs/tables/` and the figures in `outputs/figures/`.

## Rubric → output map

| Rubric item | Marks | Where it is satisfied |
|---|---|---|
| Dataset: real, ≥100k records, ≥50 features | gate | `build_dataset.py` **asserts** both: 305,796 rows and 91 engineered features (+1 train-fitted climatology), recorded in `outputs/tables/dataset_summary.json`. The data comes from CPCB via Kaggle (CC0) plus ERA5 via Open-Meteo (CC BY 4.0). |
| Sampling justified | gate | All 107 eligible stations, all seasons and all years are kept. Issue times are sampled at 4 per day (00/06/12/18 IST) instead of 24 to avoid near-duplicate overlapping 24-h windows and to keep the single-threaded boosters tractable. The fourfold sampling still covers the diurnal cycle. |
| Prediction task defined, horizon explicit | gate | README §1 and `src/config.py`. The target is the next-24-h mean PM2.5 from the issue time. The next-day calendar-mean variant (00:00 IST) is reported separately. |
| **1. EDA & preprocessing** | 2 | `eda.py` → `eda_seasonal_diurnal_spatial.png`, `missingness_heatmaps.png`, `eda_target_class_balance.png`, `missing_pct_*` tables, `eda_pollutant_overview.csv`. Cleaning and QC: `data_prep.py` → `qc_summary.csv`. Imputation: `imputation_study.py` → `imputation_comparison.png`. Leakage audit: `leakage_audit.csv` (reproduced below). Splits, scaling and lag/rolling/calendar features: `features.py`, `modeling.py`. Tests: `tests/test_pipeline.py`. |
| **2. Model benchmarking** | 5 | `train.py` → `regression_val.csv`, `regression_test.csv`, `regression_test_nextday_00IST.csv`, `classification_test.csv`, `pr_curves_test.png`, `confusion_matrices_test.png`, `tuning_results.csv`, `boosting_staged_validation.png` |
| PCA (fit on training only, explained variance, with/without) | 1 | `pca_explained_variance.png/.csv`, the `(PCA)` rows of every regression table, `ablation_pca_effect.csv` |
| Random Forest / Decision Tree | 1+1 | Rows `RandomForest` and `DecisionTree` |
| Boosting (all prescribed types) | 2 | AdaBoost.R2, Gradient Boosting and XGBoost (regression), plus their classifier counterparts (AdaBoost SAMME, GB, XGB) |
| Persistence baseline | — | `Persistence (last 24h mean)` = "tomorrow equals today". Also last-hour persistence, the 7-day mean, and the seasonal station × month climatology. |
| **3A. Feature ablation** | 2 | `analysis.py ablation` → `ablation_test.csv`, `ablation_delta_mae.png`, `ablation_pca_effect.csv` |
| **3E. Error analysis** | 2 | `analysis.py errors` → `errors_by_{band,season,issue_hour,City,StationId,station_in_training,period}.csv`, `errors_heatmaps.png`, `errors_bias_and_stations.png`, `errors_episode_timeseries.png`, `pred_vs_actual_test.png` |
| **3F. Interpretability** | 2 | `analysis.py interpret` → `grouped_permutation_importance.png/.csv`, `feature_permutation_importance.png/.csv`, `partial_dependence.png/.csv`, `model_internal_importance.csv` |
| (bonus) 3C. Efficiency | — | `efficiency.csv` (training time, inference time, compressed size) |
| **4. UI** | 2 | `app/streamlit_app.py` + `src/predict.py`; tested by `tests/test_app.py` (AppTest renders a forecast). The live server's health check returned `ok`. |
| **5. Viva** | 5 | `reports/VIVA_GUIDE.md` |

---

## 1. Data, task and preprocessing

**Data.** The raw data has 2,589,083 station-hours from 110 CPCB stations in 26 cities, covering 2015-01-01 to 2020-07-01, sampled hourly in IST. There are 12 pollutants, all in µg/m³ except CO, which is in mg/m³. Coverage grows sharply over time: 19 stations had valid PM2.5 days in 2015, against 105 in 2020. Most rows therefore come from 2018–2020.

**Patterns** (`eda_seasonal_diurnal_spatial.png`):
- Strong seasonality. Winter (Dec–Feb) and post-monsoon (Oct–Nov) medians are about 100 µg/m³, against about 30 in the monsoon.
- A night-time maximum and an afternoon minimum. This follows the daily rise and fall of the boundary layer.
- A large spatial gradient. Lucknow, Delhi, Gurugram and Patna have medians above 65 µg/m³, while Aizawl and Shillong are below 20.

**Target and class balance.** The target is right-skewed, with a test-period 95th percentile of 205 µg/m³. Rows above 90 µg/m³ make up 30.3 % of train, 41.1 % of validation and 21.2 % of test. The test year is cleaner because it includes the monsoon and the COVID lockdown.

**Missingness** (`missingness_heatmaps.png`, `missing_pct_*`):
- On the complete station-hour grid, PM2.5 is missing 25 % of the time, PM10 43 %, NH3 48 % and xylene 80 %.
- PM2.5 missingness falls from about 55 % (2016–17) to 12–17 % (2018–20).
- It peaks in the monsoon (28.7 %) and is lowest in winter (22.2 %).
- A few stations are almost entirely missing for whole years (e.g. KA005, KA010, DL011).
- Missingness is **not random**. The chance that the next hour is missing is 2.0 % after a "Good" hour and 1.2 % after a "Severe" one, compared with about 1 % in between.
- Two missingness features are therefore used: valid-hour counts and hours since the last valid reading.

**Faulty readings** (`qc_summary.csv`). Rules are listed in the docstring of `data_prep.py`.
- 0 negative values were found.
- 9,248 PM2.5 and 5,515 PM10 readings were in **stuck runs** (≥6 identical consecutive hours). These were set to missing.
- 427 **isolated single-hour PM2.5 spikes** were removed: each was more than 3× both neighbouring hours, more than 150 µg/m³ above them, and *not* corroborated by any other station in the same city. Another 75 spike candidates were *kept* because another station in the city saw at least 50 % of the value, i.e. a genuine episode.
- 449 PM2.5 values at the analyser ceiling of 999–1000 µg/m³ were kept and flagged as genuine extreme episodes.
- PM2.5 > 1.5 × PM10 (2,060 rows) and long constant runs in the low-resolution gases were reported, not deleted.
- The station-median unit check flagged only BTX stations with median 0 (below detection). No PM or CO unit inconsistencies were found.

**Imputation** (`imputation_comparison.png`). Only *causal* strategies are allowed, since interpolation would use the next valid value, which may come after the issue time.

| Strategy | Reconstruction MAE, 1-h / 6-h / 24-h gaps (µg/m³) | Downstream XGBoost val RMSE |
|---|---|---|
| none (+ train-median for residual NaN) | — | 34.36 |
| forward fill ≤ 6 h | 15.8 / 27.9 / 29.0 (covers only 25 % of 24-h gaps) | 34.02 |
| trailing 7-day same-hour mean | 33.0 / 32.9 / 34.4 (covers 99.6 %) | **33.92** |
| train median | 51.9 / 51.3 / 54.0 | — |
| linear interpolation (non-causal, reference only) | 10.7 / 20.7 / 34.5 | not allowed |

Forward fill reconstructs short gaps best, but it cannot fill long ones. The seasonal fill gives the lowest downstream validation error for both XGBoost and the Decision Tree, so it was selected (`imputation_choice.json`). The differences are small (about 0.4 RMSE), because rolling features already skip missing values. Any NaN still left is filled with the training-fold median inside the pipeline.

**Leakage audit** (`leakage_audit.csv`)

| Feature group | n | Verdict | Why |
|---|---|---|---|
| PM2.5 history (lags 1–168 h, past means, std, max, min, median, EWM, same-hour 7-day mean) | 24 | Safe | Built from stamps ≤ t−1 h by `shift(k ≥ 1)` on a complete hourly grid. A unit test corrupts t…t+23 and checks the features are unchanged. |
| Co-pollutant history (lag-1 h and 24-h means of 11 pollutants, PM ratio) | 24 | Safe | Past values only. Same-time values are excluded. |
| Missingness indicators | 3 | Safe | Windows end at t−1 h. |
| Weather up to issue time (ERA5) | 23 | Safe (proxy) | Stamps ≤ t−1 h. ERA5's delay is a caveat. |
| Weather over the target window (`pp_*`) | 6 | **Leaky, excluded** | Used only in the labelled oracle ablation. |
| Calendar, incl. Diwali distance | 13 | Safe | Known in advance. |
| Neighbour stations (same city, own station removed) and city coordinates | 5 | Safe | Values up to t−1 h only. |
| Station × month climatology | 1 | Safe if fitted per split | Re-estimated on train (for validation) and on train+val (for test). |
| AQI, AQI_Bucket | 0 | **Leaky, excluded** | Computed from same-time PM2.5. Never loaded. |
| Same-time and future PM2.5 | 0 | **Leaky, excluded** | Used only for the target. |
| Imputer, scaler, PCA | – | Safe | Inside the sklearn `Pipeline`, fitted on the training fold. |

The leakage tests (`tests/test_pipeline.py`) cover:
- features cannot see the issue hour or later, for all three imputers;
- targets are built from clock time across gaps;
- lags follow clock time;
- causal fills ignore the future;
- target windows are contained in their split;
- the climatology never uses evaluation targets;
- the rubric size checks.

**Splits and protocol.** Splits are chronological on the target window, and 424 rows whose window straddles a boundary were dropped.
- **dev phase:** fit on train (108k rows) and tune on validation (74k).
- **final phase:** refit the chosen configuration on train+val (182k) and score **once** on test (124k, 107 stations).

18 test stations, with 12,363 rows, have no train or validation history, and their errors are reported separately. Validation is not leave-station-out because the use case is forecasting at *existing* stations.

## 2. Model benchmarking

Models follow the course material:
- Decision-tree regression with variance-reduction splits (L14).
- Random Forest: bagging, bootstrap with `max_samples`, random `max_features` (L14).
- AdaBoost (L16). L16 presents AdaBoost for labels y ∈ {−1, +1} with ε_t = Σ misclassified weights and α_t = ½ ln((1−ε)/ε). For a continuous target we use **AdaBoost.R2** (Drucker 1997; sklearn `AdaBoostRegressor`). Each sample's loss is its absolute error divided by the largest error (linear, square or exponential). The learner's error is the weighted average of these losses, β = ε/(1−ε), sample weights are multiplied by β^(1−loss), and the final prediction is the **weighted median** of the learners, with weights ln(1/β).
- Gradient Boosting: base guess, then pseudo-residuals, a tree fitted on the residuals, and a learning-rate update (L16).
- XGBoost: listed as reading in L16.
- PCA: centring, covariance eigenvectors, variance maximisation (L17–18).

**Tuning on validation** (`tuning_results.csv`):

| Model | Selected setting (by validation RMSE) |
|---|---|
| Decision Tree | depth 12, min leaf 100 |
| Random Forest | 150 trees, max_features 0.6, min leaf 10, max_samples 0.5 |
| AdaBoost.R2 | depth-8 trees, linear loss, learning rate 0.1, **12 rounds** (stopped early on validation) |
| Gradient Boosting | depth 3, learning rate 0.1, 192 rounds (stopped early on validation) |
| XGBoost | depth 8, learning rate 0.05, 178 rounds (stopped early on validation) |

> **AdaBoost.R2 finding:** with a learning rate of 0.5 and 100 rounds, validation MAE was **55–58 µg/m³**, about twice persistence. The loss is normalised by the *largest* error in the round, and PM2.5 has extreme outliers, so most samples get a near-zero loss. Their weights collapse, and the resampled training sets become dominated by extreme episodes. Later learners then predict high, and the weighted median drifts upward: mean forecast 137 vs truth 103 in a diagnostic run. A learning rate of 0.1, with the number of rounds chosen on validation (staged predictions, `boosting_staged_validation.png`), fixed it, giving a validation MAE of 22.9.

**PCA.** Fitted inside the pipeline after median imputation and standardisation, on the training fold only. **48 of 92 components retain 95 % of the variance** (`pca_explained_variance.png`).

**Test results** (final models refit on train+val; test 2019-07-01 → 2020-07-01, n = 123,722 rows; µg/m³). `Top-5 %` means the observed value is at least the test 95th percentile (205 µg/m³).

| Model | MAE | RMSE | R² | MAE top-5 % | Bias top-5 % | MAE skill vs persistence |
|---|---|---|---|---|---|---|
| Persistence (last 24 h mean) | 17.10 | 32.48 | 0.78 | 72.2 | −26.3 | 0 % |
| Persistence (last hour) | 22.23 | 42.42 | 0.62 | 97.9 | −5.8 | −30 % |
| 7-day mean | 22.36 | 40.98 | 0.64 | 98.9 | −83.8 | −31 % |
| Seasonal climatology (station × month) | 35.93 | 52.70 | 0.41 | 93.3 | −84.7 | −110 % |
| Decision Tree | 17.26 | 31.09 | 0.79 | 72.2 | −50.8 | **−1.0 % (loses on MAE)** |
| Decision Tree (PCA) | 17.43 | 30.32 | 0.80 | 71.3 | −50.7 | −1.9 % |
| Random Forest | 15.70 | 27.58 | 0.84 | 65.7 | −48.5 | +8.2 % |
| Random Forest (PCA) | 16.22 | 28.32 | 0.83 | 67.1 | −48.1 | +5.1 % |
| AdaBoost.R2 | 16.28 | 29.08 | 0.82 | 69.5 | −54.5 | +4.8 % |
| AdaBoost.R2 (PCA) | 17.26 | 29.49 | 0.81 | 69.4 | −52.3 | −0.9 % |
| Gradient Boosting | 16.16 | **27.57** | 0.84 | **60.1** | −41.5 | +5.5 % |
| Gradient Boosting (PCA) | 16.82 | 29.29 | 0.82 | 67.7 | −48.3 | +1.6 % |
| **XGBoost** | **15.62** | 27.65 | 0.84 | 63.8 | −50.0 | **+8.6 %** |
| XGBoost (PCA) | 16.06 | 28.09 | 0.83 | 67.5 | −48.2 | +6.1 % |

Next-day calendar mean (issue 00:00 IST, n = 30,921): persistence has MAE 17.08 and RMSE 32.42. The best models are XGBoost with MAE 14.83 and RF with 14.93 / RMSE 25.45 (R² 0.86).

**Findings:**
- **Persistence is a hard baseline.** It beats the single Decision Tree on MAE, and two of the five PCA models do not beat it on MAE. Every ML model does beat it on RMSE (by 4–15 %), i.e. on the large errors.
- **XGBoost and Random Forest** give the lowest MAE. **Gradient Boosting** gives the lowest RMSE and the best error on the top 5 % of days.
- All models **under-predict severe days**: bias on the top 5 % ranges from −41 to −55 µg/m³. That is worse than persistence's −26, because the models pull extreme values back towards typical levels.
- **PCA increased MAE for every model under the tested paired settings** (MAE +0.2 to +1.0); PCA parameters were not independently tuned. Trees split on single meaningful features, and PCA mixes them into rotated linear combinations. It also strips out the low-variance but predictive directions; only the Decision Tree's RMSE improves slightly, through a smoothing effect.

**High-pollution classification**: test, PM2.5-only "Poor or worse" (> 90 µg/m³ next-24-h mean), positive rate 21.2 %. The model thresholds were chosen on validation; the persistence row below instead shows the fixed threshold of 90. Both rules are labelled separately in the CSV.

| Model | Type | Threshold | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| Persistence | thresholded baseline | 90 | 0.834 | 0.835 | 0.835 | 0.911 |
| Decision Tree | regressor > τ | 96 | 0.843 | 0.828 | 0.835 | 0.919 |
| Random Forest | regressor > τ | 96 | 0.856 | 0.857 | 0.856 | 0.936 |
| AdaBoost.R2 | regressor > τ | 94 | 0.838 | 0.859 | 0.849 | 0.928 |
| Gradient Boosting | regressor > τ | 96 | 0.836 | 0.857 | 0.847 | 0.935 |
| XGBoost | regressor > τ | 92 | 0.829 | 0.886 | 0.856 | 0.938 |
| Decision Tree | direct classifier | p > 0.42 | 0.785 | 0.887 | 0.833 | 0.913 |
| Random Forest | direct classifier | p > 0.50 | 0.839 | 0.875 | **0.857** | 0.935 |
| AdaBoost (SAMME) | direct classifier | p > 0.50 | 0.833 | 0.870 | 0.851 | 0.908 |
| Gradient Boosting | direct classifier | p > 0.42 | 0.797 | 0.908 | 0.849 | 0.935 |
| XGBoost | direct classifier | p > 0.46 | 0.825 | 0.891 | **0.857** | **0.939** |

Results at the fixed threshold of 90 or 0.5 are in `classification_test.csv`. Confusion matrices are in `confusion_matrices_test.png`. For example, the XGBoost classifier has TP 23,381, FP 4,973, FN 2,849 and TN 92,519.

**Classification findings:**
- Thresholded regressors and direct classifiers perform almost identically: F1 0.85–0.86 and PR-AUC 0.93–0.94.
- Persistence is only about 2 F1 points behind.
- A direct classifier is not clearly better here, because the 90 µg/m³ cut sits in the dense middle of the distribution, where the regressor's ranking is already good.
- The AdaBoost SAMME classifier has the lowest PR-AUC: its probability scores are coarse because it stopped after few rounds.

## 3. Additional analyses

### A. Feature ablation
This is a controlled comparison: the same hyper-parameters, the same rows and the same test period for every configuration, with only one feature group removed. DT, RF and XGB use all train+val rows. AdaBoost.R2 and GB, which are single-threaded, use a fixed 50 % subsample of train+val that is identical for every configuration. Their "Full" MAEs are therefore 16.16 and 16.26 here, against 16.28 and 16.16 in the benchmark. Source: `ablation_test.csv`, `ablation_delta_mae.png`.

Test MAE (µg/m³):

| Configuration (n features) | DT | RF | AdaBoost.R2 | GB | XGB |
|---|---|---|---|---|---|
| Full (92) | 17.26 | 15.70 | 16.16 | 16.26 | 15.62 |
| − PM2.5 history | 25.96 | 23.00 | 25.81 | 23.52 | 21.75 |
| − All pollutant information (PM2.5, co-pollutants, neighbour PM, climatology) | 30.87 | 29.26 | 30.88 | 29.48 | 28.82 |
| − Co-pollutant history | 17.17 | 15.60 | 16.25 | 16.33 | 15.46 |
| − Weather | 17.41 | 16.42 | 16.57 | 16.86 | 16.70 |
| − Calendar | 17.28 | 15.73 | 16.16 | 16.43 | 15.70 |
| − Neighbour stations & location | 17.07 | 15.63 | 16.15 | 16.03 | 15.52 |
| − Station climatology | 16.82 | **14.83** | 15.64 | 15.08 | **14.68** |
| Top-20 features (selected by train-only XGB gain) | 16.84 | 15.89 | 16.30 | 16.12 | 16.05 |
| + Perfect-prognosis weather (**oracle, not deployable**) | 16.95 | 15.20 | 16.07 | 15.92 | 15.02 |
| PCA, 95 % variance (48 components; benchmark) | 17.43 | 16.22 | 17.26 | 16.82 | 16.06 |

**What the ablation supports:**
- **PM2.5 history is indispensable.** Removing it adds 6–9.6 MAE. Removing all pollutant information nearly doubles the error (≈ 29–31): weather and calendar alone cannot forecast concentration levels.
- **Weather helps every model** (+0.15 to +1.1 MAE when removed). This is the clearest gain after PM2.5 history. Perfect knowledge of the target-day weather would cut MAE by a further 0.1–0.6, and top-5 % MAE by 2–5 µg/m³. That is the most a good NWP forecast could add.
- **Calendar features help slightly** (0.0 to +0.17 MAE when removed). Co-pollutant and neighbour features are **redundant**: removing them changes MAE by less than ±0.25, and sometimes slightly improves it. A compact top-20 feature set performs within ±0.4 of the full set.
- **Unexpected: the station climatology hurts** on test (−0.4 to −0.9 MAE when removed), even though permutation importance ranks it second. We checked this on **validation** (models fitted on train): removing it also improves XGB (21.38 → 20.82) and RF (21.89 → 20.98) and reduces their positive bias. The climatology is learned from the winter-heavy training years, so it pulls forecasts upward in cleaner periods. **Recommendation:** drop it, or replace it with a shrunk or recency-weighted version. The submitted models still include it, because the decision came from this analysis and not from the original validation protocol (see Limitations).
- **PCA is the worst "feature selection" option for every model:** see §2.

### E. Error analysis (test; MAE in µg/m³; full tables in `errors_by_*.csv`)

| Slice | n | Persistence | RF | XGB | GB | Who wins |
|---|---|---|---|---|---|---|
| Good (≤ 30) | 39,878 | **6.2** | 8.5 | 8.5 | 9.0 | persistence |
| Satisfactory | 39,485 | 11.4 | 11.5 | 11.5 | 11.8 | tie |
| Moderate | 18,129 | 17.8 | **15.4** | **15.4** | 16.6 | models |
| Poor | 9,522 | 25.6 | **19.9** | 20.2 | 21.8 | models |
| Very Poor | 12,803 | 42.2 | 28.2 | **27.5** | 28.8 | models (−35 %) |
| Severe (> 250) | 3,905 | 79.8 | 82.2 | 81.5 | **75.3** | only GB beats persistence |
| Winter | 32,571 | 25.9 | 21.3 | **21.0** | 22.0 | models |
| Post-monsoon | 20,696 | 29.0 | 27.0 | 27.5 | 27.4 | models, small margin |
| Pre-monsoon | 31,650 | **10.8** | 11.8 | 11.7 | 12.6 | persistence |
| Monsoon | 38,805 | 8.6 | 8.2 | **7.9** | 8.1 | models |
| COVID lockdown (25 Mar–31 May 2020) | 22,713 | **9.4** | 11.2 | 11.3 | 12.3 | persistence |
| Stations new in test | 12,363 | **11.1** | 14.0 | 14.6 | 16.2 | persistence |
| Issue 00 / 06 / 12 / 18 IST | ~31k each | 17.1 / 16.1 / 17.3 / 17.9 | 14.9 / 15.0 / 16.5 / 16.3 | 14.8 / 15.2 / 16.4 / 16.1 | — | models; midday and evening issues are hardest |

Persistence has a lower MAE than the model at **33 of 107 stations for RF and XGB**, 47 for AdaBoost, and 53–54 for GB and DT (`errors_baseline_wins.csv`).

**Interpretation:**
1. Errors grow with the pollution level (`errors_bias_and_stations.png`). Models add most value in the Moderate to Very Poor range and in winter, which is exactly where alerts matter.
2. On clean days the models carry a positive bias, because they learned a winter-heavy training distribution. They lose to persistence there and during the **COVID lockdown**, a regime shift with no precedent in training. The lockdown makes up 18 % of test rows and depresses the headline skill.
3. On **Severe** days all models under-predict by tens of µg/m³ (`errors_episode_timeseries.png`, winter 2019–20 at the most polluted station). Persistence lags each episode but is less shrunk.
4. **New stations** are better served by persistence: the station climatology falls back to city and network averages there, and those mislead.
5. Midday and evening issue times are harder than 00 and 06. At night the boundary layer is shallow and steady, so the next 24 h resemble the last 24 h more closely.

### F. Interpretability (grouped permutation importance, 20k test rows, 3 repeats; increase in test MAE when a group is permuted jointly)

| Group | DT | RF | AdaBoost.R2 | GB | XGB |
|---|---|---|---|---|---|
| PM2.5 history | 33.4 | 34.1 | 35.7 | 29.2 | 30.5 |
| Station climatology | 2.5 | 2.2 | 1.8 | 5.4 | 5.7 |
| Weather (to issue time) | 2.7 | 2.4 | 2.1 | 2.9 | 3.3 |
| Calendar | 0.3 | 0.2 | 0.2 | 0.7 | 0.7 |
| Neighbour stations | −0.1 | 0.3 | 0.0 | 0.2 | 0.3 |
| Co-pollutants | 0.0 | 0.2 | 0.0 | 0.0 | 0.2 |
| Missingness | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

The top single features agree across all five models: `pm25_ewm12h` (exponentially weighted recent PM2.5), `clim_station_month` and `pm25_lag1h`. After those come weather features: precipitation sum, wind speed, ventilation, boundary-layer height and temperature (`feature_permutation_importance.png`).

**Partial dependence** (`partial_dependence.png`, XGBoost, 2nd → 98th percentile):
- More rain in the past 24 h lowers the forecast (70.7 → 66.9; wet scavenging).
- Warmer air lowers it (76.3 → 68.4; cold air means winter inversions).
- Higher relative humidity lowers it slightly (71.6 → 69.7).

These are physically sensible. The responses to wind speed and BLH are almost flat once PM2.5 history is known, and the forecast even rises slightly as BLH increases. That is a marginal-plot artefact of strongly correlated features (BLH tracks season and dry pre-monsoon dust), not a causal effect.

What the importance results support:
- The forecast is mostly persistence-plus-correction.
- Weather and climatology supply the correction.
- Co-pollutants, neighbours and missingness flags are largely redundant once own-station PM2.5 history is present.
- Permutation importance understates groups that are correlated with another group. The ablation, which retrains the models, is the complementary test.

## 4. UI
`streamlit run app/streamlit_app.py`. See README §5. Example check (`src/predict.py`): station DL007 (Delhi), issue time 2019-11-03 00:00, test period, observed next-24-h mean 545 µg/m³.

| | DT | RF | AdaBoost.R2 | GB | XGB | Persistence |
|---|---|---|---|---|---|---|
| Forecast (µg/m³) | 392 | 313 | 404 | 295 | 275 | 319 |
| Direct classifier P(> 90) | 1.00 | 0.95 | 0.88 | 0.98 | 0.99 | — |

All models issue a "Severe" alert, but every one under-predicts the extreme early-November 2019 Delhi episode.

## 5. Limitations and requirements not fully met
- **Weather is ERA5 reanalysis up to the issue time.** That is a proxy for observations available in real time. No archived NWP *forecasts* exist for 2015–2020 in a free API. The ablation's "perfect-prognosis" row is an illustrative oracle comparison, not a proven upper bound on forecast improvements.
- **Station-level meteorology is matched at city level**, because CPCB station coordinates are absent from the Kaggle files. Neighbour features are therefore same-city only.
- **No fire, satellite or traffic data** (FIRMS needs a key). Stubble-burning episodes in Oct–Nov are only seen through PM2.5 history.
- The **daily-only design (76k rows) fell short of 100k**, hence the documented station-hour design. Overlapping 6-hourly windows mean the rows are not independent, and the effective sample size is smaller.
- The **test year contains the COVID lockdown**, a regime shift that cannot be learned. It is reported separately.
- **Extremes are under-predicted.** Quantile or extreme-value losses were not tried.
- Validation is for **existing stations**. Leave-station-out or leave-city-out evaluation was not done; only the 18 new-in-test stations give a hint.
- **Efficiency timing caveat.** The `AdaBoostR2` training time in `efficiency.csv` (2,675 s) was inflated because the laptop slept during the run. The identical PCA-variant fit took 102 s, which is representative. The other timings: DT 12 s, RF 56 s (16 cores), GB 638 s (single-threaded), XGB 6 s. Model sizes: RF 42 MB, the rest ≤ 1 MB.
- **The station-climatology feature degrades accuracy** (ablation, confirmed on validation). The models were not retrained without it; doing so is the first recommended improvement.
- **Tuning grids were small** (2–6 configurations per model) because of compute limits on a laptop.
