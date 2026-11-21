> **LEGACY DOCUMENT — NOT UPDATED RESULTS.** This document describes the original pre-fix pipeline and its old models. Causal QC and climatology-input removal changed the dataset/model inputs. Retraining and regenerating results are pending. Read [../HANDOFF.md](../HANDOFF.md) and the current README first. Do not use the numbers or old leakage claims below for the corrected submission.

# Viva guide

Each team member should be able to answer every question below. The numbers come from `REPORT.md` and `RESULTS_TABLES.md`.

## 1. Problem and dataset (≈ 2 min pitch)
- **Goal.** Act as a pollution control board's early warning. At a fixed issue time, forecast each station's **mean PM2.5 over the next 24 hours**, and flag whether it will exceed **90 µg/m³**. 90 µg/m³ is the lower edge of the "Poor" band of the PM2.5 sub-index of the Indian AQI, which uses 24-h averages.
- **Data.**
  - CPCB hourly station data (Kaggle compilation, CC0): 2.59 M rows, 110 stations, 26 cities, 2015–2020, 12 pollutants.
  - ERA5 hourly weather (Open-Meteo, CC BY 4.0) for each city's nearest grid cell, with 10 variables including boundary-layer height.
- **Why station-hour rows?** The pure next-day design gives only 76,417 eligible station-days, below the required 100k. Issuing at 00/06/12/18 IST gives **305,796 rows**, and the **91 engineered features** are verified by code. The 00:00 subset *is* the next-day forecast and is reported separately.
- **Why 4 issue times and not 24?** Hourly issues would create heavily overlapping, almost duplicate target windows (23 of 24 hours shared) and multiply the compute cost. Four issues still cover the daily cycle, and all stations, seasons and years are kept.

## 2. Leakage — the questions examiners love
- **What exactly is the target?** The mean of the PM2.5 records stamped t … t+23 h, needing at least 18 valid hours. It is computed on the raw cleaned series and is never imputed.
- **How do you stop gaps shifting the horizon?** Each station is re-indexed to a *complete* hourly grid before any `shift` or `rolling`, so `shift(24)` always means 24 clock hours. The tests in `tests/test_pipeline.py` prove this.
- **How do you know rolling windows do not include the current hour?** Every window is `s.shift(1).rolling(w)`. A test corrupts every value from t onward and checks that the features at t do not change.
- **Is AQI used?** No. AQI and AQI_Bucket are computed from same-time PM2.5, so they are never loaded.
- **Weather leakage?** Only weather up to t−1 h is used. Observed weather for the target day (`pp_*`) appears only in a clearly labelled oracle ablation. Caveat: ERA5 is a reanalysis published about 5 days late, used here as a proxy for observations available in real time.
- **Imputation leakage?** Only causal fills are used: forward fill and the trailing 7-day same-hour mean. Interpolation was rejected because it uses the next valid value. The imputer medians, scaler and PCA sit inside an sklearn `Pipeline`, so they are fitted on the training fold only.
- **Splits.** Chronological on the target window: train ≤ 2018-09-30, validation to 2019-06-30, test to 2020-07-01. 424 rows whose window straddles a boundary were dropped. Tuning uses validation only. The final models are refit on train+val and scored on test **once**.
- **Station climatology** (station × month mean) is a learned feature and the seasonal baseline. It is re-estimated on the training portion of each phase.
- **Spatial dependence.** We forecast for *known* stations, so a time split is the right design. Because every test row is later in time than every training row, correlated neighbouring stations cannot leak future information.

## 3. Cleaning and missingness
- **Faulty readings:**
  - stuck sensors: ≥6 identical hours (9,248 PM2.5 readings);
  - isolated uncorroborated spikes: more than 3× both neighbouring hours, more than 150 above them, and no other station in the city above 50 % of the value (427 removed, 75 corroborated spikes kept);
  - no negatives;
  - analyser-ceiling values of 1000 kept as genuine.
- **Missingness is informative.** It is highest in the monsoon and in early years. The next hour is more likely missing after very clean or Severe hours. That is why the missingness-count features exist; the ablation and importance analysis show they add little.
- **Imputation choice.** Forward fill reconstructs short gaps best (MAE 15.8 for 1-h gaps) but cannot fill long gaps. The seasonal fill gives the lowest downstream validation RMSE, so it was chosen.

## 4. Algorithms (link each to the lectures)
- **Decision tree regression (L14).** Split to maximise variance reduction, Var(parent) − Σ wᵢ Var(childᵢ). A leaf predicts the mean of its samples. Tuned: max_depth 12, min_samples_leaf 100, which acts as pre-pruning (L15 covers cost-complexity pruning).
- **Random Forest (L14).** Bagging: bootstrap samples (max_samples 0.5), a random subset of features at each split (max_features 0.6), and the average of 150 trees. It cuts the variance of deep trees.
- **AdaBoost (L16) → AdaBoost.R2.** The lecture version is for ±1 labels (weighted error ε, learner weight α = ½ ln((1−ε)/ε), sample weights ∝ exp(−α y h)). For regression, R2:
  1. Computes each sample's loss as |error| / max|error|.
  2. Averages these with the sample weights to get ε, and sets β = ε/(1−ε).
  3. Down-weights well-predicted samples by β^(1−loss), and fits the next tree on a weighted bootstrap.
  4. Predicts with the **weighted median** of the trees (weights ln 1/β).

  **Our finding:** with learning rate 0.5, normalising by the maximum error with extreme PM2.5 outliers drives the weights onto extreme episodes. The median then drifts high: validation MAE 55–58. A learning rate of 0.1 plus early stopping on validation (12 rounds) gives 22.9.
- **Gradient Boosting (L16).** Start from the mean, fit a tree to the pseudo-residuals (for squared loss, y − ŷ), and add learning_rate × tree. Depth 3, learning rate 0.1, 192 rounds chosen on validation.
- **XGBoost (L16 reading).** Gradient boosting with a second-order Taylor expansion of the loss, L1/L2 regularisation of the leaf weights, histogram splits and column subsampling. Depth 8, learning rate 0.05, 178 rounds (early stopping on validation).
- **PCA (L17–18).** Centre and standardise the data, form the covariance matrix, take its eigenvectors, and keep the top-k directions of maximum variance (equivalently, minimum reconstruction error). 48 of 92 components keep 95 % of the variance. It is fitted on the training fold only.
  **Why PCA hurt every model:** trees use single-feature thresholds. Rotating the features mixes the strong PM2.5-history features with noise, and the low-variance directions that PCA drops can still be predictive. PCA is unsupervised: it maximises the variance of X, not its correlation with y.
- **Direct classifiers.** DecisionTreeClassifier, RandomForestClassifier, AdaBoostClassifier (SAMME, i.e. the lecture's discrete AdaBoost), GradientBoostingClassifier and XGBClassifier, with thresholds chosen on validation for the best F1.

## 5. Metrics and headline results
- **Regression:** MAE (typical error), RMSE (penalises big misses), R², bias, and MAE on the top 5 % of days (≥ 205 µg/m³).
- **Classification:** precision, recall, F1, PR-AUC and the confusion matrix. Accuracy is not reported because of the 21 % positive rate.
- **Test results:**
  - Persistence: MAE 17.10, RMSE 32.48.
  - **XGBoost: MAE 15.62** (8.6 % better), RMSE 27.65, R² 0.84.
  - RF: MAE 15.70.
  - GB: best RMSE 27.57 and best top-5 % MAE 60.1.
  - The Decision Tree **loses** to persistence on MAE (17.26).
  - PCA versions are 0.2–1.0 MAE worse.
- **Classification:** F1 0.85–0.86 and PR-AUC 0.93–0.94 for both thresholded regressors and direct classifiers, against F1 0.835 and PR-AUC 0.911 for persistence.

## 6. Analyses — what to say
- **Ablation (A).** Retrain each model with one feature group removed (same rows, same hyper-parameters).
  - Without PM2.5 history, MAE rises by 6–9.6; without any pollutant information it is about 29–31.
  - Weather removal costs 0.15–1.1 MAE. Perfect target-day weather (oracle) would gain only 0.1–0.6 more.
  - Co-pollutants and neighbours are redundant (±0.25), and the top-20 features are within ±0.4 of the full set.
  - **Surprise:** removing the station climatology *improves* MAE (XGB 15.62 → 14.68), and this is confirmed on validation (21.38 → 20.82). It is learned from winter-heavy years and biases forecasts upward. We report this instead of quietly re-tuning on test.
- **Error analysis (E):**
  - Error rises with severity.
  - Models win clearly in the Moderate to Very Poor range and in winter, cutting Very Poor MAE by 35 % against persistence.
  - Models lose on clean days, during the pre-monsoon, during the COVID lockdown (an unseen regime shift) and at the 18 stations new in test.
  - Only GB beats persistence on Severe days.
  - All models under-predict extremes, with a bias of −41 to −55 on the top 5 %.
- **Interpretability (F).**
  - **Grouped** permutation importance permutes all columns of a group with the same row shuffle. This avoids the correlated-feature problem of single-feature importance.
  - PM2.5 history dominates every model (+29 to +36 MAE when permuted), followed by climatology and weather.
  - Partial dependence: rain and higher temperature lower the forecast, which is physically right (wet scavenging; winter inversions).
  - The flat BLH and wind curves are explained by correlation with PM2.5 history and with the season.

## 7. Likely tricky questions
- **"Your model barely beats persistence — is it useful?"** On average the gain is 8.6 % in MAE and 15 % in RMSE. In the episodes that matter for warnings (Poor and Very Poor) the gain is 20–35 %. On clean days persistence is better, and we report that honestly. An operational system could blend the two.
- **"Why not a random split?"** Neighbouring hours and stations are correlated, so a random split leaks the future and inflates the scores.
- **"Why does validation have more pollution than test?"** Validation contains the winter of 2018–19. The test year contains the monsoon and the 2020 lockdown, so the positive rate is 41 % against 21 %.
- **"Why threshold 90 and not the official AQI?"** The official AQI is the maximum over several pollutant sub-indices. We forecast PM2.5 only, so we use its sub-index band and label it as PM2.5-only.
- **"Thresholded regressor or direct classifier?"** They are equivalent here (F1 0.856 against 0.857). A direct classifier optimises the decision boundary itself. A regressor gives one model for both tasks, plus a magnitude that can be explained to users.
- **"What would you do next?"** Quantile or extreme-aware losses for severe days, NWP forecast weather, FIRMS fire counts for stubble burning, station coordinates for proper spatial neighbours, leave-city-out evaluation, and a hybrid of persistence and the model.

## 8. Live demo script
1. Run `streamlit run app/streamlit_app.py`.
2. Choose Delhi, station DL007, 2019-11-03, 00:00. The banner says this is a test-period replay.
3. Point out:
   - the five model forecasts (275–404) against the observed 545;
   - all five direct classifiers alerting;
   - the observation chart, where the dashed 24 h are shown for verification only.
4. Switch to the "Station replay" tab to show the test-period forecast series and per-model MAE at that station.
5. Switch to the "Benchmark results" tab to show the tables and figures.
