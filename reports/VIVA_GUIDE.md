# Viva guide for the air-quality forecast

**Opening explanation.** At four fixed times each day, we forecast the average PM2.5 concentration a station will experience over the next 24 hours. We also estimate whether the average will exceed 90 µg/m³. The forecast serves as a station-level early-warning experiment. Past-only ERA5 is a retrospective weather proxy.

| Likely question | Answer to explain in your own words |
|---|---|
| Why four forecasts per day? | Midnight alone yielded 76,645 eligible cases. The four issue hours give 306,723 cases covering 107 stations, 26 cities and several seasons, with 91 features. Adjacent target windows overlap by 18 hours. |
| What data can a 12:00 forecast see? | Station measurements through the hour stamped 11:00. Verification uses 12:00 through 11:00 the following day. It needs 18 measured future hours. |
| What changed after the leakage review? | A sensor decision can only use evidence already observed. Six identical readings can mark the sixth as stuck, but the first five were already available. Sudden jumps are retained. Target-derived climatology was removed from model inputs. |
| How do you handle a missing hour? | Reindex the station to an hourly clock. A one-hour lag then refers to the previous clock hour even if a measurement is missing. Compare causal filling on training and validation data. Leave the target unimputed. |
| Why can ERA5 overstate operational performance? | A weather record stamped before issue time may be published days later. Operational validation would need archived weather forecasts or observations with recorded arrival times. |
| What does each tree model add? | A single tree learns threshold splits. A forest averages trees trained with randomized samples and feature choices. AdaBoost.R2 reweights difficult regression cases. Gradient Boosting fits successive residual corrections. XGBoost uses regularized boosting with gradient and curvature information. |
| Why test PCA on trees? | PCA rotates scaled features into directions of high variance. It can compress redundant inputs, but rotation also changes the thresholds a tree needs. Compare paired PCA and original-feature runs. |
| How are models chosen? | Tune on the chronological validation period, then refit on train plus validation. Keep each target window within its split. The original team had seen the historical test period, which limits claims of independent confirmation. |
| Why report two kinds of alert? | The regressor supplies both a concentration and a thresholded alert. A direct classifier estimates event probability. Compare precision, recall, F1 and average precision. State whether the threshold is fixed or selected on validation. |
| Why show persistence? | Yesterday's 24-hour average may already be a strong prediction. Relative MAE improvement is 100 × (1 − model MAE / persistence MAE). Seasonal climatology adds a station/month reference. |
| What would worry a pollution board? | Large errors during the most polluted episodes and missed alerts. Compare top-5% MAE, signed bias and recall with overall performance. MAE and RMSE use µg/m³. |
| Can feature importance prove wind caused a change? | Shuffling measures predictive dependence. Correlated history and weather can share information. Partial dependence can evaluate uncommon feature combinations. |
| What does a new station mean? | Its station ID was absent from the final training partition. It can still have recent local observations and share weather with other stations in its city. |

**Demo walkthrough.** Pick Delhi and a test-period issue time. Explain the forecast horizon, the median of five models and the PM2.5 alert. Toggle PCA, distinguish observed verification from inputs, then show station replay and the known/new-station benchmark views.

**Individual contribution.** Each member should identify a file, decision or experiment they personally worked on and explain how they checked it. The repository does not establish individual ownership.

<!-- corrected-results -->
## Corrected run findings

XGBoost had the lowest validation RMSE among the five original-feature regressors (33.06 µg/m³). On historical test issues its MAE was 14.67, compared with 17.14 for persistence. Its RMSE was 27.58 µg/m³ and R² was 0.838.

For the highest 5% of observed test targets, XGBoost had MAE 68.91 µg/m³ and signed bias -57.54 µg/m³ (forecast minus observed).

The UI's fixed median of five had MAE 14.79 µg/m³.

Training run 2026-11-21T22:49:45.822958+00:00. [Full results](RESULTS_TABLES.md)
