# Predicting Air Quality — next-24-hour PM2.5 forecasting for CPCB stations (India)

This project studies next-24-hour PM2.5 forecasting at CPCB stations and high-pollution alerts using historical data. It covers five course models (Decision Tree, Random Forest, AdaBoost.R2, Gradient Boosting and XGBoost), each with and without PCA. They are compared against persistence and seasonal baselines. The repo also includes the three graded analyses and a Streamlit demo for replaying past forecasts.

* Rubric → output map: [`reports/REPORT.md`](reports/REPORT.md)
* Viva guide: [`reports/VIVA_GUIDE.md`](reports/VIVA_GUIDE.md)
* Every results table, auto-generated: [`reports/RESULTS_TABLES.md`](reports/RESULTS_TABLES.md)

> **Completed training (22 November 2026):** full retraining, imputation selection, EDA, all three analyses, and the narrative/results reports are complete. All **38 tests passed with no skips**, including real forecast and Streamlit control checks (`outputs/forecast-tests.xml`). Training run: `2026-11-21T22:49:45.822958+00:00`. This branch contains the regenerated artifacts. After installing dependencies and running `git lfs pull`, open the demo with `Open-forecast.cmd`; this loads saved models without retraining.

## 1. Task definition

| Item | Definition |
|---|---|
| Unit | Station × issue time (chronological evaluation; known and new stations reported separately) |
| Timezone | IST (Asia/Kolkata, UTC+05:30) for CPCB data and weather |
| Timestamp convention | A record stamped `h` is the average for hour `h..h+1`. This was verified: the Kaggle `station_day` value equals the mean of hourly stamps 00:00–23:00 for all 86,410 matching days. |
| Issue time `t` | 00:00, 06:00, 12:00 and 18:00 IST every day. Features use only records stamped ≤ `t − 1 h`. |
| Target | Mean of the hourly PM2.5 records stamped `t … t+23 h`, i.e. the next 24 hours |
| Valid target | At least 18 of those 24 hours observed (75 % completeness). Targets come from the cleaned raw series and are never imputed. |
| Eligible row | Valid target, plus at least 12 valid PM2.5 hours in the 24 h before issue (so persistence is defined) |
| Classification | `target > 90 µg/m³`. 90 is the lower edge of the "Poor" band of the PM2.5 sub-index of the Indian National AQI, which is defined on 24-h means — the same averaging period as the target. **This is a PM2.5-only category, not the official multi-pollutant AQI.** |
| Splits (target window wholly inside) | train: until 2018-09-30 · validation: 2018-10-01 → 2019-06-30 · test: 2019-07-01 → 2020-07-01 |

**Why not daily rows only?** The brief started from a next-day calendar-mean forecast. The corrected dataset has **76,645** eligible station-days at issue hour 00:00. That is below the 100,000-row rule, so the design was changed to the fixed-horizon station-hour setup above.
The original next-day task is exactly the 00:00 IST subset, and it is reported separately (`outputs/tables/regression_test_nextday_00IST.csv`).

**Verified dataset size** (`build_dataset.py` asserts it and writes `outputs/tables/dataset_summary.json`):
**306,723 rows × 91 engineered model inputs**. Climatology is retained only as a seasonal baseline. The rows cover 107 stations in 26 cities from 2015-01 to 2020-06, split train 108,714 / val 74,133 / test 123,876.

Cleaning never revises earlier readings using future run length or the next hour. A suspected constant PM sensor is masked only from its sixth consecutive identical clock-hour onward; missing hours reset the run. Abrupt spikes are reported and retained because they may be real episode onsets. Targets use this same causal QC and are never imputed.

This is a retrospective study: lagged ERA5 is a proxy, not proof that weather was published at the issue time. Target-window weather is excluded from deployed model inputs and appears only in a labelled oracle experiment. The historical test period was already inspected in the original project and review; revised results are a re-evaluation, not an independent untouched holdout.

## 2. Data sources

| Source | What | Licence / caveats | Join rule |
|---|---|---|---|
| Kaggle *Air Quality Data in India (2015-2020)*, `rohanrao/air-quality-data-in-india` v12 — <https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india>; original data from CPCB <https://cpcb.nic.in/> | `station_hour.csv` (2,589,083 rows, 110 stations, 12 pollutants), `stations.csv` | CC0 Public Domain. Compiled from CPCB's CCR portal. There are no station coordinates, and values are capped at the analyser range (PM 1000, gases 200–500). | Primary key: `StationId` + `Datetime` (IST) |
| Open-Meteo Historical Weather API (ERA5 reanalysis) — <https://open-meteo.com/en/docs/historical-weather-api> | Hourly 2 m temperature, RH, dew point, surface pressure, precipitation, 10 m wind speed/direction, cloud cover, shortwave radiation and **boundary-layer height**, 2014-12-01 → 2020-07-02, 48,984 h per city | Data CC BY 4.0 (Open-Meteo); ERA5 © Copernicus C3S/ECMWF. ERA5 is a reanalysis released with about 5 days' delay, so here it stands in for the observations or NWP analysis that would be available at issue time. | Nearest ERA5 0.25° grid cell to the **city centre** (`src/config.py:CITY_COORDS`). City-level matching is used because station coordinates are not in the dataset. The grid cells used are in `data/raw/openmeteo_era5/_grid_cells.json`. |
| Diwali dates 2015-2020 | Calendar feature for firecracker spikes | Public lunar calendar | By date |

Not used: NASA FIRMS fires (needs an API key) and Sentinel-5P, MODIS and CAMS (not needed to meet the rubric). These are listed as limitations.

## 3. How to reproduce

Install Git LFS and run `git lfs pull` after cloning; CSV, Parquet and saved models use LFS. Use Python 3.12 (local checks used 3.12.14).

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.lock.txt  # captured Python 3.12 environment; requirements.txt lists minimums

python src/download_data.py           # CPCB via kagglehub (no login needed) + ERA5 via Open-Meteo  (~2 min)
python src/build_dataset.py           # QC, features/targets for 3 imputation strategies, rubric checks (~4 min)
python src/imputation_study.py        # compare causal imputation strategies -> chooses one   (~1 min)
python src/eda.py                     # EDA figures, missingness tables, leakage audit       (<1 min)
python src/train.py                   # tuning on val, final fit on train+val, test scores, classifiers (~1-2 h on a laptop)
# PowerShell, before running scripts: $env:PYTHONIOENCODING="utf-8"
python src/analysis.py                # ablation, error analysis, interpretability          (~1 h)
python src/make_report.py             # collects all tables into reports/RESULTS_TABLES.md
python -m pytest -q tests             # leakage, model serialization, and app tests; forecast tests skip until retraining
streamlit run app/streamlit_app.py    # demo UI
```

Most of the runtime is the single-threaded scikit-learn Gradient Boosting and AdaBoost fits. The local corrected run is complete. Opening the app only loads saved models; it does not train again. `models/meta.json` records package versions and source/data hashes. PCA variants use parameters selected without PCA as a paired comparison, not independent tuning. Direct classifiers inherit the corresponding regression parameters except for XGBoost early stopping; this is not an exhaustive classifier search.

## 4. Repository layout

```
src/config.py            task definition, split dates, thresholds, city coordinates
src/download_data.py     data acquisition
src/data_prep.py         loading + quality control (stuck sensors, spikes, ranges, units)
src/features.py          leakage-safe features and timestamp-based targets (one code path for training AND the app)
src/build_dataset.py     dataset assembly, splits, rubric verification
src/imputation_study.py  imputation comparison
src/eda.py               EDA, missingness, leakage audit
src/modeling.py          model zoo, pipelines (imputer -> scaler -> [PCA] -> model), metrics, climatology
src/train.py             benchmark (regression + classification), saved models
src/analysis.py          (A) ablation, (E) error analysis, (F) interpretability
src/predict.py           inference service used by the app
src/make_report.py       auto-generated results tables (requires current training and analyses)
src/provenance.py        model compatibility checks and training provenance
HANDOFF.md               current status and teammate continuation instructions
app/streamlit_app.py     UI
tests/                   pytest suite
data/raw, data/processed downloaded and derived data
models/                  saved pipelines (reg_*, reg_*_pca, clf_*), meta.json, climatology
outputs/tables, outputs/figures, outputs/*.log, outputs/predictions_test.parquet
reports/                 REPORT.md, VIVA_GUIDE.md, RESULTS_TABLES.md
```

## 5. Streamlit app

`streamlit run app/streamlit_app.py`. Pick a city, a station, an issue date and an issue hour (00/06/12/18 IST). The app then:

1. Rebuilds the features from data available before the issue time, using the same `features.station_features` code as training.
2. Runs the five saved regressors (optionally the PCA variants as well) and the five direct classifiers, plus the persistence, seasonal-climatology and 7-day-mean baselines.
3. Shows the forecast, its PM2.5 band, the number of classifiers raising an alert, and a model-comparison table and chart.
4. Plots the last 7 days of observations. The 24 hours being forecast are drawn dashed and labelled "verification only".
5. Clearly labels the forecast as a **historical replay** and says whether the issue time falls in the train, validation or test period.

Extra tabs show the station's whole test-period replay and the benchmark tables and figures. `tests/test_app.py` runs the app headlessly through Streamlit's `AppTest` and checks that it renders a forecast.
