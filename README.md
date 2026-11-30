# Predicting Air Quality: next-24-hour PM2.5 forecasting for Indian CPCB stations

A machine learning course project. Given the hourly air-quality history of a monitoring station, the models forecast
the **mean PM2.5 over the next 24 hours** (regression) and whether it will **exceed 90 µg/m³** (high-pollution alert).
Decision Tree, Random Forest, AdaBoost.R2, Gradient Boosting and XGBoost are benchmarked, each with and without PCA,
against simple baselines. A Streamlit app lets you replay forecasts for any station and date.

📄 **Full write-up: [`reports/6_Tarot-Club.pdf`](reports/6_Tarot-Club.pdf)**

## Results at a glance

Test period: 1 Jul 2019 – 1 Jul 2020 (123,876 forecasts, 107 stations).

| Model | MAE (µg/m³) | RMSE | R² |
|---|---|---|---|
| Persistence baseline (last 24 h mean) | 17.14 | 32.56 | 0.77 |
| Decision Tree | 16.81 | 30.97 | 0.80 |
| AdaBoost.R2 | 15.95 | 29.44 | 0.82 |
| Gradient Boosting | 15.24 | 27.21 | 0.84 |
| Random Forest | 14.92 | 27.18 | 0.84 |
| **XGBoost** | **14.67** | 27.58 | 0.84 |

- XGBoost, Random Forest and Gradient Boosting are close; XGBoost also trains fastest (9 s).
- PCA increased overall test MAE for all five models (it shortened training for most and slightly improved some top-5% error metrics).
- Recent PM2.5 history drives the forecasts. Weather, calendar and neighbouring stations add little.
- All models under-predict severe episodes by roughly 70–80 µg/m³. On the top 5% of cases Random Forest, Gradient Boosting and
  XGBoost still have lower MAE than persistence, but a much stronger negative bias.
- Alert detection (> 90 µg/m³): F1 0.86 both for thresholded XGBoost regression and for the direct XGBoost classifier; the
  direct classifier has higher recall (0.90 vs 0.85), the thresholded regression higher precision (0.87 vs 0.82).

## Getting started

Requires Python 3.12 and [Git LFS](https://git-lfs.com) (data, tables and saved models are stored with LFS).

```bash
git clone <repo-url>
cd <repo-folder>
git lfs pull

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt
```

### Run the app

```bash
streamlit run app/streamlit_app.py
```

The app loads the saved models; it does not retrain. Choose a city, station, date and issue hour (00/06/12/18 IST)
to see the five model forecasts, the PM2.5 band, the alert votes and the observed values for comparison.

### Reproduce everything from scratch

```bash
python src/download_data.py      # CPCB data (via Kaggle) + ERA5 weather (Open-Meteo)
python src/build_dataset.py      # cleaning, features, targets, splits
python src/imputation_study.py   # compares imputation strategies
python src/eda.py                # EDA figures, missingness, leakage audit
python src/train.py              # tuning, final fit, test scores (about 1–2 h)
python src/analysis.py           # ablation, error analysis, interpretability (about 1 h)
python src/make_report.py        # regenerates reports/RESULTS_TABLES.md
# Report PDF: open reports/report_source.html in Chrome/Edge and print to PDF (A4, no headers/footers)
python -m pytest -q tests        # unit tests
```

On Windows PowerShell, run `$env:PYTHONIOENCODING="utf-8"` first. Most of the time goes to the single-threaded
scikit-learn Gradient Boosting and AdaBoost fits.

## Task definition

| | |
|---|---|
| **Issue times** | 00:00, 06:00, 12:00, 18:00 IST. Features use only data stamped at least 1 h before. |
| **Target** | Mean PM2.5 of the next 24 hours (at least 18 of 24 hours observed). Targets are never imputed. |
| **Alert** | Target > 90 µg/m³ (lower edge of the "Poor" PM2.5 band). This is **not** the official multi-pollutant AQI. |
| **Split** | Chronological. Train to 30 Sep 2018, validation to 30 Jun 2019, test 1 Jul 2019 – 1 Jul 2020. |
| **Dataset** | 306,723 forecasts, 107 stations, 26 cities, 91 features. |

**Features:** PM2.5 history, co-pollutant history, ERA5 weather up to the issue time, calendar and Diwali distance,
neighbouring stations, missing-data counts. Weather during the target window and the official AQI are excluded to
prevent leakage.

## Project structure

```
app/streamlit_app.py     Streamlit UI
src/                     pipeline code
  config.py                task definition, split dates, city coordinates
  download_data.py         data acquisition
  data_prep.py             quality control (stuck sensors, spikes, units)
  features.py              leakage-safe features and targets (shared by training and the app)
  build_dataset.py         dataset assembly and splits
  imputation_study.py      imputation comparison
  eda.py                   EDA and leakage audit
  modeling.py              model definitions, pipelines, metrics
  train.py                 tuning, final fit, classification
  analysis.py              ablation, error analysis, interpretability
  predict.py               inference used by the app
  make_report.py           generates reports/RESULTS_TABLES.md
models/                  saved pipelines and meta.json (versions, hashes)
outputs/figures/         figures used in the report
outputs/tables/          every result as CSV/JSON
reports/6_Tarot-Club.pdf project report (source: reports/report_source.html)
reports/RESULTS_TABLES.md  all generated result tables (auto-generated, do not edit by hand)
tests/                   pytest suite
```

## Analyses (course requirement)

| Analysis | Where |
|---|---|
| **A. Feature analysis and ablation** | `outputs/figures/ablation_delta_mae.png`, `outputs/tables/ablation_*.csv` |
| **E. Error analysis** | `outputs/figures/errors_*.png`, `outputs/tables/errors_*.csv` |
| **F. Interpretability** | `outputs/figures/grouped_permutation_importance.png`, `partial_dependence.png` |

Model efficiency (`outputs/tables/efficiency.csv`) and visualisations of data and predictions are also included.

## Data sources

- **CPCB hourly air quality, 2015–2020**: [Kaggle `rohanrao/air-quality-data-in-india`](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) (CC0; original data from [CPCB](https://cpcb.nic.in/)).
- **Weather**: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis, CC BY 4.0; © Copernicus C3S/ECMWF).
- **Diwali dates**: public lunar calendar.

## Limitations

- ERA5 is a delayed reanalysis used retrospectively. Only values stamped before the issue time are used, but historical timestamps do
  not prove they would have been available in real time, so this is a retrospective study, not a live forecasting system.
- Weather is matched at city level because the dataset has no station coordinates.
- Consecutive forecasts overlap by 18 hours, so errors are correlated. Results are from a single run, without confidence intervals.
- The test period is cleaner than validation (it includes the 2020 COVID lockdown) and had been inspected in an earlier version of the project, so it is not a perfectly untouched holdout.
- Direct classifiers reuse the regression hyper-parameters rather than a separate search.