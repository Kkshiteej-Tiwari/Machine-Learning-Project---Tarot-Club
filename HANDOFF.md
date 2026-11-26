# Team handoff: causal preprocessing fixes

## Local completion — 22 November 2026

The pending computation below has now been completed locally: imputation selection (forward fill), EDA, 10 regression variants, five classifiers, the climatology baseline, all three analyses, and regenerated narrative/results reports. The training run is `2026-11-21T22:49:45.822958+00:00`; `outputs/analysis_manifest.json` links all three analyses to this run.

Final verification: **38 passed, zero skipped**, recorded in `outputs/forecast-tests.xml`. The initial final-test attempt encountered Windows permissions on shared pytest temporary/cache folders. Verification succeeded using a fresh workspace temporary directory and disabling pytest's shared cache. If affected, run `python -m pytest -q -p no:cacheprovider tests --basetemp=.pytest-local-tmp` from this repository, ensuring that directory is writable by your account. Pytest owns and clears this temporary directory. No retraining was needed for that fix.

Use `Open-forecast.cmd` to open the saved-model demo after installing dependencies and pulling Git LFS files. Results are in `reports/REPORT.md`, `reports/RESULTS_TABLES.md`, and `reports/VIVA_GUIDE.md`. This branch contains the regenerated artifacts. Individual contribution statements and teammate coordination remain the team's responsibility.

## Original handoff (historical record)

Status: 21 November 2026. Full retraining is deliberately left to the team.

## What is complete

- Raw QC uses only current/past observations. Constant PM runs are masked from the sixth consecutive hour onward without changing earlier readings. Missing clock-hours reset the run.
- Abrupt PM2.5 jumps are reported and kept; future hours are never used to delete potential episode onsets.
- Tests exercise the whole raw-data -> QC -> city totals -> features path for all three imputation strategies, including the two original leakage cases.
- Target-derived station/month climatology is excluded from model inputs and retained as a seasonal baseline.
- All three processed tables (none, forward fill, seasonal) were rebuilt: 306,723 rows, 91 inputs, 107 stations, 26 cities. Train / validation / test = 108,714 / 74,133 / 123,876. There are 76,645 eligible midnight issues and 424 excluded split-boundary rows.
- Training code now produces separate known/new-station benchmark tables, evaluates the UI's fixed median-of-five ensemble, records package versions and code/data hashes, and avoids retaining every staged boosting prediction in memory.
- The app labels retrospective weather assumptions and station history. It refuses to use legacy or incomplete models and displays a retraining notice instead.
- Report generation accepts the new dataset-summary format and requires the three analyses to belong to the current training run.
- `requirements.lock.txt` captures the local Python 3.12 dependency environment. It is not the unknown environment used for the original saved models.

## What is NOT complete

The checked-in `models/`, `outputs/predictions_*.parquet`, most tables/figures/logs in `outputs/`, and the three legacy report documents still represent the original experiment. Do not claim their scores are results from the corrected code. Only the rebuilt processed data, QC tables, dataset summary and build log are current. The original raw data is unchanged.

The app's pending-training screen is expected at this handoff. A working forecast demonstration requires the steps below. Do not bypass the model-version guard or edit `meta.json` to pretend the old models are compatible.

## Verification at handoff

- Python 3.12.14 with `requirements.lock.txt`: **34 tests passed, 2 skipped**. Skips are the two real-forecast tests awaiting regenerated models; the pending-training UI was tested successfully with local loopback networking enabled.
- All 15 model variants fit and survive save/load on small synthetic fixtures. This verifies API/serialization compatibility, not benchmark accuracy or completion of full training.
- All three rebuilt tables were checked against their summaries: row/feature counts, chronological window containment, target/history completeness, unique station/time keys, finite targets and no infinite input values.
- Python syntax and `git diff --check` passed.

## Continue on a teammate's machine

Use Python 3.12 and Git LFS. From the repository root, PowerShell:

```powershell
git lfs install
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt
$env:PYTHONIOENCODING = "utf-8"
```

Run the following **in order**, stopping if any command fails. Full training and analyses can take several hours; keep the machine awake. Do not run multiple writers concurrently.

```powershell
# Already rebuilt and included in this handoff; rerun to reproduce or if QC/features change:
python src/build_dataset.py

# These stages have NOT been rerun after the fixes:
python src/imputation_study.py
python src/eda.py
python src/train.py
python src/analysis.py
python src/make_report.py
python -m pytest -q tests
python -m streamlit run app/streamlit_app.py
```

The raw source files are already present through LFS. Run `python src/download_data.py` only if they are missing; the downloader's Kaggle reference is not version-pinned, so a fresh download could differ from the committed snapshot.

`train.py` tunes on validation, fits final models on train+validation, then saves 10 regressors (five with PCA, five without), five classifiers and a climatology baseline. Opening the app later loads these models and does not retrain them.

If training fails or is interrupted, rerun `python src/train.py`. The `models/training_in_progress.json` marker intentionally prevents inference until training finishes; deleting it does not repair partial model files. Restart the app after retraining so its cached metadata/models refresh.

`analysis.py` can also run `ablation`, `errors`, and `interpret` separately. All three must finish for the current training run before report generation. Their completion is tracked in `outputs/analysis_manifest.json`.

## Finish before submission

1. Verify no forecast smoke tests are skipped after retraining. In this handoff those two tests skip explicitly because legacy models are incompatible.
2. Check the app's forecast, PCA option, known/new station selector, replay charts and benchmarks using the new saved models.
3. Rewrite `reports/REPORT.md` and `reports/VIVA_GUIDE.md` around the corrected methodology and newly generated `reports/RESULTS_TABLES.md`. Remove legacy banners only after reviewing the replacement content. `make_report.py` regenerates the tables document, not those two narrative documents.
4. Explain that this is retrospective reanalysis-assisted forecasting. ERA5 timestamp availability is not the same as its publication availability. Future target-window weather is an oracle experiment only.
5. Present known/new-station results separately. PCA uses paired regressor parameters rather than independently tuned settings. Direct classifiers mostly inherit regressor parameters. Use consistent, explicitly labelled fixed or validation-selected classification thresholds.
6. The historical test period has already been examined in the original project and review. Do not describe the revision as evaluation on a new untouched holdout or keep selecting features against its scores.
7. Check actual training timings, severe-event errors, source versions, and all numerical claims against regenerated outputs. Do not reuse the old performance percentages.
8. Commit the regenerated models/data/results through Git LFS and coordinate merging with teammates. Each member should understand the whole pipeline and document their real contribution for the individual viva.

## Relation to the assignment

The updated six screenshots allow station-hour rows, engineered features, PM2.5 regression/classification, and any three additional analyses. This project implements A (ablation), E (error analysis), and F (interpretability). Extra satellite/fire/traffic sources are suggestions, not requirements. Functional UI verification with the corrected models and individual viva preparation remain necessary.
