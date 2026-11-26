"""Report integration checks without running the expensive training benchmark."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_report as report


@pytest.mark.parametrize("minus", ["−", "-"])
def test_discussion_uses_analysis_labels_and_validation_selection(tmp_path, monkeypatch, minus):
    tables = tmp_path / "tables"
    tables.mkdir()
    monkeypatch.setattr(report.C, "TAB", tables)
    monkeypatch.setattr(report, "OUT", tmp_path)

    def save(name, rows):
        pd.DataFrame(rows).to_csv(tables / f"{name}.csv", index=False)

    save("regression_val", [{"model": "DecisionTree", "RMSE": 24.0},
                            {"model": "XGBoost", "RMSE": 23.0}])
    save("regression_test", [
        {"model": model, "MAE": mae, "RMSE": 25.0, "R2": 0.7,
         "MAE_top5pct": 60.0, "Bias_top5pct": -40.0}
        for model, mae in [("DecisionTree", 15.0), ("XGBoost", 18.0),
                           ("Persistence (last 24h mean)", 22.0), ("Median of 5 models", 19.0)]
    ])
    for cohort in ("known", "new"):
        save(f"regression_test_{cohort}_stations",
             [{"model": "XGBoost", "stations": 2, "MAE": 18.0, "rows": 100}])
    save("ablation_pca_effect", [{"model": "XGBoost", "MAE_PCA": 20.0, "MAE_noPCA": 18.0}])
    save("classification_test", [
        {"model": f"XGBoost {kind}", "threshold_rule": "val-F1-optimal",
         "threshold": threshold, "precision": 0.8, "recall": 0.7, "F1": 0.75, "PR_AUC": 0.85}
        for kind, threshold in [("regressor > threshold", 88.0), ("classifier (direct)", 0.4)]
    ])
    save("ablation_test", [{"model": "XGBoost", "config": config, "MAE": mae}
                           for config, mae in [("Full feature set", 18.0),
                                               (f"{minus} Weather", 19.0),
                                               (f"{minus} PM2.5 history", 23.0)]])
    save("grouped_permutation_importance_test",
         [{"model": "XGBoost", "group": "PM2.5 history", "ΔMAE_mean": 6.0}])
    save("efficiency", [{"model": "XGBoost", "train_s": 30.0, "predict_s_per_1000_rows": 0.1}])
    prefix = "# Methodology\n\nKeep this explanation.\n\n<!-- corrected-results -->"
    for name in ("REPORT.md", "VIVA_GUIDE.md"):
        (tmp_path / name).write_text(prefix + "\nPending training.", encoding="utf-8")

    report.update_discussion({"best_params": {"DecisionTree": {}, "XGBoost": {}},
                              "pca_k95_full": 25,
                              "provenance": {"created_at_utc": "synthetic-report-test"}})

    generated = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert generated.startswith(prefix)
    assert "XGBoost had the lowest validation RMSE" in generated
    assert "removing PM2.5 history (change +5.00" in generated
    assert "50% subsample" in generated
    for name in ("REPORT.md", "VIVA_GUIDE.md"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert "Pending training" not in text
        assert "Training run synthetic-report-test" in text
