"""Collect every results table into reports/RESULTS_TABLES.md (numbers are never typed by hand).

Usage: python src/make_report.py
"""
import json

import pandas as pd

import config as C
from provenance import read_model_metadata

OUT = C.ROOT / "reports"
OUT.mkdir(exist_ok=True)


def md(df, floatfmt=2):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def section(title, path, cols=None, query=None, fmt=2, note=""):
    p = C.TAB / path
    if not p.exists():
        raise FileNotFoundError(f"Missing report input: {p}")
    df = pd.read_csv(p)
    if query:
        df = df.query(query)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return f"\n## {title}\n\nSource: `outputs/tables/{path}`. {note}\n\n{md(df, fmt)}\n"


def update_discussion(meta):
    """Build both narrative result sections from the verified run's tables."""
    def table(name):
        return pd.read_csv(C.TAB / f"{name}.csv")

    models = list(meta["best_params"])
    val = table("regression_val").set_index("model")
    model = val.loc[models, "RMSE"].idxmin()
    test = table("regression_test").set_index("model")
    score = test.loc[model]
    persistence = test.loc["Persistence (last 24h mean)"]
    ensemble = test.loc["Median of 5 models"]
    selection = (f"{model} had the lowest validation RMSE among the five original-feature "
                 f"regressors ({val.loc[model, 'RMSE']:.2f} µg/m³). On historical test issues its "
                 f"MAE was {score.MAE:.2f}, compared with {persistence.MAE:.2f} for persistence. "
                 f"Its RMSE was {score.RMSE:.2f} µg/m³ and R² was {score.R2:.3f}.")
    severe = (f"For the highest 5% of observed test targets, {model} had MAE "
              f"{score.MAE_top5pct:.2f} µg/m³ and signed bias {score.Bias_top5pct:+.2f} µg/m³ "
              "(forecast minus observed).")
    disc = [selection, severe, f"The UI's fixed median of five had MAE {ensemble.MAE:.2f} µg/m³."]
    for cohort in ("known", "new"):
        row = table(f"regression_test_{cohort}_stations").set_index("model").loc[model]
        disc.append(f"At {int(row.stations)} {cohort} stations, {model} recorded "
                    f"MAE {row.MAE:.2f} µg/m³ across {int(row.rows):,} issues.")
    pca = table("ablation_pca_effect")
    improved = (pca.MAE_PCA < pca.MAE_noPCA).sum()
    disc.append(f"PCA retained {meta['pca_k95_full']} components at the 95% variance target. "
                f"Test MAE fell for {improved} of the {len(pca)} paired models.")
    alerts = table("classification_test")
    alerts = alerts[(alerts.threshold_rule == "val-F1-optimal") &
                    (alerts.model.isin([f"{model} regressor > threshold", f"{model} classifier (direct)"]))]
    disc.append(md(alerts[["model", "threshold", "precision", "recall", "F1", "PR_AUC"]], 3) +
                "\n\nThresholds were selected on validation. PR_AUC here denotes average precision.")
    abl = table("ablation_test")
    removed = abl[(abl.model == model) & abl.config.str.startswith(("− ", "- "))]
    if removed.empty:
        raise ValueError(f"No feature-removal ablations found for {model}")
    worst = removed.loc[removed.MAE.idxmax()]
    full_mae = abl.loc[(abl.model == model) & (abl.config == "Full feature set"), "MAE"].item()
    disc.append(f"For {model}, the highest MAE among group-removal fits came from "
                f"removing {worst.config[2:]} (change {worst.MAE-full_mae:+.2f} µg/m³).")
    disc.append("Ablations use the same fitting rows across feature configurations within each model. "
                "AdaBoost.R2 and Gradient Boosting use a fixed 50% subsample of train plus validation; "
                "the other three models use all fitting rows. Ablation changes are relative to each "
                "model's corresponding full-feature ablation fit.")
    importance = table("grouped_permutation_importance_test")
    group = importance[importance.model == model].nlargest(1, "ΔMAE_mean").iloc[0]
    disc.append(f"For the same model, jointly shuffling {group['group']} produced the largest "
                f"mean permutation change in MAE ({group['ΔMAE_mean']:+.2f} µg/m³). "
                "The ablation refits the model, while shuffling keeps it fixed.")
    efficiency = table("efficiency").set_index("model").loc[model]
    disc.append(f"The final {model} regression fit took {efficiency.train_s:.1f} seconds "
                f"on the recorded training machine. Batched prediction took "
                f"{efficiency.predict_s_per_1000_rows:.3f} seconds per 1,000 rows.")
    marker = "<!-- corrected-results -->"
    for filename, discussion in [("REPORT.md", disc), ("VIVA_GUIDE.md", [selection, severe, disc[2]])]:
        path = OUT / filename
        prefix, sep, _ = path.read_text(encoding="utf-8").partition(marker)
        if not sep:
            raise ValueError(f"Missing results section in {path}")
        run = meta["provenance"]["created_at_utc"]
        path.write_text(prefix + marker + "\n## Corrected run findings\n\n" +
                        "\n\n".join(discussion) +
                        f"\n\nTraining run {run}. [Full results](RESULTS_TABLES.md)\n", encoding="utf-8")


def main():
    s = json.loads((C.TAB / "dataset_summary.json").read_text())
    meta = read_model_metadata()
    manifest_path = C.OUT / "analysis_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if (manifest.get("training_run") != meta["provenance"]["created_at_utc"]
            or not {"ablation", "errors", "interpret"} <= set(manifest.get("completed", []))):
        raise ValueError("Run all three src/analysis.py analyses for the current models before generating a report.")
    st = s["strategies"][meta["strategy"]]
    parts = ["# Results tables (auto-generated by `src/make_report.py`)\n",
             f"Imputation strategy used: **{meta['strategy']}**. Eligible station-issue rows: "
             f"**{st['eligible_station_issue_rows']:,}**; engineered features: **{st['n_model_features_engineered']}** "
             "(climatology is a baseline only, not an input). "
             f"Rows by split: {st['rows_by_split']}. Next-day (00:00 IST) rows only: "
             f"{st['next_day_calendar_mean_rows_issue_00IST']:,} (< 100,000, hence the station-hour design).\n",
             f"Best hyper-parameters (selected on validation RMSE): `{json.dumps(meta['best_params'])}`\n",
             f"PCA components retaining 95 % variance: {meta['pca_components_95']} of {meta['pca_total_features']}.\n",
             f"Protocol: {meta['provenance']['protocol']}\n",
             f"PCA comparison: {meta['pca_comparison']}.\n"]
    reg_cols = ["model", "MAE", "RMSE", "R2", "Bias", "MAE_top5pct", "Bias_top5pct", "MAE_veryPoor+(>120)",
                "MAE_skill_vs_persistence_%", "RMSE_skill_vs_persistence_%"]
    parts += [
        section("Data quality control", "qc_summary.csv"),
        section("Imputation: reconstruction of hidden values", "imputation_reconstruction.csv"),
        section("Imputation: downstream validation error", "imputation_downstream.csv"),
        section("Leakage audit", "leakage_audit.csv"),
        section("Class balance by split", "class_balance_by_split.csv", fmt=3),
        section("Regression — validation (models fit on train)", "regression_val.csv", reg_cols),
        section("Regression — TEST (models refit on train+val)", "regression_test.csv", reg_cols,
                note="Top-5 % = observed target >= 95th percentile of the test period."),
        section("Regression — TEST, next-day calendar mean only (issue 00:00 IST)",
                "regression_test_nextday_00IST.csv", reg_cols),
        section("Regression — TEST, known stations", "regression_test_known_stations.csv", reg_cols + ["rows", "stations"]),
        section("Regression — TEST, new stations", "regression_test_new_stations.csv", reg_cols + ["rows", "stations"]),
        section("Classification — TEST (PM2.5-only 'Poor or worse', > 90 µg/m³)", "classification_test.csv",
                ["model", "kind", "threshold_rule", "threshold", "precision", "recall", "F1", "PR_AUC",
                 "TP", "FP", "FN", "TN"], fmt=3),
        section("Model efficiency (final fit on train+val)", "efficiency.csv"),
        section("Ablation (test MAE/RMSE, fit train+val)", "ablation_test.csv",
                ["config", "model", "n_features", "train_rows", "MAE", "RMSE", "R2", "MAE_top5pct", "ΔMAE_vs_full", "ΔRMSE_vs_full"],
                note="AdaBoost.R2 and Gradient Boosting use the same fixed 50% fitting subsample across configurations."),
        section("PCA effect", "ablation_pca_effect.csv"),
        section("Errors by severity band", "errors_by_band.csv", fmt=1),
        section("Errors by season", "errors_by_season.csv", fmt=1),
        section("Errors by issue hour", "errors_by_issue_hour.csv", fmt=1),
        section("Errors: stations seen in training vs new", "errors_by_station_in_training.csv", fmt=1),
        section("Errors: COVID lockdown vs rest of test year", "errors_by_period.csv", fmt=1),
        section("Stations where persistence beats the model", "errors_baseline_wins.csv"),
        section("Grouped permutation importance (test)", "grouped_permutation_importance_test.csv"),
    ]
    (OUT / "RESULTS_TABLES.md").write_text("\n".join(parts), encoding="utf-8")
    update_discussion(meta)
    print("wrote reports for", meta["provenance"]["created_at_utc"])


if __name__ == "__main__":
    main()
