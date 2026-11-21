"""Benchmark the course models (+ PCA variants, baselines, high-pollution classification).

Protocol
  dev   : fit on TRAIN, score on VALIDATION  -> hyper-parameter selection, decision thresholds
  final : refit the selected configuration on TRAIN+VAL, evaluate on TEST
Imputer, scaler and PCA live inside each sklearn Pipeline, so in every phase they are
fitted only on that phase's training portion. Climatology is a baseline only.
The test period was inspected in the original project: revised results are a
re-evaluation, not a claim of performance on a new untouched holdout.
PCA uses the same selected regressor parameters for a controlled transformation
comparison; it is not a separately tuned best-possible PCA model search.

Usage: python src/train.py [--strategy seasonal]
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import plotstyle
from provenance import training_provenance
from modeling import (LECTURE_REF, MODEL_NAMES, best_f1_threshold, classification_metrics, load_table,
                      make_classifier, make_pipeline, make_regressor, model_size_mb, prepare_phase,
                      regression_metrics, timed_fit)

plotstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

GRIDS = {
    "DecisionTree": [{"max_depth": d, "min_samples_leaf": l} for d in (8, 12, 16) for l in (20, 100)],
    "RandomForest": [{"max_features": mf, "min_samples_leaf": l} for mf in (0.33, 0.6) for l in (10, 30)],
    # AdaBoost.R2: lr 0.1 + rounds chosen on validation. With lr 0.5 the max-error-normalised loss
    # concentrates the resampling weights on extreme episodes and validation error rises after ~8 rounds.
    "AdaBoostR2": [{"base_depth": d, "loss": loss, "n_estimators": 60, "learning_rate": 0.1}
                   for d in (6, 8) for loss in ("linear", "square")],
    "GradientBoosting": [{"max_depth": d, "learning_rate": 0.1, "n_estimators": 400} for d in (3, 5)],
    "XGBoost": [{"max_depth": d, "learning_rate": 0.05} for d in (4, 6, 8)],
}
def GRIDS_KEY(params):
    return {k: v for k, v in params.items() if k != "n_estimators"}


THR = C.HIGH_POLLUTION_THRESHOLD
CLASS_LABEL = f"PM2.5-only 'Poor or worse' (next-24h mean > {THR:g} µg/m³; not the official multi-pollutant AQI)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def baselines(fit, ev, clim_col="clim_station_month"):
    b = {
        "Persistence (last 24h mean)": ev["base_persist24h"],
        "Persistence (last hour)": ev["base_last_hour"].fillna(ev["base_persist24h"]),
        "7-day mean": ev["base_mean7d"].fillna(ev["base_persist24h"]),
        "Seasonal climatology (station x month)": ev[clim_col],
    }
    return {k: v.values.astype(float) for k, v in b.items()}


def xgb_with_early_stopping(params, Xtr, ytr, Xva, yva, classifier=False):
    """Pre-processing fitted on train only, then XGBoost with early stopping on validation."""
    from xgboost import XGBClassifier, XGBRegressor
    pre = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]).fit(Xtr)
    cls = XGBClassifier if classifier else XGBRegressor
    m = cls(tree_method="hist", subsample=0.8, colsample_bytree=0.8, min_child_weight=5, n_jobs=-1,
            random_state=C.SEED, n_estimators=3000, early_stopping_rounds=50, **params)
    m.fit(pre.transform(Xtr), ytr, eval_set=[(pre.transform(Xva), yva)], verbose=False)
    return m.best_iteration + 1


def main(strategy):
    df = load_table(strategy)
    progress = C.MODELS / "training_in_progress.json"
    progress.write_text(json.dumps({"strategy": strategy, "started_at_unix": time.time()}), encoding="utf-8")
    log("table", strategy, df.shape)
    fit_d, val, feats, _ = prepare_phase(df, "dev")
    fit_f, test, feats_f, clim_f = prepare_phase(df, "final")
    assert feats == feats_f
    log("features", len(feats), "dev fit", len(fit_d), "val", len(val), "final fit", len(fit_f), "test", len(test))
    severe_val = np.quantile(val.target, 0.95)
    severe_test = np.quantile(test.target, 0.95)

    # ------------------------------------------------------------------ tuning on validation
    tuning, best, stage_curves = [], {}, []
    for name in MODEL_NAMES:
        for params in GRIDS[name]:
            params = dict(params)
            t0 = time.perf_counter()
            if name == "XGBoost":
                params["n_estimators"] = xgb_with_early_stopping(params, fit_d[feats], fit_d.target,
                                                                 val[feats], val.target)
            pipe = make_pipeline(make_regressor(name, params))
            pipe.fit(fit_d[feats], fit_d.target)
            if name in ("AdaBoostR2", "GradientBoosting"):
                # choose the number of boosting rounds on validation (staged predictions = early stopping)
                Xv = pipe[:-1].transform(val[feats])
                curve, pv, best_rmse = [], None, float("inf")
                for round_, pred in enumerate(pipe[-1].staged_predict(Xv), 1):
                    rmse = float(np.sqrt(np.mean((pred - val.target.values) ** 2)))
                    curve.append(rmse)
                    if rmse < best_rmse:
                        best_rmse, pv = rmse, pred.copy()
                        params["n_estimators"] = round_
                stage_curves.append(pd.DataFrame({"model": name, "config": json.dumps(GRIDS_KEY(params)),
                                                  "round": np.arange(1, len(curve) + 1), "val_RMSE": curve}))
            else:
                pv = pipe.predict(val[feats])
            r = regression_metrics(val.target, pv, severe_val)
            tuning.append({"model": name, "params": json.dumps(params), **r, "fit_s": time.perf_counter() - t0})
            log("tune", name, params, f"MAE={r['MAE']:.2f} RMSE={r['RMSE']:.2f}")
        tb = [t for t in tuning if t["model"] == name]
        best[name] = json.loads(min(tb, key=lambda t: t["RMSE"])["params"])
    pd.DataFrame(tuning).to_csv(C.TAB / "tuning_results.csv", index=False)
    if stage_curves:
        sc = pd.concat(stage_curves)
        sc.to_csv(C.TAB / "boosting_staged_val_rmse.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
        for ax, name in zip(axes, ["AdaBoostR2", "GradientBoosting"]):
            for i, (cfg, g) in enumerate(sc[sc.model == name].groupby("config", sort=False)):
                ax.plot(g["round"], g.val_RMSE, lw=1.5, color=plotstyle.SEQ_BLUE[min(6, 2 + i)], label=cfg)
            ax.set_title(f"{name}: validation RMSE vs boosting round")
            ax.set_xlabel("boosting round")
            ax.set_ylabel("val RMSE (µg/m³)")
            ax.legend(fontsize=6.5)
        fig.savefig(C.FIG / "boosting_staged_validation.png")
        plt.close(fig)
    (C.TAB / "best_params.json").write_text(json.dumps(best, indent=1))

    # ------------------------------------------------------------------ dev + final fits
    preds_val = pd.DataFrame({"target": val.target.values})
    preds_test = test[["StationId", "City", "issue_time", "target", "base_persist24h", "base_last_hour",
                       "base_mean7d", "clim_station_month"]].reset_index(drop=True).copy()
    for k, v in baselines(fit_d, val).items():
        preds_val[k] = v
    for k, v in baselines(fit_f, test).items():
        preds_test[k] = v
    eff, pca_info = [], {}
    for name in MODEL_NAMES:
        for use_pca in (False, True):
            label = name + (" (PCA)" if use_pca else "")
            # dev fit -> validation predictions (threshold selection, val table)
            pipe = make_pipeline(make_regressor(name, best[name]), pca=use_pca)
            pipe.fit(fit_d[feats], fit_d.target)
            preds_val[label] = pipe.predict(val[feats])
            # final fit -> test
            pipe = make_pipeline(make_regressor(name, best[name]), pca=use_pca)
            fit_s = timed_fit(pipe, fit_f[feats], fit_f.target)
            t0 = time.perf_counter()
            preds_test[label] = pipe.predict(test[feats])
            inf_s = time.perf_counter() - t0
            size = model_size_mb(pipe)
            eff.append({"model": label, "train_s": fit_s, "predict_s_per_1000_rows": 1000 * inf_s / len(test),
                        "size_MB_compressed": size})
            if use_pca:
                pca = pipe.named_steps["pca"]
                pca_info[name] = int(pca.n_components_)
            fn = f"reg_{name}{'_pca' if use_pca else ''}.joblib"
            joblib.dump(pipe, C.MODELS / fn, compress=3)
            log("final", label, f"fit {fit_s:.0f}s size {size:.1f}MB")
    # The UI displays this ensemble; benchmark it explicitly without selecting
    # weights or members from test scores.
    preds_val["Median of 5 models"] = preds_val[MODEL_NAMES].median(axis=1)
    preds_test["Median of 5 models"] = preds_test[MODEL_NAMES].median(axis=1)
    pd.DataFrame(eff).to_csv(C.TAB / "efficiency.csv", index=False)

    # ------------------------------------------------------------------ regression tables
    def reg_table(preds, severe):
        rows = []
        for c in preds.columns:
            if c in ("target", "StationId", "City", "issue_time") or c.startswith("base_") or \
                    c == "clim_station_month" or c.startswith("clf_"):
                continue
            rows.append({"model": c, **regression_metrics(preds.target, preds[c], severe)})
        t = pd.DataFrame(rows)
        p = t.loc[t.model == "Persistence (last 24h mean)"].iloc[0]
        t["MAE_skill_vs_persistence_%"] = 100 * (1 - t.MAE / p.MAE)
        t["RMSE_skill_vs_persistence_%"] = 100 * (1 - t.RMSE / p.RMSE)
        return t
    reg_val = reg_table(preds_val, severe_val)
    reg_test = reg_table(preds_test, severe_test)
    reg_val.to_csv(C.TAB / "regression_val.csv", index=False)
    reg_test.to_csv(C.TAB / "regression_test.csv", index=False)
    seen = test.StationId.isin(set(fit_f.StationId)).to_numpy()
    for label, mask in [("known_stations", seen), ("new_stations", ~seen)]:
        subset = preds_test.loc[mask]
        if len(subset):
            reg_table(subset, np.quantile(subset.target, 0.95)).assign(
                rows=len(subset), stations=subset.StationId.nunique()
            ).to_csv(C.TAB / f"regression_test_{label}.csv", index=False)
    log("\n" + reg_test.round(2).to_string())
    # next-day calendar-mean subset (issue 00:00 IST) = the originally requested daily task
    daily = preds_test[preds_test.issue_time.dt.hour == 0]
    reg_daily = reg_table(daily.drop(columns=[]), np.quantile(daily.target, 0.95))
    reg_daily.to_csv(C.TAB / "regression_test_nextday_00IST.csv", index=False)

    # ------------------------------------------------------------------ PCA explained variance
    pre = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    Z = pre.fit_transform(fit_f[feats])
    pfull = PCA(svd_solver="full").fit(Z)
    evr = pfull.explained_variance_ratio_
    pd.DataFrame({"component": np.arange(1, len(evr) + 1), "explained_variance_ratio": evr,
                  "cumulative": np.cumsum(evr)}).to_csv(C.TAB / "pca_explained_variance.csv", index=False)
    k95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(np.arange(1, len(evr) + 1), evr, color=plotstyle.SEQ_BLUE[3], width=0.8, label="per component")
    ax.plot(np.arange(1, len(evr) + 1), np.cumsum(evr), color=plotstyle.INK2, lw=1.5, label="cumulative")
    ax.axhline(0.95, color=plotstyle.ACCENT, lw=1, ls="--")
    ax.axvline(k95, color=plotstyle.ACCENT, lw=1, ls="--")
    ax.text(k95 + 1, 0.5, f"{k95} of {len(evr)} components\nretain 95 % of variance", fontsize=8,
            color=plotstyle.INK)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax.set_title("PCA on standardised features (fitted on train+val only)")
    ax.legend(loc="center right")
    fig.savefig(C.FIG / "pca_explained_variance.png")
    plt.close(fig)

    # ------------------------------------------------------------------ classification
    y_val = (val.target.values > THR).astype(int)
    y_test = (test.target.values > THR).astype(int)
    grid = np.arange(40, 160, 2.0)
    cls_rows_val, cls_rows_test, cm_store, pr_store = [], [], {}, {}

    def add(label, kind, s_val, s_test, fixed_thr, grid_):
        t_opt = best_f1_threshold(y_val, s_val, grid_)
        for thr_name, thr in (("fixed", fixed_thr), ("val-F1-optimal", t_opt)):
            cls_rows_val.append({"model": label, "kind": kind, "threshold_rule": thr_name,
                                 **classification_metrics(y_val, s_val, thr)})
            m = classification_metrics(y_test, s_test, thr)
            cls_rows_test.append({"model": label, "kind": kind, "threshold_rule": thr_name, **m})
            if thr_name == "val-F1-optimal":
                cm_store[label] = confusion_matrix(y_test, (s_test > thr).astype(int), labels=[0, 1])
        pr_store[label] = precision_recall_curve(y_test, s_test)

    add("Persistence (last 24h mean)", "baseline (thresholded)", preds_val["Persistence (last 24h mean)"].values,
        preds_test["Persistence (last 24h mean)"].values, THR, grid)
    for name in MODEL_NAMES:
        add(f"{name} regressor > threshold", "thresholded regression", preds_val[name].values,
            preds_test[name].values, THR, grid)
    pgrid = np.round(np.arange(0.1, 0.9, 0.02), 2)
    for name in MODEL_NAMES:
        params = dict(best[name])
        if name == "XGBoost":
            params = {"max_depth": params["max_depth"], "learning_rate": params["learning_rate"]}
            params["n_estimators"] = xgb_with_early_stopping(params, fit_d[feats], (fit_d.target > THR).astype(int),
                                                             val[feats], y_val, classifier=True)
        clf = make_pipeline(make_classifier(name, params)).fit(fit_d[feats], (fit_d.target > THR).astype(int))
        s_val = clf.predict_proba(val[feats])[:, 1]
        clf = make_pipeline(make_classifier(name, params))
        fit_s = timed_fit(clf, fit_f[feats], (fit_f.target > THR).astype(int))
        s_test = clf.predict_proba(test[feats])[:, 1]
        preds_test[f"clf_{name}_proba"] = s_test
        add(f"{name} classifier (direct)", "direct classifier", s_val, s_test, 0.5, pgrid)
        joblib.dump(clf, C.MODELS / f"clf_{name}.joblib", compress=3)
        log("classifier", name, f"fit {fit_s:.0f}s")
    cv, ct = pd.DataFrame(cls_rows_val), pd.DataFrame(cls_rows_test)
    cv.to_csv(C.TAB / "classification_val.csv", index=False)
    ct.to_csv(C.TAB / "classification_test.csv", index=False)
    log("\n" + ct.round(3).to_string())

    # PR curves (small multiples: one panel per model family; regression vs direct)
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)
    base_p, base_r, _ = pr_store["Persistence (last 24h mean)"]
    for ax, name in zip(axes, MODEL_NAMES):
        ax.plot(base_r, base_p, color=plotstyle.BASELINE_COLOR, lw=1.2, label="persistence")
        p, r, _ = pr_store[f"{name} regressor > threshold"]
        ax.plot(r, p, color=plotstyle.color(name), lw=2, label="regressor score")
        p, r, _ = pr_store[f"{name} classifier (direct)"]
        ax.plot(r, p, color=plotstyle.color(name), lw=1.5, ls="--", label="direct classifier")
        ax.axhline(y_test.mean(), color=plotstyle.GRID, lw=1)
        ax.set_title(name)
        ax.set_xlabel("Recall")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Precision")
    fig.suptitle("Test precision-recall: " + CLASS_LABEL, fontsize=9, color=plotstyle.INK2)
    fig.savefig(C.FIG / "pr_curves_test.png")
    plt.close(fig)

    # confusion matrices (val-F1-optimal thresholds)
    keys = [k for k in cm_store]
    fig, axes = plt.subplots(2, 6, figsize=(17, 6))
    for ax, k in zip(axes.ravel(), keys):
        cm = cm_store[k]
        ax.imshow(cm, cmap="Blues", vmin=0)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() * 0.6 else plotstyle.INK)
        ax.set_xticks([0, 1], ["pred ≤90", "pred >90"])
        ax.set_yticks([0, 1], ["true ≤90", "true >90"])
        ax.grid(False)
        ax.set_title(k.replace(" > threshold", "\n> threshold").replace(" (direct)", "\n(direct)"), fontsize=8)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle("Test confusion matrices at validation-chosen thresholds — " + CLASS_LABEL, fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIG / "confusion_matrices_test.png")
    plt.close(fig)

    # ------------------------------------------------------------------ persist artefacts
    preds_test.to_parquet(C.OUT / "predictions_test.parquet", index=False)
    preds_val.to_parquet(C.OUT / "predictions_val.parquet", index=False)
    thr_reg = {r["model"]: r["threshold"] for r in cls_rows_test if r["threshold_rule"] == "val-F1-optimal"}
    meta = {"schema_version": 2, "strategy": strategy, "features": feats, "best_params": best, "pca_components_95": pca_info,
            "pca_total_features": len(feats), "pca_k95_full": k95,
            "class_threshold_ugm3": THR, "class_label": CLASS_LABEL, "val_optimal_thresholds": thr_reg,
            "lecture_refs": LECTURE_REF, "train_end": C.TRAIN_END, "val_end": C.VAL_END, "test_end": C.TEST_END,
            "issue_hours": [0, 6, 12, 18],
            "training_stations": sorted(fit_f.StationId.unique().tolist()),
            "split_rows": {"train": len(fit_d), "val": len(val), "test": len(test)},
            "climatology_role": "baseline only",
            "pca_comparison": "paired regressor parameters selected without PCA on validation",
            "provenance": training_provenance(strategy)}
    joblib.dump(clim_f, C.MODELS / "climatology_final.joblib")
    (C.MODELS / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    progress.unlink()
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default = json.loads((C.TAB / "imputation_choice.json").read_text())["chosen_strategy"] \
        if (C.TAB / "imputation_choice.json").exists() else "seasonal"
    ap.add_argument("--strategy", default=default)
    main(ap.parse_args().strategy)
