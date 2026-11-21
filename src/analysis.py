"""The three graded analyses: (A) feature ablation, (E) error analysis, (F) interpretability.

All use the FINAL protocol (fit on train+val with the hyper-parameters selected on
validation, score on the held-out test period) so every number is comparable with
the benchmark table. Nothing here is used to choose a model.

Usage: python src/analysis.py [ablation] [errors] [interpret]   (default: all three)
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence
from sklearn.metrics import mean_absolute_error, mean_squared_error

import config as C
import plotstyle
from features import feature_groups
from modeling import MODEL_NAMES, load_table, make_pipeline, make_regressor, prepare_phase, regression_metrics
from provenance import read_model_metadata

plotstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

META = read_model_metadata()
BEST = META["best_params"]
BANDS = [b[2] for b in C.PM25_BANDS]
SEASONS = {0: "Winter", 1: "Pre-monsoon", 2: "Monsoon", 3: "Post-monsoon"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def band_of(y):
    return pd.cut(y, [-1, 30, 60, 90, 120, 250, 1e9], labels=BANDS)


# ======================================================================================
# A. Feature ablation
# ======================================================================================
def ablation():
    df = load_table(META["strategy"])
    fit, test, feats, _ = prepare_phase(df, "final")
    fit_dev, _, _, _ = prepare_phase(df, "dev")
    g = feature_groups(feats)
    pollutant_all = g["PM2.5 history"] + g["Co-pollutant history"] + \
        [c for c in feats if c.startswith("nbr_pm25")]
    pp = [c for c in df.columns if c.startswith("pp_")]
    # train-only feature selection: top-20 by XGBoost gain from a fit on the TRAIN split only
    xgb_dev = make_pipeline(make_regressor("XGBoost", BEST["XGBoost"])).fit(fit_dev[feats], fit_dev.target)
    imp = pd.Series(xgb_dev.named_steps["model"].feature_importances_, index=feats).sort_values(ascending=False)
    top20 = list(imp.index[:20])
    configs = {
        "Full feature set": feats,
        "− PM2.5 history": [c for c in feats if c not in g["PM2.5 history"]],
        "− Co-pollutant history": [c for c in feats if c not in g["Co-pollutant history"]],
        "− All pollutant information": [c for c in feats if c not in pollutant_all],
        "− Weather": [c for c in feats if c not in g["Weather (observed to issue time)"]],
        "− Calendar": [c for c in feats if c not in g["Calendar"]],
        "− Neighbour stations & location": [c for c in feats if c not in g["Neighbour stations & location"]],
        "Top-20 features (train-only XGB gain)": top20,
        "+ Perfect-prognosis weather (ORACLE, not deployable)": feats + pp,
    }
    rows = []
    # Compute budget: the single-threaded sequential boosters (AdaBoost.R2, sklearn GB) are fitted on a
    # fixed 50 % random subsample of train+val rows - the SAME rows for every configuration, so the
    # comparison across feature sets stays controlled. DT, RF and XGBoost use all rows.
    half = fit.sample(frac=0.5, random_state=C.SEED)
    for cname, cols in configs.items():
        for name in MODEL_NAMES:
            pipe = make_pipeline(make_regressor(name, BEST[name]))
            t0 = time.perf_counter()
            ff = half if name in ("AdaBoostR2", "GradientBoosting") else fit
            pipe.fit(ff[cols], ff.target)
            p = pipe.predict(test[cols])
            r = regression_metrics(test.target, p, np.quantile(test.target, 0.95))
            rows.append({"config": cname, "model": name, "n_features": len(cols), "train_rows": len(ff), **r,
                         "fit_s": time.perf_counter() - t0})
            log("ablation", cname, name, f"MAE={r['MAE']:.2f}")
    res = pd.DataFrame(rows)
    full = res[res.config == "Full feature set"].set_index("model")
    res["ΔMAE_vs_full"] = res.apply(lambda r: r.MAE - full.loc[r.model, "MAE"], axis=1)
    res["ΔRMSE_vs_full"] = res.apply(lambda r: r.RMSE - full.loc[r.model, "RMSE"], axis=1)
    res.to_csv(C.TAB / "ablation_test.csv", index=False)
    pd.Series(top20, name="feature").to_csv(C.TAB / "ablation_top20_features.csv", index=False)

    # PCA effect (from the benchmark) appended for the ablation narrative
    bench = pd.read_csv(C.TAB / "regression_test.csv").set_index("model")
    pca_rows = [{"model": m, "MAE_noPCA": bench.loc[m, "MAE"], "MAE_PCA": bench.loc[f"{m} (PCA)", "MAE"],
                 "RMSE_noPCA": bench.loc[m, "RMSE"], "RMSE_PCA": bench.loc[f"{m} (PCA)", "RMSE"],
                 "PCA_components": META["pca_components_95"][m]} for m in MODEL_NAMES]
    pd.DataFrame(pca_rows).to_csv(C.TAB / "ablation_pca_effect.csv", index=False)

    piv = res.pivot(index="config", columns="model", values="ΔMAE_vs_full").reindex(list(configs)[1:])
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(piv))
    h = 0.16
    for i, m in enumerate(MODEL_NAMES):
        ax.barh(y + (i - 2) * h, piv[m], height=h * 0.9, color=plotstyle.color(m), label=m)
    ax.axvline(0, color=plotstyle.INK2, lw=0.8)
    ax.set_yticks(y, piv.index)
    ax.invert_yaxis()
    ax.set_xlabel("Change in test MAE vs full feature set (µg/m³)  —  right = feature group helps")
    ax.set_title("Feature-group ablation (fit train+val, score test)")
    ax.legend(loc="lower right")
    fig.savefig(C.FIG / "ablation_delta_mae.png")
    plt.close(fig)


# ======================================================================================
# E. Error analysis
# ======================================================================================
def errors():
    P = pd.read_parquet(C.OUT / "predictions_test.parquet")
    models = MODEL_NAMES + ["Persistence (last 24h mean)", "Seasonal climatology (station x month)"]
    P["season"] = P.issue_time.dt.month.map(lambda m: SEASONS[0 if m in (12, 1, 2) else 1 if m in (3, 4, 5)
                                                               else 2 if m in (6, 7, 8, 9) else 3])
    P["band"] = band_of(P.target)
    P["issue_hour"] = P.issue_time.dt.hour
    df = load_table(META["strategy"])
    seen = set(df[df.split.isin(["train", "val"])].StationId)
    P["station_in_training"] = np.where(P.StationId.isin(seen), "seen in train/val", "new in test")
    P["period"] = np.where((P.issue_time >= "2020-03-25") & (P.issue_time < "2020-06-01"),
                           "COVID lockdown (25 Mar-31 May 2020)", "rest of test year")

    def by(col):
        rows = []
        for key, g in P.groupby(col, observed=True):
            r = {col: key, "n": len(g), "mean_target": g.target.mean()}
            for m in models:
                r[f"MAE {m}"] = mean_absolute_error(g.target, g[m])
                r[f"Bias {m}"] = float(np.mean(g[m] - g.target))
            rows.append(r)
        return pd.DataFrame(rows)

    outs = {c: by(c) for c in ["season", "band", "issue_hour", "City", "StationId", "station_in_training",
                               "period"]}
    for c, t in outs.items():
        t.to_csv(C.TAB / f"errors_by_{c}.csv", index=False)

    # where does persistence beat each model?
    st = outs["StationId"]
    wins = {m: int((st["MAE Persistence (last 24h mean)"] < st[f"MAE {m}"]).sum()) for m in MODEL_NAMES}
    pd.Series(wins, name="stations_where_persistence_has_lower_MAE").to_csv(C.TAB / "errors_baseline_wins.csv")

    # ---- figure 1: MAE heatmaps model x (band, season, hour)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={"width_ratios": [6, 4, 4]})
    for ax, key, title in zip(axes, ["band", "season", "issue_hour"],
                              ["by observed PM2.5 band", "by season", "by issue hour (IST)"]):
        t = outs[key].set_index(key)[[f"MAE {m}" for m in models]].T
        t.index = [i.replace("MAE ", "") for i in t.index]
        im = ax.imshow(t.values, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(t.values):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > np.nanmax(t.values) * 0.6 else plotstyle.INK)
        ax.set_xticks(range(t.shape[1]), [str(c) for c in t.columns], fontsize=8)
        ax.set_yticks(range(t.shape[0]), t.index if ax is axes[0] else [""] * t.shape[0], fontsize=8)
        ax.grid(False)
        ax.set_title(f"Test MAE {title}")
    fig.tight_layout()
    fig.savefig(C.FIG / "errors_heatmaps.png")
    plt.close(fig)

    # ---- figure 2: bias by band (under-prediction of extremes)
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    b = outs["band"].set_index("band")
    x = np.arange(len(b))
    w = 0.12
    for i, m in enumerate(models):
        ax[0].bar(x + (i - 3) * w, b[f"Bias {m}"], width=w * 0.9, color=plotstyle.color(m)
                  if m in MODEL_NAMES else (plotstyle.BASELINE_COLOR if "Persist" in m else "#c3c2b7"), label=m)
    ax[0].axhline(0, color=plotstyle.INK2, lw=0.8)
    ax[0].set_xticks(x, b.index)
    ax[0].set_ylabel("Mean (forecast − observed), µg/m³")
    ax[0].set_title("Bias by observed severity band (test)")
    ax[0].legend(fontsize=7, ncol=2)
    # station-level MAE vs station mean level (best model and persistence)
    bestm = pd.read_csv(C.TAB / "regression_test.csv").query("model in @MODEL_NAMES").sort_values("MAE").model.iloc[0]
    ax[1].scatter(st.mean_target, st["MAE Persistence (last 24h mean)"], s=14, color=plotstyle.BASELINE_COLOR,
                  label="Persistence", edgecolor="white", linewidth=0.5)
    ax[1].scatter(st.mean_target, st[f"MAE {bestm}"], s=14, color=plotstyle.color(bestm), label=bestm,
                  edgecolor="white", linewidth=0.5)
    ax[1].set_xlabel("Station mean of target in test (µg/m³)")
    ax[1].set_ylabel("Station MAE (µg/m³)")
    ax[1].set_title("Per-station error grows with pollution level")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(C.FIG / "errors_bias_and_stations.png")
    plt.close(fig)

    # ---- figure 3: episode time series (most polluted test station, issue 00 IST) + scatter grid
    ep = P[(P.issue_hour == 0) & (P.issue_time >= "2019-10-15") & (P.issue_time < "2020-01-31")]
    sid = ep.groupby("StationId").target.mean().idxmax()
    e = ep[ep.StationId == sid].sort_values("issue_time")
    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.plot(e.issue_time, e.target, color=plotstyle.INK, lw=2, label="observed next-day mean")
    ax.plot(e.issue_time, e["Persistence (last 24h mean)"], color=plotstyle.BASELINE_COLOR, lw=1.2,
            label="persistence")
    for m in ["RandomForest", "XGBoost"]:
        ax.plot(e.issue_time, e[m], color=plotstyle.color(m), lw=1.5, label=m)
    ax.axhline(C.HIGH_POLLUTION_THRESHOLD, color=plotstyle.ACCENT, lw=1, ls="--")
    ax.set_title(f"Winter 2019-20 episodes at {sid} ({e.City.iloc[0]}), forecasts issued 00:00 IST")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(ncol=4)
    fig.savefig(C.FIG / "errors_episode_timeseries.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 6, figsize=(18, 3.3), sharex=True, sharey=True)
    for ax, m in zip(axes, ["Persistence (last 24h mean)"] + MODEL_NAMES):
        ax.hexbin(P.target.clip(upper=500), P[m].clip(upper=500), gridsize=50, bins="log", cmap="Blues",
                  mincnt=1)
        ax.plot([0, 500], [0, 500], color=plotstyle.ACCENT, lw=0.8)
        ax.set_title(m.replace(" (last 24h mean)", ""), fontsize=9)
        ax.set_xlabel("observed")
    axes[0].set_ylabel("forecast")
    fig.suptitle("Predicted vs observed next-24h PM2.5 (test, µg/m³, log-density)", fontsize=9)
    fig.savefig(C.FIG / "pred_vs_actual_test.png")
    plt.close(fig)
    log("errors done; persistence wins per station:", wins)


# ======================================================================================
# F. Interpretability
# ======================================================================================
def grouped_permutation_importance(pipe, X, y, groups, n_repeats=3, seed=C.SEED):
    rng = np.random.default_rng(seed)
    base = mean_absolute_error(y, pipe.predict(X))
    out = {}
    for gname, cols in groups.items():
        if not cols:
            continue
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].values[perm]       # permute the whole group jointly (same row shuffle)
            deltas.append(mean_absolute_error(y, pipe.predict(Xp)) - base)
        out[gname] = (np.mean(deltas), np.std(deltas))
    return base, out


def interpret():
    df = load_table(META["strategy"])
    _, test, feats, _ = prepare_phase(df, "final")
    sub = test.sample(20000, random_state=C.SEED)
    X, y = sub[feats], sub.target
    groups = feature_groups(feats)
    pipes = {m: joblib.load(C.MODELS / f"reg_{m}.joblib") for m in MODEL_NAMES}
    rows = []
    for m, pipe in pipes.items():
        base, imp = grouped_permutation_importance(pipe, X, y, groups)
        for gname, (mu, sd) in imp.items():
            rows.append({"model": m, "group": gname, "ΔMAE_mean": mu, "ΔMAE_std": sd, "base_MAE": base,
                         "n_features": len(groups[gname])})
        log("grouped PI", m)
    gpi = pd.DataFrame(rows)
    gpi.to_csv(C.TAB / "grouped_permutation_importance_test.csv", index=False)

    # single-feature permutation importance (top 15) for each model
    rng = np.random.default_rng(C.SEED)
    small = X.iloc[:8000]
    ys = y.iloc[:8000]
    frows = []
    for m, pipe in pipes.items():
        base = mean_absolute_error(ys, pipe.predict(small))
        for f in feats:
            Xp = small.copy()
            Xp[f] = rng.permutation(Xp[f].values)
            frows.append({"model": m, "feature": f, "ΔMAE": mean_absolute_error(ys, pipe.predict(Xp)) - base})
        log("feature PI", m)
    fpi = pd.DataFrame(frows)
    fpi.to_csv(C.TAB / "feature_permutation_importance_test.csv", index=False)

    # impurity / gain importances (model-internal, for comparison)
    imp_rows = []
    for m, pipe in pipes.items():
        fi = getattr(pipe.named_steps["model"], "feature_importances_", None)
        if fi is not None:
            for f, v in zip(feats, fi):
                imp_rows.append({"model": m, "feature": f, "importance": v})
    pd.DataFrame(imp_rows).to_csv(C.TAB / "model_internal_importance.csv", index=False)

    # ---- figures
    piv = gpi.pivot(index="group", columns="model", values="ΔMAE_mean")[MODEL_NAMES]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    yy = np.arange(len(piv))
    h = 0.16
    for i, m in enumerate(MODEL_NAMES):
        ax.barh(yy + (i - 2) * h, piv[m], height=h * 0.9, color=plotstyle.color(m), label=m)
    ax.set_yticks(yy, piv.index)
    ax.invert_yaxis()
    ax.set_xlabel("Increase in test MAE when the group is permuted jointly (µg/m³)")
    ax.set_title("Grouped permutation importance (20k test rows, 3 repeats)")
    ax.legend(loc="lower right")
    fig.savefig(C.FIG / "grouped_permutation_importance.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    for ax, m in zip(axes, MODEL_NAMES):
        t = fpi[fpi.model == m].sort_values("ΔMAE", ascending=False).head(12)
        ax.barh(t.feature, t["ΔMAE"], color=plotstyle.color(m), height=0.7)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(m)
        ax.set_xlabel("ΔMAE (µg/m³)")
    fig.suptitle("Top-12 single-feature permutation importances (8k test rows)", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIG / "feature_permutation_importance.png")
    plt.close(fig)

    # partial dependence: weather & calendar drivers, all models on one panel per feature
    pd_feats = ["wx_blh_mean24h", "wx_ws_mean24h", "wx_rh_mean24h", "wx_temp_mean24h",
                "wx_precip_sum24h", "cal_days_from_diwali", "pm25_mean24h", "nbr_pm25_mean24h"]
    pdx = sub[feats].iloc[:3000].astype("float64")
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    pdrows = []
    for ax, f in zip(axes.ravel(), pd_feats):
        for m, pipe in pipes.items():
            r = partial_dependence(pipe, pdx, [f], grid_resolution=25, percentiles=(0.02, 0.98), kind="average")
            gx, gy = r["grid_values"][0], r["average"][0]
            ax.plot(gx, gy, color=plotstyle.color(m), lw=1.6, label=m)
            pdrows += [{"feature": f, "model": m, "x": a, "partial_dependence": b} for a, b in zip(gx, gy)]
        ax.set_title(f, fontsize=9)
        ax.set_ylabel("predicted PM2.5 (µg/m³)", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Partial dependence (3k test rows): is the learned response physically sensible?", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIG / "partial_dependence.png")
    plt.close(fig)
    pd.DataFrame(pdrows).to_csv(C.TAB / "partial_dependence.csv", index=False)
    log("interpret done")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["ablation", "errors", "interpret"]
    manifest_path = C.OUT / "analysis_manifest.json"
    run_id = META["provenance"]["created_at_utc"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest.get("training_run") != run_id:
        manifest = {"training_run": run_id, "completed": []}
    for t in todo:
        {"ablation": ablation, "errors": errors, "interpret": interpret}[t]()
        manifest["completed"] = sorted(set(manifest["completed"]) | {t})
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
