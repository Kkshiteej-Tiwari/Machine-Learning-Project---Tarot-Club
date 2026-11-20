"""Compare imputation strategies that only use information available at forecast time.

Part 1 - reconstruction: in the TRAINING period, hide 5 % of observed hourly PM2.5
readings in gaps of 1, 3, 6 and 24 hours, re-fill them with each strategy and score
MAE on the hidden values. Linear interpolation is shown ONLY as a non-causal
reference (it looks at the next valid value, i.e. the future).
Part 2 - downstream: train the same XGBoost and Decision Tree on the train split of
each model table (built with each strategy) and score on the validation split.

Usage: python src/imputation_study.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

import config as C
import plotstyle
from features import causal_fill
from modeling import make_pipeline, make_regressor, prepare_phase, load_table

plotstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

rng = np.random.default_rng(C.SEED)


def reconstruction():
    h = pd.read_parquet(C.PROCESSED / "hourly_clean.parquet", columns=["StationId", "Datetime", "PM2.5"])
    h = h[h.Datetime <= pd.Timestamp(C.TRAIN_END) + pd.Timedelta(hours=23)]
    train_median = float(h["PM2.5"].median())
    rows = []
    for gap in (1, 3, 6, 24):
        errs = {k: [] for k in ["ffill (causal, <=6h)", "seasonal 7-day same-hour (causal)",
                                "train median (causal)", "linear interpolation (NON-causal reference)"]}
        cover = {k: [] for k in errs}
        for sid, g in h.groupby("StationId"):
            s = g.set_index("Datetime")["PM2.5"]
            s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
            obs = np.flatnonzero(s.notna().values)
            if len(obs) < 500:
                continue
            n_gaps = max(1, int(0.05 * len(obs) / gap))
            starts = rng.choice(obs[:-gap], size=n_gaps, replace=False)
            idx = np.unique((starts[:, None] + np.arange(gap)[None, :]).ravel())
            idx = idx[idx < len(s)]
            idx = idx[s.values[idx] == s.values[idx]]       # only originally observed values
            truth = s.values[idx]
            m = s.copy()
            m.iloc[idx] = np.nan
            fills = {
                "ffill (causal, <=6h)": causal_fill(m, "ffill"),
                "seasonal 7-day same-hour (causal)": causal_fill(m, "seasonal"),
                "train median (causal)": m.fillna(train_median),
                "linear interpolation (NON-causal reference)": m.interpolate(limit_area="inside"),
            }
            for k, f in fills.items():
                v = f.values[idx]
                ok = ~np.isnan(v)
                errs[k].append(np.abs(v[ok] - truth[ok]))
                cover[k].append(ok)
        for k in errs:
            e = np.concatenate(errs[k])
            c = np.concatenate(cover[k])
            rows.append({"gap_hours": gap, "strategy": k, "MAE": e.mean(), "coverage_pct": 100 * c.mean(),
                         "n_hidden": int(len(c))})
    return pd.DataFrame(rows)


def downstream():
    rows = []
    for strat in ["none", "ffill", "seasonal"]:
        df = load_table(strat)
        fit, ev, feats, _ = prepare_phase(df, "dev")
        for name, params in [("XGBoost", {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600}),
                             ("DecisionTree", {"max_depth": 12, "min_samples_leaf": 50})]:
            pipe = make_pipeline(make_regressor(name, params))
            pipe.fit(fit[feats], fit["target"])
            p = pipe.predict(ev[feats])
            rows.append({"strategy": strat, "model": name, "val_MAE": mean_absolute_error(ev.target, p),
                         "val_RMSE": float(np.sqrt(mean_squared_error(ev.target, p))),
                         "residual_NaN_share_train_%": float(100 * fit[feats].isna().mean().mean())})
        print(rows[-2:])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rec = reconstruction()
    rec.to_csv(C.TAB / "imputation_reconstruction.csv", index=False)
    print(rec.round(2).to_string())
    ds = downstream()
    ds.to_csv(C.TAB / "imputation_downstream.csv", index=False)
    print(ds.round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    piv = rec.pivot(index="gap_hours", columns="strategy", values="MAE")
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#8a8984"]
    for c, col in zip(piv.columns, cols):
        ax[0].plot(piv.index, piv[c], marker="o", color=col, label=c,
                   linestyle="--" if "NON-causal" in c else "-")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks([1, 3, 6, 24], ["1", "3", "6", "24"])
    ax[0].set_xlabel("Length of hidden gap (hours)")
    ax[0].set_ylabel("MAE on hidden PM2.5 (µg/m³)")
    ax[0].set_title("Reconstruction of hidden hourly PM2.5 (train period)")
    ax[0].legend()
    piv2 = ds.pivot(index="strategy", columns="model", values="val_RMSE")
    x = np.arange(len(piv2))
    for i, m in enumerate(piv2.columns):
        ax[1].bar(x + (i - 0.5) * 0.38, piv2[m], width=0.36, color=plotstyle.color(m), label=m)
    ax[1].set_xticks(x, piv2.index)
    ax[1].set_ylabel("Validation RMSE (µg/m³)")
    ax[1].set_title("Downstream forecast error by imputation strategy")
    ax[1].set_ylim(piv2.values.min() * 0.9, piv2.values.max() * 1.03)
    ax[1].legend()
    fig.savefig(C.FIG / "imputation_comparison.png")
    best = ds[ds.model == "XGBoost"].sort_values("val_RMSE").iloc[0]["strategy"]
    (C.TAB / "imputation_choice.json").write_text(json.dumps({"chosen_strategy": best}))
    print("chosen:", best)
