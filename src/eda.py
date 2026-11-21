"""Exploratory data analysis, missingness analysis and leakage audit.

Usage: python src/eda.py      (after build_dataset.py)
Writes figures to outputs/figures and tables to outputs/tables.
"""
import json

import numpy as np
import pandas as pd

import config as C
import plotstyle
from features import feature_groups, model_feature_columns

plotstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

UNITS = {p: "µg/m³" for p in C.POLLUTANTS}
UNITS["CO"] = "mg/m³"
SEASONS = {0: "Winter (DJF)", 1: "Pre-monsoon (MAM)", 2: "Monsoon (JJAS)", 3: "Post-monsoon (ON)"}


def season_of(month):
    return np.select([month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8, 9])], [0, 1, 2], 3)


def main():
    h = pd.read_parquet(C.PROCESSED / "hourly_clean.parquet")
    st = pd.read_csv(C.PROCESSED / "stations.csv")
    h["City"] = h.StationId.map(st.set_index("StationId").City)

    # ---------------- overview
    overview = pd.DataFrame({
        "pollutant": C.POLLUTANTS, "unit": [UNITS[p] for p in C.POLLUTANTS],
        "observed_hours": [int(h[p].notna().sum()) for p in C.POLLUTANTS],
        "missing_%_of_station_grid": None,
        "median": [float(h[p].median()) for p in C.POLLUTANTS],
        "p99": [float(h[p].quantile(0.99)) for p in C.POLLUTANTS]})
    # full hourly grid per station (first..last record) to measure missingness honestly
    grids = []
    for sid, g in h.groupby("StationId"):
        idx = pd.date_range(g.Datetime.min(), g.Datetime.max(), freq="h")
        gg = g.set_index("Datetime").reindex(idx)
        gg["StationId"], gg["City"] = sid, g.City.iloc[0]
        grids.append(gg.rename_axis("Datetime").reset_index())
    full = pd.concat(grids, ignore_index=True)
    overview["missing_%_of_station_grid"] = [100 * full[p].isna().mean() for p in C.POLLUTANTS]
    overview.round(2).to_csv(C.TAB / "eda_pollutant_overview.csv", index=False)
    span = {"stations": int(h.StationId.nunique()), "cities": int(h.City.nunique()),
            "first": str(h.Datetime.min()), "last": str(h.Datetime.max()), "frequency": "hourly (IST)",
            "station_grid_hours": int(len(full)), "raw_rows": int(len(h))}
    (C.TAB / "eda_overview.json").write_text(json.dumps(span, indent=1))

    full["year"] = full.Datetime.dt.year
    full["season"] = season_of(full.Datetime.dt.month)
    miss = full[C.POLLUTANTS].isna()
    # by pollutant x year
    by_year = miss.groupby(full.year).mean().mul(100).round(1)
    by_year.to_csv(C.TAB / "missing_pct_pollutant_by_year.csv")
    by_season = miss.groupby(full.season).mean().mul(100).round(1).rename(index=SEASONS)
    by_season.to_csv(C.TAB / "missing_pct_pollutant_by_season.csv")
    by_station = miss.groupby(full.StationId).mean().mul(100).round(1)
    by_station.insert(0, "City", st.set_index("StationId").City.reindex(by_station.index))
    by_station.to_csv(C.TAB / "missing_pct_pollutant_by_station.csv")
    # station x year (PM2.5) heatmap; "not yet reporting" years shown blank
    sy = full.groupby(["StationId", "year"])["PM2.5"].apply(lambda s: 100 * s.isna().mean()).unstack()
    sy = sy.loc[sy.notna().sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1, 1.3]})
    im = ax[0].imshow(sy.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax[0].set_yticks(range(len(sy)), sy.index, fontsize=4.5)
    ax[0].set_xticks(range(len(sy.columns)), sy.columns)
    ax[0].grid(False)
    ax[0].set_title("PM2.5 missing % by station × year\n(blank = station not yet reporting)")
    fig.colorbar(im, ax=ax[0], shrink=0.5, label="% hours missing")
    im2 = ax[1].imshow(by_year.T.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax[1].set_yticks(range(len(C.POLLUTANTS)), C.POLLUTANTS)
    ax[1].set_xticks(range(len(by_year)), by_year.index)
    for (i, j), v in np.ndenumerate(by_year.T.values):
        ax[1].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                   color="white" if v > 60 else plotstyle.INK)
    ax[1].grid(False)
    ax[1].set_title("Missing % by pollutant × year (station-hour grid)")
    fig.tight_layout()
    fig.savefig(C.FIG / "missingness_heatmaps.png")
    plt.close(fig)

    # informative missingness: is a PM2.5 gap more likely after high pollution?
    full = full.sort_values(["StationId", "Datetime"])
    prev = full.groupby("StationId")["PM2.5"].shift(1)
    band = pd.cut(prev, [0, 30, 60, 90, 120, 250, 1001], labels=[b[2] for b in C.PM25_BANDS])
    nxt_missing = full["PM2.5"].isna()
    inf = nxt_missing.groupby(band, observed=True).mean().mul(100).rename("P(next hour missing) %")
    inf_season = miss["PM2.5"].groupby(full.season).mean().mul(100)
    inf.to_frame().to_csv(C.TAB / "missing_vs_previous_pm25_band.csv")

    # ---------------- seasonal & diurnal patterns
    h["month"] = h.Datetime.dt.month
    h["hour"] = h.Datetime.dt.hour
    h["season"] = season_of(h.month)
    top = h.groupby("City")["PM2.5"].count().sort_values(ascending=False).index[:8]
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
    cmap = ["#2a78d6", "#eb6834", "#1baf7a"]
    # monthly profile: network median with IQR band, plus Delhi (highlighted city)
    mon = h.groupby("month")["PM2.5"].quantile([0.25, 0.5, 0.75]).unstack()
    ax[0].fill_between(mon.index, mon[0.25], mon[0.75], color=plotstyle.SEQ_BLUE[1], alpha=0.6, lw=0,
                       label="network IQR")
    ax[0].plot(mon.index, mon[0.5], color=cmap[0], label="network median")
    dmon = h[h.City == "Delhi"].groupby("month")["PM2.5"].median()
    ax[0].plot(dmon.index, dmon.values, color=cmap[1], label="Delhi median")
    ax[0].axhline(C.NAAQS_24H_PM25, color=plotstyle.ACCENT, lw=1, ls="--")
    ax[0].text(1.1, C.NAAQS_24H_PM25 + 4, "NAAQS 24-h (60)", fontsize=7, color=plotstyle.INK2)
    ax[0].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax[0].set_title("Seasonal cycle of hourly PM2.5")
    ax[0].set_ylabel("PM2.5 (µg/m³)")
    ax[0].legend()
    di = h.groupby(["season", "hour"])["PM2.5"].median().unstack(0)
    for s, col in zip([0, 3, 1, 2], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]):
        ax[1].plot(di.index, di[s], color=col, label=SEASONS[s])
    ax[1].set_xlabel("Hour of day (IST)")
    ax[1].set_title("Diurnal cycle of PM2.5 by season (median)")
    ax[1].legend()
    cm = h.groupby("City")["PM2.5"].median().sort_values()
    ax[2].barh(cm.index, cm.values, color=plotstyle.SEQ_BLUE[3], height=0.7)
    ax[2].axvline(C.NAAQS_24H_PM25, color=plotstyle.ACCENT, lw=1, ls="--")
    ax[2].tick_params(axis="y", labelsize=6.5)
    ax[2].set_title("Spatial: median PM2.5 by city")
    ax[2].set_xlabel("PM2.5 (µg/m³)")
    fig.tight_layout()
    fig.savefig(C.FIG / "eda_seasonal_diurnal_spatial.png")
    plt.close(fig)

    # ---------------- modelling table: target distribution, class balance
    strat = json.loads((C.TAB / "imputation_choice.json").read_text())["chosen_strategy"]
    df = pd.read_parquet(C.PROCESSED / f"model_table_{strat}.parquet")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ax[0].hist(df.target.clip(upper=500), bins=100, color=plotstyle.SEQ_BLUE[3])
    top = ax[0].get_ylim()[1] * 1.12
    ax[0].set_ylim(0, top)
    for lo, hi, name in C.PM25_BANDS:
        if lo > 0:
            ax[0].axvline(lo, color=plotstyle.ACCENT if lo == C.HIGH_POLLUTION_THRESHOLD else plotstyle.INK2,
                          lw=0.8, ls="--")
        ax[0].text(lo + 3, top * 0.97, name, fontsize=6.5, rotation=90, va="top", color=plotstyle.INK2)
    ax[0].set_title("Target: next-24h mean PM2.5 (clipped at 500 for display)")
    ax[0].set_xlabel("µg/m³")
    df["season"] = season_of(df.issue_time.dt.month)
    cb = df.assign(pos=df.target > C.HIGH_POLLUTION_THRESHOLD).groupby(["split", "season"]).pos.mean().unstack(0)
    cb = cb[["train", "val", "test"]].rename(index=SEASONS)
    x = np.arange(len(cb))
    for i, (sp, col) in enumerate(zip(cb.columns, ["#2a78d6", "#eb6834", "#1baf7a"])):
        ax[1].bar(x + (i - 1) * 0.27, 100 * cb[sp], width=0.25, color=col, label=sp)
    ax[1].set_xticks(x, cb.index, fontsize=8)
    ax[1].set_ylabel("% rows > 90 µg/m³")
    ax[1].set_title("Class balance: PM2.5-only 'Poor or worse' share by season & split")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(C.FIG / "eda_target_class_balance.png")
    plt.close(fig)
    bal = df.assign(pos=df.target > C.HIGH_POLLUTION_THRESHOLD).groupby("split").agg(
        rows=("target", "size"), positive_rate=("pos", "mean"), target_mean=("target", "mean"),
        target_p95=("target", lambda s: s.quantile(0.95)), stations=("StationId", "nunique"))
    bal.to_csv(C.TAB / "class_balance_by_split.csv")

    # feature-target Spearman correlation on TRAIN rows only
    tr = df[df.split == "train"]
    feats = model_feature_columns(df.columns)
    corr = tr[feats].corrwith(tr.target, method="spearman").sort_values(key=np.abs, ascending=False)
    corr.rename("spearman_rho_train").to_csv(C.TAB / "feature_target_spearman_train.csv")

    # ---------------- leakage audit
    groups = feature_groups(feats)
    audit = [
        ("Raw-data QC before features", 0, "CAUSAL",
         "Negative values and trailing constant runs only; no next-hour lookup or retrospective run deletion. Abrupt jumps are kept. Raw-to-feature tests perturb future readings."),
        ("PM2.5 history (lags 1-168 h, past means/std/max/min/EWM, same-hour 7-day mean)",
         len(groups["PM2.5 history"]), "SAFE",
         "Built from stamps <= t-1h via shift(k>=1) on a complete hourly grid; unit test perturbs t..t+23 and checks features are unchanged."),
        ("Co-pollutant history (PM10, NO, NO2, NOx, NH3, CO, SO2, O3, BTX lag-1h & 24h means)",
         len(groups["Co-pollutant history"]), "SAFE",
         "Past values only. Same-time values are excluded because they would not be known at issue time."),
        ("Missingness indicators", len(groups["Missingness indicators"]), "SAFE",
         "Counts of valid readings in windows ending at t-1h; computed from the raw series."),
        ("Weather observed up to issue time (ERA5 lag-1h, 24h means/sums, tendency)",
         len(groups["Weather (observed to issue time)"]), "RETROSPECTIVE PROXY",
         "Only stamps <= t-1h. Caveat: ERA5 is a reanalysis released with ~5 days latency; in operations it stands in for station observations/NWP analysis available at issue time."),
        ("Weather over the target window (pp_* columns)", 6, "LEAKY -> EXCLUDED",
         "Observed target-time weather. Used only in a labelled oracle comparison, not an operational forecast or a proven upper bound."),
        ("Calendar (issue hour, weekday, month, day-of-year, season, Diwali distance)",
         len(groups["Calendar"]), "SAFE", "Deterministic functions of the clock; Diwali dates are known in advance."),
        ("Neighbour stations (same-city other-station PM2.5, lag-1h & 24h) and city coordinates",
         len(groups["Neighbour stations & location"]), "SAFE",
         "Other stations' readings up to t-1h. Own station removed from the city total."),
        ("Station climatology (station x month mean target)", 0, "BASELINE ONLY",
         "Excluded from model inputs. Seasonal baseline fitted on train for validation and train+val for test."),
        ("AQI, AQI_Bucket (Kaggle columns)", 0, "LEAKY -> EXCLUDED",
         "Deterministic function of same-time sub-indices incl. PM2.5; never loaded."),
        ("Same-time / future PM2.5 (stamps >= t)", 0, "LEAKY -> EXCLUDED", "Only used to construct the target."),
        ("Imputation by interpolation / centred windows", 0, "LEAKY -> NOT USED",
         "Uses the next valid value; only causal ffill / trailing seasonal fill are used."),
        ("Imputer medians, scaler, PCA", 0, "SAFE",
         "Inside sklearn Pipeline, fitted on the training portion of each phase only."),
    ]
    a = pd.DataFrame(audit, columns=["feature group", "n features", "verdict", "reason"])
    a.to_csv(C.TAB / "leakage_audit.csv", index=False)
    print(overview.round(1).to_string())
    print(inf.round(2))
    print(inf_season.round(1))
    print(bal)


if __name__ == "__main__":
    main()
