"""Build the modelling dataset.

Steps
 1. QC the raw CPCB hourly data (data_prep.quality_control) -> data/processed/hourly_clean.parquet
 2. Hourly city totals of PM2.5 (for neighbour-station features)
 3. Hourly ERA5 weather per city
 4. For every station and each imputation strategy: features + target for every hour,
    then keep issue hours ISSUE_HOURS and eligible rows.
 5. Chronological split on the TARGET WINDOW, programmatic verification of the rubric
    (>= 100,000 rows, >= 50 features) and a JSON summary.

Usage: python src/build_dataset.py [--strategies none ffill seasonal]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config as C
from data_prep import load_raw_hourly, load_stations, quality_control
from features import IMPUTATION_STRATEGIES, model_feature_columns, station_features

ISSUE_HOURS = [0, 6, 12, 18]     # forecasts issued four times a day (IST)
MIN_RECENT_PM_HOURS = 12         # eligibility: >= 12 valid PM2.5 hours in the 24 h before issue


def assign_split(issue_time: pd.Series) -> pd.Series:
    start = issue_time
    end = issue_time + pd.Timedelta(hours=23)          # last hourly stamp inside the target window
    tr_end = pd.Timestamp(C.TRAIN_END) + pd.Timedelta(hours=23)
    va_end = pd.Timestamp(C.VAL_END) + pd.Timedelta(hours=23)
    te_end = pd.Timestamp(C.TEST_END) + pd.Timedelta(hours=23)
    split = np.select(
        [end <= tr_end,
         (start > tr_end) & (end <= va_end),
         (start > va_end) & (end <= te_end)],
        ["train", "val", "test"], default="boundary")
    return pd.Series(split, index=issue_time.index)


def load_weather():
    wx = {}
    for city in C.CITY_COORDS:
        d = pd.read_csv(C.RAW_WX / f"{city}.csv", parse_dates=["time"]).set_index("time")
        d.index.name = "Datetime"
        wx[city] = d.astype("float32")
    return wx


def main(strategies):
    raw = load_raw_hourly()
    stations = load_stations()
    clean, qc, unit_flags = quality_control(raw, stations)
    qc.to_csv(C.TAB / "qc_summary.csv", index=False)
    unit_flags.to_csv(C.TAB / "qc_unit_flags.csv", index=False)
    print(qc.to_string())
    clean.to_parquet(C.PROCESSED / "hourly_clean.parquet", index=False)
    stations.to_csv(C.PROCESSED / "stations.csv", index=False)

    city_of = stations.set_index("StationId")["City"]
    clean["City"] = clean["StationId"].map(city_of)
    city_tot = clean.groupby(["City", "Datetime"])["PM2.5"].agg(["sum", "count"]).rename(
        columns={"count": "cnt"}).reset_index()
    city_tot.to_parquet(C.PROCESSED / "city_pm25_totals.parquet", index=False)
    city_tot = {c: g.set_index("Datetime")[["sum", "cnt"]] for c, g in city_tot.groupby("City")}
    wx = load_weather()

    summary = {"raw_hourly_rows": int(len(raw)), "stations_with_data": int(raw.StationId.nunique()),
               "cities_with_data": int(clean.City.nunique()),
               "raw_time_span": [str(raw.Datetime.min()), str(raw.Datetime.max())],
               "issue_hours_IST": ISSUE_HOURS, "strategies": {}}

    for strat in strategies:
        parts, daily_any = [], 0
        for sid, g in clean.groupby("StationId"):
            city = city_of[sid]
            lat, lon = C.CITY_COORDS[city]
            feat = station_features(g.set_index("Datetime")[C.POLLUTANTS], wx[city], city_tot[city],
                                    lat, lon, strategy=strat)
            feat = feat[feat.index.hour.isin(ISSUE_HOURS)]
            ok = feat["target"].notna() & (feat["miss_pm25_nvalid24h"] >= MIN_RECENT_PM_HOURS)
            feat = feat[ok].reset_index()
            feat.insert(0, "StationId", sid)
            feat.insert(1, "City", city)
            parts.append(feat)
        df = pd.concat(parts, ignore_index=True)
        df["split"] = assign_split(df["issue_time"])
        n_boundary = int((df.split == "boundary").sum())
        df = df[df.split != "boundary"].reset_index(drop=True)
        feats = model_feature_columns(df.columns)
        df.to_parquet(C.PROCESSED / f"model_table_{strat}.parquet", index=False)

        daily = df[df.issue_time.dt.hour == 0]
        s = {
            "eligible_station_issue_rows": int(len(df)),
            "n_model_features_engineered": len(feats),
            "n_model_features": len(feats),
            "climatology_role": "baseline only; excluded from model inputs",
            "rows_by_split": df.split.value_counts().to_dict(),
            "rows_dropped_straddling_split_boundary": n_boundary,
            "stations": int(df.StationId.nunique()), "cities": int(df.City.nunique()),
            "stations_by_split": df.groupby("split").StationId.nunique().to_dict(),
            "issue_time_span": [str(df.issue_time.min()), str(df.issue_time.max())],
            "rows_by_year": df.issue_time.dt.year.value_counts().sort_index().to_dict(),
            "next_day_calendar_mean_rows_issue_00IST": int(len(daily)),
            "positive_rate_gt90": float((df.target > C.HIGH_POLLUTION_THRESHOLD).mean()),
        }
        s["rubric_rows_ok"] = s["eligible_station_issue_rows"] >= 100_000
        s["rubric_features_ok"] = s["n_model_features_engineered"] >= 50
        s["daily_only_design_meets_100k"] = s["next_day_calendar_mean_rows_issue_00IST"] >= 100_000
        assert s["rubric_rows_ok"] and s["rubric_features_ok"], s
        summary["strategies"][strat] = {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()})
                                        for k, v in s.items()}
        print(strat, json.dumps(summary["strategies"][strat], indent=1, default=str))

    # daily design check on the raw data (independent of issue-hour sampling)
    pm = clean.assign(date=clean.Datetime.dt.normalize()).groupby(["StationId", "date"])["PM2.5"].count()
    summary["station_days_with_valid_daily_mean_ge18h"] = int((pm >= C.TARGET_MIN_HOURS).sum())
    (C.TAB / "dataset_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    pd.Series(model_feature_columns(df.columns)).to_csv(C.TAB / "feature_list.csv", index=False,
                                                        header=["feature"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=IMPUTATION_STRATEGIES)
    main(ap.parse_args().strategies)
