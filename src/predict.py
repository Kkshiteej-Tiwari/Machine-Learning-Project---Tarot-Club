"""Inference service used by the Streamlit app (and by tests).

Rebuilds the features for a station with the SAME code path as training
(features.station_features), adds the saved train+val climatology, and runs the
saved final pipelines. Any historical issue time can be replayed.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

import config as C
from features import station_features
from modeling import MODEL_NAMES, apply_climatology
from provenance import read_model_metadata

BAND_EDGES = [(lo, hi, name) for lo, hi, name in C.PM25_BANDS]


def pm25_band(v):
    """Map a PM2.5 concentration (µg/m³) to its CPCB band name; NaN/None gives "n/a"."""
    if v is None or np.isnan(v):
        return "n/a"
    for lo, hi, name in BAND_EDGES:
        if lo < v <= hi or (lo == 0 and v <= hi):
            return name
    return BAND_EDGES[-1][2]


@lru_cache(maxsize=1)
def meta():
    return read_model_metadata()


@lru_cache(maxsize=1)
def stations():
    st = pd.read_csv(C.PROCESSED / "stations.csv")
    have = pd.read_parquet(C.PROCESSED / "hourly_clean.parquet", columns=["StationId"]).StationId.unique()
    return st[st.StationId.isin(have)].sort_values(["City", "StationName"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def models(include_pca=False):
    out = {}
    for m in MODEL_NAMES:
        out[m] = joblib.load(C.MODELS / f"reg_{m}.joblib")
        if include_pca:
            out[f"{m} (PCA)"] = joblib.load(C.MODELS / f"reg_{m}_pca.joblib")
    return out


@lru_cache(maxsize=1)
def classifiers():
    return {m: joblib.load(C.MODELS / f"clf_{m}.joblib") for m in MODEL_NAMES}


@lru_cache(maxsize=1)
def climatology():
    return joblib.load(C.MODELS / "climatology_final.joblib")


@lru_cache(maxsize=4)
def _city_totals(city):
    t = pd.read_parquet(C.PROCESSED / "city_pm25_totals.parquet", filters=[("City", "==", city)])
    return t.set_index("Datetime")[["sum", "cnt"]]


@lru_cache(maxsize=4)
def _weather(city):
    d = pd.read_csv(C.RAW_WX / f"{city}.csv", parse_dates=["time"]).set_index("time")
    d.index.name = "Datetime"
    return d.astype("float32")


@lru_cache(maxsize=8)
def station_hourly(station_id):
    h = pd.read_parquet(C.PROCESSED / "hourly_clean.parquet", filters=[("StationId", "==", station_id)])
    return h.set_index("Datetime")[C.POLLUTANTS].sort_index()


@lru_cache(maxsize=8)
def station_feature_frame(station_id):
    st = stations().set_index("StationId").loc[station_id]
    lat, lon = C.CITY_COORDS[st.City]
    f = station_features(station_hourly(station_id), _weather(st.City), _city_totals(st.City), lat, lon,
                         strategy=meta()["strategy"])
    f = f.reset_index()
    f["StationId"], f["City"] = station_id, st.City
    f["month"] = f.issue_time.dt.month
    f["clim_station_month"] = apply_climatology(f, climatology())
    return f.set_index("issue_time")


def split_of(issue_time):
    """Name the data split whose whole 24 h target window contains ``issue_time``."""
    window = pd.Timedelta(hours=23)
    start = pd.Timestamp(issue_time)
    end = start + window
    train_end = pd.Timestamp(C.TRAIN_END) + window
    val_end = pd.Timestamp(C.VAL_END) + window
    test_end = pd.Timestamp(C.TEST_END) + window
    if end <= train_end:
        return "train"
    if start > train_end and end <= val_end:
        return "validation"
    if start > val_end and end <= test_end:
        return "test"
    if end > test_end:
        return "outside evaluation"
    return "split boundary"


def forecast(station_id, issue_time, include_pca=False):
    """Return a dict with model forecasts, classification and context for one issue time."""
    issue_time = pd.Timestamp(issue_time)
    f = station_feature_frame(station_id)
    if issue_time not in f.index:
        raise ValueError(f"{issue_time} is outside the data range of {station_id}")
    row = f.loc[[issue_time]]
    feats = meta()["features"]
    X = row[feats]
    thr_opt = meta()["val_optimal_thresholds"]
    out_rows = []
    for name, pipe in models(include_pca).items():
        p = float(pipe.predict(X)[0])
        base = name.replace(" (PCA)", "")
        r = {"model": name, "forecast_ugm3": p, "PM2.5 band": pm25_band(p),
             f"> {C.HIGH_POLLUTION_THRESHOLD:g}": p > C.HIGH_POLLUTION_THRESHOLD}
        if "(PCA)" not in name:
            proba = float(classifiers()[base].predict_proba(X)[0, 1])
            r["direct classifier P(>90)"] = proba
            r["direct classifier alert"] = proba > thr_opt[f"{base} classifier (direct)"]
            r["regressor alert (val-tuned thr)"] = p > thr_opt[f"{base} regressor > threshold"]
        out_rows.append(r)
    base_rows = [
        {"model": "Persistence (last 24h mean)", "forecast_ugm3": float(row["base_persist24h"].iloc[0])},
        {"model": "Seasonal climatology", "forecast_ugm3": float(row["clim_station_month"].iloc[0])},
        {"model": "7-day mean", "forecast_ugm3": float(row["base_mean7d"].iloc[0])},
    ]
    for b in base_rows:
        b["PM2.5 band"] = pm25_band(b["forecast_ugm3"])
        b[f"> {C.HIGH_POLLUTION_THRESHOLD:g}"] = b["forecast_ugm3"] > C.HIGH_POLLUTION_THRESHOLD
    table = pd.DataFrame(out_rows + base_rows)
    actual = float(row["target"].iloc[0])
    return {
        "station": station_id, "issue_time": issue_time, "split": split_of(issue_time),
        "station_seen_in_training": station_id in meta()["training_stations"],
        "table": table, "actual_next24h_mean": actual, "actual_band": pm25_band(actual),
        "actual_n_hours": float(row["target_n_hours"].iloc[0]),
        "recent_valid_pm25_hours_24h": float(row["miss_pm25_nvalid24h"].iloc[0]),
        "eligible": bool(row["miss_pm25_nvalid24h"].iloc[0] >= 12),
        "features": X.T.rename(columns={issue_time: "value"}),
    }


def recent_observations(station_id, issue_time, hours_before=168, hours_after=24):
    """Hourly pollutant readings around an issue time, labelled as known vs. verification-only."""
    h = station_hourly(station_id)
    t = pd.Timestamp(issue_time)
    grid = pd.date_range(t - pd.Timedelta(hours=hours_before), t + pd.Timedelta(hours=hours_after - 1), freq="h")
    r = h.reindex(grid)
    r["period"] = np.where(r.index < t, "known at issue time", "after issue (verification only)")
    return r.rename_axis("Datetime").reset_index()
