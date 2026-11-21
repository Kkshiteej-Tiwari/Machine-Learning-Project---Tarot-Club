"""Leakage-safe feature and target construction for one station.

Convention (verified against the CPCB daily file: station_day = mean of hourly
stamps 00:00..23:00 of the same date): an hourly record stamped h describes the
hour h..h+1 IST.

For an issue time t (on the hour, IST):
  * features may only use records stamped <= t-1h (that hour has closed at t);
  * target  y(t) = mean of PM2.5 records stamped t, t+1h, ..., t+23h, valid only
    if >= TARGET_MIN_HOURS of those 24 hourly values exist.
Every station series is re-indexed to a COMPLETE hourly grid before any shift or
rolling window, so a missing hour stays a missing row and can never shift the
horizon ("shift(k)" always means "k hours earlier on the clock").

All past-window features are built as s.shift(1).rolling(w): the shift(1)
guarantees the window ends at t-1h, never at t.
"""
import numpy as np
import pandas as pd

import config as C

PM_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
PM_MEANS = [3, 6, 12, 24, 72, 168]
CO_POLLUTANTS = ["PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
IMPUTATION_STRATEGIES = ["none", "ffill", "seasonal"]


def _slug(p):
    return p.lower().replace(".", "")


def causal_fill(s: pd.Series, strategy: str) -> pd.Series:
    """Fill gaps using ONLY earlier timestamps (safe at forecast time).

    none     : leave gaps (rolling stats skip NaN; residual NaN -> train median later)
    ffill    : carry the last valid reading forward for at most 6 hours
    seasonal : replace a gap by the mean of the same clock-hour over the previous
               7 days (stamps u-24h ... u-168h), i.e. a trailing diurnal profile
    Linear/spline interpolation is deliberately NOT offered: it uses the next valid
    reading, which may lie after the issue time.
    """
    if strategy == "none":
        return s
    if strategy == "ffill":
        return s.ffill(limit=6)
    if strategy == "seasonal":
        prof = pd.concat([s.shift(24 * k) for k in range(1, 8)], axis=1).mean(axis=1)
        return s.fillna(prof)
    raise ValueError(strategy)


def _past_mean(s, w, minp=None):
    return s.shift(1).rolling(w, min_periods=minp or max(1, w // 4)).mean()


def calendar_features(t: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=t)
    hour = t.hour
    doy = t.day_of_year
    month = t.month
    out["cal_issue_hour"] = hour
    out["cal_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["cal_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["cal_dow"] = t.day_of_week
    out["cal_is_weekend"] = (t.day_of_week >= 5).astype(int)
    out["cal_month"] = month
    out["cal_month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["cal_month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    out["cal_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["cal_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    season = np.select([month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8, 9])],
                       [0, 1, 2], default=3)  # 0 winter, 1 pre-monsoon, 2 monsoon, 3 post-monsoon
    out["cal_season"] = season
    diw = pd.to_datetime(C.DIWALI).values.astype("datetime64[D]")
    days = t.values.astype("datetime64[D]")
    diff = (days[:, None] - diw[None, :]).astype(int)          # days since each Diwali
    nearest = diff[np.arange(len(days)), np.abs(diff).argmin(axis=1)]
    out["cal_days_from_diwali"] = np.clip(nearest, -30, 30)
    out["cal_diwali_window"] = (np.abs(nearest) <= 3).astype(int)
    return out


def station_features(raw: pd.DataFrame, wx: pd.DataFrame, city_tot: pd.DataFrame,
                     lat: float, lon: float, strategy: str = "ffill") -> pd.DataFrame:
    """raw: cleaned hourly pollutants of ONE station indexed by Datetime (may have gaps).
    wx: hourly weather of the station's city indexed by Datetime.
    city_tot: hourly 'sum' and 'cnt' of cleaned PM2.5 over all stations of the city.
    Returns one row per hour of the station's complete grid (issue time = index)."""
    grid = pd.date_range(raw.index.min().floor("D"), raw.index.max(), freq="h", name="issue_time")
    r = raw.reindex(grid)
    f = {}
    pm = r[C.TARGET_POLLUTANT]
    pmf = causal_fill(pm, strategy)

    # ---- target-pollutant (PM2.5) history -------------------------------------------------
    for k in PM_LAGS:
        f[f"pm25_lag{k}h"] = pmf.shift(k)
    for w in PM_MEANS:
        f[f"pm25_mean{w}h"] = _past_mean(pmf, w)
    past24 = pmf.shift(1).rolling(24, min_periods=6)
    f["pm25_std24h"] = past24.std()
    f["pm25_max24h"] = past24.max()
    f["pm25_min24h"] = past24.min()
    f["pm25_median24h"] = past24.median()
    f["pm25_trend6h"] = _past_mean(pmf, 6) - pmf.shift(7).rolling(6, min_periods=2).mean()
    f["pm25_ewm12h"] = pmf.shift(1).ewm(halflife=12, ignore_na=True).mean()
    # same clock-hour, previous 7 days (diurnal profile anchor for the target window start)
    f["pm25_samehour_mean7d"] = pd.concat([pmf.shift(24 * k) for k in range(1, 8)], axis=1).mean(axis=1)
    # missingness indicators (always from the RAW series, never from the filled one)
    valid = pm.notna().astype(float)
    f["miss_pm25_nvalid24h"] = valid.shift(1).rolling(24, min_periods=1).sum()
    f["miss_pm25_nvalid168h"] = valid.shift(1).rolling(168, min_periods=1).sum()
    last_valid = pd.Series(np.where(pm.notna(), np.arange(len(pm)), np.nan), index=grid).ffill().shift(1)
    f["miss_pm25_hours_since_valid"] = np.clip(np.arange(len(pm)) - last_valid, 0, 168)

    # ---- co-pollutant history --------------------------------------------------------------
    nvalid_co = []
    for p in CO_POLLUTANTS:
        sp = causal_fill(r[p], strategy)
        f[f"{_slug(p)}_lag1h"] = sp.shift(1)
        f[f"{_slug(p)}_mean24h"] = _past_mean(sp, 24)
        nvalid_co.append(r[p].notna().astype(float).shift(1).rolling(24, min_periods=1).mean())
    f["pm10_mean168h"] = _past_mean(causal_fill(r["PM10"], strategy), 168)
    f["pm_ratio_24h"] = f["pm25_mean24h"] / f["pm10_mean24h"]
    f["miss_copoll_frac_valid24h"] = pd.concat(nvalid_co, axis=1).mean(axis=1)

    # ---- meteorology (ERA5 observed up to t-1h; no target-time weather) --------------------
    w = wx.reindex(grid)
    rad = np.deg2rad(w["wind_direction_10m"])
    ws_ms = w["wind_speed_10m"] / 3.6
    u = -ws_ms * np.sin(rad)
    v = -ws_ms * np.cos(rad)
    vent = w["boundary_layer_height"] * ws_ms
    base = {"temp": w["temperature_2m"], "rh": w["relative_humidity_2m"], "dew": w["dew_point_2m"],
            "pres": w["surface_pressure"], "ws": ws_ms, "u": u, "v": v, "cloud": w["cloud_cover"],
            "swrad": w["shortwave_radiation"], "blh": w["boundary_layer_height"]}
    for k_, s_ in base.items():
        f[f"wx_{k_}_lag1h"] = s_.shift(1)
    for k_ in ["temp", "rh", "ws", "u", "v", "cloud", "blh"]:
        f[f"wx_{k_}_mean24h"] = _past_mean(base[k_], 24)
    f["wx_temp_range24h"] = base["temp"].shift(1).rolling(24).max() - base["temp"].shift(1).rolling(24).min()
    f["wx_blh_max24h"] = base["blh"].shift(1).rolling(24).max()
    f["wx_precip_sum24h"] = w["precipitation"].shift(1).rolling(24, min_periods=1).sum()
    f["wx_precip_sum72h"] = w["precipitation"].shift(1).rolling(72, min_periods=1).sum()
    f["wx_pres_tend24h"] = base["pres"].shift(1) - base["pres"].shift(25)
    f["wx_vent_mean24h"] = _past_mean(vent, 24)

    # ---- neighbouring stations in the same city (spatial) ----------------------------------
    ct = city_tot.reindex(grid)
    o_sum = ct["sum"].fillna(0) - pm.fillna(0)
    o_cnt = ct["cnt"].fillna(0) - pm.notna().astype(float)
    f["nbr_pm25_lag1h"] = (o_sum.shift(1) / o_cnt.shift(1).replace(0, np.nan))
    f["nbr_pm25_mean24h"] = (o_sum.shift(1).rolling(24, min_periods=1).sum()
                             / o_cnt.shift(1).rolling(24, min_periods=1).sum().replace(0, np.nan))
    f["nbr_n_reporting24h"] = o_cnt.shift(1).rolling(24, min_periods=1).mean()
    f["geo_lat"] = pd.Series(lat, index=grid)
    f["geo_lon"] = pd.Series(lon, index=grid)

    out = pd.DataFrame(f, index=grid)
    out = out.join(calendar_features(grid))

    # ---- target: next-24-hour mean of RAW (cleaned, never imputed) PM2.5 -------------------
    out["target_n_hours"] = valid.rolling(24, min_periods=1).sum().shift(-23)
    out["target"] = pm.rolling(24, min_periods=C.TARGET_MIN_HOURS).mean().shift(-23)

    # ---- baselines (from the raw series, so they do not depend on the imputation strategy) --
    out["base_persist24h"] = pm.shift(1).rolling(24, min_periods=12).mean()   # "tomorrow = today"
    out["base_last_hour"] = pm.shift(1).ffill(limit=5)
    out["base_mean7d"] = pm.shift(1).rolling(168, min_periods=48).mean()

    # ---- NOT model inputs: observed weather over the target window ("perfect-prognosis"
    #      proxy for a weather forecast). Used only in a clearly labelled oracle experiment.
    for k_, s_ in {"temp": base["temp"], "rh": base["rh"], "ws": base["ws"], "blh": base["blh"],
                   "vent": vent}.items():
        out[f"pp_{k_}_next24h"] = s_.rolling(24).mean().shift(-23)
    out["pp_precip_next24h"] = w["precipitation"].rolling(24).sum().shift(-23)
    return out.astype("float32")


# Feature groups used for ablation and grouped permutation importance -----------------------
def feature_groups(columns):
    groups = {
        "PM2.5 history": [c for c in columns if c.startswith("pm25_")],
        "Co-pollutant history": [c for c in columns if any(c.startswith(_slug(p) + "_") for p in CO_POLLUTANTS)
                                 or c == "pm_ratio_24h"],
        "Missingness indicators": [c for c in columns if c.startswith("miss_")],
        "Weather (observed to issue time)": [c for c in columns if c.startswith("wx_")],
        "Calendar": [c for c in columns if c.startswith("cal_")],
        "Neighbour stations & location": [c for c in columns if c.startswith("nbr_") or c.startswith("geo_")],
        "Station climatology": [c for c in columns if c.startswith("clim_")],
    }
    return groups


def model_feature_columns(df_columns):
    """All legitimate model inputs (excludes targets, baselines, oracle weather, ids)."""
    excl_prefix = ("target", "base_", "pp_", "clim_")
    excl = {"StationId", "City", "issue_time", "split", "year", "month"}
    return [c for c in df_columns if not c.startswith(excl_prefix) and c not in excl]
