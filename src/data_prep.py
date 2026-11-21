"""Loading and quality control (QC) of the raw CPCB hourly station data.

QC rules (all counts are written to outputs/tables/qc_summary.csv):
  1. Impossible values: negative concentrations -> NaN.
  2. Suspected stuck PM sensor: from the sixth identical consecutive clock-hour
     onward -> NaN. Earlier readings are never revised using future run length.
     Missing hours break a run. This is a heuristic, not proof of sensor failure.
  3. Abrupt PM2.5 jumps relative to the previous two clock-hours are reported,
     including same-hour city corroboration, but KEPT. A true episode onset
     cannot be distinguished from an isolated spike without future information.
  4. Instrument range: PM values of 999-1000 ug/m3 are kept (genuine extreme
     episodes reported at the analyser's upper range) but flagged/counted.
  5. Unit consistency: each station's median per pollutant is compared with the
     network median; ratios > 20x or < 1/20 are reported (none are auto-converted).
  6. PM2.5 > PM10 inconsistencies are counted but not removed (different
     instruments; small violations are normal).
Missing values are NOT filled here; imputation happens in features.py so that
it can only use information available at forecast time.
"""
import numpy as np
import pandas as pd

import config as C

STUCK_RUN = 6


def load_raw_hourly():
    df = pd.read_csv(C.RAW_CPCB / "station_hour.csv", low_memory=False,
                     usecols=["StationId", "Datetime"] + C.POLLUTANTS)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    for p in C.POLLUTANTS:
        df[p] = df[p].astype("float32")
    return df.sort_values(["StationId", "Datetime"]).reset_index(drop=True)


def load_stations():
    st = pd.read_csv(C.RAW_CPCB / "stations.csv")
    st["lat"] = st["City"].map(lambda c: C.CITY_COORDS.get(c, (np.nan, np.nan))[0])
    st["lon"] = st["City"].map(lambda c: C.CITY_COORDS.get(c, (np.nan, np.nan))[1])
    return st


def _runs(values: pd.Series, sid: pd.Series, times: pd.Series) -> pd.Series:
    """Trailing run length known at each hour; gaps and station changes reset it."""
    same = ((values == values.shift()) & (sid == sid.shift()) & values.notna()
            & times.diff().eq(pd.Timedelta(hours=1)))
    grp = (~same).cumsum()
    return values.groupby(grp).cumcount() + 1


def quality_control(df: pd.DataFrame, stations: pd.DataFrame):
    df = df.sort_values(["StationId", "Datetime"]).reset_index(drop=True).copy()
    if df.duplicated(["StationId", "Datetime"]).any():
        raise ValueError("Duplicate station/hour readings must be resolved before QC")
    qc = []
    n_obs = {p: int(df[p].notna().sum()) for p in C.POLLUTANTS}

    # 1. negatives
    for p in C.POLLUTANTS:
        m = df[p] < 0
        qc.append({"rule": "negative -> NaN", "pollutant": p, "rows": int(m.sum()), "observed": n_obs[p]})
        df.loc[m, p] = np.nan

    # 2. Only mask readings once the trailing run reaches the threshold.
    for p in ["PM2.5", "PM10"]:
        run = _runs(df[p], df["StationId"], df["Datetime"])
        m = (run >= STUCK_RUN) & df[p].notna()
        qc.append({"rule": f"trailing constant run >= {STUCK_RUN} h -> NaN (no backdating)", "pollutant": p, "rows": int(m.sum()),
                   "observed": n_obs[p]})
        df.loc[m, p] = np.nan
    for p in [q for q in C.POLLUTANTS if q not in ("PM2.5", "PM10")]:
        run = _runs(df[p], df["StationId"], df["Datetime"])
        m = (run >= 24) & df[p].notna()
        qc.append({"rule": "constant run >= 24 h (reported only, gases have coarse resolution)",
                   "pollutant": p, "rows": int(m.sum()), "observed": n_obs[p]})

    # 3. One-sided jump diagnostics only. Do not delete possible episode onsets.
    city = stations.set_index("StationId")["City"]
    df["City"] = df["StationId"].map(city)
    x = df["PM2.5"]
    same_station_prev = df["StationId"].eq(df["StationId"].shift()) & \
        (df["Datetime"] - df["Datetime"].shift() == pd.Timedelta(hours=1))
    prev = x.shift().where(same_station_prev)
    prev2 = x.shift(2).where(same_station_prev & same_station_prev.shift(1, fill_value=False))
    nb = np.fmax(prev, prev2)
    cand = (x > 3 * nb) & (x - nb > 150) & prev.notna() & prev2.notna()
    # corroboration: max PM2.5 of OTHER stations of the same city in the same hour
    # second-largest value in the city-hour: if the station is the city maximum this is the best
    # "other" station; otherwise the city maximum itself is the best other station.
    g = df.groupby(["City", "Datetime"])["PM2.5"]
    rk = g.rank(ascending=False, method="first")
    second = df["PM2.5"].where(rk == 2).groupby([df["City"], df["Datetime"]]).transform("max")
    city_max = g.transform("max")
    other_best = np.where(x >= city_max, second, city_max)
    corroborated = other_best >= 0.5 * x
    m = cand & ~corroborated
    qc.append({"rule": "abrupt uncorroborated PM2.5 jump (kept, reported)", "pollutant": "PM2.5",
               "rows": int(m.sum()), "observed": n_obs["PM2.5"]})
    qc.append({"rule": "abrupt PM2.5 jump (kept, corroborated by city)", "pollutant": "PM2.5",
               "rows": int((cand & corroborated).sum()), "observed": n_obs["PM2.5"]})

    # 4. instrument range
    for p in ["PM2.5", "PM10"]:
        m = df[p] >= 999
        qc.append({"rule": "value at analyser range 999-1000 (kept, flagged)", "pollutant": p,
                   "rows": int(m.sum()), "observed": n_obs[p]})
    # 6. PM2.5 > PM10
    m = (df["PM2.5"] > 1.5 * df["PM10"]) & (df["PM2.5"] > 30)
    qc.append({"rule": "PM2.5 > 1.5 x PM10 (kept, reported)", "pollutant": "PM2.5",
               "rows": int(m.sum()), "observed": n_obs["PM2.5"]})

    # 5. Retrospective diagnostic ONLY: never alters values or enters features.
    med = df.groupby("StationId")[C.POLLUTANTS].median()
    ratio = (med / med.median()).stack().rename("ratio_to_network_median").reset_index()
    ratio.columns = ["StationId", "pollutant", "ratio_to_network_median"]
    unit_flags = ratio[(ratio.ratio_to_network_median > 20) | (ratio.ratio_to_network_median < 0.05)]

    qc = pd.DataFrame(qc)
    qc["pct_of_observed"] = (100 * qc["rows"] / qc["observed"]).round(3)
    return df.drop(columns=["City"]), qc, unit_flags
