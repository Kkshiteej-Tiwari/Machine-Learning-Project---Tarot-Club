"""Loading and quality control (QC) of the raw CPCB hourly station data.

QC rules (all counts are written to outputs/tables/qc_summary.csv):
  1. Impossible values: negative concentrations -> NaN.
  2. Stuck sensor: >= STUCK_RUN consecutive identical non-missing PM2.5 / PM10
     readings -> the whole run is set to NaN (an optical/BAM monitor reporting the
     exact same value to 2 decimals for 6+ hours is a frozen logger, not air).
  3. Isolated single-hour PM2.5 spike: value > 3x both neighbouring hours AND more
     than 150 ug/m3 above them AND NOT corroborated by another station in the same
     city (no other station >= 50 % of the value in that hour) -> NaN.
     Sustained or city-wide episodes (e.g. Diwali night) are therefore kept.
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


def _runs(values: pd.Series, sid: pd.Series) -> pd.Series:
    """Length of the run of identical consecutive values (per station) each row belongs to."""
    same = (values == values.shift()) & (sid == sid.shift()) & values.notna()
    grp = (~same).cumsum()
    return values.groupby(grp).transform("size")


def quality_control(df: pd.DataFrame, stations: pd.DataFrame):
    df = df.copy()
    qc = []
    n_obs = {p: int(df[p].notna().sum()) for p in C.POLLUTANTS}

    # 1. negatives
    for p in C.POLLUTANTS:
        m = df[p] < 0
        qc.append({"rule": "negative -> NaN", "pollutant": p, "rows": int(m.sum()), "observed": n_obs[p]})
        df.loc[m, p] = np.nan

    # 2. stuck sensor runs (PM only); runs are computed on the observed sequence of hours.
    for p in ["PM2.5", "PM10"]:
        run = _runs(df[p], df["StationId"])
        m = (run >= STUCK_RUN) & df[p].notna()
        qc.append({"rule": f"stuck run >= {STUCK_RUN} h -> NaN", "pollutant": p, "rows": int(m.sum()),
                   "observed": n_obs[p]})
        df.loc[m, p] = np.nan
    for p in [q for q in C.POLLUTANTS if q not in ("PM2.5", "PM10")]:
        run = _runs(df[p], df["StationId"])
        m = (run >= 24) & df[p].notna()
        qc.append({"rule": "constant run >= 24 h (reported only, gases have coarse resolution)",
                   "pollutant": p, "rows": int(m.sum()), "observed": n_obs[p]})

    # 3. isolated, uncorroborated PM2.5 spikes (needs a gap-free hourly grid per station)
    city = stations.set_index("StationId")["City"]
    df["City"] = df["StationId"].map(city)
    x = df["PM2.5"]
    same_station_prev = df["StationId"].eq(df["StationId"].shift()) & \
        (df["Datetime"] - df["Datetime"].shift() == pd.Timedelta(hours=1))
    same_station_next = df["StationId"].eq(df["StationId"].shift(-1)) & \
        (df["Datetime"].shift(-1) - df["Datetime"] == pd.Timedelta(hours=1))
    prev = x.shift().where(same_station_prev)
    nxt = x.shift(-1).where(same_station_next)
    nb = np.fmax(prev, nxt)
    cand = (x > 3 * nb) & (x - nb > 150) & prev.notna() & nxt.notna()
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
    qc.append({"rule": "isolated uncorroborated PM2.5 spike -> NaN", "pollutant": "PM2.5",
               "rows": int(m.sum()), "observed": n_obs["PM2.5"]})
    qc.append({"rule": "isolated spike candidates kept (corroborated by city)", "pollutant": "PM2.5",
               "rows": int((cand & corroborated).sum()), "observed": n_obs["PM2.5"]})
    df.loc[m, "PM2.5"] = np.nan

    # 4. instrument range
    for p in ["PM2.5", "PM10"]:
        m = df[p] >= 999
        qc.append({"rule": "value at analyser range 999-1000 (kept, flagged)", "pollutant": p,
                   "rows": int(m.sum()), "observed": n_obs[p]})
    # 6. PM2.5 > PM10
    m = (df["PM2.5"] > 1.5 * df["PM10"]) & (df["PM2.5"] > 30)
    qc.append({"rule": "PM2.5 > 1.5 x PM10 (kept, reported)", "pollutant": "PM2.5",
               "rows": int(m.sum()), "observed": n_obs["PM2.5"]})

    # 5. unit consistency (station median vs network median)
    med = df.groupby("StationId")[C.POLLUTANTS].median()
    ratio = (med / med.median()).stack().rename("ratio_to_network_median").reset_index()
    ratio.columns = ["StationId", "pollutant", "ratio_to_network_median"]
    unit_flags = ratio[(ratio.ratio_to_network_median > 20) | (ratio.ratio_to_network_median < 0.05)]

    qc = pd.DataFrame(qc)
    qc["pct_of_observed"] = (100 * qc["rows"] / qc["observed"]).round(3)
    return df.drop(columns=["City"]), qc, unit_flags
