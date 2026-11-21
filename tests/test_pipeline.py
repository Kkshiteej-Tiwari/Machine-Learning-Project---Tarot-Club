"""Leakage and target-construction tests.  Run:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
from build_dataset import assign_split  # noqa: E402
from features import causal_fill, model_feature_columns, station_features  # noqa: E402
from modeling import apply_climatology, fit_climatology  # noqa: E402
from data_prep import quality_control  # noqa: E402

RNG = np.random.default_rng(0)


def synthetic(n_hours=24 * 30, drop_frac=0.15):
    idx = pd.date_range("2019-01-01", periods=n_hours, freq="h")
    raw = pd.DataFrame({p: RNG.gamma(2, 30, n_hours).astype("float32") for p in C.POLLUTANTS}, index=idx)
    keep = RNG.random(n_hours) > drop_frac
    keep[0] = keep[-1] = True
    raw = raw[keep]                                    # genuine gaps: rows are absent
    wx_idx = pd.date_range("2018-12-01", "2019-03-01", freq="h")
    wx = pd.DataFrame({v: RNG.normal(10, 3, len(wx_idx)) for v in C.WX_VARS}, index=wx_idx).abs()
    city = pd.DataFrame({"sum": RNG.gamma(2, 60, len(wx_idx)), "cnt": 2.0}, index=wx_idx)
    city["sum"] += raw["PM2.5"].reindex(wx_idx).fillna(0)
    city.loc[raw.index, "cnt"] += 0  # own station already counted in cnt=2 when present
    return raw, wx, city


@pytest.mark.parametrize("strategy", ["none", "ffill", "seasonal"])
def test_features_do_not_see_issue_hour_or_future(strategy):
    raw, wx, city = synthetic()
    f1 = station_features(raw, wx, city, 28.6, 77.2, strategy)
    t = pd.Timestamp("2019-01-20 06:00")
    raw2 = raw.copy()
    fut = raw2.index >= t
    raw2.loc[fut, C.POLLUTANTS] = raw2.loc[fut, C.POLLUTANTS] * 7 + 500   # corrupt t, t+1h, ...
    wx2 = wx.copy()
    wx2.loc[wx2.index >= t] = -999
    city2 = city.copy()
    city2.loc[city2.index >= t, "sum"] += 1e5
    f2 = station_features(raw2, wx2, city2, 28.6, 77.2, strategy)
    cols = model_feature_columns(f1.columns)
    pd.testing.assert_series_equal(f1.loc[t, cols], f2.loc[t, cols], check_names=False)
    # ...but the target at t must change (it is built from t..t+23)
    assert f1.loc[t, "target"] != f2.loc[t, "target"]


def test_target_uses_clock_time_not_row_position():
    raw, wx, city = synthetic(drop_frac=0.2)
    f = station_features(raw, wx, city, 28.6, 77.2, "none")
    pm = raw["PM2.5"]
    for t in pd.date_range("2019-01-03", "2019-01-25", freq="13h"):
        win = pm[(pm.index >= t) & (pm.index <= t + pd.Timedelta(hours=23))]
        expected = win.mean() if len(win) >= C.TARGET_MIN_HOURS else np.nan
        got = f.loc[t, "target"]
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(expected, rel=1e-5)
        assert f.loc[t, "target_n_hours"] == len(win)


def test_lag_is_clock_based_across_gaps():
    raw, wx, city = synthetic(drop_frac=0.3)
    f = station_features(raw, wx, city, 28.6, 77.2, "none")
    pm = raw["PM2.5"]
    for t in pd.date_range("2019-01-10", "2019-01-20", freq="7h"):
        for k in (1, 24, 168):
            src = t - pd.Timedelta(hours=k)
            exp = pm.get(src, np.nan)
            got = f.loc[t, f"pm25_lag{k}h"]
            assert (np.isnan(exp) and np.isnan(got)) or got == pytest.approx(exp, rel=1e-5)


def test_causal_fill_is_causal():
    s = pd.Series(np.r_[np.arange(10.0), [np.nan] * 5, np.arange(100.0, 300.0)],
                  index=pd.date_range("2019-01-01", periods=215, freq="h"))
    for strat in ("ffill", "seasonal"):
        a = causal_fill(s, strat)
        s2 = s.copy()
        s2.iloc[15:] = -1          # change everything after the gap
        b = causal_fill(s2, strat)
        pd.testing.assert_series_equal(a.iloc[:15], b.iloc[:15])


def test_split_windows_are_contained():
    t = pd.Series(pd.date_range("2018-09-28", "2018-10-03", freq="6h"))
    sp = assign_split(t)
    tr_end = pd.Timestamp(C.TRAIN_END) + pd.Timedelta(hours=23)
    for ti, s in zip(t, sp):
        end = ti + pd.Timedelta(hours=23)
        if s == "train":
            assert end <= tr_end
        if s == "val":
            assert ti > tr_end
        if s == "boundary":
            assert ti <= tr_end < end


def test_climatology_uses_training_rows_only():
    fit = pd.DataFrame({"StationId": ["A"] * 40, "City": ["X"] * 40, "month": [1] * 40, "target": [50.0] * 40})
    ev = pd.DataFrame({"StationId": ["A", "B"], "City": ["X", "X"], "month": [1, 1], "target": [999.0, 1.0]})
    clim = fit_climatology(fit)
    v = apply_climatology(ev, clim)
    assert list(v) == [50.0, 50.0]          # B falls back to city x month; eval targets never used


def test_processed_dataset_meets_rubric():
    import json
    p = C.TAB / "dataset_summary.json"
    if not p.exists():
        pytest.skip("run build_dataset.py first")
    s = json.loads(p.read_text())
    for strat, d in s["strategies"].items():
        assert d["eligible_station_issue_rows"] >= 100_000
        assert d["n_model_features_engineered"] >= 50


@pytest.mark.parametrize("strategy", ["none", "ffill", "seasonal"])
@pytest.mark.parametrize("case", ["spike", "constant_run"])
def test_raw_qc_to_features_does_not_see_future(strategy, case):
    """Regression for look-ahead in cleaning, before the feature-building stage."""
    idx = pd.date_range("2019-01-01", periods=300, freq="h")
    t = idx[200]
    raw = pd.DataFrame({p: 40.0 + np.arange(len(idx)) % 9 for p in C.POLLUTANTS}, index=idx)
    if case == "spike":
        raw.loc[idx[198:201], "PM2.5"] = [40.0, 400.0, 40.0]
    else:
        raw.loc[idx[195:204], ["PM2.5", "PM10"]] = 50.0
    changed = raw.copy()
    changed.loc[changed.index >= t] += 500 + np.arange(len(changed.loc[t:]))[:, None]
    stations = pd.DataFrame({"StationId": ["A"], "City": ["Delhi"]})
    wx = pd.DataFrame({v: 10.0 for v in C.WX_VARS}, index=idx)

    def build(r):
        frame = r.rename_axis("Datetime").reset_index().assign(StationId="A")
        clean, _, _ = quality_control(frame, stations)
        clean = clean.set_index("Datetime")[C.POLLUTANTS]
        city = pd.DataFrame({"sum": clean["PM2.5"].fillna(0),
                             "cnt": clean["PM2.5"].notna().astype(float)})
        return clean, station_features(clean, wx, city, 28.6, 77.2, strategy)

    a, fa = build(raw)
    b, fb = build(changed)
    pd.testing.assert_frame_equal(a.loc[a.index < t], b.loc[b.index < t])
    cols = model_feature_columns(fa.columns)
    pd.testing.assert_series_equal(fa.loc[t, cols], fb.loc[t, cols])
    # Removing all future rows must also leave cleaned history unchanged.
    prefix, _ = build(raw.loc[raw.index < t])
    pd.testing.assert_frame_equal(a.loc[a.index < t], prefix)


def test_stuck_sensor_detection_is_trailing_and_clock_based():
    idx = pd.date_range("2019-01-01", periods=10, freq="h")
    raw = pd.DataFrame({p: [50.0] * 10 for p in C.POLLUTANTS})
    raw = raw.assign(Datetime=idx, StationId="A")
    stations = pd.DataFrame({"StationId": ["A"], "City": ["Delhi"]})
    cleaned, _, _ = quality_control(raw, stations)
    assert cleaned.loc[:4, "PM2.5"].eq(50).all()
    assert cleaned.loc[5:, "PM2.5"].isna().all()
    cleaned_gap, _, _ = quality_control(raw.drop(index=4), stations)
    assert cleaned_gap["PM2.5"].eq(50).all()  # 4-hour and 5-hour runs, not 9 consecutive hours


def test_target_derived_columns_are_not_model_inputs():
    cols = ["pm25_lag1h", "clim_station_month", "target", "target_n_hours", "base_persist24h",
            "pp_temp_next24h", "StationId", "month"]
    assert model_feature_columns(cols) == ["pm25_lag1h"]
