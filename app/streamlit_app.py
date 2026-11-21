"""PM2.5 early-warning demo (historical forecast replay).

Run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
import predict as P  # noqa: E402

st.set_page_config(page_title="PM2.5 Forecast Replay", page_icon="🌫️", layout="wide")

MODEL_COLORS = {"DecisionTree": "#2a78d6", "RandomForest": "#eb6834", "AdaBoostR2": "#1baf7a",
                "GradientBoosting": "#eda100", "XGBoost": "#e87ba4"}
BAND_COLOR = {"Good": "#1baf7a", "Satisfactory": "#8fd19e", "Moderate": "#eda100", "Poor": "#eb6834",
              "Very Poor": "#e34948", "Severe": "#8b1a1a", "n/a": "#8a8984"}

st.title("Next-24-hour PM2.5 forecast — CPCB stations, India")
try:
    meta = P.meta()
except (ValueError, FileNotFoundError) as exc:
    st.warning("Retraining required before forecasts are available.")
    st.write(str(exc))
    st.info("The preprocessing was corrected. The original saved models and benchmark results "
            "must be regenerated before this demo can display updated predictions.")
    st.stop()
stations = P.stations()
st.caption("**Historical forecast replay.** Pick a station and a past issue time: the app rebuilds the "
           "features from data available *before* that time, runs the saved models, and then shows what "
           "actually happened. Category = PM2.5-only sub-index band of the Indian National AQI "
           "(24-h mean); it is **not** the official multi-pollutant AQI.")
st.info("Research replay using ERA5 reanalysis as a weather proxy. Reanalysis may be published after "
        "the issue time; these are not live operational forecasts. The historical test period was "
        "previously inspected during project development.")

with st.sidebar:
    st.header("Forecast set-up")
    city = st.selectbox("City", sorted(stations.City.unique()), index=sorted(stations.City.unique()).index("Delhi"))
    s_city = stations[stations.City == city]
    label = st.selectbox("Station", s_city.StationName + " (" + s_city.StationId + ")")
    sid = label.split("(")[-1].rstrip(")")
    hourly = P.station_hourly(sid)
    first, last = hourly.index.min().date(), (hourly.index.max() - pd.Timedelta(hours=23)).date()
    default = max(first, min(last, pd.Timestamp("2019-11-03").date()))
    day = st.date_input("Issue date (IST)", value=default, min_value=first, max_value=last)
    hour = st.selectbox("Issue hour (IST)", meta["issue_hours"], format_func=lambda h: f"{h:02d}:00")
    include_pca = st.checkbox("Also show PCA variants", value=False)
    st.markdown("---")
    st.markdown(f"**Target:** mean PM2.5 over the 24 h starting at the issue time "
                f"(≥{C.TARGET_MIN_HOURS} valid hours).  \n**Alert:** > {C.HIGH_POLLUTION_THRESHOLD:g} µg/m³ "
                "('Poor' or worse PM2.5 band).")
    st.markdown(f"Splits — train ≤ {C.TRAIN_END}, validation ≤ {C.VAL_END}, test ≤ {C.TEST_END}.")

issue_time = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
tab1, tab2, tab3 = st.tabs(["Forecast", "Station replay (test period)", "Benchmark results"])

with tab1:
    try:
        with st.spinner("Building features and running models…"):
            res = P.forecast(sid, issue_time, include_pca=include_pca)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    split = res["split"]
    msg = {"test": "Issue time is in the **test period**, excluded from fitting these models.",
           "validation": "Issue time is in the **validation period** (used for tuning; final models were refit on it).",
           "train": "Issue time is in the **training period** — in-sample, so forecasts look optimistic.",
           "split boundary": "Target window straddles a split boundary.",
           "outside evaluation": "Target window is outside the evaluated date range."}[split]
    (st.success if split == "test" else st.warning)(f"Historical forecast replay · {msg}")
    st.caption("Station history: " + ("present in train/validation." if res["station_seen_in_training"]
                                      else "new to the fitted models; consult new-station benchmark results."))
    if not res["eligible"]:
        st.warning(f"Only {res['recent_valid_pm25_hours_24h']:.0f} valid PM2.5 hours in the last 24 h "
                   "(model rows require ≥12) — treat this forecast with caution.")

    tbl = res["table"]
    main = tbl[tbl.model.isin(list(MODEL_COLORS))].copy()
    ens = main.forecast_ugm3.median()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Median of 5 model forecasts", f"{ens:.0f} µg/m³", help="Median across the five course models")
    c2.metric("Forecast PM2.5 band", P.pm25_band(ens))
    votes = int(main["direct classifier alert"].sum())
    c3.metric("High-pollution alert (direct classifiers)", f"{votes}/5 models",
              help="Each direct classifier uses its validation-chosen probability threshold")
    if pd.notna(res["actual_next24h_mean"]):
        c4.metric("Observed (verification)", f"{res['actual_next24h_mean']:.0f} µg/m³",
                  delta=f"{ens - res['actual_next24h_mean']:+.0f} forecast error", delta_color="off")
    else:
        c4.metric("Observed (verification)", "n/a", help="Fewer than 18 valid hours in the target window")

    st.subheader("Model comparison")
    show = tbl.copy()
    show["forecast_ugm3"] = show.forecast_ugm3.round(1)
    if "direct classifier P(>90)" in show:
        show["direct classifier P(>90)"] = show["direct classifier P(>90)"].round(3)
    st.dataframe(show, hide_index=True, use_container_width=True)

    bar = alt.Chart(tbl.dropna(subset=["forecast_ugm3"])).mark_bar(cornerRadiusEnd=4, height=14).encode(
        y=alt.Y("model:N", sort=None, title=None),
        x=alt.X("forecast_ugm3:Q", title="Forecast next-24h mean PM2.5 (µg/m³)"),
        color=alt.Color("model:N", legend=None, scale=alt.Scale(
            domain=list(tbl.model), range=[MODEL_COLORS.get(m.replace(" (PCA)", ""), "#8a8984") for m in tbl.model])),
        tooltip=["model", alt.Tooltip("forecast_ugm3:Q", format=".1f"), "PM2.5 band"])
    rules = [alt.Chart(pd.DataFrame({"x": [C.HIGH_POLLUTION_THRESHOLD], "lab": ["alert threshold 90"]}))
             .mark_rule(color="#e34948", strokeDash=[4, 3]).encode(x="x:Q", tooltip=["lab"])]
    if pd.notna(res["actual_next24h_mean"]):
        rules.append(alt.Chart(pd.DataFrame({"x": [res["actual_next24h_mean"]], "lab": ["observed"]}))
                     .mark_rule(color="#0b0b0b", strokeWidth=2).encode(x="x:Q", tooltip=["lab"]))
    st.altair_chart(alt.layer(bar, *rules), use_container_width=True)
    st.caption("Black line = observed next-24h mean (revealed only because this is a replay). Red dashed = 90 µg/m³.")

    st.subheader("Recent observations at the station")
    obs = P.recent_observations(sid, issue_time)
    pol = st.multiselect("Pollutants", C.POLLUTANTS, default=["PM2.5", "PM10"])
    long = obs.melt(id_vars=["Datetime", "period"], value_vars=pol, var_name="pollutant", value_name="value")
    line = alt.Chart(long).mark_line(strokeWidth=1.8).encode(
        x=alt.X("Datetime:T", title="IST"), y=alt.Y("value:Q", title="concentration (CO in mg/m³, others µg/m³)"),
        color=alt.Color("pollutant:N"), strokeDash=alt.StrokeDash("period:N", title=None),
        tooltip=["Datetime:T", "pollutant", alt.Tooltip("value:Q", format=".1f"), "period"])
    issue_rule = alt.Chart(pd.DataFrame({"t": [issue_time]})).mark_rule(color="#52514e").encode(x="t:T")
    st.altair_chart(line + issue_rule, use_container_width=True)
    st.caption("Solid = known when the forecast was issued; dashed = the 24 h being forecast (verification only). "
               "Gaps are missing readings.")

    with st.expander("Inputs the models saw (feature vector)"):
        st.dataframe(res["features"], use_container_width=True)

with tab2:
    preds = pd.read_parquet(C.OUT / "predictions_test.parquet", filters=[("StationId", "==", sid)])
    if preds.empty:
        st.info("This station has no eligible rows in the test period.")
    else:
        hsel = st.radio("Issue hour", meta["issue_hours"], horizontal=True, format_func=lambda h: f"{h:02d}:00")
        p = preds[preds.issue_time.dt.hour == hsel]
        cols = ["target", "Persistence (last 24h mean)"] + list(MODEL_COLORS)
        long = p.melt(id_vars="issue_time", value_vars=cols, var_name="series", value_name="ugm3")
        long["series"] = long.series.replace({"target": "Observed"})
        dom = ["Observed", "Persistence (last 24h mean)"] + list(MODEL_COLORS)
        rng = ["#0b0b0b", "#8a8984"] + list(MODEL_COLORS.values())
        ch = alt.Chart(long).mark_line(strokeWidth=1.5).encode(
            x=alt.X("issue_time:T", title="Issue time (IST)"), y=alt.Y("ugm3:Q", title="next-24h mean PM2.5"),
            color=alt.Color("series:N", scale=alt.Scale(domain=dom, range=rng)),
            tooltip=["issue_time:T", "series", alt.Tooltip("ugm3:Q", format=".1f")]).interactive()
        st.altair_chart(ch, use_container_width=True)
        err = {c: (p[c] - p.target).abs().mean() for c in cols[1:]}
        st.dataframe(pd.DataFrame({"model": list(err), "MAE at this station (µg/m³)": [round(v, 1) for v in err.values()]}),
                     hide_index=True)

with tab3:
    cohort = st.selectbox("Evaluation stations", ["All stations", "Known stations", "New stations"])
    table_file = {"All stations": "regression_test.csv", "Known stations": "regression_test_known_stations.csv",
                  "New stations": "regression_test_new_stations.csv"}[cohort]
    reg = pd.read_csv(C.TAB / table_file)
    st.subheader("Regression — historical test period")
    st.dataframe(reg.round(2), hide_index=True, use_container_width=True)
    cls = pd.read_csv(C.TAB / "classification_test.csv")
    st.subheader("High-pollution classification (> 90 µg/m³, PM2.5-only) — test")
    st.dataframe(cls.round(3), hide_index=True, use_container_width=True)
    for f in ["ablation_delta_mae.png", "grouped_permutation_importance.png", "errors_heatmaps.png",
              "pr_curves_test.png"]:
        fp = C.FIG / f
        if fp.exists():
            st.image(str(fp), use_container_width=True)
