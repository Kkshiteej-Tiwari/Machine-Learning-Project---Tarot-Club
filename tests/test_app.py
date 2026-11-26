"""Smoke tests: the saved pipeline produces a forecast, and the Streamlit app renders one."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

@pytest.fixture
def trained_models():
    from provenance import read_model_metadata
    try:
        read_model_metadata()
    except (ValueError, FileNotFoundError) as exc:
        pytest.skip(f"Full retraining pending: {exc}")


def test_forecast_service(trained_models):
    import predict as P
    res = P.forecast("DL007", "2019-11-03 00:00")
    t = res["table"]
    assert res["split"] == "test"
    assert set(["DecisionTree", "RandomForest", "AdaBoostR2", "GradientBoosting", "XGBoost"]) <= set(t.model)
    assert np.isfinite(t.forecast_ugm3).all()
    assert t["direct classifier P(>90)"].dropna().between(0, 1).all()


def test_streamlit_app_renders_prediction(trained_models):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert "Median of 5 model forecasts" in labels
    val = [m.value for m in at.metric if m.label == "Median of 5 model forecasts"][0]
    assert "µg/m³" in val
    assert len(at.dataframe) >= 1

    # Exercise the real controls a presenter will use during a replay.
    import pandas as pd
    at.checkbox[0].check().run()
    assert not at.exception, at.exception
    comparison = at.dataframe[0].value
    assert len(comparison[comparison.model.str.endswith(" (PCA)")]) == 5
    for cohort, filename in [
        ("Known stations", "regression_test_known_stations.csv"),
        ("New stations", "regression_test_new_stations.csv"),
    ]:
        selector = next(control for control in at.selectbox if control.label == "Evaluation stations")
        selector.select(cohort).run()
        assert not at.exception, at.exception
        expected = pd.read_csv(C.TAB / filename).round(2)
        displayed = [item.value for item in at.dataframe if "stations" in item.value.columns]
        assert len(displayed) == 1
        pd.testing.assert_frame_equal(displayed[0].reset_index(drop=True), expected, check_dtype=False)
    assert any(control.label == "Issue hour" for control in at.radio)


def test_streamlit_explains_pending_retraining(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import predict as P

    def unavailable():
        raise ValueError("Saved models predate causal cleaning. Run src/train.py.")

    monkeypatch.setattr(P, "meta", unavailable)
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    assert any("Retraining required" in item.value for item in at.warning)
    assert not at.metric
