"""Small synthetic smoke tests, not substitutes for full benchmark training."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C
from modeling import MODEL_NAMES, make_classifier, make_pipeline, make_regressor
from provenance import read_model_metadata


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("variant", ["regression", "pca_regression", "classification"])
def test_model_roundtrip_on_synthetic_data(name, variant, tmp_path):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(80, 6)), columns=list("abcdef"))
    X.loc[::7, "b"] = np.nan
    y = 50 + 10 * X.a + rng.normal(size=len(X))
    params = {"max_depth": 2}
    if name == "AdaBoostR2":
        params = {"base_depth": 2, "n_estimators": 3, "learning_rate": 0.1, "loss": "linear"}
    elif name in ("GradientBoosting", "XGBoost"):
        params["n_estimators"] = 3
    classifier = variant == "classification"
    if classifier:
        y = (y > 50).astype(int)
    model = make_classifier(name, params) if classifier else make_regressor(name, params)
    pipe = make_pipeline(model, pca=variant == "pca_regression").fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump(pipe, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(pipe.predict(X), restored.predict(X))
    assert np.isfinite(restored.predict(X)).all()
    if classifier:
        probabilities = restored.predict_proba(X)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)


def test_legacy_or_incomplete_models_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MODELS", tmp_path)
    with pytest.raises(ValueError, match="No trained models"):
        read_model_metadata()
    (tmp_path / "meta.json").write_text(json.dumps({"features": ["clim_station_month"]}))
    with pytest.raises(ValueError, match="predate causal cleaning"):
        read_model_metadata()
    (tmp_path / "meta.json").write_text(json.dumps({"schema_version": 2}))
    assert read_model_metadata()["schema_version"] == 2
    (tmp_path / "training_in_progress.json").write_text("{}")
    with pytest.raises(ValueError, match="Training is incomplete"):
        read_model_metadata()
