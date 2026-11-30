"""Shared modelling utilities: data loading, train-only climatology, model zoo, metrics."""
import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

import config as C
from features import model_feature_columns

MODEL_NAMES = ["DecisionTree", "RandomForest", "AdaBoostR2", "GradientBoosting", "XGBoost"]
LECTURE_REF = {
    "DecisionTree": "Lecture 14 (decision-tree regression, variance-reduction split); Lecture 15 (cost-complexity pruning)",
    "RandomForest": "Lecture 14 (bagging, bootstrap sampling, random feature selection, max_depth/min_samples/max_features)",
    "AdaBoostR2": "Lecture 16 (AdaBoost sample re-weighting, learner importance); R2 variant = Drucker (1997) for continuous targets",
    "GradientBoosting": "Lecture 16 (gradient boosting: base guess, pseudo-residuals, tree on residuals, learning rate)",
    "XGBoost": "Lecture 16 reading 'XGBoost (eXtreme Gradient Boosting)'",
    "PCA": "Lectures 17-18 (centering, covariance eigenvectors, variance maximisation / reconstruction error)",
}


# ------------------------------------------------------------------------------------------
def load_table(strategy="ffill"):
    """Load the processed model table for an imputation strategy and add a ``month`` column."""
    df = pd.read_parquet(C.PROCESSED / f"model_table_{strategy}.parquet")
    df["month"] = df["issue_time"].dt.month
    return df


def fit_climatology(fit_df: pd.DataFrame, min_n=30):
    """Seasonal BASELINE learned from the training portion only (not an input):
    station x month mean, falling back to city x month, then month (network)."""
    st = fit_df.groupby(["StationId", "month"])["target"].agg(["mean", "size"])
    ci = fit_df.groupby(["City", "month"])["target"].agg(["mean", "size"])
    mo = fit_df.groupby("month")["target"].mean()
    return {"station": st[st["size"] >= min_n]["mean"], "city": ci[ci["size"] >= min_n]["mean"], "month": mo}


def apply_climatology(df: pd.DataFrame, clim) -> pd.Series:
    """Look up the fitted climatology for each row (station -> city -> network month fallback)."""
    k_st = pd.MultiIndex.from_arrays([df["StationId"], df["month"]])
    k_ci = pd.MultiIndex.from_arrays([df["City"], df["month"]])
    v = pd.Series(clim["station"].reindex(k_st).values, index=df.index)
    v = v.fillna(pd.Series(clim["city"].reindex(k_ci).values, index=df.index))
    v = v.fillna(df["month"].map(clim["month"]))
    return v.astype("float32")


def prepare_phase(df, phase):
    """phase 'dev': fit on train, evaluate on val. phase 'final': fit on train+val, evaluate on test."""
    if phase == "dev":
        fit, ev = df[df.split == "train"].copy(), df[df.split == "val"].copy()
    else:
        fit, ev = df[df.split.isin(["train", "val"])].copy(), df[df.split == "test"].copy()
    clim = fit_climatology(fit)
    fit["clim_station_month"] = apply_climatology(fit, clim)
    ev["clim_station_month"] = apply_climatology(ev, clim)
    feats = model_feature_columns([c for c in fit.columns if c != "month"])
    assert "clim_station_month" not in feats
    return fit, ev, feats, clim


# ------------------------------------------------------------------------------------------
def make_regressor(name, params):
    """Build the named regressor with tuned ``params`` plus the project's fixed settings."""
    p = dict(params)
    if name == "DecisionTree":
        return DecisionTreeRegressor(random_state=C.SEED, **p)
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=150, max_samples=0.5, n_jobs=-1, random_state=C.SEED, **p)
    if name == "AdaBoostR2":
        depth = p.pop("base_depth")
        return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20),
                                 random_state=C.SEED, **p)
    if name == "GradientBoosting":
        n = p.pop("n_estimators", 400)
        return GradientBoostingRegressor(n_estimators=n, subsample=0.8, random_state=C.SEED, **p)
    if name == "XGBoost":
        return XGBRegressor(tree_method="hist", subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                            n_jobs=-1, random_state=C.SEED, **p)
    raise ValueError(name)


def make_classifier(name, params):
    """Classification counterpart of make_regressor, reusing the regression hyper-parameters."""
    p = dict(params)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=C.SEED, **p)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=150, max_samples=0.5, n_jobs=-1, random_state=C.SEED, **p)
    if name == "AdaBoostR2":   # classification counterpart: discrete AdaBoost (SAMME) as in Lecture 16
        depth = p.pop("base_depth")
        p.pop("loss", None)
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20),
                                  random_state=C.SEED, **p)
    if name == "GradientBoosting":
        n = p.pop("n_estimators", 400)
        return GradientBoostingClassifier(n_estimators=n, subsample=0.8, random_state=C.SEED, **p)
    if name == "XGBoost":
        p.pop("early_stopping_rounds", None)
        return XGBClassifier(tree_method="hist", subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                             n_jobs=-1, random_state=C.SEED, **p)
    raise ValueError(name)


def make_pipeline(estimator, pca=False):
    """Median-impute -> standardise -> (optional PCA keeping 95% variance) -> estimator."""
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=C.SEED)))
    steps.append(("model", estimator))
    return Pipeline(steps)


def timed_fit(pipe, X, y, **fit_kw):
    """Fit ``pipe`` in place and return the wall-clock training time in seconds."""
    t0 = time.perf_counter()
    pipe.fit(X, y, **fit_kw)
    return time.perf_counter() - t0


def model_size_mb(obj):
    """Size in MB of ``obj`` when serialised with joblib (compress=3)."""
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.tell() / 1e6


# ------------------------------------------------------------------------------------------
def regression_metrics(y, p, severe_cut=None):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    out = {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "R2": r2_score(y, p), "Bias": float(np.mean(p - y))}
    if severe_cut is not None:
        m = y >= severe_cut
        out["MAE_top5pct"] = mean_absolute_error(y[m], p[m])
        out["Bias_top5pct"] = float(np.mean(p[m] - y[m]))
    m = y > 120
    if m.any():
        out["MAE_veryPoor+(>120)"] = mean_absolute_error(y[m], p[m])
        out["Recall_like_hit_rate_>120"] = float(np.mean(p[m] > 120))
    return out


def classification_metrics(y_true, score, threshold):
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(score) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0), "F1": f1_score(y_true, pred, zero_division=0),
            "PR_AUC": average_precision_score(y_true, score), "TP": int(tp), "FP": int(fp), "FN": int(fn),
            "TN": int(tn), "positive_rate": float(y_true.mean())}


def best_f1_threshold(y_true, score, grid):
    """Return the threshold in ``grid`` that maximises F1 on the given labels."""
    best = max(grid, key=lambda t: f1_score(y_true, (score > t).astype(int), zero_division=0))
    return float(best)
