"""Model-ready loading and train-only preprocessing (used in the modelling phase)."""
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
import config as C


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Clip to quantiles learned from the training rows."""

    def __init__(self, low=0.01, high=0.99):
        self.low, self.high = low, high

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(values, self.low, axis=0)
        self.upper_ = np.nanquantile(values, self.high, axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def check_features(columns):
    spec = C.load_scenarios()
    bad = {"row_id", C.TIME, C.SENSOR, C.TARGET, "target_label", "target_time", "target_row_id",
           "horizon_h", "current_label"} | set(spec["excluded_leakage"]) | set(spec["excluded_metadata"])
    hit = [c for c in columns if c in bad or c.split("__")[0] in bad]
    if hit:
        raise ValueError(f"forbidden predictor(s): {hit}")


def load_xy(scenario, target="T1", temporal=False):
    """Return X, y and info (row_id, times, sensor, zone), in chronological order."""
    sets = json.loads((C.PROCESSED / "feature_sets.json").read_text())
    columns = sets[scenario]["base"] + (sets[scenario]["engineered"] if temporal else [])
    check_features(columns)
    data = pd.read_csv(C.PROCESSED / "data_clean.csv")
    if temporal:
        data = data.merge(pd.read_csv(C.PROCESSED / "temporal_features.csv"), on="row_id", validate="1:1")
    t = pd.read_csv(C.PROCESSED / f"targets_{target}.csv", parse_dates=["timestamp", "target_time"])
    t = t[t.status == "ok"]
    meta = pd.read_csv(C.PROCESSED / "data_metadata.csv", usecols=["row_id", "field_zone"])
    info = t[["row_id", "timestamp", "target_time", C.SENSOR]].merge(meta, on="row_id", validate="1:1")
    info = info.sort_values(["timestamp", "row_id"]).reset_index(drop=True)
    X = data.set_index("row_id").loc[info.row_id, columns].reset_index(drop=True)
    y = t.set_index("row_id").loc[info.row_id, "target_label"].reset_index(drop=True)
    return X, y, info


def build_preprocessor(columns, categorical=("crop_type", "growth_stage"), imputer=None,
                       scaler=None, clip=None):
    """Unfitted transformer. Put it inside a Pipeline so it is fitted on training rows only."""
    cfg = C.preprocessing_config()
    imputer = imputer or cfg["imputer"]
    scaler = scaler or cfg["scaler"]
    clip = clip or cfg["outlier_clip_quantiles"]
    check_features(columns)
    num = [c for c in columns if c not in categorical]
    cat = [c for c in columns if c in categorical]
    steps = []
    if clip:
        steps.append(("clip", QuantileClipper(*clip)))
    if imputer == "knn":
        steps.append(("impute", KNNImputer(add_indicator=True)))
    else:
        steps.append(("impute", SimpleImputer(strategy=imputer, add_indicator=True)))
    if scaler != "none":
        steps.append(("scale", {"standard": StandardScaler, "robust": RobustScaler}[scaler]()))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(steps), num), ("cat", Pipeline(cat_steps), cat)])
