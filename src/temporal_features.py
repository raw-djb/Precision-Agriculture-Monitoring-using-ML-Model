"""Step 3: past-only features, computed separately for each sensor.

For a reading at time t, only readings of the same sensor with timestamp <= t are used.
Labels and irrigation columns are never used.
"""
import numpy as np
import pandas as pd
import config as C
from preprocess import load_typed

TIME_FEATURES = ["hour_sin", "hour_cos", "hours_since_prev", "n_readings_24h"]


def base_numeric(df):
    return [c for c in C.load_scenarios()["features"]["A"] if pd.api.types.is_numeric_dtype(df[c])]


def engineered_names(base, cfg):
    out = []
    for col in base:
        out += [f"{col}__lag{k}" for k in cfg["lags"]]
        out += [f"{col}__mean{h}h" for h in cfg["rolling_windows_hours"]]
        out.append(f"{col}__std{cfg['rolling_std_window_hours']}h")
    return out


def build_features(df, cfg=None):
    cfg = cfg or C.preprocessing_config()
    base = base_numeric(df)
    d = df.sort_values([C.SENSOR, C.TIME, "row_id"], kind="stable")
    parts = []
    for _, g in d.groupby(C.SENSOR, sort=True):
        if g[C.TIME].duplicated().any():
            raise ValueError("duplicate timestamps within a sensor: define a rule before building lags")
        cols = {"row_id": g.row_id.values}
        indexed = g.set_index(C.TIME)[base]
        for k in cfg["lags"]:
            for c in base:
                cols[f"{c}__lag{k}"] = indexed[c].shift(k).values
        for h in cfg["rolling_windows_hours"]:
            roll = indexed.rolling(f"{h}h", closed="right")
            mean = roll.mean()
            for c in base:
                cols[f"{c}__mean{h}h"] = mean[c].values
        h = cfg["rolling_std_window_hours"]
        std = indexed.rolling(f"{h}h", closed="right").std()
        for c in base:
            cols[f"{c}__std{h}h"] = std[c].values
        hour = g[C.TIME].dt.hour + g[C.TIME].dt.minute / 60
        cols["hour_sin"] = np.sin(2 * np.pi * hour / 24).values
        cols["hour_cos"] = np.cos(2 * np.pi * hour / 24).values
        cols["hours_since_prev"] = (g[C.TIME].diff().dt.total_seconds() / 3600).values
        cols["n_readings_24h"] = indexed[base[0]].rolling("24h", closed="right").count().values
        parts.append(pd.DataFrame(cols))
    out = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
    return out[["row_id"] + engineered_names(base, cfg) + TIME_FEATURES]


def feature_sets(df, cfg=None):
    """A scenario only gets history of variables that belong to it."""
    cfg = cfg or C.preprocessing_config()
    numeric = set(base_numeric(df))
    sets = {}
    for name, base in C.load_scenarios()["features"].items():
        eng = engineered_names([c for c in base if c in numeric], cfg) + TIME_FEATURES
        sets[name] = {"base": base, "engineered": eng, "n_base": len(base), "n_engineered": len(eng)}
    return sets


def run():
    _, df = load_typed()
    cfg = C.preprocessing_config()
    feats = build_features(df, cfg)
    feats.to_csv(C.PROCESSED / "temporal_features.csv", index=False)
    C.save_json(feature_sets(df, cfg), C.PROCESSED / "feature_sets.json")
    C.save_json({"source_columns": base_numeric(df), "lags_readings": cfg["lags"],
                 "rolling_windows_hours": cfg["rolling_windows_hours"],
                 "formulas": {"lagK": "value K readings earlier, same sensor",
                              "meanNh/stdNh": "over readings with time in (t-N h, t], same sensor",
                              "hours_since_prev": "t minus previous reading time",
                              "n_readings_24h": "count of readings in (t-24 h, t]",
                              "hour_sin/cos": "sin/cos(2*pi*hour/24)"},
                 "lag_direction": "past only", "grouping": C.SENSOR,
                 "boundary_handling": "no value across sensors; missing history left blank",
                 "availability_assumption": "all readings of the sensor up to and including t are available at prediction time, including readings from earlier evaluation periods",
                 "excluded_sources": C.load_scenarios()["excluded_leakage"] + [C.TARGET],
                 "status": "optional block (configuration C5); not part of the 20/16/17/13 base counts",
                 "missing_per_feature": {k: int(v) for k, v in feats.isna().sum().items() if v}},
                C.PROCESSED / "temporal_feature_manifest.json")


if __name__ == "__main__":
    run()
