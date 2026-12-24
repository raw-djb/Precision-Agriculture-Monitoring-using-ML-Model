"""Scenario membership, leakage guards and descriptive proxy evidence (development rows only)."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from config import SEED, TARGET, TIME, SENSOR, load_scenarios


def check_scenarios(columns):
    spec = load_scenarios()
    forbidden = set(spec["excluded_leakage"]) | set(spec["excluded_metadata"]) | {TARGET, TIME, SENSOR, "row_id"}
    out = {}
    for name, feats in spec["features"].items():
        out[name] = {"n": len(feats), "expected": spec["expected_counts"][name],
                     "count_ok": len(feats) == spec["expected_counts"][name],
                     "no_repeats": len(set(feats)) == len(feats),
                     "forbidden_present": sorted(set(feats) & forbidden),
                     "future_or_target_named": [f for f in feats if f.startswith(("target", "next_", "future"))],
                     "absent_from_data": sorted(set(feats) - set(columns))}
    return out


def proxy_screen(dev):
    """R^2 of rebuilding each label input from one other numeric feature."""
    spec = load_scenarios()
    cv = KFold(5, shuffle=True, random_state=SEED)
    rows = []
    for feat in spec["proxies_P4"] + spec["other_R13"]:
        if not pd.api.types.is_numeric_dtype(dev[feat]):
            continue
        for target in spec["label_inputs_L3"]:
            X, y = dev[[feat]], dev[target]
            lin = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()
            hgb = cross_val_score(HistGradientBoostingRegressor(random_state=SEED, max_iter=60),
                                  X, y, cv=cv, scoring="r2").mean()
            rows.append({"feature": feat, "label_input": target, "r2_linear": lin, "r2_boosting": hgb})
    return pd.DataFrame(rows)


def label_rule_check(dev):
    """Descriptive: rule inferred by an earlier audit (report 03), natural comparators."""
    sm, rh, t = dev.soil_moisture_pct, dev.relative_humidity_pct, dev.air_temperature_c
    pred = pd.Series("Optimal", index=dev.index)
    pred[(sm > 70) | (t < 20) | (rh < 45) | (t > 32) | (rh > 80)] = "Adverse"
    pred[t > 34] = "Heat_Stress"
    pred[rh > 85] = "High_Humidity"
    pred[sm <= 35] = "Dry_Stress"
    return {"rows": len(dev), "exceptions": int((pred != dev[TARGET]).sum()),
            "agreement": float((pred == dev[TARGET]).mean()),
            "exception_row_ids": dev.row_id[pred != dev[TARGET]].tolist()}


def joint_reconstruction(dev):
    """R^2 of rebuilding each label input (and ET) from several columns together."""
    spec = load_scenarios()
    cv = KFold(5, shuffle=True, random_state=SEED)
    jobs = []
    for target in spec["label_inputs_L3"]:
        for name in ("B", "B_noP"):
            cols = [c for c in spec["features"][name] if pd.api.types.is_numeric_dtype(dev[c])]
            jobs.append((target, f"numeric features of {name}", cols))
    jobs.append(("evapotranspiration_mm", "solar, air temp, humidity, wind",
                 ["solar_radiation_w_m2", "air_temperature_c", "relative_humidity_pct", "wind_speed_m_s"]))
    rows = []
    for target, label, cols in jobs:
        for model_name, model in [("linear", LinearRegression()),
                                  ("boosting", HistGradientBoostingRegressor(random_state=SEED, max_iter=100))]:
            r2 = cross_val_score(model, dev[cols], dev[target], cv=cv, scoring="r2").mean()
            rows.append({"rebuilt_column": target, "from": label, "estimator": model_name, "r2": r2})
    return pd.DataFrame(rows)
