"""Exploratory_Data.csv (33 columns) and Exploratory_temporal.csv (18 columns).
Schemas: All_files_CSV.pdf p1-2. Descriptive only, computed on all rows; never used to fit or select."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller
import config as C
from preprocess import load_typed
from temporal_features import base_numeric

DATA_COLUMNS = ("variable family type n_total n_missing pct_missing n_unique n_duplicates_key min q1 median q3 max "
                "mean std skewness kurtosis iqr n_out_iqr pct_out_iqr n_out_z pct_out_z n_out_if pct_out_if "
                "n_out_lof pct_out_lof max_abs_corr corr_partner vif modalities target_assoc target_pval notes").split()
TEMPORAL_COLUMNS = ("variable node_id n_records t_min t_max sampling_interval_median_sec sampling_interval_std_sec "
                    "pct_missing_intervals acf_lag1 acf_lag24 ljung_box_p adf_p trend_slope_per_day trend_pval "
                    "diurnal_amplitude seasonal_amplitude class_drift_pval notes").split()
FAMILIES = {
    "Temporal": ["timestamp"], "IoT": ["sensor_node_id", "battery_level_pct", "signal_strength_dbm", "sensor_status"],
    "Spatial": ["field_zone", "latitude", "longitude"], "Crop": ["crop_type", "growth_stage"],
    "Soil": ["soil_temperature_c", "soil_moisture_pct", "soil_ph", "soil_ec_ds_m", "nitrogen_mg_kg",
             "phosphorus_mg_kg", "potassium_mg_kg"],
    "Atmospheric": ["atmospheric_pressure_hpa", "wind_speed_m_s", "wind_direction_deg", "co2_ppm"],
    "Environmental": ["air_temperature_c", "relative_humidity_pct", "solar_radiation_w_m2", "light_intensity_lux",
                      "rainfall_mm", "leaf_wetness_pct", "evapotranspiration_mm"],
    "Irrigation": ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"],
    "Target": ["environmental_condition"],
}


def eda_table(text, df):
    cfg = C.preprocessing_config()
    cols = list(text.columns)
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    corr = df[numeric].corr()
    vif = pd.Series(np.diag(np.linalg.pinv(corr.values)), index=numeric)
    family = {c: f for f, members in FAMILIES.items() for c in members}
    dup = int(df.duplicated([C.TIME, C.SENSOR, "field_zone"]).sum())
    spec = C.load_scenarios()
    rows = []
    for col in cols:
        s = df[col]
        kind = ("datetime" if col == C.TIME else "id" if col == C.SENSOR
                else "numeric" if col in numeric else "categorical")
        r = dict.fromkeys(DATA_COLUMNS, np.nan)
        r.update(variable=col, family=family[col], type=kind, n_total=len(s), n_missing=int(s.isna().sum()),
                 pct_missing=100 * s.isna().mean(), n_unique=s.nunique(), n_duplicates_key=dup)
        notes = []
        if col in spec["excluded_leakage"]:
            notes.append("LEAKAGE: encodes Dry_Stress; excluded from predictors")
        if col in spec["label_inputs_L3"]:
            notes.append("label input of an inferred rule; removed in scenarios B, B_noP")
        if col in spec["proxies_P4"]:
            notes.append("proxy candidate; removed in A_noP, B_noP")
        if col in spec["excluded_metadata"] + spec["identifiers"]:
            notes.append("not a predictor")
        if kind == "numeric":
            v = s.to_numpy(float).reshape(-1, 1)
            q1, med, q3 = s.quantile([.25, .5, .75])
            iqr = q3 - q1
            n_iqr = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            n_z = int((np.abs((s - s.mean()) / s.std()) > 3).sum())
            n_if = int((IsolationForest(contamination=cfg["isolation_forest_contamination"],
                                        random_state=C.SEED).fit_predict(v) == -1).sum())
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                n_lof = int((LocalOutlierFactor(n_neighbors=cfg["lof_neighbors"]).fit_predict(v) == -1).sum())
            if w:
                notes.append("LOF unreliable: many repeated values")
            partner = corr[col].drop(col).abs().idxmax()
            r.update(min=s.min(), q1=q1, median=med, q3=q3, max=s.max(), mean=s.mean(), std=s.std(),
                     skewness=s.skew(), kurtosis=s.kurt(), iqr=iqr, n_out_iqr=n_iqr, pct_out_iqr=100 * n_iqr / len(s),
                     n_out_z=n_z, pct_out_z=100 * n_z / len(s), n_out_if=n_if, pct_out_if=100 * n_if / len(s),
                     n_out_lof=n_lof, pct_out_lof=100 * n_lof / len(s), max_abs_corr=abs(corr.loc[col, partner]),
                     corr_partner=partner, vif=vif[col])
            f, p = stats.f_oneway(*[g.to_numpy() for _, g in s.groupby(df[C.TARGET])])
            r.update(target_assoc=f"anova_F={f:.2f}", target_pval=p)
            notes.append(f"IF share is set by contamination={cfg['isolation_forest_contamination']}")
        elif kind in ("categorical", "id"):
            r["modalities"] = s.nunique()
            if col != C.TARGET:
                res = stats.chi2_contingency(pd.crosstab(s, df[C.TARGET]))
                r.update(target_assoc=f"chi2={res.statistic:.2f}", target_pval=res.pvalue)
        r["notes"] = "; ".join(notes) or "none"
        rows.append(r)
    out = pd.DataFrame(rows, columns=DATA_COLUMNS)
    for c in ["n_total", "n_missing", "n_unique", "n_duplicates_key", "n_out_iqr", "n_out_z",
              "n_out_if", "n_out_lof", "modalities"]:
        out[c] = out[c].astype("Int64")
    return out


def temporal_table(df):
    lag = C.preprocessing_config()["ljung_box_lag"]
    variables = base_numeric(df)
    d = df.sort_values([C.TIME, "row_id"])
    groups = [("ALL", d)] + [(n, g) for n, g in d.groupby(C.SENSOR, sort=True)]
    rows = []
    for node, g in groups:
        times = g[C.TIME]
        step = times.diff().dt.total_seconds().dropna()
        median = step.median()
        missing = np.maximum(np.round(step / median) - 1, 0).sum()
        pct_missing = 100 * missing / (missing + len(step))
        table = pd.crosstab(times.dt.month, g[C.TARGET])
        drift = stats.chi2_contingency(table).pvalue
        low = (stats.chi2_contingency(table).expected_freq < 5).any()
        days = (times - times.iloc[0]).dt.total_seconds() / 86400
        for var in variables:
            x = g[var].to_numpy(float)
            a = acf(x, nlags=24, fft=True)
            trend = stats.linregress(days, x)
            notes = ["merged stream mixes 30 sensors" if node == "ALL"
                     else "irregular sampling: lags count records, not hours; pct_missing relative to node median interval"]
            if low:
                notes.append("drift chi-square has expected counts below 5")
            rows.append([var, node, len(g), times.min().strftime("%Y-%m-%d %H:%M"), times.max().strftime("%Y-%m-%d %H:%M"),
                         float(median), float(step.std()), float(pct_missing), a[1], a[24],
                         float(acorr_ljungbox(x, lags=[lag]).lb_pvalue.iloc[0]),
                         float(adfuller(x, maxlag=24, autolag="AIC", result_object=False)[1]), trend.slope, trend.pvalue,
                         float(np.ptp(g.groupby(times.dt.hour)[var].mean())),
                         float(np.ptp(g.groupby(times.dt.month)[var].mean())), float(drift), "; ".join(notes)])
    return pd.DataFrame(rows, columns=TEMPORAL_COLUMNS)


def run():
    text, df = load_typed()
    eda_table(text, df).to_csv(C.TABLES / "Exploratory_Data.csv", index=False)
    temporal_table(df).to_csv(C.TABLES / "Exploratory_temporal.csv", index=False)


if __name__ == "__main__":
    run()
