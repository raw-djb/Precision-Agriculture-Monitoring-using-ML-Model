"""Schema and quality checks. Nothing here modifies the data."""
import csv
import numpy as np
import pandas as pd
from config import TIME, SENSOR, TARGET, CLASSES, load_scenarios, expected_columns

# Plausibility limits are ASSUMPTIONS: the dataset's units are not documented.
RANGES = {
    "soil_moisture_pct": (0, 100), "relative_humidity_pct": (0, 100), "leaf_wetness_pct": (0, 100),
    "battery_level_pct": (0, 100), "air_temperature_c": (-40, 60), "soil_temperature_c": (-40, 70),
    "soil_ph": (0, 14), "soil_ec_ds_m": (0, None), "nitrogen_mg_kg": (0, None),
    "phosphorus_mg_kg": (0, None), "potassium_mg_kg": (0, None), "rainfall_mm": (0, None),
    "evapotranspiration_mm": (0, None), "solar_radiation_w_m2": (0, 1500),
    "light_intensity_lux": (0, None), "atmospheric_pressure_hpa": (800, 1100),
    "wind_speed_m_s": (0, 75), "wind_direction_deg": (0, 360), "co2_ppm": (0, None),
    "irrigation_amount_l": (0, None), "water_flow_rate_l_min": (0, None),
    "latitude": (-90, 90), "longitude": (-180, 180), "signal_strength_dbm": (-150, 0),
}
NON_NUMERIC = {"timestamp", "sensor_node_id", "field_zone", "crop_type", "growth_stage",
               "irrigation_status", "sensor_status", "environmental_condition"}


def load_raw(path):
    """Text copy (to inspect formats) and typed copy. row_id = 0-based file position."""
    text = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = pd.read_csv(path)
    df.insert(0, "row_id", np.arange(len(df)))
    return text, df


def column_report(text, df):
    rows = []
    for col in text.columns:
        t = text[col]
        blank = t.str.strip().isin(["", "NA", "N/A", "NaN", "nan", "null", "None", "?"])
        unparsable = 0
        if col not in NON_NUMERIC:
            unparsable = int((pd.to_numeric(t, errors="coerce").isna() & ~blank).sum())
        low, high = RANGES.get(col, (None, None))
        out = 0
        if col in RANGES:
            v = pd.to_numeric(t, errors="coerce")
            out = int(((v < low) if low is not None else False).sum()) if low is not None else 0
            if high is not None:
                out += int((v > high).sum())
        variants = 0
        if col in NON_NUMERIC - {TIME}:
            variants = int(t.nunique() - t.str.strip().str.lower().nunique())
        rows.append({"column": col, "dtype": str(df[col].dtype), "n_unique": int(t.nunique()),
                     "n_missing": int(blank.sum()), "n_unparsable_numeric": unparsable,
                     "n_outside_assumed_range": out, "range_low": low, "range_high": high,
                     "n_outer_whitespace": int((t != t.str.strip()).sum()),
                     "n_case_or_space_variants": variants})
    return pd.DataFrame(rows)


def dataset_checks(text, df):
    original = list(text.columns)
    ts = pd.to_datetime(df[TIME], errors="coerce", format="mixed")
    spec = load_scenarios()
    features = spec["features"]["A"]
    return {
        "n_rows": len(df), "n_columns": len(original), "columns": original,
        "missing_expected_columns": sorted(set(expected_columns()) - set(original)),
        "unexpected_columns": sorted(set(original) - set(expected_columns())),
        "duplicate_full_rows": int(text.duplicated().sum()),
        "duplicate_timestamp_sensor_zone": int(text.duplicated([TIME, SENSOR, "field_zone"]).sum()),
        "duplicate_timestamp_sensor": int(text.duplicated([SENSOR, TIME]).sum()),
        "duplicate_timestamp_any_sensor": int(text.duplicated([TIME]).sum()),
        "duplicate_scenario_A_vectors": int(text.duplicated(features).sum()),
        "timestamp_unparsable": int(ts.isna().sum()),
        "timestamp_formats": text[TIME].str.replace(r"\d", "9", regex=True).value_counts().to_dict(),
        "timestamp_min": ts.min(), "timestamp_max": ts.max(),
        "file_is_chronological": bool(ts.is_monotonic_increasing),
        "n_sensors": int(df[SENSOR].nunique()), "sensor_ids": sorted(df[SENSOR].astype(str).unique()),
        "n_classes": int(df[TARGET].nunique()),
        "unexpected_classes": sorted(set(df[TARGET].dropna()) - set(CLASSES)),
        "absent_classes": sorted(set(CLASSES) - set(df[TARGET])),
    }


def class_distribution(df):
    c = df[TARGET].value_counts()
    return pd.DataFrame({"class": c.index, "count": c.values,
                         "percentage": (100 * c.values / len(df)).round(4)})


def irrigation_report(df):
    out = []
    for col in load_scenarios()["excluded_leakage"]:
        for label, group in df.groupby(TARGET)[col]:
            row = {"column": col, "class": label, "n": len(group)}
            if pd.api.types.is_numeric_dtype(group):
                row.update(min=group.min(), median=group.median(), max=group.max(),
                           share_above_zero=float((group > 0).mean()))
            else:
                row.update(values=str(group.value_counts().to_dict()))
            out.append(row)
    return pd.DataFrame(out)


def verify_row_id(path, df):
    """Re-read the file line by line: line row_id+2 must hold that row."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        i_t, i_s = header.index(TIME), header.index(SENSOR)
        lines, mismatches = 0, 0
        for row_id, row in enumerate(reader):
            lines += 1
            if reader.line_num != row_id + 2 or row_id >= len(df) or \
               row[i_t] != str(df[TIME].iat[row_id]) or row[i_s] != str(df[SENSOR].iat[row_id]):
                mismatches += 1
    return {"definition": "0-based data row position", "mapping": "source_file_line = row_id + 2",
            "data_lines": lines, "rows_loaded": len(df), "mismatches": mismatches,
            "verified": mismatches == 0 and lines == len(df)}
