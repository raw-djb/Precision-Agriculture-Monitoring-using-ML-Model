"""Step 1: fixed, documented cleaning. No imputation, scaling, clipping or selection here."""
import pandas as pd
import config as C
import data_checks as D

CATEGORICAL = ["sensor_node_id", "field_zone", "crop_type", "growth_stage",
               "irrigation_status", "sensor_status", "environmental_condition"]


def load_typed(path=C.RAW_CSV):
    """Read the original file, check it, and apply type conversions only."""
    if C.sha256(path) != C.EXPECTED_SHA256:
        raise SystemExit("STOP: input differs from the recorded original file.")
    text, df = D.load_raw(path)
    df[C.TIME] = pd.to_datetime(df[C.TIME], format="%Y-%m-%d %H:%M:%S", errors="raise")
    for col in CATEGORICAL:
        df[col] = df[col].astype("string")
    return text, df


def clean_tables(df):
    spec = C.load_scenarios()
    clean = df[["row_id", C.TIME, C.TARGET] + spec["features"]["A"]].copy()
    meta = df[["row_id", C.SENSOR] + spec["excluded_metadata"] + spec["excluded_leakage"]].copy()
    meta.insert(1, "source_file_line", meta.row_id + 2)
    return clean, meta


def decisions(text):
    spec = C.load_scenarios()
    rep = D.column_report(text, D.load_raw(C.RAW_CSV)[1])
    n_missing, n_range = int(rep.n_missing.sum()), int(rep.n_outside_assumed_range.sum())
    rows = [
        ("row_id", "create", "traceability", "0-based file position; line = row_id + 2", "fixed"),
        ("timestamp", "parse YYYY-MM-DD HH:MM:SS", "type conversion", "all rows share this format", "fixed"),
        ("categorical columns", "store as string", "type conversion", "no case or space variants", "fixed"),
        ("all columns: missing values", "none needed", "no missing values", f"{n_missing} missing cells", "fixed"),
        ("all rows: duplicates", "none removed", "no duplicates", f"{int(text.duplicated().sum())} duplicate rows", "fixed"),
        ("all numeric: range rules", "no row changed or removed", "no value outside assumed limits", f"{n_range} values outside", "fixed"),
        ("statistical outliers", "kept, only reported", "may be real events (assignment p4)", "see Exploratory_Data.csv", "fixed"),
        ("engineered missing history", "left blank; imputed inside training folds", "series starts", "temporal_features.csv", "learned"),
    ]
    for col in spec["excluded_leakage"]:
        rows.append((col, "exclude from predictors; keep in data_metadata.csv", "direct target leakage",
                     "irrigation_vs_class.csv: non-zero/On exactly for Dry_Stress", "fixed"))
    for col in spec["excluded_metadata"] + spec["identifiers"]:
        rows.append((col, "not a predictor", "identifier or audit metadata", "working decision", "fixed"))
    return pd.DataFrame(rows, columns=["column_or_row_rule", "action", "reason", "evidence", "fixed_or_learned"])


def quality_report(text, df):
    checks = D.dataset_checks(text, D.load_raw(C.RAW_CSV)[1])
    rows = []
    for rec in D.column_report(text, D.load_raw(C.RAW_CSV)[1]).to_dict("records"):
        for key in ["dtype", "n_missing", "n_unparsable_numeric", "n_outside_assumed_range", "n_case_or_space_variants"]:
            status = "info" if key == "dtype" else ("pass" if rec[key] == 0 else "review")
            rows.append((key, rec["column"], rec[key], status))
    for key in ["duplicate_full_rows", "duplicate_timestamp_sensor", "duplicate_timestamp_sensor_zone",
                "duplicate_timestamp_any_sensor", "timestamp_unparsable"]:
        rows.append((key, "ALL", checks[key], "pass" if checks[key] == 0 else "review"))
    rows.append(("file_is_chronological", "timestamp", checks["file_is_chronological"],
                 "pass" if checks["file_is_chronological"] else "review"))
    return pd.DataFrame(rows, columns=["check", "column", "value", "status"])


def run():
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    text, df = load_typed()
    clean, meta = clean_tables(df)
    clean.to_csv(C.PROCESSED / "data_clean.csv", index=False)
    meta.to_csv(C.PROCESSED / "data_metadata.csv", index=False)
    decisions(text).to_csv(C.PROCESSED / "cleaning_decisions.csv", index=False)
    D.class_distribution(df).to_csv(C.TABLES / "class_distribution.csv", index=False)
    quality_report(text, df).to_csv(C.TABLES / "data_quality_report.csv", index=False)
    step = df[C.TIME].sort_values().diff().dropna().dt.total_seconds() / 60
    src = sorted((C.ROOT / "src").glob("*.py"))
    C.save_json({"source_file": C.RAW_CSV.name, "source_sha256": C.EXPECTED_SHA256,
                 "row_count": len(df), "original_column_count": text.shape[1], "original_columns": list(text.columns),
                 "clean_columns": list(clean.columns), "metadata_columns": list(meta.columns),
                 "target": C.TARGET, "classes": C.CLASSES,
                 "row_id_definition": "0-based data row position; source_file_line = row_id + 2",
                 "timestamp_frequency_minutes": {str(k): int(v) for k, v in step.value_counts().items()},
                 "script_version_sha256": {p.name: C.sha256(p)[:16] for p in src}, "seed": C.SEED},
                C.PROCESSED / "dataset_manifest.json")


if __name__ == "__main__":
    run()
