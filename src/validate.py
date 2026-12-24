"""Validate every Phase 2 output. Any failed check stops with a non-zero exit."""
import json
import numpy as np
import pandas as pd
import config as C
from exploratory import DATA_COLUMNS, TEMPORAL_COLUMNS
from pipeline import check_features
from preprocess import load_typed
from temporal_features import build_features

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "passed": bool(ok), "detail": str(detail)})


def run():
    RESULTS.clear()
    _, raw = load_typed()
    spec = C.load_scenarios()
    P, T = C.PROCESSED, C.TABLES
    clean = pd.read_csv(P / "data_clean.csv", parse_dates=["timestamp"])
    meta = pd.read_csv(P / "data_metadata.csv")

    check("data_clean columns and order", list(clean.columns) == ["row_id", "timestamp", C.TARGET] + spec["features"]["A"])
    check("data_clean row count", len(clean) == 15000, len(clean))
    check("row_id unique and 0-based", clean.row_id.tolist() == list(range(15000)))
    check("data_clean no missing", clean.isna().sum().sum() == 0)
    check("data_clean target classes", set(clean[C.TARGET]) == set(C.CLASSES))
    same = all(np.array_equal(clean[c].to_numpy(), raw[c].to_numpy()) if pd.api.types.is_numeric_dtype(raw[c])
               else clean[c].astype(str).tolist() == raw[c].astype(str).tolist() for c in clean.columns)
    check("data_clean values equal original", same)
    check("data_clean types", clean.row_id.dtype.kind == "i" and clean.timestamp.dtype.kind == "M"
          and sum(pd.api.types.is_numeric_dtype(clean[c]) for c in spec["features"]["A"]) == 18)
    check("irrigation preserved in metadata", set(spec["excluded_leakage"]) <= set(meta.columns))
    check("irrigation absent from data_clean", not set(spec["excluded_leakage"]) & set(clean.columns))
    check("source_file_line", (meta.source_file_line == meta.row_id + 2).all())

    for kind in ("T1", "T2"):
        t = pd.read_csv(P / f"targets_{kind}.csv", parse_dates=["timestamp", "target_time"])
        ok = t[t.status == "ok"]
        src = raw.set_index("row_id").loc[ok.target_row_id.astype(int)]
        check(f"{kind} row count", len(t) == 15000, len(t))
        check(f"{kind} same sensor", (src[C.SENSOR].to_numpy() == ok[C.SENSOR].to_numpy()).all())
        check(f"{kind} strictly future", (ok.target_time > ok.timestamp).all())
        check(f"{kind} label matches source row", (src[C.TARGET].to_numpy() == ok.target_label.to_numpy()).all())
        check(f"{kind} time matches source row", (src[C.TIME].to_numpy() == ok.target_time.to_numpy()).all())
        check(f"{kind} unusable rows have no label", t[t.status != "ok"].target_label.isna().all())
        check(f"{kind} classes", set(ok.target_label) <= set(C.CLASSES))
        if kind == "T2":
            check("T2 within 24h +-2h", ok.horizon_h.between(22, 26).all())

    feats = pd.read_csv(P / "temporal_features.csv")
    sets = json.loads((P / "feature_sets.json").read_text())
    check("temporal_features rows", len(feats) == 15000 and feats.row_id.is_unique, len(feats))
    check("temporal_features columns", list(feats.columns) == ["row_id"] + sets["A"]["engineered"])
    check("first reading of each sensor has no lag", feats.filter(like="__lag1").isna().all(axis=1).sum() == 30)
    check("no infinite values", np.isfinite(feats.fillna(0).to_numpy()).all())
    for name, count in spec["expected_counts"].items():
        s = sets[name]
        check(f"{name} base feature count", s["n_base"] == count == len(s["base"]), s["n_base"])
        try:
            check_features(s["base"] + s["engineered"])
            check(f"{name} no forbidden predictors", True)
        except ValueError as e:
            check(f"{name} no forbidden predictors", False, e)
        roots = {c.split("__")[0] for c in s["engineered"] if "__" in c}
        check(f"{name} history only from own variables", roots <= set(s["base"]))

    # truncation test: removing the future must not change any feature
    for q in (0.25, 0.6, 0.9):
        cut = raw[C.TIME].quantile(q)
        part = build_features(raw[raw[C.TIME] <= cut])
        full = feats.set_index("row_id").loc[part.row_id]
        diff = np.abs(full.to_numpy() - part.set_index("row_id").to_numpy())
        same_nan = np.array_equal(full.isna().to_numpy(), part.set_index("row_id").isna().to_numpy())
        check(f"truncation test at {q:.0%} of time", same_nan and np.nanmax(diff) < 1e-6, f"max diff {np.nanmax(diff):.2e}")

    eda = pd.read_csv(T / "Exploratory_Data.csv")
    check("Exploratory_Data columns and order", list(eda.columns) == DATA_COLUMNS, len(eda.columns))
    check("Exploratory_Data one row per column", len(eda) == 32 and eda.variable.is_unique, len(eda))
    tmp = pd.read_csv(T / "Exploratory_temporal.csv")
    check("Exploratory_temporal columns and order", list(tmp.columns) == TEMPORAL_COLUMNS, len(tmp.columns))
    check("Exploratory_temporal rows", len(tmp) == 18 * 31, len(tmp))
    check("Exploratory_temporal no missing", tmp.isna().sum().sum() == 0, int(tmp.isna().sum().sum()))
    dist = pd.read_csv(T / "class_distribution.csv")
    check("class_distribution totals", dist["count"].sum() == 15000 and len(dist) == 5)
    q = pd.read_csv(T / "data_quality_report.csv")
    check("quality report has no review items", (q.status != "review").all(), int((q.status == "review").sum()))
    check("original unchanged", C.sha256(C.RAW_CSV) == C.EXPECTED_SHA256)

    failed = [r for r in RESULTS if not r["passed"]]
    C.save_json({"n_checks": len(RESULTS), "n_failed": len(failed), "checks": RESULTS}, P / "validation_report.json")
    print(f"{len(RESULTS)} checks, {len(failed)} failed")
    for r in failed:
        print("FAILED", r)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
