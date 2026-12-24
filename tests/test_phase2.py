"""Phase 2 tests: cleaned tables, temporal features without future information, output schemas."""
import json

import numpy as np
import pandas as pd
import pytest

import config as C
import exploratory
import pipeline as P
import temporal_features as TF
from conftest import need


def test_data_clean_matches_original(raw_df):
    path = C.PROCESSED / "data_clean.csv"
    need(path)
    spec = C.load_scenarios()
    clean = pd.read_csv(path, parse_dates=["timestamp"])
    assert list(clean.columns) == ["row_id", "timestamp", C.TARGET] + spec["features"]["A"]
    assert clean.row_id.tolist() == list(range(15000))
    assert not clean.isna().any().any()
    for c in clean.columns:
        a, b = clean[c], raw_df[c]
        if pd.api.types.is_numeric_dtype(b):
            assert np.array_equal(a.to_numpy(), b.to_numpy()), c
        else:
            assert a.astype(str).tolist() == b.astype(str).tolist(), c


def test_irrigation_only_in_metadata():
    need(C.PROCESSED / "data_clean.csv", C.PROCESSED / "data_metadata.csv")
    spec = C.load_scenarios()
    clean = pd.read_csv(C.PROCESSED / "data_clean.csv", nrows=5)
    meta = pd.read_csv(C.PROCESSED / "data_metadata.csv")
    assert not set(spec["excluded_leakage"]) & set(clean.columns)
    assert set(spec["excluded_leakage"]) <= set(meta.columns)
    assert (meta.source_file_line == meta.row_id + 2).all()


def test_manifest_records_original_hash():
    need(C.PROCESSED / "dataset_manifest.json")
    m = json.loads((C.PROCESSED / "dataset_manifest.json").read_text())
    assert m["source_sha256"] == C.EXPECTED_SHA256
    assert m["row_count"] == 15000 and m["original_column_count"] == 32
    assert m["seed"] == 42


def test_engineered_feature_counts(raw_df):
    sets = TF.feature_sets(raw_df)
    assert {k: v["n_base"] for k, v in sets.items()} == {"A": 20, "A_noP": 16, "B": 17, "B_noP": 13}
    assert {k: v["n_engineered"] for k, v in sets.items()} == {"A": 94, "A_noP": 74, "B": 79, "B_noP": 59}


def test_no_forbidden_predictors_in_any_scenario(raw_df):
    for name, s in TF.feature_sets(raw_df).items():
        P.check_features(s["base"] + s["engineered"])           # raises ValueError if a forbidden column is present
        roots = {c.split("__")[0] for c in s["engineered"] if "__" in c}
        assert roots <= set(s["base"]), name                      # history only of variables that belong to the scenario
        assert "horizon_h" not in s["engineered"] and "target_time" not in s["engineered"]


def test_forbidden_columns_are_rejected():
    for bad in ("irrigation_status", "irrigation_amount_l", "latitude", "target_label", "horizon_h", "irrigation_amount_l__lag1"):
        with pytest.raises(ValueError):
            P.check_features(["soil_ph", bad])


@pytest.mark.parametrize("quantile", [0.25, 0.5, 0.8])
def test_features_do_not_use_the_future(raw_df, quantile):
    """Delete every reading after a cut time: features of the remaining rows must not change."""
    cut = raw_df[C.TIME].quantile(quantile)
    part = raw_df[raw_df[C.TIME] <= cut]
    full = TF.build_features(raw_df).set_index("row_id").loc[part.row_id]
    small = TF.build_features(part).set_index("row_id")
    pd.testing.assert_frame_equal(full, small.loc[full.index], check_exact=False, rtol=1e-9, atol=1e-12)


def test_lags_stay_inside_one_sensor(raw_df):
    feats = TF.build_features(raw_df).set_index("row_id")
    d = raw_df.sort_values([C.SENSOR, C.TIME, "row_id"])
    col = "soil_ph"
    prev = d.groupby(C.SENSOR)[col].shift(1)
    prev.index = d.row_id.to_numpy()
    both = pd.concat([feats[f"{col}__lag1"], prev.rename("expected")], axis=1).dropna(how="all")
    pd.testing.assert_series_equal(both.iloc[:, 0].fillna(-999), both["expected"].fillna(-999), check_names=False, check_exact=False)
    first = d.groupby(C.SENSOR).head(1).row_id
    assert feats.loc[first, f"{col}__lag1"].isna().all()


def test_preprocessor_is_unfitted_and_learns_from_training_rows_only():
    from sklearn.utils.validation import check_is_fitted
    from sklearn.exceptions import NotFittedError
    pre = P.build_preprocessor(["soil_ph", "co2_ppm", "crop_type"])
    with pytest.raises(NotFittedError):
        check_is_fitted(pre)
    X = pd.DataFrame({"soil_ph": [1.0, 2.0, 3.0, 100.0], "co2_ppm": [10.0, 20.0, 30.0, 40.0], "crop_type": ["a", "b", "a", "b"]})
    fitted = pre.fit(X.iloc[:3])                                  # fitted on the first 3 rows only
    imputer = fitted.named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_.tolist() == [2.0, 20.0]            # medians of the training rows, not of all 4 rows


@pytest.mark.parametrize("name,ncol", [("Exploratory_Data.csv", 33), ("Exploratory_temporal.csv", 18)])
def test_exploratory_schemas(name, ncol):
    need(C.TABLES / name)
    t = pd.read_csv(C.TABLES / name)
    assert t.shape[1] == ncol and len(t) > 0
    expected = exploratory.DATA_COLUMNS if ncol == 33 else exploratory.TEMPORAL_COLUMNS
    assert list(t.columns) == list(expected)


def test_validation_report_has_no_failures():
    need(C.PROCESSED / "validation_report.json")
    r = json.loads((C.PROCESSED / "validation_report.json").read_text())
    assert r["n_failed"] == 0, [c for c in r["checks"] if not c["passed"]]
