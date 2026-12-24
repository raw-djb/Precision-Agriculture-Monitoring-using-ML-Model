"""Phase 4 tests: split integrity, train/test separation, selection frozen before the test, model code, output schemas."""
import json

import numpy as np
import pandas as pd
import pytest

import config as C
from conftest import need

SPL = C.ROOT / "splits"
TAB = C.ROOT / "results" / "tables" / "ml"


def _targets(kind="T1"):
    p = C.PROCESSED / f"targets_{kind}.csv"
    need(p)
    return pd.read_csv(p, parse_dates=["timestamp", "target_time"]).set_index("row_id")


def test_partitions_are_disjoint_and_complete():
    need(SPL / "dev_index.csv", SPL / "gap_index.csv", SPL / "test_index.csv", SPL / "split_summary.json")
    dev, gap, test = (pd.read_csv(SPL / f"{n}_index.csv", parse_dates=["timestamp"]) for n in ("dev", "gap", "test"))
    ids = [set(x.row_id) for x in (dev, gap, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == 15000
    s = json.loads((SPL / "split_summary.json").read_text())
    assert dev.timestamp.max() < pd.Timestamp(s["gap_start"]) <= gap.timestamp.min()
    assert pd.Timestamp(s["test_start"]) <= test.timestamp.min()
    assert s["dataset_sha256"] == C.EXPECTED_SHA256


@pytest.mark.parametrize("kind,suffix", [("T1", ""), ("T2", "_T2")])
def test_temporal_folds_respect_time_and_purge(kind, suffix):
    need(SPL / f"splits_temporal{suffix}.json")
    t = _targets(kind)
    folds = json.loads((SPL / f"splits_temporal{suffix}.json").read_text())
    assert len(folds) == 5
    test_ids = set(pd.read_csv(SPL / "test_index.csv").row_id)
    for k, f in folds.items():
        tr, ga, va = (np.array(f[x]) for x in ("train_row_ids", "gap_row_ids", "validation_row_ids"))
        assert not set(tr) & set(va) and not set(tr) & set(ga) and not set(va) & set(ga)
        assert not (set(tr) | set(va)) & test_ids
        v_start = t.loc[va, "timestamp"].min()
        assert t.loc[tr, "timestamp"].max() < v_start
        assert t.loc[tr, "target_time"].max() < v_start            # purge by target time
        assert (t.loc[tr, "status"] == "ok").all() and (t.loc[va, "status"] == "ok").all()


@pytest.mark.parametrize("stem,n_folds", [("splits_stratified", 30), ("splits_stratified5", 5)])
def test_stratified_folds_validate_each_row_once_per_repetition(stem, n_folds):
    need(SPL / f"{stem}.json")
    folds = json.loads((SPL / f"{stem}.json").read_text())
    assert len(folds) == n_folds
    dev = None
    for f in folds:
        tr, va = set(f["train_row_ids"]), set(f["validation_row_ids"])
        assert not tr & va
        dev = dev or (tr | va)
        assert (tr | va) == dev
    by_rep = {}
    for f in folds:
        by_rep.setdefault(f["repeat_id"], []).extend(f["validation_row_ids"])
    for rep, ids in by_rep.items():
        assert len(ids) == len(set(ids)) == len(dev), rep


def test_group_folds_keep_groups_apart():
    need(SPL / "splits_spatial.json")
    for f in json.loads((SPL / "splits_spatial.json").read_text()):
        assert not set(f["train_group_ids"]) & set(f["validation_group_ids"])
        assert not set(f["train_row_ids"]) & set(f["validation_row_ids"])


def test_no_development_fold_contains_test_rows():
    need(SPL / "test_index.csv", SPL / "splits_stratified5.json")
    test_ids = set(pd.read_csv(SPL / "test_index.csv").row_id)
    for f in json.loads((SPL / "splits_stratified5.json").read_text()):
        assert not (set(f["train_row_ids"]) | set(f["validation_row_ids"])) & test_ids


def test_selection_was_frozen_before_test_scores():
    need(TAB / "selection.json", TAB / "test_metrics.csv")
    sel = json.loads((TAB / "selection.json").read_text())
    assert sel["test_evaluated_before_freeze"] is False
    assert (TAB / "selection.json").stat().st_mtime <= (TAB / "test_metrics.csv").stat().st_mtime


# ---- model code (needs the ML packages, not the data) -----------------------------------------------
def test_metrics_perfect_and_chance():
    M = pytest.importorskip("ml_models")
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    m = M.metrics(y, y, np.eye(5)[y])
    assert m["f1_macro"] == 1.0 and m["accuracy"] == 1.0 and m["balanced_accuracy"] == 1.0
    m = M.metrics(y, np.zeros_like(y), np.eye(5)[np.zeros_like(y)])
    assert m["recall_Optimal"] == 1.0 and m["recall_Heat_Stress"] == 0.0


@pytest.mark.parametrize("name", ["tree", "rf", "extra_trees", "xgboost", "lightgbm", "mlp"])
def test_models_use_seed_42(name):
    M = pytest.importorskip("ml_models")
    est = M.estimator(name)
    assert est.get_params()["random_state"] == C.SEED


def test_experiment_grid_is_consistent():
    pytest.importorskip("ml_models")
    import ml_run
    jobs = ml_run.experiment_list()
    assert len(jobs) == len(set(jobs))
    e = json.loads((C.ROOT / "config" / "experiments.json").read_text())
    assert {j[0] for j in jobs} == set(e["targets"])
    assert {j[3] for j in jobs} == set(e["schemes"])
    c2 = {(j[0], j[1], j[3], j[4]) for j in jobs if j[2] == "C2_knn_impute"}
    c5 = {(j[0], j[1], j[3], j[4]) for j in jobs if j[2] == "C5_temporal"}
    assert c2 <= c5                                               # ml_report compares C2 against C5


# ---- output schemas --------------------------------------------------------------------------------
@pytest.mark.parametrize("name,cols", [
    ("results.csv", ["binome_id", "model_id", "model_family", "dataset_split", "cv_scheme", "cv_repetition", "cv_fold",
                     "niveau", "metric", "value", "random_state"]),
    ("hyperparameters.csv", ["binome_id", "model_id", "cv_repetition", "cv_fold", "hyperparameter", "value"]),
    ("feature_importance.csv", ["binome_id", "model_id", "cv_repetition", "cv_fold", "method", "feature", "importance"]),
    ("comparisons.csv", ["comparison_id", "binome_id", "model_a", "model_b", "metric", "mean_a", "mean_b", "delta",
                         "delta_ci_lower", "delta_ci_upper", "test_used", "significant", "practically_relevant"]),
    ("experiments.csv", ["binome_id", "model_id", "description", "library_versions", "start_time", "end_time"]),
])
def test_course_schema_files(name, cols):
    p = C.ROOT / "results" / name
    need(p)
    t = pd.read_csv(p)
    assert len(t) > 0
    assert set(cols) <= set(t.columns), set(cols) - set(t.columns)


@pytest.mark.parametrize("name", ["fold_metrics.csv", "compare_cv_results.csv", "test_metrics.csv"])
def test_ml_tables_not_empty(name):
    need(TAB / name)
    t = pd.read_csv(TAB / name)
    assert len(t) > 0 and "f1_macro" in " ".join(t.columns)
