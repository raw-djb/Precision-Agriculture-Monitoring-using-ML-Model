"""Phase 1 tests: configuration, dataset integrity, row_id mapping, targets, purge rule."""
import numpy as np
import pandas as pd
import pytest

import config as C
import data_checks as D
import features as F
import splits as S
import temporal as T
from conftest import need


# ---- configuration (no dataset needed) -------------------------------------------------------------
def test_scenario_counts():
    spec = C.load_scenarios()
    assert {k: len(v) for k, v in spec["features"].items()} == spec["expected_counts"]
    assert spec["expected_counts"] == {"A": 20, "A_noP": 16, "B": 17, "B_noP": 13}


def test_scenarios_have_no_repeats_and_no_forbidden_columns():
    spec = C.load_scenarios()
    forbidden = set(spec["excluded_leakage"]) | set(spec["excluded_metadata"]) | {C.TARGET, C.TIME, C.SENSOR}
    for name, feats in spec["features"].items():
        assert len(set(feats)) == len(feats), name
        assert not set(feats) & forbidden, name


def test_scenario_relations():
    f = C.load_scenarios()["features"]
    assert set(f["A_noP"]) == set(f["A"]) - set(C.load_scenarios()["proxies_P4"])
    assert set(f["B"]) == set(f["A"]) - set(C.load_scenarios()["label_inputs_L3"])
    assert set(f["B_noP"]) == set(f["A"]) - set(C.load_scenarios()["proxies_P4"]) - set(C.load_scenarios()["label_inputs_L3"])


def test_expected_columns_are_32_and_unique():
    cols = C.expected_columns()
    assert len(cols) == 32 and len(set(cols)) == 32


def test_seed_and_hash_constants():
    assert C.SEED == 42
    assert len(C.EXPECTED_SHA256) == 64


# ---- purge rule on a tiny hand-written table (unit test of the rule only) ---------------------------
def test_purge_keeps_only_targets_observed_before_start():
    t = pd.DataFrame({"status": ["ok", "ok", "ok", "no_later_reading"],
                      "target_time": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 12:00", "2024-01-01 13:00", None])})
    kept = S.purge(t, pd.Timestamp("2024-01-01 12:00"))
    assert kept.index.tolist() == [0]


# ---- real dataset ---------------------------------------------------------------------------------
def test_original_file_hash_and_shape():
    need(C.RAW_CSV)
    assert C.sha256(C.RAW_CSV) == C.EXPECTED_SHA256
    text, df = D.load_raw(C.RAW_CSV)
    assert (len(df), text.shape[1]) == C.EXPECTED_SHAPE


def test_row_id_is_zero_based_and_maps_to_file_line():
    need(C.RAW_CSV)
    _, df = D.load_raw(C.RAW_CSV)
    assert df.row_id.tolist() == list(range(len(df)))
    lines = C.RAW_CSV.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(df) + 1
    for rid in (0, 1, 1183, 7586, 10929, len(df) - 1):
        line = lines[rid + 2 - 1]                      # source_file_line = row_id + 2 (1-based line numbers)
        assert line.startswith(str(df.loc[rid, C.TIME])), rid


def test_scenario_checks_pass_on_real_columns():
    need(C.RAW_CSV)
    text, _ = D.load_raw(C.RAW_CSV)
    for name, r in F.check_scenarios(text.columns).items():
        assert r["count_ok"] and r["no_repeats"] and not r["forbidden_present"] and not r["absent_from_data"], name


def test_t1_is_next_reading_of_same_sensor(raw_df):
    t = T.build_targets(raw_df, "T1")
    ok = t[t.status == "ok"]
    d = raw_df.sort_values([C.SENSOR, C.TIME, "row_id"])
    d["next_time"] = d.groupby(C.SENSOR)[C.TIME].shift(-1)
    expect = d.set_index("row_id").loc[ok.row_id, "next_time"].to_numpy()
    assert (ok.target_time.to_numpy() == expect).all()
    assert (ok.target_time > ok[C.TIME]).all()
    src = raw_df.set_index("row_id").loc[ok.target_row_id.astype(int)]
    assert (src[C.SENSOR].to_numpy() == ok[C.SENSOR].to_numpy()).all()
    assert (src[C.TARGET].to_numpy() == ok.target_label.to_numpy()).all()


def test_t2_window(raw_df):
    t = T.build_targets(raw_df, "T2")
    ok = t[t.status == "ok"]
    assert len(ok) > 0
    assert ok.horizon_h.between(C.T2_HORIZON_H - C.T2_TOLERANCE_H, C.T2_HORIZON_H + C.T2_TOLERANCE_H).all()


def test_split_boundaries_order(raw_df):
    gap_start, test_start = S.boundaries(raw_df)
    assert gap_start < test_start
    assert (test_start - gap_start) == pd.Timedelta(hours=C.GAP_HOURS)
    share = (raw_df[C.TIME] >= test_start).mean()
    assert abs(share - C.TEST_FRACTION) < 0.01
