"""Shared constants and helpers. All paths are relative to the project root."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "precision_agriculture_dataset.csv"
EXPECTED_SHA256 = "f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2"
EXPECTED_SHAPE = (15000, 32)
SEED = 42
TIME, SENSOR, TARGET = "timestamp", "sensor_node_id", "environmental_condition"
CLASSES = ["Optimal", "Dry_Stress", "Adverse", "High_Humidity", "Heat_Stress"]

# Phase 1 design assumptions (see reports/phase1_methodology.md)
TEST_FRACTION, GAP_HOURS = 0.20, 24
T2_HORIZON_H, T2_TOLERANCE_H = 24, 2


def load_scenarios():
    spec = json.loads((ROOT / "config" / "feature_scenarios.json").read_text())
    spec["features"] = {name: [c for group in groups for c in spec[group]]
                        for name, groups in spec["scenarios"].items()}
    return spec


def expected_columns():
    s = load_scenarios()
    return (s["features"]["A"] + s["excluded_leakage"] + s["excluded_metadata"]
            + s["identifiers"] + [s["target"]])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def preprocessing_config():
    return json.loads((ROOT / "config" / "preprocessing.json").read_text())


PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
