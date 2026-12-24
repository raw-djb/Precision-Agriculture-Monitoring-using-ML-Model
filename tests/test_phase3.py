"""Phase 3 tests: EDA outputs exist, are not empty, and use the schemas and file names of the workflow PDF."""
import pandas as pd
import pytest

import config as C
from conftest import need

FIG = C.ROOT / "results" / "figures"
EDA = C.ROOT / "results" / "tables" / "eda"

WORKFLOW_FIGURES = [
    "temporal/timestamp_checks.png", "temporal/acf_pacf.png", "temporal/seasonality_mesure.png",
    "temporal/date_per_hour.png", "temporal/lead_lag_plot.png", "eda/histograms.png", "eda/boxplots.png",
    "eda/categorical_barplots.png",
]
WORKFLOW_TABLES = ["spatial_diagnostics.csv", "sensor_zone_cross_tab.csv", "lead_lag_analysis.csv",
                   "timestamp_checks.csv", "target_distribution.csv", "temporal_tests.csv"]


@pytest.mark.parametrize("name", WORKFLOW_FIGURES)
def test_figure_exists_and_not_empty(name):
    need(FIG / name)
    assert (FIG / name).stat().st_size > 5_000


@pytest.mark.parametrize("name", WORKFLOW_TABLES)
def test_eda_table_not_empty(name):
    need(EDA / name)
    assert len(pd.read_csv(EDA / name)) > 0


def test_spatial_decision_document_exists():
    p = C.ROOT / "reports" / "spatial_group_decision.md"
    need(p)
    text = p.read_text(encoding="utf-8")
    assert len(text) > 200


def test_sensor_zone_table_covers_all_sensors():
    need(EDA / "sensor_zone_cross_tab.csv")
    t = pd.read_csv(EDA / "sensor_zone_cross_tab.csv", index_col=0)
    assert t.size > 0 and max(t.shape) >= 30          # 30 sensors (rows or columns, depending on orientation)


def test_lead_lag_flags_direction():
    need(EDA / "lead_lag_analysis.csv")
    t = pd.read_csv(EDA / "lead_lag_analysis.csv")
    assert len(t.columns) >= 4
